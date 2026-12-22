"""Local, single-writer accounting for one subscription window. No account access."""
from __future__ import annotations

import math
from pathlib import Path
import time

from .state import read_json, write_json


def _path(project):
    return Path(project) / "state" / "host-window.json"


def _number(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("Expected a finite nonnegative number")
    return value


_GROUP = ("kind", "model", "tier", "reasoning_effort", "speed")


def _validate_tokens(tokens):
    if not isinstance(tokens, dict) or set(tokens) - {"input", "cached_input", "output", "reasoning"} or any(
            type(n) is not int or n < 0 for n in tokens.values()) or (
            "input" in tokens and tokens.get("cached_input", 0) > tokens["input"]) or (
            "output" in tokens and tokens.get("reasoning", 0) > tokens["output"]):
        raise ValueError("Invalid token counts")
    return tokens


def get_host_calibration(project):
    """Only whole, homogeneous call groups between two snapshots can inform a rate.

    Deltas include controller overhead. Do not divide overlapping mixed stages into
    fictitious per-model charges or use intervals straddling a reset.
    """
    state = read_json(_path(project))
    rows = []
    for before, after in zip(state["samples"], state["samples"][1:]):
        calls = [c for c in state["calls"] if c["started"] < after["at"]
                 and c.get("finished", math.inf) > before["at"]]
        if not calls or any(c["started"] < before["at"] or c.get("finished", math.inf) > after["at"]
                            or c.get("failed") or not c.get("input_estimate") for c in calls):
            continue
        if len({tuple(c[k] for k in _GROUP) for c in calls}) != 1:
            continue
        deltas = {key: before[key] - after[key] for key in ("five", "week")}
        if min(deltas.values()) <= 0:
            continue
        seconds = max(after["at"] - before["at"], sum(c["finished"] - c["started"] for c in calls))
        rows.append(dict(platform=state["platform"], **{k: calls[0][k] for k in _GROUP},
                         seconds=seconds, groups=len(calls),
                         input_estimate=sum(c["input_estimate"] for c in calls), **deltas))
    return rows


def estimate_host_work(info, observations, *, remaining, tail):
    """Quote one group and a serial queue from matching real intervals.

    remaining excludes this group and existing reservations. tail covers unlisted
    stages, contingency, manual gates and any time to drain existing reservations.
    Return None on missing calibration rather than silently pricing a model.
    """
    observations = list(observations)

    def estimate(job):
        size = _number(job["input_estimate"])
        matched = [r for r in observations if all(r[k] == job[k] for k in (*_GROUP, "platform"))]
        if not matched or not size:
            return None
        # Conservative envelope: at least a full average call, scale up larger packets.
        return {k: max(_number(r[k]) * max(1 / r["groups"], size / r["input_estimate"])
                       for r in matched) for k in ("five", "week", "seconds")}

    current = estimate(info)
    if not current:
        return None
    forecast = {k: _number(tail[k]) for k in current}
    forecast["seconds"] += current["seconds"]
    for job in remaining:
        if job["platform"] != info["platform"]:
            raise ValueError("Mixed platforms in queue")
        quote = estimate(job)
        if not quote:
            return None
        for key in forecast:
            forecast[key] += quote[key]
    return dict(five=current["five"], week=current["week"], forecast=forecast)


def record_host_usage(project, *, platform, five_left, week_left, five_reset, week_reset, resume=False,
                      controller_tokens=None):
    """Record remaining percentages and Unix reset seconds from the signed-in host."""
    if platform not in {"codex", "antigravity"}:
        raise ValueError("Unknown platform")
    if not (Path(project) / "project.json").is_file():
        raise ValueError("Expected an existing translation project")
    now = time.time()
    if max(_number(five_left), _number(week_left)) > 100 or min(
            _number(five_reset), _number(week_reset)) <= now:
        raise ValueError("Invalid remaining percentages or expired snapshot")
    path = _path(project)
    state = read_json(path) if path.exists() else {
        "platform": platform, "start": now, "samples": [], "calls": [], "bindings": {},
        "cold_start": not (Path(project) / "work/document.json").exists(),
    }
    if platform != state["platform"]:
        raise ValueError("Cannot combine platform quotas")
    sample = dict(at=now, five=five_left, week=week_left, five_reset=five_reset, week_reset=week_reset)
    if controller_tokens is not None:
        sample["controller_tokens"] = _validate_tokens(controller_tokens)
    if resume and state["samples"]:
        old = state["samples"][-1]
        if now < min(old["five_reset"], old["week_reset"]) or any(
                "finished" not in call for call in state["calls"]):
            raise ValueError("Previous window is still active")
        write_json(path.with_name(f"host-window-{int(state['start'])}.json"), state)
        state.update(start=now, cold_start=False, samples=[], calls=[])
    if state["samples"]:
        last = state["samples"][-1]
        if (five_reset != last["five_reset"] or week_reset != last["week_reset"]
                or five_left > last["five"] or week_left > last["week"]):
            raise ValueError("Window changed or balance increased. Cannot combine quota samples")
    state["samples"].append(sample)
    write_json(path, state)
    return get_window_status(project)


def get_window_status(project, *, remaining_seconds=0, remaining_five=0, remaining_week=0):
    """Forecast excludes reserved calls. Never infer percentages from API prices."""
    path = _path(project)
    if not path.exists():
        return {"status": "unmetered"}
    state = read_json(path)
    first, last = state["samples"][0], state["samples"][-1]
    now = time.time()
    seconds = min(first["five_reset"], first["week_reset"], state["start"] + 18000) - now
    reserved = [call for call in state["calls"] if call.get("finished", math.inf) > last["at"]]
    result = dict(platform=state["platform"], cold_start=state["cold_start"],
                  elapsed_seconds=now - state["start"],
                  in_flight=[call["task_ids"] for call in reserved if "finished" not in call],
                  seconds_left=seconds, snapshot_at=last["at"], calls=len(state["calls"]))
    fits = seconds > _number(remaining_seconds)
    for name, estimate in (("five", remaining_five), ("week", remaining_week)):
        available = last[name] - sum(call[name] for call in reserved)
        result[name + "_used"] = first[name] - last[name]
        result[name + "_after_reservations"] = available
        fits = fits and available > 0 and available >= _number(estimate)
    result["status"] = "within_forecast" if fits else "at_risk"
    result["reserve_warning"] = result["five_after_reservations"] - remaining_five < 15
    return result


def reserve_call(project, item, task_ids, worker, *, five, week, forecast, packet=None):
    path = _path(project)
    if not path.exists():
        raise ValueError("Record a host quota snapshot before reserving work")
    state = read_json(path)
    if not worker.strip() or worker.strip() != worker or item["platform"] != state["platform"]:
        raise ValueError("Missing worker or incorrect platform")
    logical = item["worker_id"]
    bindings = state["bindings"]
    if bindings.get(logical, worker) != worker or any(
            key != logical and real.casefold() == worker.casefold() for key, real in bindings.items()):
        raise ValueError("Worker binding changed or independence violated")
    session = (packet or {}).get("session_id")
    for call in state["calls"]:
        if session and call.get("session_id") == session and call["worker_id"] != logical:
            raise ValueError("A live session cannot be shared across worker roles")
        if "finished" not in call and (call["worker"] == worker or set(call["task_ids"]) & set(task_ids)):
            raise ValueError("Worker or task already in flight")
    status = get_window_status(project, remaining_seconds=forecast["seconds"],
                               remaining_five=_number(five) + _number(forecast["five"]),
                               remaining_week=_number(week) + _number(forecast["week"]))
    if status["status"] != "within_forecast":
        raise ValueError("Insufficient time or quota for this forecast")
    bindings[logical] = worker
    state["calls"].append({
        "worker": worker, "task_ids": task_ids, "started": time.time(),
        "kind": ("repair" if (item["task"].get("context_capsule", {}).get("batch") or {}).get("current_targets")
                 else item["task"]["task_type"]), "five": five, "week": week,
        **{key: item[key] for key in ("worker_id", "model", "tier", "reasoning_effort", "speed")},
        **(packet or {}),
    })
    write_json(path, state)


def finish_host_call(project, worker, task_ids, *, failed=False, tokens=None):
    """Close a lease after core submission or a failed attempt. Never release quota until resampled."""
    path = _path(project)
    state = read_json(path)
    call = next((row for row in state["calls"] if row["worker"] == worker
                 and row["task_ids"] == task_ids and "finished" not in row), None)
    if not call:
        raise ValueError("No matching active call")
    if not failed and any(not (Path(project) / "work/host/results" / f"{key}.json").exists()
                          for key in task_ids):
        raise ValueError("Submit all host results first")
    tokens = _validate_tokens({} if tokens is None else tokens)
    call.update(finished=time.time(), failed=failed, tokens=tokens)
    write_json(path, state)
