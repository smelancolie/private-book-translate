"""Nonblocking task handoff between a local host and the existing Python core.

The host dispatches returned tasks and submits their JSON results. No Python
process waits for an Agent, and only the core applies patches and QA evidence.
"""
import json
from pathlib import Path
import uuid

from .core.batching import (ensure_task_budget, fit_task_batches, provider_budgets, task_input_tokens,
                            repair_context, translation_batches, translation_output_budget)
from .core.execution import (
    PatchConflict, apply_translation_patch, build_translation_task, create_translation_task,
    load_translation_task, validate_translation_patch, validate_review_evidence_current,
)
from .core.glossary import load_glossary, seed_decisions, validate_terminology_result, validate_terminology_task_current
from .core.language import DRAFT_REFERENCES, load_language_package
from .core.model import content_hash
from .core.packets import (add_passage_checks, compact_view, continuous_view, load_packet, packet_path,
                           prepare_draft, prepare_refinement, restore_result, save_packet, worker_view)
from .core.providers import ProviderCapabilities
from .core.qa import (
    validate_book_consistency_result, validate_book_consistency_task_current,
    validate_book_consistency_fix_current, consistency_snapshot, run_chapter_qa_agent,
)
from .core.pipeline import (
    _load_project, _translate_agent, _write_run_state, assert_project_source_current, run_project,
)
from .core.project import (
    DEFAULT_PROJECTS_DIR, import_draft_translation, list_projects as _list_project_records,
)
from .core.routing import (
    MODEL_TIERS, BookProfile, ModelRouting, ModelSlot, load_project_routing, save_project_routing,
)
from .core.spotcheck import (
    REVIEWERS, STRATA, _round_dirs, _run_directory, _stratum,
    accept_spotcheck_evidence_batches, accept_spotcheck_evidence_pair,
    close_spotcheck_defect_families, create_spotcheck_round,
    create_spotcheck_task_batches, create_spotcheck_tasks,
    finalize_spotcheck_round, validate_spotcheck_evidence_current,
)
from .core.state import read_json, write_json
from .core.window import (estimate_host_work, finish_host_call, get_host_calibration,
                          get_window_status, record_host_usage, reserve_call)
from .core.worker import compact_task, consistency_groups, expand_translation, share_consistency_texts


def single_window_routing(profile: BookProfile, *, fast_context: int, fast_output: int,
                          strong_context: int, strong_output: int) -> ModelRouting:
    """Explicit book presets. The caller must verify availability on the selected host."""
    fast, strong = {
        "codex": ("gpt-6-luna", "gpt-6.3-astra"),
        "antigravity": ("gemini-helium", "gemini-4-neon"),
    }[profile.platform]
    return ModelRouting.single_window(
        profile,
        fast=ProviderCapabilities(profile.platform, fast, fast_context, fast_output, True, True),
        strong=ProviderCapabilities(profile.platform, strong, strong_context, strong_output, True, True),
    )


class HostTaskPending(Exception):
    """Yield control to the host instead of blocking inside executor.execute."""

    def __init__(self, task: dict, model: str, *, tasks: list[dict] | None = None):
        self.task = task
        self.tasks = list(tasks) if tasks is not None else [task]
        self.model = model
        super().__init__(f"Host task pending: {task['task_id']}")


def _response_path(project: Path, task_id: str) -> Path:
    try:
        normalized = str(uuid.UUID(task_id))
    except (ValueError, TypeError, AttributeError) as error:
        raise ValueError("Invalid host task ID") from error
    if normalized != task_id:
        raise ValueError("Invalid host task ID")
    return project / "work" / "host" / "results" / f"{task_id}.json"


class FileHostExecutor:
    def __init__(self, project: Path, *, parallel_review: bool = False):
        self.project = project
        self.parallel_review = parallel_review
        self.section_tasks = {}

    def run_sections(self, document, routing, language, glossary, reviewer_id):
        """One outstanding task per chapter. Unrelated chapters may advance independently."""
        outstanding = self.section_tasks
        self.section_tasks = {}
        pending = []
        sizes = {}
        for unit in document.units:
            if unit.translatable:
                sizes[unit.section_id] = sizes.get(unit.section_id, 0) + len(unit.source_text)
        if not outstanding.keys() <= sizes.keys():
            raise ValueError("A pending chapter disappeared")
        # Drain existing work first, then prefer longer chapters. Do not lose other
        # in-flight IDs when one worker returns early.
        draft = language.get("reading_draft")
        limit = routing.profile.translators + (0 if draft else routing.profile.reviewers)
        busy = set()
        chapter_executor = FileHostExecutor(self.project)
        for chapter in sorted(sizes, key=lambda k: (k not in outstanding, -sizes[k])):
            if len(pending) >= limit and chapter not in outstanding:
                break
            previous = outstanding.get(chapter)
            owner, reviewer_index = language["assignments"][chapter]
            if draft and owner in busy and not previous:
                continue
            translation_id = fix_id = None
            if previous:
                task_id = previous["task_id"]
                if not _response_path(self.project, task_id).exists():
                    pending.append(previous)
                    busy.add(owner)
                    continue
                if previous["task_type"] == "translation":
                    archive = self.project / "work/patches/translation" / f"{task_id}.json"
                    if not archive.exists():
                        if previous["context_capsule"]["batch"].get("review_issues"):
                            fix_id = task_id
                        else:
                            translation_id = task_id
            try:
                document = _translate_agent(
                    document, self.project, routing.translation.capabilities, language, glossary,
                    chapter_executor, routing.translation.model, translation_id, section_id=chapter, owner_id=owner)
                if draft:
                    continue
                document = run_chapter_qa_agent(
                    self.project, document, None, language, glossary, chapter_executor,
                    reviewer_id=f"{reviewer_id}:{reviewer_index}", translation_owner_id=owner,
                    review_model=routing.chapter_review.model, translation_backend=1,
                    translation_executor=chapter_executor, translation_model=routing.repair.model,
                    resume_fix_task_id=fix_id, capabilities=routing.chapter_review.capabilities,
                    fix_capabilities=routing.repair.capabilities, section_id=chapter)
            except HostTaskPending as blocked:
                pending.append(blocked.task)
                busy.add(owner)
                # Patch application returns a replacement Document. Do not let an
                # older in-memory copy overwrite another chapter's accepted result.
                if previous:
                    _, _, document = _load_project(self.project)
        if pending:
            raise HostTaskPending(pending[0], routing.slot_for_task(pending[0]).model, tasks=pending)
        return document

    def execute(self, task: dict, *, model: str) -> dict:
        response = _response_path(self.project, task["task_id"])
        if response.exists():
            return read_json(response)
        raise HostTaskPending(task, model)

    def execute_many(self, tasks: list[dict], *, model: str) -> list[dict]:
        missing = [task for task in tasks if not _response_path(self.project, task["task_id"]).exists()]
        if missing:
            raise HostTaskPending(missing[0], model, tasks=missing)
        return [read_json(_response_path(self.project, task["task_id"])) for task in tasks]


def _request_path(project: Path) -> Path:
    return project / "work" / "host" / "request.json"


def _dispatch(task: dict, model: str, tier: str | None = None, *, routing=None) -> dict:
    payload = {"task": task, "model": model,
               "worker_id": task.get("owner_id") or task["reviewer_id"]}
    if tier is not None:
        payload["tier"] = tier
    if routing and routing.profile:
        profile = routing.profile
        slot = routing.slot_for_task(task)
        if model != slot.model or tier != slot.tier:
            raise ValueError("Single-window model or tier mismatch")
        payload.update(platform=profile.platform, reasoning_effort=profile.effort(task),
                       speed="standard" if profile.platform == "codex" else "default")
        if task["task_type"] in {"book_consistency", "terminology"}:
            payload["worker_id"] += f":{task['task_type']}:{slot.tier}:{payload['reasoning_effort']}"
    return payload


def _validate_auxiliary_task_current(project: Path, task: dict, result: dict | None = None) -> None:
    if task["task_type"] == "terminology":
        if result is None:
            validate_terminology_task_current(project, task)
        else:
            validate_terminology_result(project, result, task, allow_applied=True)
    elif task["task_type"] == "book_consistency":
        validate_book_consistency_task_current(project, task)
    elif task["task_type"] == "translation" and (task["context_capsule"].get("batch") or {}).get("consistency_issues"):
        validate_book_consistency_fix_current(project, task)


def get_host_request(project: Path) -> dict:
    """Read a durable request; only return tasks whose results are still missing."""
    project = project.resolve(strict=True)
    path = _request_path(project)
    request = read_json(path) if path.exists() else {"status": "not_started", "tasks": []}
    if request["status"] == "awaiting_host":
        request["tasks"] = [item for item in request["tasks"]
                            if not _response_path(project, item["task"]["task_id"]).exists()]
        if not request["tasks"]:
            request["status"] = "results_ready"
        if "call_groups" in request:
            missing = {item["task"]["task_id"] for item in request["tasks"]}
            request["call_groups"] = [[key for key in group if key in missing]
                                      for group in request["call_groups"] if missing.intersection(group)]
    return request


def _group_consistency_calls(project, routing, dispatched):
    manifest = read_json(project / "project.json")
    language = load_language_package(manifest["source_language"], manifest["target_language"])
    by_id = {i["task"]["task_id"]: i for i in dispatched}
    by_worker = {}
    for item in dispatched:
        by_worker.setdefault(item["worker_id"], []).append(item["task"])
    groups = []
    for tasks in by_worker.values():
        slot = routing.slot_for_task(tasks[0])
        limits = provider_budgets(slot.capabilities, language)
        for group in consistency_groups(tasks, limits, compact=routing.profile.compact_handoff):
            lane = len(groups) % routing.profile.consistency_reviewers
            for key in group:
                by_id[key]["worker_id"] += f":{lane}"
            groups.append(group)
    return groups


def get_project_status(project: Path) -> dict:
    """Return workspace progress and pending host identities without dispatching."""
    project = project.resolve(strict=True)
    manifest = read_json(project / "project.json")
    document_path = project / "work" / "document.json"
    counts = {}
    if document_path.exists():
        for unit in read_json(document_path)["units"]:
            status = unit["translation_status"]
            if status == "translated":
                status = f"qa_{unit['qa_status']}"
            counts[status] = counts.get(status, 0) + 1
    state_path = project / "state" / "state.json"
    status = read_json(state_path)["status"] if state_path.exists() else (
        "not_run" if document_path.exists() else "imported"
    )
    request = get_host_request(project)
    window = get_window_status(project)
    return {"project_id": manifest["project_id"], "status": status,
            **({"phase": "draft"} if request.get("phase") == "draft" else {}),
            **({"window": window} if window["status"] != "unmetered" else {}),
            "unit_counts": counts, "host_status": request["status"],
            "pending_task_ids": [item["task"]["task_id"] for item in request["tasks"]]}


def list_projects(projects_dir: Path = DEFAULT_PROJECTS_DIR) -> list[dict]:
    """List translation projects under projects_dir with live status summaries."""
    results = []
    for record in _list_project_records(projects_dir):
        status = get_project_status(Path(record["path"]))
        results.append({**record, **status})
    return results


def get_draft_progress(project: Path) -> dict:
    """Local word coverage and current-window readings. Never price tokens as quota."""
    from .core.draft import draft_progress
    project, _, document = _load_project(project)
    if get_host_request(project).get("phase") != "draft" or document is None:
        raise ValueError("No current reading draft")
    return draft_progress(project, document, get_window_status(project))


def seed_terminology_decisions(project: Path, *, previous: Path) -> dict:
    """Opt in to carrying manual decisions from a verified copy of this exact book."""
    assert_project_source_current(previous)
    return seed_decisions(project, previous)


def prepare_host_call(project: Path, task_ids: list[str], *, worker: str, platform: str,
                      model: str, tier: str, reasoning_effort: str, speed: str,
                      five: float, week: float, forecast: dict) -> dict:
    """Reserve a measured call. forecast covers the remaining queue and tail, excluding this call."""
    first, payload, _ = _project_call(project, task_ids, platform=platform, model=model,
                                      tier=tier, reasoning_effort=reasoning_effort, speed=speed)
    reserve_call(project, first, task_ids, worker, five=five, week=week, forecast=forecast)
    return payload


def _project_call(project, task_ids, *, platform, model, tier, reasoning_effort, speed,
                  pending=None, routing=None, packet=False):
    project = project.resolve(strict=True)
    if not task_ids or len(task_ids) != len(set(task_ids)):
        raise ValueError("Expected distinct pending task IDs")
    if pending is None:
        pending = {item["task"]["task_id"]: item for item in get_host_request(project)["tasks"]}
    if not set(task_ids) <= pending.keys():
        raise ValueError("Expected pending tasks")
    first = pending[task_ids[0]]
    expected = dict(platform=platform, model=model, reasoning_effort=reasoning_effort, speed=speed,
                    tier=tier, worker_id=first["worker_id"])
    routing = routing or load_project_routing(project)
    if not routing or not routing.profile:
        raise ValueError("Expected a single-window profile")
    tasks = []
    for key in task_ids:
        item = pending[key]
        if any(item.get(k) != v for k, v in expected.items()):
            raise ValueError("Worker selection does not match the requested route")
        task = item["task"]
        if len(task_ids) > 1 and task["task_type"] != "book_consistency":
            raise ValueError("Only consistency evidence can share pairs")
        tasks.append(compact_task(task))
    payload = tasks[0] if len(tasks) == 1 else share_consistency_texts(tasks)
    caps = routing.slot_for_task(first["task"]).capabilities
    manifest = read_json(project / "project.json")
    language = load_language_package(manifest["source_language"], manifest["target_language"])
    limits = provider_budgets(caps, language)
    limit = limits["translation_batch_target_tokens" if tasks[0]["task_type"] in {"translation", "terminology"}
                   else "review_batch_target_tokens"]
    if task_input_tokens(payload) > limit or (len(tasks) > 1 and
            sum(160 + 120 * len(t["unit_ids"]) for t in tasks) > limits["max_output_tokens"]):
        raise ValueError("Worker call exceeds budget. Split grouped consistency tasks")
    if packet and routing.profile.continuous_handoff:
        checks = list(language.get("passage_checks", ()))
        batch = payload.get("context_capsule", {}).get("batch") or {}
        if batch.get("reading_draft"):
            checks.extend(language.get("refinement_checks", ()))
            checks.extend(language["draft_checks"])
        if routing.profile.efficient_refinement and (
                payload.get("task_type") == "chapter_review" or batch.get("current_targets")):
            checks.extend(language.get("refinement_checks", ()))
            prepare_refinement(payload)
        add_passage_checks(payload, checks)
        if batch.get("reading_draft"):
            examples_for, _ = DRAFT_REFERENCES[language["draft_audit"]["required_check"]]
            _, _, document = _load_project(project)
            examples = examples_for(document, payload)
            if examples:
                payload["prior_usage_examples"] = examples
                if task_input_tokens(continuous_view(payload, first["worker_id"])) > limit:
                    del payload["prior_usage_examples"]
            prepare_draft(payload)
    return first, payload, limit


def _packet_calls(project):
    path = project / "state/host-window.json"
    if not path.exists():
        raise ValueError("Record a host quota snapshot before packet dispatch")
    calls = read_json(path)["calls"]
    if any("packet_id" not in c and "finished" not in c for c in calls):
        raise ValueError("Finish existing non-packet calls before switching dispatch methods")
    return {c["packet_id"]: c for c in calls if "packet_id" in c}


def read_worker_packet(project: Path, packet_id: str, *, worker: str, known_rules=None,
                       continue_from=None) -> dict:
    """Worker-side read. Omit both acknowledgements after any context loss."""
    call = _packet_calls(project).get(packet_id)
    if not call or call["worker"] != worker or "finished" in call:
        raise ValueError("Expected this worker's active packet")
    if call.get("continuous"):
        # A previous ID acknowledges that exact live context. Any mismatch is a cold read.
        version = None
        if continue_from and continue_from == call.get("previous"):
            version = call.get("previous_rules")
        return continuous_view(load_packet(project, call), worker, known_rules=version)
    view = compact_view if call.get("compact") else worker_view
    return view(load_packet(project, call), worker, known_rules=known_rules)


class _InvalidOutput(ValueError):
    def __init__(self, call, reason, **details):
        super().__init__(reason)
        self.report = dict(status="correction_required", worker=call["worker"],
                           packet_id=call["packet_id"], reason=reason, **details)


def _checked_packet(project, call, *, collecting=False):
    """Validate all members of this delivery before committing any of them."""
    payload = load_packet(project, call)
    path = packet_path(project, call["packet_id"], output=True)

    def unique_fields(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise _InvalidOutput(call, "Duplicate JSON field")
        return obj

    def invalid_number(_):
        raise _InvalidOutput(call, "Non-finite JSON number")

    try:
        output = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_fields,
                            parse_constant=invalid_number)
        # Reject unpaired escaped surrogates before the UTF-8 atomic write.
        json.dumps(output, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except FileNotFoundError as error:
        raise _InvalidOutput(call, "Missing worker output") from error
    except json.JSONDecodeError as error:
        raise _InvalidOutput(call, error.msg, line=error.lineno, column=error.colno) from error
    except _InvalidOutput:
        raise
    except (ValueError, RecursionError) as error:
        raise _InvalidOutput(call, "Invalid UTF-8 or JSON value") from error
    results = output if isinstance(output, list) else [output]
    if (not all(isinstance(row, dict) and isinstance(row.get("task_id"), str) for row in results)
            or sorted(row["task_id"] for row in results) != sorted(call["task_ids"])):
        raise _InvalidOutput(call, "Expected one result per reserved task")
    checked = []
    for result in results:
        try:
            draft = (payload.get("context_capsule", {}).get("batch") or {}).get("reading_draft")
            retained = result.pop("retained", {}) if draft else None
            if draft:
                from .core.draft import correction_rows, packet_checks
                scope_path = packet_path(project, call["packet_id"]).with_suffix(".scope.json")
                scope = read_json(scope_path) if scope_path.exists() else None
                result = correction_rows(result, scope)
            restored = restore_result(payload, result, compact=call.get("compact", False),
                                      continuous=call.get("continuous", False))
            response, validated = _validated_host_result(project, restored, worker=call["worker"],
                                                         packet_id=call["packet_id"])
        except PatchConflict:
            raise
        except (ValueError, TypeError, KeyError) as error:
            raise _InvalidOutput(call, str(error)[:200]) from error
        records = None
        if draft:
            _, _, document = _load_project(project)
            required = []
            checks, records = packet_checks(document, payload, validated, retained, required=required)
            if records is None:
                details = dict(checks=checks)
                if required:
                    details["must_fix"] = required
                if collecting and (checks or scope):
                    # Preserve the last validated candidate across process restarts. A retry
                    # can introduce new warnings but cannot expand its own edit permissions.
                    allowed = scope["allowed"] if scope else list(checks)
                    write_json(scope_path, dict(scope or {}, allowed=allowed, rows=result["rows"]))
                    raise _InvalidOutput(call, "Correct all must_fix rows. Send task_id, updates: "
                                         "[[id, [[unique_old, new], ...]], ...] or [id, full_text] per row, "
                                         "and retained: {id: reason} for remaining warnings only.",
                                         allowed=allowed, **details)
                raise _InvalidOutput(call, "Correct all must_fix rows. Fix or explain other flagged rows. "
                                     "Remove obsolete reasons.", **details)
        checked.append((response, validated, records))
    return checked


def preflight_worker_result(project: Path, packet_id: str, *, worker: str) -> dict:
    """Read-only check. Success does not submit, apply, or release a call."""
    project = project.resolve(strict=True)
    call = _packet_calls(project).get(packet_id)
    if not call or call["worker"] != worker or "finished" in call:
        raise ValueError("Expected this worker's active packet")
    try:
        _checked_packet(project, call)
    except _InvalidOutput as error:
        return error.report
    return dict(status="ready", packet_id=packet_id, worker=worker)


def _collect_packet(project, call, *, worker, tokens=None, failed=False):
    if not call or call["worker"] != worker:
        raise ValueError("Unknown packet or incorrect worker")
    if "finished" in call:
        if call["failed"] != failed:
            raise ValueError("Conflicting completion")
        return
    ids = call["task_ids"]
    if not failed:
        for path, result, records in _checked_packet(project, call, collecting=True):
            if records:
                write_json(project / "qa/draft-confirmations" / path.name, records)
            _store_host_result(path, result)
    finish_host_call(project, worker, ids, failed=failed, tokens=tokens)


def _session_budget(selection, previous, used, *, single_delivery=False):
    """Bound the gap when the monitor has not yet counted the just-finished generation."""
    session = selection.get("session_id")
    if not isinstance(session, str) or not session.strip():
        raise ValueError("Continuous handoff requires a live session_id")
    if not previous or previous.get("session_id") != session:
        return used, {"session_id": session, "session_packets": 1}
    meta = dict(session_id=session, session_packets=previous["session_packets"] + 1)
    if not previous.get("failed"):
        meta.update(previous=previous["packet_id"], previous_rules=previous.get("rules_version"))
    if selection.get("context_through") != previous["packet_id"]:
        # A reported output of zero is meaningful only on a completed telemetry record.
        output = previous.get("tokens", {}).get("output", previous["output_reserve"])
        # A completion hook can run before telemetry for the tool call arrives.
        # A fresh measurement right before that packet replaces only the older
        # accumulated estimate. Still charge its full cold input and output.
        measured = single_delivery and selection.get("context_before_packet") == previous["packet_id"]
        base = used if measured else previous["context_tokens"]
        floor = base + previous["input_estimate"] + output
        used = max(used, floor)
    return used, meta


def host_cycle(project: Path, *, completed=(), plan=None, usage=None, bilingual=False,
               max_in_flight=None) -> dict:
    """Collect notifications, advance once and reserve ready work. Never wait for workers.

    Begin with advance_host_run or start_host_spotcheck. The local plan callback receives
    only a small description and returns prepare_host_call kwargs, or None to defer.
    Explicitly resume after manual approvals and finish spotchecks separately.
    """
    project = project.resolve(strict=True)
    if max_in_flight is not None and (type(max_in_flight) is not int or max_in_flight < 1):
        raise ValueError("Expected a positive host concurrency limit")
    calls = _packet_calls(project)
    corrections = []
    for notice in completed:
        key = notice["packet_id"]
        try:
            _collect_packet(project, calls.get(key), **{k: v for k, v in notice.items() if k != "packet_id"})
        except _InvalidOutput as error:
            if not calls[key].get("preflight"):
                raise
            corrections.append(error.report)
    if usage is not None:
        record_host_usage(project, **usage)
    current = _packet_calls(project)
    active = [c for c in current.values() if "finished" not in c]
    req = get_host_request(project)
    if corrections:
        return dict(status="correction_required", operation=req.get("operation"), pending=len(req["tasks"]),
                    dispatch=[], deferred=[], corrections=corrections,
                    waiting=[dict(worker=c["worker"], packet_id=c["packet_id"]) for c in active])
    pending_ids = {i["task"]["task_id"] for i in req["tasks"]}
    closing = any(not set(c["task_ids"]) <= pending_ids for c in active)
    if not closing and req.get("operation") == "run" and req["status"] in {"awaiting_host", "results_ready"}:
        # Also recover a crash after the last finish but before advance.
        stored = read_json(_request_path(project))
        # Terminology and consistency apply atomically only after the whole request
        # returns. Do not repeatedly rescan the entire book on partial deliveries.
        partial_chapters = any(i["task"]["task_type"] in {"translation", "chapter_review"}
                               for i in stored["tasks"])
        if req["status"] == "results_ready" or (partial_chapters and len(req["tasks"]) < len(stored["tasks"])):
            req = advance_host_run(project, reviewer_id=stored["reviewer_id"], bilingual=bilingual)
    result = dict(status=req["status"], operation=req.get("operation"), pending=len(req["tasks"]),
                  dispatch=[], waiting=[dict(worker=c["worker"], packet_id=c["packet_id"])
                                        for c in active], deferred=[])
    if closing:
        result["status"] = "completion_required"
        return result
    if req["status"] != "awaiting_host":
        return result
    by_id = {i["task"]["task_id"]: i for i in req["tasks"]}
    routing = load_project_routing(project)
    if not routing or not routing.profile:
        raise ValueError("Expected a single-window profile")
    compact = routing.profile.compact_handoff
    continuous = routing.profile.continuous_handoff
    view = continuous_view if continuous else compact_view if compact else worker_view
    latest = {c["worker_id"]: c for c in current.values()} if continuous else {}
    busy = {c["worker_id"] for c in active}
    groups = req.get("call_groups", [[key] for key in by_id])
    if continuous:
        def continues_chapter(ids):
            item = by_id[ids[0]]
            chapter = item["task"].get("chapter_id")
            return bool(chapter and latest.get(item["worker_id"], {}).get("chapter") == chapter)
        groups = sorted(groups, key=continues_chapter, reverse=True)
    for ids in groups:
        if max_in_flight and len(active) + len(result["dispatch"]) >= max_in_flight:
            break
        item = by_id[ids[0]]
        logical = item["worker_id"]
        if logical in busy:
            continue
        busy.add(logical)
        route = {k: item[k] for k in ("platform", "model", "speed", "tier", "reasoning_effort")}
        first, payload, limit = _project_call(project, ids, pending=by_id, routing=routing, packet=True, **route)
        task = first["task"]
        repair = (task.get("context_capsule", {}).get("batch") or {}).get("current_targets")
        info = dict(worker_id=logical, kind="repair" if repair else task["task_type"],
                    tasks=len(ids), input_estimate=task_input_tokens(view(payload, logical)), **route)
        if compact:
            caps = routing.slot_for_task(task).capabilities
            info.update(context_limit=caps.max_context_tokens, output_reserve=caps.max_output_tokens,
                        chapter=task.get("chapter_id"))
        previous = latest.get(logical)
        if previous:
            info.update(last_packet_id=previous["packet_id"], session_packets=previous["session_packets"])
        selection = plan(dict(info)) if plan else None
        if selection is None:
            result["deferred"].append(info)
            continue
        if any(selection.get(k) != v for k, v in route.items()):
            raise ValueError("Worker selection does not match the requested route")
        worker = selection["worker"]
        cold = info["input_estimate"]
        if cold > limit:
            raise ValueError("Worker packet exceeds input budget")
        if compact:
            used = selection.get("context_tokens")
            ceiling = selection.get("context_limit", info["context_limit"])
            if used is None:
                result["deferred"].append({**info, "reason": "context_unknown"})
                continue
            if type(used) is not int or used < 0 or type(ceiling) is not int or ceiling <= 0:
                raise ValueError("Invalid live context size")
            if continuous:
                single_delivery = bool(
                    req.get("phase") == "draft" and previous and not previous.get("failed")
                    and selection.get("context_before_packet") == previous["packet_id"]
                    and not packet_path(project, previous["packet_id"]).with_suffix(".scope.json").exists())
                used, session = _session_budget(selection, previous, used, single_delivery=single_delivery)
                bounded = routing.profile.efficient_refinement or req.get("phase") == "draft"
                default_cap = 5 if bounded and task["task_type"] in {"translation", "chapter_review"} else None
                cap = selection.get("max_session_packets", default_cap)
                if cap is not None:
                    if type(cap) is not int or cap < 1:
                        raise ValueError("Invalid session packet limit")
                    if session["session_packets"] > cap:
                        result["deferred"].append({**info, "reason": "session_limit"})
                        continue
            if used + cold + info["output_reserve"] > min(ceiling, info["context_limit"]):
                result["deferred"].append({**info, "reason": "context_full"})
                continue
        forecast = selection["forecast"]
        five, week = selection["five"], selection["week"]
        if five <= 0 or week <= 0 or forecast["seconds"] <= 0:
            raise ValueError("Supply positive calibrated costs and a time forecast")
        status = get_window_status(project, remaining_seconds=forecast["seconds"],
                                   remaining_five=five + forecast["five"],
                                   remaining_week=week + forecast["week"])
        if status["status"] != "within_forecast":
            result["deferred"].append({**info, "reason": "at_risk"})
            continue
        packet = save_packet(project, payload)
        packet["input_estimate"] = cold
        if compact:
            packet.update(compact=True, context_tokens=used, context_limit=min(ceiling, info["context_limit"]),
                          chapter=info["chapter"])
        if continuous:
            packet.update(continuous=True, output_reserve=info["output_reserve"], **session)
            if routing.profile.efficient_refinement or req.get("phase") == "draft":
                packet["preflight"] = True
            if task["task_type"] in {"translation", "chapter_review"}:
                packet["rules_version"] = view(payload, worker)["rules_version"]
        reserve_call(project, first, ids, worker, five=five, week=week, forecast=forecast, packet=packet)
        key = packet["packet_id"]
        result["dispatch"].append(dict(worker=worker, packet_id=key, kind=info["kind"],
                                       output=packet_path(project, key, output=True).relative_to(project).as_posix()))
        if (continuous and packet.get("rules_version")
                and packet["rules_version"] == packet.get("previous_rules")):
            result["dispatch"][-1]["continue_from"] = packet["previous"]
    return result


def draft_exchange(project: Path, *, worker: str, session_id: str, plan, completed=None,
                   tokens=None, usage=None) -> dict:
    """Host-side, single-translator handoff. Deliver the returned view directly to this
    live worker. A completion acknowledges its context. Omit it on a cold start.
    """
    project = project.resolve(strict=True)
    routing = load_project_routing(project)
    if (get_host_request(project).get("phase") != "draft" or not routing or not routing.profile
            or not routing.profile.continuous_handoff or routing.profile.translators != 1):
        raise ValueError("Expected a continuous single-translator draft")
    notices = []
    if completed is not None:
        call = _packet_calls(project).get(completed)
        if (not call or "finished" in call or call["worker"] != worker
                or call.get("session_id") != session_id or call["kind"] not in {"translation", "repair"}):
            raise ValueError("Expected this session's active draft packet")
        notices.append(dict(packet_id=completed, worker=worker, tokens=tokens))
    elif tokens is not None:
        raise ValueError("Token counts require a completed packet")

    def select(info):
        if info["kind"] not in {"translation", "repair"}:
            return None
        choice = plan(info)
        if choice is not None and (choice["worker"] != worker or choice.get("session_id") != session_id):
            raise ValueError("Draft plan changed worker or session")
        return choice

    cycle = host_cycle(project, completed=notices, plan=select, usage=usage, max_in_flight=1)
    if cycle.get("corrections"):
        return cycle["corrections"][0]
    if not cycle["dispatch"]:
        return cycle
    job, = cycle["dispatch"]
    view = read_worker_packet(project, job["packet_id"], worker=worker, continue_from=completed)
    return dict(status="dispatch", **job, view=view)


def handle_draft_event(project: Path, *, worker: str, session_id: str, plan, enqueue,
                       completed=None, tokens=None, usage=None, next_session=None):
    """Local event hook for a short controller. Return only exceptions and gates.

    enqueue delivers directly to the live translator and returns True immediately
    on confirmed delivery. A scoped retry is offered once per reservation. Never
    send chapter text to the controller or run a waiting loop in the core.
    Optional next_session(info) supplies (fresh_session_id, plan) or None.
    It must not dispatch work. Only enqueue receives a reserved job.
    """
    event = draft_exchange(project, worker=worker, session_id=session_id, plan=plan,
                           completed=completed, tokens=tokens, usage=usage)
    if (next_session is not None and completed is not None and event["status"] == "awaiting_host"
            and not event["waiting"] and len(event["deferred"]) == 1
            and event["deferred"][0].get("reason") in {"session_limit", "context_full"}):
        rotation = next_session(dict(event["deferred"][0]))
        if rotation is not None:
            session_id, fresh_plan = rotation
            if (not isinstance(session_id, str) or not session_id.strip() or session_id != session_id.strip()
                    or any(c.get("session_id") == session_id for c in _packet_calls(project).values())):
                raise ValueError("Expected an unused draft session_id")
            # One cold attempt. Never resubmit the completion or the usage snapshot.
            event = draft_exchange(project, worker=worker, session_id=session_id, plan=fresh_plan)
    if event["status"] == "correction_required" and event.get("allowed"):
        scope_path = packet_path(project, completed).with_suffix(".scope.json")
        scope = read_json(scope_path)
        if scope.get("retry_sent"):
            return event
        # Commit before the handoff so restart or ambiguous delivery cannot
        # automatically spend another generation on the same packet.
        scope["retry_sent"] = True
        write_json(scope_path, scope)
        event["task_id"], = _packet_calls(project)[completed]["task_ids"]
        event["output"] = packet_path(project, completed, output=True).relative_to(project).as_posix()
    elif event["status"] != "dispatch":
        return event
    if next_session is not None:
        event["session_id"] = session_id
    if enqueue(event) is not True:
        return dict(status="check_delivery", packet_id=event["packet_id"], worker=worker)
    return None


def handle_host_event(project: Path, *, enqueue, plan, completed=(), usage=None,
                      max_in_flight=None, bilingual=False, notify_correction=None):
    """Nonblocking adapter for a host completion hook. Return only exceptions and gates.

    enqueue must immediately hand a packet to the bound real host worker and return True
    when queued. Unconfirmed packets stay reserved for explicit reconciliation.
    """
    cycle = host_cycle(project, completed=completed, plan=plan, usage=usage, bilingual=bilingual,
                       max_in_flight=max_in_flight)
    if cycle["status"] == "correction_required":
        if notify_correction is not None:
            for notice in cycle["corrections"]:
                notify_correction(dict(notice))
        return cycle
    for index, job in enumerate(cycle["dispatch"]):
        if enqueue(dict(job)) is not True:
            return dict(status="check_delivery", unconfirmed=cycle["dispatch"][index:])
    if cycle["status"] == "awaiting_host" and not cycle["deferred"]:
        return None
    return {k: cycle[k] for k in ("status", "operation", "pending", "deferred", "waiting")}


def submit_host_result(project: Path, result: dict, *, worker: str | None = None) -> dict:
    """Validate and store a result. advance/finish commits it through the core."""
    return _store_host_result(*_validated_host_result(project, result, worker=worker))


def _validated_host_result(project, result, *, worker, packet_id=None):
    project = project.resolve(strict=True)
    if not isinstance(result, dict):
        raise ValueError("Host result must be a JSON object")
    response = _response_path(project, result.get("task_id"))
    if set(result) == {"task_id", "translations"}:
        # A retry may arrive after advance has already replaced request.json.
        original = load_translation_task(project, result["task_id"])
        if response.exists():
            saved = read_json(response)
            item = {"task": original, "model": saved.get("model"), "reasoning_effort": saved.get("reasoning_effort")}
        else:
            item = next((i for i in read_json(_request_path(project))["tasks"]
                         if i["task"]["task_id"] == result["task_id"]), None)
            if not item or "reasoning_effort" not in item or original != item["task"]:
                raise ValueError("Invalid compact task")
        routing = load_project_routing(project)
        result = expand_translation(item, result, ordered=bool(
            routing and routing.profile and routing.profile.continuous_handoff))
    if response.exists():
        if read_json(response) != result:
            raise ValueError("Host task already has a different result")
        return response, result
    request = read_json(_request_path(project))
    item = next((item for item in request["tasks"]
                 if item["task"]["task_id"] == result["task_id"]), None)
    if request["status"] != "awaiting_host" or item is None:
        raise ValueError("Host result does not belong to the pending request")
    if "platform" in item:
        meter = project / "state/host-window.json"
        if meter.exists():
            active = next((c for c in read_json(meter)["calls"] if c["worker"] == worker
                           and result["task_id"] in c["task_ids"] and "finished" not in c), None)
            if not active:
                raise ValueError("Missing or incorrect worker reservation")
            if request.get("phase") == "draft" and active.get("packet_id") != packet_id:
                raise ValueError("Collect the reserved draft packet through host_cycle")
        for field in ("model", "reasoning_effort"):
            if field in result and result[field] != item[field]:
                raise ValueError("Worker reported a different model or reasoning effort")
    assert_project_source_current(project)
    task = item["task"]
    if task["task_type"] == "translation":
        _validate_auxiliary_task_current(project, task)
        validate_translation_patch(project, result)
        if request.get("phase") == "draft":
            from .core.draft import validate_draft_patch
            checking_packet = bool(packet_id and (task["context_capsule"].get("batch") or {}).get("reading_draft"))
            validate_draft_patch(task, result, checking_packet=checking_packet)
    elif task["task_type"] == "chapter_review":
        validate_review_evidence_current(project, result, task)
    elif task["task_type"] == "terminology":
        validate_terminology_result(project, result, task)
    elif task["task_type"] == "book_consistency":
        validate_book_consistency_result(project, result, task)
    elif task["task_type"] == "spotcheck":
        _, _, document = _load_project(project)
        validate_spotcheck_evidence_current(project, document, project / request["directory"], task, result)
    else:
        raise ValueError("Unknown host task type")
    return response, result


def _store_host_result(response, result):
    if not response.exists():
        write_json(response, result)
    return {"status": "result_stored", "task_id": result["task_id"]}


def _resolve_run_routing(
    project: Path,
    *,
    capabilities: ProviderCapabilities | None,
    routing: ModelRouting | None,
    agent_model: str | None,
    review_model: str | None,
) -> ModelRouting:
    if routing is not None:
        if capabilities is not None or agent_model is not None or review_model is not None:
            raise ValueError("Pass either routing= or capabilities=/agent_model=/review_model=, not both")
        return routing
    if capabilities is not None:
        return ModelRouting.from_legacy(
            capabilities=capabilities,
            agent_model=agent_model,
            review_model=review_model,
        )
    if agent_model is not None or review_model is not None:
        raise ValueError("Pass routing= or capabilities= when specifying agent_model= or review_model=")
    saved = load_project_routing(project)
    if saved is None:
        raise ValueError("Pass routing= or capabilities= to advance_host_run")
    return saved


def advance_host_run(
    project: Path, *, capabilities: ProviderCapabilities | None = None,
    routing: ModelRouting | None = None,
    bilingual: bool = False, agent_model: str | None = None,
    review_model: str | None = None, reviewer_id: str = "host:chapter-reviewer",
    parallel_review: bool = False, phase: str | None = None,
) -> dict:
    """Run until the next Agent task(s) or candidate output, then return immediately.

    Use the same capabilities/routing settings throughout one pending run. All
    model tasks, including terminology and consistency, execute in the host.
    phase="draft" starts a reading copy on a new continuous profile. Omit
    phase on resume. After draft_ready, phase="refine" starts strict QA.
    When parallel_review=True, all pending read-only review batches for the
    current chapter or book-consistency round are returned together.
    """
    project = project.resolve(strict=True)
    active_routing = _resolve_run_routing(
        project, capabilities=capabilities, routing=routing,
        agent_model=agent_model, review_model=review_model,
    )
    pending = get_host_request(project)
    previous_phase = pending.get("phase", "refine")
    if phase is None:
        phase = previous_phase
    if phase not in {"draft", "refine"}:
        raise ValueError("Expected draft or refine phase")
    if previous_phase != phase and pending["status"] not in {"not_started", "draft_ready"}:
        raise ValueError("Cannot change phase during an active run")
    if phase == "draft" or previous_phase == "draft":
        if not active_routing.profile or not active_routing.profile.continuous_handoff:
            raise ValueError("Reading draft requires a continuous host profile")
        if pending["status"] != "not_started" and load_project_routing(project) != active_routing:
            raise ValueError("Keep the original draft routing and translation owners")
        if phase == "draft" and bilingual:
            raise ValueError("Reading draft is target-only")
        if pending["status"] == "draft_ready":
            assert_project_source_current(project)
            if phase == "draft":
                from .core.pipeline import validate_draft
                if not validate_draft(project)["current_revision"]:
                    raise ValueError("Draft state changed after export")
                return pending
    resume_translation = resume_fix = None
    meter = get_window_status(project)
    if meter["status"] != "unmetered":
        saved = load_project_routing(project)
        if (not active_routing.profile or meter["platform"] != active_routing.profile.platform
                or (saved and saved.profile and active_routing != saved)):
            raise ValueError("Wrong routing for the recorded window")
    section_tasks = {}
    stop_after_terminology = False
    if pending["status"] in {"awaiting_host", "results_ready"}:
        if pending["operation"] != "run":
            raise ValueError("Finish the pending host spotcheck before running the project")
        assert_project_source_current(project)
        saved = load_project_routing(project)
        if (active_routing.profile or (saved and saved.profile)) and (
            active_routing != saved or pending.get("reviewer_id") != reviewer_id
        ):
            raise ValueError("Pending request requires the original routing and reviewer")
        stored_tasks = [item["task"] for item in read_json(_request_path(project))["tasks"]]
        if active_routing.profile and all(t["task_type"] == "chapter_review" or (
                t["task_type"] == "translation" and not t["context_capsule"]["batch"].get("consistency_issues"))
                for t in stored_tasks):
            section_tasks = {t["chapter_id"]: t for t in stored_tasks}
            if phase == "draft" and stored_tasks[0]["context_capsule"]["batch"].get("review_issues"):
                section_tasks = {}  # One targeted repair after the translation queue drains.
        snapshot = None
        for stored_task in stored_tasks:
            if stored_task["task_type"] == "book_consistency":
                snapshot = snapshot or consistency_snapshot(project)
                validate_book_consistency_task_current(project, stored_task, snapshot=snapshot)
                continue
            result = read_json(_response_path(project, stored_task["task_id"])) if pending["status"] == "results_ready" else None
            _validate_auxiliary_task_current(project, stored_task, result)
        if pending["status"] == "awaiting_host" and (
                not section_tasks or len(pending["tasks"]) == len(stored_tasks)):
            return pending
        task = stored_tasks[0]
        stop_after_terminology = task["task_type"] == "terminology"
        if task["task_type"] == "translation":
            if (task["context_capsule"].get("batch") or {}).get("review_issues"):
                resume_fix = task["task_id"]
            elif not (task["context_capsule"].get("batch") or {}).get("consistency_issues"):
                resume_translation = task["task_id"]
    executor = FileHostExecutor(project, parallel_review=parallel_review or bool(active_routing.profile))
    executor.section_tasks = section_tasks
    try:
        outputs = run_project(
            project, routing=active_routing, auxiliary_executor=executor, bilingual=bilingual,
            translation_backend=1, agent_executor=executor,
            review_backend=1, review_executor=executor, reviewer_id=reviewer_id,
            resume_translation_task_id=resume_translation,
            resume_fix_task_id=resume_fix,
            stop_after_terminology=stop_after_terminology,
            reading_draft=phase == "draft",
        )
    except HostTaskPending as pending_task:
        save_project_routing(project, active_routing)
        dispatched = [
            _dispatch(t, active_routing.slot_for_task(t).model, tier=active_routing.slot_for_task(t).tier,
                      routing=active_routing)
            for t in pending_task.tasks
        ]
        request = {"status": "awaiting_host", "operation": "run",
                   "tasks": dispatched}
        if active_routing.profile:
            request["reviewer_id"] = reviewer_id
            if pending_task.task["task_type"] == "book_consistency":
                request["call_groups"] = _group_consistency_calls(project, active_routing, dispatched)
        _write_run_state(project, "awaiting_host", host_task_id=pending_task.task["task_id"])
    else:
        save_project_routing(project, active_routing)
        status = "draft_ready" if phase == "draft" else "spotcheck_pending"
        request = {"status": "terminology_ready" if stop_after_terminology else status, "operation": "run", "tasks": [],
                   "outputs": [str(path) for path in outputs]}
    if phase == "draft":
        request["phase"] = phase
        if request["status"] == "draft_ready":
            report = read_json(project / "qa/draft.json")
            request["warnings"] = len(report["warnings"])
    write_json(_request_path(project), request)
    return request


def start_host_spotcheck(
    project: Path, *, seed: int, reviewer_a_id: str, reviewer_b_id: str,
    model: str | None = None, tier: str | None = None,
    routing: ModelRouting | None = None, capabilities: ProviderCapabilities | None = None,
    new_run: bool = False, planned_rounds: int | None = None,
) -> dict:
    """Export budget-checked spotcheck tasks; reviewer IDs must identify two distinct host workers."""
    project = project.resolve(strict=True)
    if routing is not None and (model is not None or tier is not None or capabilities is not None):
        raise ValueError("Pass either routing= or model=/tier=/capabilities= to start_host_spotcheck, not both")
    if tier is not None and tier not in MODEL_TIERS:
        raise ValueError(f"Model tier must be one of {MODEL_TIERS}: {tier!r}")
    saved = load_project_routing(project)
    if routing is not None:
        selected_model = routing.spotcheck.model
        selected_tier = routing.spotcheck.tier
        selected_capabilities = routing.spotcheck.capabilities
    elif model is not None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("Spotcheck requires an explicit non-empty model name")
        selected_model = model.strip()
        selected_tier = tier or (saved.spotcheck.tier if saved and saved.spotcheck.model == selected_model else "strong")
        selected_capabilities = capabilities or (saved.spotcheck.capabilities if saved is not None else None)
    else:
        if saved is None:
            raise ValueError("Spotcheck requires model= or a configured project ModelRouting")
        selected_model = saved.spotcheck.model
        selected_tier = tier or saved.spotcheck.tier
        selected_capabilities = capabilities or saved.spotcheck.capabilities
    if saved and saved.profile and (routing not in (None, saved) or selected_model != saved.spotcheck.model
            or selected_tier != saved.spotcheck.tier or selected_capabilities != saved.spotcheck.capabilities):
        raise ValueError("Spotcheck requires the saved single-window route")
    current = get_host_request(project)
    if current.get("phase") == "draft":
        raise ValueError("Run strict refinement before spotchecking a reading draft")
    if current["status"] in {"awaiting_host", "results_ready"}:
        raise ValueError("A host request is already pending; resume it before starting another")
    if not reviewer_a_id.strip() or not reviewer_b_id.strip() or reviewer_a_id.casefold() == reviewer_b_id.casefold():
        raise ValueError("Spotcheck requires two distinct host workers")
    assert_project_source_current(project)
    _, _, document = _load_project(project)
    directory = create_spotcheck_round(
        project, document, seed, new_run=new_run, planned_rounds=planned_rounds,
    )
    try:
        tasks_by_slot = create_spotcheck_task_batches(
            project, document, directory, reviewer_a_id, reviewer_b_id,
            model=selected_model, capabilities=selected_capabilities,
        )
    except BaseException:
        import shutil
        if directory.exists():
            shutil.rmtree(directory)
        raise
    dispatched = []
    for slot in REVIEWERS:
        slot_tasks = tasks_by_slot[slot]
        if len(slot_tasks) == 1:
            write_json(directory / "tasks" / f"{slot}.json", slot_tasks[0])
        else:
            batch_names = []
            for index, task in enumerate(slot_tasks, start=1):
                name = f"{slot}-batch-{index:04d}.json"
                batch_names.append(name)
                write_json(directory / "tasks" / name, task)
            write_json(directory / "tasks" / f"{slot}.manifest.json", {"slot": slot, "batches": batch_names})
        for task in slot_tasks:
            dispatched.append(_dispatch(task, selected_model, tier=selected_tier, routing=routing or saved))
    request = {"status": "awaiting_host", "operation": "spotcheck",
               "directory": directory.relative_to(project).as_posix(),
               "tasks": dispatched}
    write_json(_request_path(project), request)
    return request


def finish_host_spotcheck(project: Path) -> dict:
    project = project.resolve(strict=True)
    pending = get_host_request(project)
    if pending["status"] not in {"awaiting_host", "results_ready"} or pending["operation"] != "spotcheck":
        raise ValueError("No host spotcheck is pending")
    assert_project_source_current(project)
    if pending["status"] == "awaiting_host":
        return pending
    request = read_json(_request_path(project))
    _, _, document = _load_project(project)
    directory = project / request["directory"]
    tasks_by_slot = {slot: [] for slot in REVIEWERS}
    evidence_by_slot = {slot: [] for slot in REVIEWERS}
    for item in request["tasks"]:
        task = item["task"]
        slot = task["reviewer_slot"]
        tasks_by_slot[slot].append(task)
        evidence_by_slot[slot].append(read_json(_response_path(project, task["task_id"])))
    accept_spotcheck_evidence_batches(project, document, directory, tasks_by_slot, evidence_by_slot)
    result = finalize_spotcheck_round(project, document, directory)
    finished = {"status": "spotcheck_finished", "operation": "spotcheck", "tasks": [], "result": result}
    write_json(_request_path(project), finished)
    return finished


def _latest_open_spotcheck_round(project: Path, directory: Path | None = None) -> Path:
    if directory is not None:
        resolved = directory.resolve(strict=True)
        if not (resolved / "closure-required.json").is_file():
            raise ValueError(f"No open spotcheck defect closure in {resolved}")
        return resolved
    root = project / "qa" / "spotcheck"
    active_path = root / "active.json"
    if not active_path.is_file():
        raise ValueError("No active spotcheck run exists")
    run_dir = _run_directory(root, read_json(active_path))
    for candidate in reversed(_round_dirs(run_dir)):
        if (candidate / "closure-required.json").is_file() and not (candidate / "closure.json").is_file():
            return candidate
    raise ValueError("No open spotcheck defect round is waiting for repair or closure")


def start_host_spotcheck_repair(
    project: Path,
    *,
    unit_ids: list[str] | None = None,
    directory: Path | None = None,
    routing: ModelRouting | None = None,
    capabilities: ProviderCapabilities | None = None,
    model: str | None = None,
    owner_id: str = "agent:translation-owner",
) -> dict:
    """Batch all blocking spotcheck findings (and optional audited units) into repair tasks on the repair slot."""
    project = project.resolve(strict=True)
    if get_host_request(project)["status"] in {"awaiting_host", "results_ready"}:
        raise ValueError("A host request is already pending; resume it before starting spotcheck repair")
    assert_project_source_current(project)
    round_dir = _latest_open_spotcheck_round(project, directory)
    required = read_json(round_dir / "closure-required.json")
    _, manifest, document = _load_project(project)
    if document is None:
        raise ValueError("Project has not been parsed")

    saved = load_project_routing(project)
    active_routing = routing or saved
    if saved and saved.profile and (routing not in (None, saved) or capabilities is not None
                                    or model not in (None, saved.repair.model)):
        raise ValueError("Spotcheck repair requires the saved single-window route")
    if active_routing is not None and capabilities is None:
        repair_slot = active_routing.repair
        repair_model = model or repair_slot.model
        repair_tier = repair_slot.tier
        repair_caps = repair_slot.capabilities
    elif capabilities is not None:
        repair_model = (model or capabilities.model).strip()
        if not repair_model:
            raise ValueError("Spotcheck repair requires a non-empty model name")
        repair_tier = "strong"
        repair_caps = capabilities
    else:
        raise ValueError("Spotcheck repair requires routing=, capabilities=, or a saved project ModelRouting")

    session_path = round_dir / "repair-session.json"
    existing_session = read_json(session_path) if session_path.is_file() else {}
    reported_ids = {
        unit_id
        for family in required["families"]
        for unit_id in family["reported_issue_unit_ids"]
    }
    explicit_ids = set(unit_ids or [])
    all_requested = reported_ids | set(existing_session.get("requested_unit_ids", [])) | explicit_ids
    known_translatable = {unit.id: unit for unit in document.units if unit.translatable}
    unknown = all_requested - set(known_translatable)
    if unknown:
        raise ValueError(f"Unknown or non-translatable spotcheck repair unit_ids: {sorted(unknown)}")

    completed_ids = set(existing_session.get("completed_unit_ids", [])) - explicit_ids
    target_ids = all_requested - completed_ids
    if not target_ids:
        finished = {
            "status": "spotcheck_repairs_applied",
            "operation": "spotcheck_repair",
            "directory": round_dir.relative_to(project).as_posix(),
            "tasks": [],
            "remaining_unit_ids": [],
            "fixed_units": existing_session.get("fixed_units", {}),
            "affected_chapters": [],
        }
        write_json(_request_path(project), finished)
        return finished

    language = load_language_package(manifest["source_language"], manifest["target_language"])
    glossary = load_glossary(project / "glossary" / "terms.csv")
    budget = provider_budgets(repair_caps, language)["translation_batch_target_tokens"]
    profile = active_routing.profile if active_routing else None
    if profile:
        language["book_profile"] = profile
        assignments = profile.assignments(document)
    findings_context = [
        {
            "family_id": family["family_id"],
            "category": family["category"],
            "description": family["description"],
            "reusable_rule": family["reusable_rule"],
            "reported_issue_unit_ids": family["reported_issue_unit_ids"],
        }
        for family in required["families"]
    ]
    baseline_hashes = {
        unit_id: content_hash(known_translatable[unit_id].target_text or "")
        for unit_id in sorted(all_requested)
    }

    dispatched = []
    remaining_unit_ids = []
    for section in document.sections:
        if profile:
            owner_id = assignments[section.section_id][0]
        selected = [
            unit for unit in document.units
            if unit.section_id == section.section_id and unit.id in target_ids
        ]
        if not selected:
            continue
        context = json.dumps({"purpose": "fix spotcheck defect families"}, ensure_ascii=False)

        def pack(group):
            return [
                (batch, batch_context)
                for batch, batch_context, _ in translation_batches(group, repair_caps, language, context, glossary)
            ]

        def batch_payload(batch, batch_context):
            return repair_context(document, batch, {
                "spotcheck_findings": findings_context,
                "translation_batch": json.loads(batch_context),
            }, language)

        def draft(batch, batch_context):
            return build_translation_task(
                project, document, section.section_id, owner_id,
                unit_ids=[unit.id for unit in batch],
                batch_context=batch_payload(batch, batch_context),
            )

        chapter_batches = fit_task_batches(selected, budget, pack, draft,
                                           output_budget=translation_output_budget(repair_caps, language))
        first_batch, first_context = chapter_batches[0]
        task_path = create_translation_task(
            project, section.section_id, owner_id,
            unit_ids=[unit.id for unit in first_batch],
            batch_context=batch_payload(first_batch, first_context),
        )
        task = load_translation_task(project, task_path.stem)
        ensure_task_budget(task, budget)
        dispatched.append(_dispatch(task, repair_model, tier=repair_tier, routing=active_routing))
        for overflow_batch, _ in chapter_batches[1:]:
            remaining_unit_ids.extend(unit.id for unit in overflow_batch)

    merged_baselines = {**baseline_hashes, **existing_session.get("baseline_hashes", {})}
    write_json(session_path, {
        "round_id": required["round_id"],
        "baseline_hashes": merged_baselines,
        "requested_unit_ids": sorted(all_requested),
        "completed_unit_ids": sorted(completed_ids),
        "remaining_unit_ids": sorted(remaining_unit_ids),
        "task_ids": [*existing_session.get("task_ids", []), *(item["task"]["task_id"] for item in dispatched)],
        "fixed_units": existing_session.get("fixed_units", {}),
    })
    request = {
        "status": "awaiting_host",
        "operation": "spotcheck_repair",
        "directory": round_dir.relative_to(project).as_posix(),
        "tasks": dispatched,
        "remaining_unit_ids": sorted(remaining_unit_ids),
    }
    write_json(_request_path(project), request)
    return request


def finish_host_spotcheck_repair(project: Path) -> dict:
    """Apply submitted batch spotcheck repair patches and record before/after target hashes."""
    project = project.resolve(strict=True)
    pending = get_host_request(project)
    if pending["status"] not in {"awaiting_host", "results_ready"} or pending["operation"] != "spotcheck_repair":
        raise ValueError("No host spotcheck repair is pending")
    assert_project_source_current(project)
    if pending["status"] == "awaiting_host":
        return pending
    request = read_json(_request_path(project))
    round_dir = project / request["directory"]
    session_path = round_dir / "repair-session.json"
    session = read_json(session_path)
    baseline_hashes = session["baseline_hashes"]

    affected_chapters = set()
    completed_ids = set(session.get("completed_unit_ids", []))
    document = None
    for item in request["tasks"]:
        task = item["task"]
        patch = read_json(_response_path(project, task["task_id"]))
        validate_translation_patch(project, patch)
        document = apply_translation_patch(project, patch)
        affected_chapters.add(task["chapter_id"])
        completed_ids.update(task["required_unit_ids"])

    if document is None:
        _, _, document = _load_project(project)
    units_by_id = {unit.id: unit for unit in document.units}
    fixed_units = dict(session.get("fixed_units", {}))
    for unit_id, baseline_hash in baseline_hashes.items():
        current_hash = content_hash(units_by_id[unit_id].target_text or "")
        if current_hash != baseline_hash:
            fixed_units[unit_id] = {
                "baseline_target_hash": baseline_hash,
                "target_hash": current_hash,
            }
    requested_ids = set(session.get("requested_unit_ids", baseline_hashes))
    remaining_unit_ids = sorted(requested_ids - completed_ids)
    session["completed_unit_ids"] = sorted(completed_ids)
    session["remaining_unit_ids"] = remaining_unit_ids
    session["fixed_units"] = fixed_units
    write_json(session_path, session)

    finished = {
        "status": "spotcheck_repairs_more_pending" if remaining_unit_ids else "spotcheck_repairs_applied",
        "operation": "spotcheck_repair",
        "directory": request["directory"],
        "tasks": [],
        "remaining_unit_ids": remaining_unit_ids,
        "fixed_units": fixed_units,
        "affected_chapters": sorted(affected_chapters),
    }
    write_json(_request_path(project), finished)
    return finished


def build_spotcheck_closure(
    project: Path,
    *,
    audit_method: str,
    directory: Path | None = None,
    resolutions: dict[str, str] | None = None,
    default_resolution: str = "Revised target translation to resolve the reported defect family.",
    exceptions: dict[str, dict[str, str]] | None = None,
    scope_strata_by_family: dict[str, list[str]] | None = None,
    fixed_units_by_family: dict[str, list[str]] | None = None,
) -> tuple[Path, dict]:
    """Assemble a schema-valid closure.json payload from repair-session hashes and current document."""
    project = project.resolve(strict=True)
    round_dir = _latest_open_spotcheck_round(project, directory)
    required = read_json(round_dir / "closure-required.json")
    sample = read_json(round_dir / "sample.json")
    sample_hashes = {item["unit_id"]: item["target_hash"] for item in sample["samples"]}
    session_path = round_dir / "repair-session.json"
    session_fixed = read_json(session_path).get("fixed_units", {}) if session_path.is_file() else {}
    _, _, document = _load_project(project)
    units_by_id = {unit.id: unit for unit in document.units}
    resolutions = resolutions or {}
    exceptions = exceptions or {}
    scope_strata_by_family = scope_strata_by_family or {}
    fixed_units_by_family = fixed_units_by_family or {}

    families = []
    for req_family in required["families"]:
        family_id = req_family["family_id"]
        scope = scope_strata_by_family.get(family_id, req_family["scope_strata"])
        audited = [unit for unit in document.units if _stratum(unit) in scope]
        family_exceptions = dict(exceptions.get(family_id, {}))
        explicit_fixed = set(fixed_units_by_family.get(family_id, []))
        fixed_candidates = explicit_fixed | set(req_family["reported_issue_unit_ids"]) | set(session_fixed)

        audit_results = {}
        fixes = {}
        for unit in audited:
            uid = unit.id
            current_hash = content_hash(unit.target_text or "")
            baseline = (
                sample_hashes.get(uid)
                or (session_fixed.get(uid) or {}).get("baseline_target_hash")
            )
            if uid in fixed_candidates and baseline is not None and current_hash != baseline:
                audit_results[uid] = "fixed"
                fixes[uid] = {
                    "baseline_target_hash": baseline,
                    "target_hash": current_hash,
                    "resolution": resolutions.get(uid, default_resolution),
                }
            elif uid in family_exceptions:
                audit_results[uid] = "exception"
            else:
                audit_results[uid] = "clear"

        families.append({
            **req_family,
            "scope_strata": list(scope),
            "audit_method": audit_method,
            "audit_results": audit_results,
            "fixes": fixes,
            "exceptions": family_exceptions,
            "closure_status": "CLOSED",
        })

    closure = {
        "run_id": sample["run_id"],
        "round_id": sample["round_id"],
        "round": sample["round"],
        "families": families,
    }
    return round_dir, closure
