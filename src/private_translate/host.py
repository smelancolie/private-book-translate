"""Nonblocking task handoff between a local host and the existing Python core.

The host dispatches returned tasks and submits their JSON results. No Python
process waits for an Agent, and only the core applies patches and QA evidence.
"""
import json
from pathlib import Path
import uuid

from .core.batching import ensure_task_budget, fit_task_batches, provider_budgets, translation_batches
from .core.execution import (
    apply_translation_patch, build_translation_task, create_translation_task,
    load_translation_task, validate_translation_patch, validate_review_evidence_current,
)
from .core.glossary import load_glossary, validate_terminology_result, validate_terminology_task_current
from .core.language import load_language_package
from .core.model import content_hash
from .core.providers import ProviderCapabilities
from .core.qa import (
    validate_book_consistency_result, validate_book_consistency_task_current,
    validate_book_consistency_fix_current,
)
from .core.pipeline import (
    _load_project, _write_run_state, assert_project_source_current, run_project,
)
from .core.project import DEFAULT_PROJECTS_DIR, list_projects as _list_project_records
from .core.routing import (
    MODEL_TIERS, ModelRouting, ModelSlot, load_project_routing, save_project_routing,
)
from .core.spotcheck import (
    REVIEWERS, STRATA, _round_dirs, _run_directory, _stratum,
    accept_spotcheck_evidence_batches, accept_spotcheck_evidence_pair,
    close_spotcheck_defect_families, create_spotcheck_round,
    create_spotcheck_task_batches, create_spotcheck_tasks,
    finalize_spotcheck_round, validate_spotcheck_evidence_current,
)
from .core.state import read_json, write_json


class HostTaskPending(Exception):
    """Yield control to the host instead of blocking inside executor.execute."""

    def __init__(self, task: dict, model: str):
        self.task = task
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
    def __init__(self, project: Path):
        self.project = project

    def execute(self, task: dict, *, model: str) -> dict:
        response = _response_path(self.project, task["task_id"])
        if response.exists():
            return read_json(response)
        raise HostTaskPending(task, model)


def _request_path(project: Path) -> Path:
    return project / "work" / "host" / "request.json"


def _dispatch(task: dict, model: str, tier: str | None = None) -> dict:
    payload = {"task": task, "model": model,
               "worker_id": task.get("owner_id") or task["reviewer_id"]}
    if tier is not None:
        payload["tier"] = tier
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
    return request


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
    return {"project_id": manifest["project_id"], "status": status,
            "unit_counts": counts, "host_status": request["status"],
            "pending_task_ids": [item["task"]["task_id"] for item in request["tasks"]]}


def list_projects(projects_dir: Path = DEFAULT_PROJECTS_DIR) -> list[dict]:
    """List translation projects under projects_dir with live status summaries."""
    results = []
    for record in _list_project_records(projects_dir):
        status = get_project_status(Path(record["path"]))
        results.append({**record, **status})
    return results


def submit_host_result(project: Path, result: dict) -> dict:
    """Validate and store a result. advance/finish commits it through the core."""
    project = project.resolve(strict=True)
    if not isinstance(result, dict):
        raise ValueError("Host result must be a JSON object")
    response = _response_path(project, result.get("task_id"))
    if response.exists():
        if read_json(response) != result:
            raise ValueError("Host task already has a different result")
        return {"status": "result_stored", "task_id": result["task_id"]}
    request = read_json(_request_path(project))
    item = next((item for item in request["tasks"]
                 if item["task"]["task_id"] == result["task_id"]), None)
    if request["status"] != "awaiting_host" or item is None:
        raise ValueError("Host result does not belong to the pending request")
    assert_project_source_current(project)
    task = item["task"]
    _validate_auxiliary_task_current(project, task)
    if task["task_type"] == "translation":
        validate_translation_patch(project, result)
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
    write_json(response, result)
    return {"status": "result_stored", "task_id": task["task_id"]}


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
) -> dict:
    """Run until the next Agent task or candidate output, then return immediately.

    Use the same capabilities/routing settings throughout one pending run. All
    model tasks, including terminology and consistency, execute in the host.
    """
    project = project.resolve(strict=True)
    active_routing = _resolve_run_routing(
        project, capabilities=capabilities, routing=routing,
        agent_model=agent_model, review_model=review_model,
    )
    pending = get_host_request(project)
    resume_translation = resume_fix = None
    stop_after_terminology = False
    if pending["status"] in {"awaiting_host", "results_ready"}:
        if pending["operation"] != "run":
            raise ValueError("Finish the pending host spotcheck before running the project")
        assert_project_source_current(project)
        task = read_json(_request_path(project))["tasks"][0]["task"]
        result = read_json(_response_path(project, task["task_id"])) if pending["status"] == "results_ready" else None
        _validate_auxiliary_task_current(project, task, result)
        if pending["status"] == "awaiting_host":
            return pending
        stop_after_terminology = task["task_type"] == "terminology"
        if task["task_type"] == "translation":
            if (task["context_capsule"].get("batch") or {}).get("review_issues"):
                resume_fix = task["task_id"]
            elif not (task["context_capsule"].get("batch") or {}).get("consistency_issues"):
                resume_translation = task["task_id"]
    executor = FileHostExecutor(project)
    try:
        outputs = run_project(
            project, routing=active_routing, auxiliary_executor=executor, bilingual=bilingual,
            translation_backend=1, agent_executor=executor,
            review_backend=1, review_executor=executor, reviewer_id=reviewer_id,
            resume_translation_task_id=resume_translation,
            resume_fix_task_id=resume_fix,
            stop_after_terminology=stop_after_terminology,
        )
    except HostTaskPending as pending_task:
        slot = active_routing.slot_for_task(pending_task.task)
        save_project_routing(project, active_routing)
        request = {"status": "awaiting_host", "operation": "run",
                   "tasks": [_dispatch(pending_task.task, pending_task.model, tier=slot.tier)]}
        _write_run_state(project, "awaiting_host", host_task_id=pending_task.task["task_id"])
    else:
        save_project_routing(project, active_routing)
        request = {"status": "terminology_ready" if stop_after_terminology else "spotcheck_pending", "operation": "run", "tasks": [],
                   "outputs": [str(path) for path in outputs]}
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
    if get_host_request(project)["status"] in {"awaiting_host", "results_ready"}:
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
            dispatched.append(_dispatch(task, selected_model, tier=selected_tier))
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

    active_routing = routing or load_project_routing(project)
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
            return {
                "spotcheck_findings": findings_context,
                "translation_batch": json.loads(batch_context),
            }

        def draft(batch, batch_context):
            return build_translation_task(
                project, document, section.section_id, owner_id,
                unit_ids=[unit.id for unit in batch],
                batch_context=batch_payload(batch, batch_context),
            )

        chapter_batches = fit_task_batches(selected, budget, pack, draft)
        first_batch, first_context = chapter_batches[0]
        task_path = create_translation_task(
            project, section.section_id, owner_id,
            unit_ids=[unit.id for unit in first_batch],
            batch_context=batch_payload(first_batch, first_context),
        )
        task = load_translation_task(project, task_path.stem)
        ensure_task_budget(task, budget)
        dispatched.append(_dispatch(task, repair_model, tier=repair_tier))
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
