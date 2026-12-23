from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import re
import time
import uuid
from typing import Protocol

from .batching import (_neighbor_context, ensure_task_budget, fit_task_batches, provider_budgets,
                       repair_context, review_batches, translation_batches, translation_output_budget)
from .execution import (
    PatchConflict,
    SCHEMAS,
    apply_translation_patch,
    build_translation_task,
    create_review_task,
    create_translation_task,
    load_translation_task,
    load_review_task_state,
    review_target_digest,
    set_review_task_status,
    validate_review_evidence_current,
    validate_review_task_current,
    validate_translation_patch,
)
from .glossary import consistency_issues, load_glossary, strip_inline_markers, term_source_pattern
from .model import Document, TranslationUnit, content_hash
from .project import load_defect_knowledge_rules
from .providers import ProviderCapabilities, TranslationProvider
from .state import read_json, write_json


REVIEWS_PER_INVOCATION = 3


class ReviewExecutor(Protocol):
    def execute(self, task: dict, *, model: str) -> dict: ...


def _target_hash(units: list[TranslationUnit]) -> str:
    return content_hash(json.dumps([(unit.id, unit.target_text) for unit in units], ensure_ascii=False, separators=(",", ":")))


def _save_document(project: Path, document: Document) -> None:
    write_json(project / "work" / "document.json", document.to_dict())


def _review_text(units: list[TranslationUnit], field: str) -> str:
    return "\n\n".join(f"[{unit.id}] {getattr(unit, field) or ''}" for unit in units if unit.translatable)


def _review_issues(units: list[TranslationUnit], provider: TranslationProvider, language: dict, context: str, rubric: str) -> tuple[list[dict], int]:
    issues = []
    batches = review_batches(units, provider.capabilities, language, context, rubric)
    for batch, batch_context in batches:
        targets = {unit.id: unit.target_text for unit in batch}
        issues.extend(provider.review(
            _review_text(batch, "source_text"), json.dumps(targets, ensure_ascii=False),
            batch_context, rubric, language,
        ))
    return issues, len(batches)


def _translate_fixes(units: list[TranslationUnit], provider: TranslationProvider, language: dict,
                     glossary: list[dict[str, str]], issues: list[dict]) -> dict[str, str]:
    translations = {}
    context = "Fix these review findings: " + json.dumps(issues, ensure_ascii=False)
    for batch, batch_context, batch_glossary in translation_batches(units, provider.capabilities, language, context, glossary):
        result = provider.translate(batch, batch_context, batch_glossary, language)
        if set(result) != {unit.id for unit in batch}:
            raise ValueError("Provider response must contain exactly one translation per requested unit")
        translations.update(result)
    return translations


def _append_round(path: Path, rounds: list[dict], record: dict) -> dict:
    task_ids = set(record.get("evidence_task_ids", []))
    if task_ids:
        project = path.parents[2]
        document = Document.from_dict(read_json(project / "work" / "document.json"))
        digest = review_target_digest([
            {"unit_id": unit.id, "target_text": unit.target_text or ""}
            for unit in document.units if unit.section_id == path.stem and unit.translatable
        ])
        if digest != record["target_digest"]:
            raise PatchConflict("STALE_REVIEW_ROUND: chapter target changed")
        for task_id in task_ids:
            state_path = project / "work" / "task-state" / "review" / f"{task_id}.json"
            if state_path.exists() and read_json(state_path)["status"] in {"superseded", "rejected"}:
                raise PatchConflict("REVIEW_ROUND_CONFLICT: task is superseded or rejected")
    for previous in reversed(rounds):
        if task_ids & set(previous.get("evidence_task_ids", [])):
            if (task_ids != set(previous["evidence_task_ids"])
                    or record["target_digest"] != previous["target_digest"]
                    or record.get("issues", []) != previous.get("issues", [])):
                raise PatchConflict("REVIEW_ROUND_CONFLICT: evidence already belongs to another round")
            return previous
    rounds.append(record)
    write_json(path, {"rounds": rounds, "latest_round_status": record["latest_round_status"]})
    return record


def _review_task_matches(saved: dict, candidate: dict) -> bool:
    return all(saved[key] == candidate[key] for key in
               ("reviewer_id", "translation_owner_id", "source_units", "target_units", "rubric", "context_capsule"))


def _prepare_review_task(project: Path, document: Document, candidate: dict, rounds: list[dict]) -> tuple[dict, dict, Path]:
    task = candidate
    for path in sorted((project / "work" / "tasks" / "review").glob("*.json")):
        saved = read_json(path)
        if saved["chapter_id"] != candidate["chapter_id"]:
            continue
        state_path = project / "work" / "task-state" / "review" / f"{saved['task_id']}.json"
        try:
            validate_review_task_current(document, saved)
        except PatchConflict as error:
            if not state_path.exists() or read_json(state_path)["status"] not in {"superseded", "rejected"}:
                set_review_task_status(project, saved, "superseded", reason=str(error))
            continue
        if not _review_task_matches(saved, candidate):
            continue
        full_digest = saved["context_capsule"].get("chapter_target_digest")
        if full_digest is None:
            full_digest = next((row.get("target_digest") for row in reversed(rounds)
                                if saved["task_id"] in row.get("evidence_task_ids", [])), None)
        if full_digest is not None and full_digest != candidate["context_capsule"]["chapter_target_digest"]:
            if not state_path.exists() or read_json(state_path)["status"] not in {"superseded", "rejected"}:
                set_review_task_status(project, saved, "superseded", reason="chapter target changed")
            continue
        state = load_review_task_state(project, saved)
        if state["status"] in {"superseded", "rejected"}:
            raise PatchConflict(f"REVIEW_TASK_{state['status'].upper()}: {saved['task_id']}")
        task = saved
        break
    else:
        set_review_task_status(project, task, "pending")
        write_json(project / "work" / "tasks" / "review" / f"{task['task_id']}.json", task)
        state = {"status": "pending"}
    evidence_path = project / "qa" / "review-evidence" / f"{task['task_id']}.json"
    return task, state, evidence_path


def _finalize_review_evidence(project: Path, task: dict, state: dict, evidence_path: Path, evidence: dict) -> dict:
    try:
        validate_review_evidence_current(project, evidence, task)
    except ValueError as error:
        status = "superseded" if str(error).startswith("STALE_REVIEW") else "rejected"
        set_review_task_status(project, task, status, reason=str(error))
        raise
    if state["status"] != "completed":
        write_json(evidence_path, evidence)
        set_review_task_status(project, task, "completed", evidence=str(evidence_path.relative_to(project)))
    return evidence


def _agent_review_evidence(project: Path, document: Document, candidate: dict,
                           executor: ReviewExecutor, model: str, budget: int) -> dict:
    control = project / "qa" / "chapter-controls" / f"{candidate['chapter_id']}.json"
    rounds = read_json(control).get("rounds", []) if control.exists() else []
    task, state, evidence_path = _prepare_review_task(project, document, candidate, rounds)
    if state["status"] == "completed" or evidence_path.exists():
        # Missing completed output is an error, never permission to redispatch.
        evidence = read_json(evidence_path)
    else:
        ensure_task_budget(task, budget)
        evidence = executor.execute(task, model=model)
    return _finalize_review_evidence(project, task, state, evidence_path, evidence)


def run_chapter_qa(project: Path, document: Document, provider: TranslationProvider, language: dict, glossary: list[dict[str, str]], section_ids: set[str] | None = None) -> None:
    units_by_section = {}
    for unit in document.units:
        units_by_section.setdefault(unit.section_id, []).append(unit)
    for section in document.sections:
        if section_ids is not None and section.section_id not in section_ids:
            continue
        units = units_by_section.get(section.section_id, [])
        translated = [unit for unit in units if unit.translatable]
        if not translated:
            continue
        control = project / "qa" / "chapter-controls" / f"{section.section_id}.json"
        rounds = read_json(control).get("rounds", []) if control.exists() else []
        review_config = {"review_model": provider.capabilities.model, "rubric": language["review_rubric"],
                         "context_capsule": {"section_title": section.title, "glossary": glossary}}
        if (all(unit.qa_status == "passed" and unit.target_text is not None
                and unit.last_qa_target_hash == content_hash(unit.target_text) for unit in translated)
                and rounds and rounds[-1].get("review_config") == review_config
                and rounds[-1]["latest_round_status"] == "PASS"):
            continue
        if rounds and rounds[-1]["latest_round_status"] == "PASS":
            for unit in translated:
                unit.qa_status = "pending"
                unit.last_qa_target_hash = None
            _save_document(project, document)
        for _ in range(REVIEWS_PER_INVOCATION):
            current_round = len(rounds) + 1
            context = json.dumps({"section_title": section.title, "glossary": glossary}, ensure_ascii=False)
            issues, review_batch_count = _review_issues(translated, provider, language, context, language["review_rubric"])
            if not issues:
                target_hashes = {unit.id: content_hash(unit.target_text or "") for unit in translated}
                record = {
                    "round": current_round,
                    "scope": "FULL_CHAPTER",
                    "issues_found": 0,
                    "fixes_applied": 0,
                    "unresolved_blocking_issues": 0,
                    "latest_round_status": "PASS",
                    "allow_next_chapter": True,
                    "target_hash": _target_hash(translated),
                    "review_batch_count": review_batch_count,
                    "review_config": review_config,
                }
                _append_round(control, rounds, record)
                for unit in translated:
                    unit.qa_status = "passed"
                    unit.last_qa_target_hash = target_hashes[unit.id]
                    unit.last_error = None
                _save_document(project, document)
                break

            known_ids = {unit.id for unit in translated}
            issue_ids = {issue["unit_id"] for issue in issues if issue.get("unit_id") in known_ids}
            if any(issue.get("unit_id") and issue["unit_id"] not in known_ids for issue in issues):
                raise ValueError("Chapter review returned an unknown translation-unit id")
            selected = [unit for unit in translated if not issue_ids or unit.id in issue_ids]
            fixes = _translate_fixes(selected, provider, language, glossary, issues)
            applied = 0
            for unit in selected:
                new_target = fixes[unit.id]
                applied += new_target != unit.target_text
                unit.target_text = new_target
                unit.qa_status = "pending"
                unit.last_qa_target_hash = None
            record = {
                "round": current_round,
                "scope": "FULL_CHAPTER",
                "issues_found": len(issues),
                "fixes_applied": applied,
                "unresolved_blocking_issues": len(issues),
                "latest_round_status": "FIXED_RECHECK_REQUIRED",
                "allow_next_chapter": False,
                "issues": issues,
            }
            _append_round(control, rounds, record)
            _save_document(project, document)
        else:
            for unit in translated:
                unit.qa_status = "failed"
            _save_document(project, document)
            raise RuntimeError(f"Chapter {section.section_id} still needs a zero-issue full recheck; resume to continue")


def _agent_review_fixes(
    project: Path, document: Document, chapter_id: str, issues: list[dict],
    capabilities: ProviderCapabilities, language: dict, glossary: list[dict[str, str]],
    executor: ReviewExecutor, owner_id: str, model: str, review_round: dict, rounds: list[dict],
    resume_task_id: str | None = None,
) -> tuple[Document, int]:
    issue_ids = {issue["unit_id"] for issue in issues}
    selected = [unit for unit in document.units if unit.section_id == chapter_id and unit.id in issue_ids]
    reading_draft = language.get("reading_draft")
    purpose = language["draft_repair"] if reading_draft else "fix these independent review findings"
    control_dir = "draft-controls" if reading_draft else "chapter-controls"
    context = json.dumps({"purpose": purpose}, ensure_ascii=False)
    applied = review_round["fixes_applied"]
    budget = provider_budgets(capabilities, language)["translation_batch_target_tokens"]
    batches = []
    if resume_task_id is not None:
        completed_ids = set()
        for task_id in review_round["fix_task_ids"]:
            patch_path = project / "work" / "patches" / "translation" / f"{task_id}.json"
            if patch_path.exists():
                completed_ids.update(row["unit_id"] for row in read_json(patch_path)["patch"]["translations"])
        selected = [unit for unit in selected if unit.id not in completed_ids]
        saved = load_translation_task(project, resume_task_id)
        pending_ids = set(saved["unit_ids"])
        batch = [unit for unit in selected if unit.id in pending_ids]
        selected = [unit for unit in selected if unit.id not in pending_ids]
        if reading_draft and not batch and pending_ids <= completed_ids:
            # A crash can leave request.json one step behind the patch archive.
            resume_task_id = None
        else:
            batches.append((batch, saved["context_capsule"]["batch"]))
    def fix_context(batch, batch_context):
        batch_ids = {unit.id for unit in batch}
        previous = rounds[-2].get("issues", []) if len(rounds) > 1 else []
        return repair_context(document, batch, {
            "review_issues": [issue for issue in issues if issue["unit_id"] in batch_ids],
            "translation_batch": json.loads(batch_context)}, language, previous)

    def pack(group):
        return [(batch, batch_context) for batch, batch_context, _ in
                translation_batches(group, capabilities, language, context, glossary)]

    def draft(batch, batch_context):
        return build_translation_task(project, document, chapter_id, owner_id,
                                      unit_ids=[unit.id for unit in batch],
                                      batch_context=fix_context(batch, batch_context))

    batches.extend((batch, fix_context(batch, batch_context))
                   for batch, batch_context in fit_task_batches(
                       selected, budget, pack, draft, output_budget=translation_output_budget(capabilities, language),
                       consolidate=getattr(language.get("book_profile"), "continuous_handoff", False)))
    for batch, batch_context in batches:
        batch_ids = {unit.id for unit in batch}
        task_path = create_translation_task(
            project, chapter_id, owner_id,
            unit_ids=[unit.id for unit in batch],
            batch_context=batch_context,
            resume_task_id=resume_task_id,
        )
        resume_task_id = None
        task = load_translation_task(project, task_path.stem)
        ensure_task_budget(task, budget)
        if task["task_id"] not in review_round.setdefault("fix_task_ids", []):
            review_round["fix_task_ids"].append(task["task_id"])
        control = project / "qa" / control_dir / f"{chapter_id}.json"
        write_json(control, {"rounds": rounds, "latest_round_status": review_round["latest_round_status"]})
        patch = executor.execute(task, model=model)
        if not isinstance(patch, dict):
            raise ValueError("Agent executor must return a TranslationPatch object")
        patch.setdefault("model", model)
        before = {unit.id: unit.target_text for unit in batch}
        validate_translation_patch(project, patch)
        document = apply_translation_patch(project, patch)
        after = {unit.id: unit.target_text for unit in document.units if unit.id in batch_ids}
        applied += sum(before[unit_id] != after[unit_id] for unit_id in batch_ids)
        review_round["fixes_applied"] += sum(before[unit_id] != after[unit_id] for unit_id in batch_ids)
        chapter_targets = [
            {"unit_id": unit.id, "target_text": unit.target_text or ""}
            for unit in document.units if unit.section_id == chapter_id and unit.translatable
        ]
        write_json(project / "work" / "patches" / "translation" / f"{task['task_id']}.json", {
            "task_id": task["task_id"], "patch_id": patch["patch_id"],
            "chapter_id": task["chapter_id"], "owner_id": task["owner_id"],
            "requested_backend": 1, "actual_backend": 1, "model": patch.get("model", model),
            "patch": patch, "accepted_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "base_chapter_digest": task["base_chapter_digest"],
            "target_digest_after_merge": review_target_digest(chapter_targets),
            "review_round": review_round["round"], "review_task_ids": review_round["evidence_task_ids"],
        })
        review_round["target_digest_after_fixes"] = review_target_digest(chapter_targets)
        write_json(control, {"rounds": rounds, "latest_round_status": review_round["latest_round_status"]})
    return document, applied


def run_chapter_qa_agent(
    project: Path, document: Document, provider: TranslationProvider | None, language: dict,
    glossary: list[dict[str, str]], executor: ReviewExecutor, *, reviewer_id: str,
    translation_owner_id: str, review_model: str, translation_backend: int,
    translation_executor: ReviewExecutor | None = None, translation_model: str | None = None,
    resume_fix_task_id: str | None = None,
    capabilities: ProviderCapabilities | None = None,
    fix_capabilities: ProviderCapabilities | None = None,
    section_id: str | None = None,
) -> Document:
    if reviewer_id == translation_owner_id:
        raise ValueError("reviewer_id must differ from translation_owner_id")
    if not isinstance(review_model, str) or not review_model.strip():
        raise ValueError("review_model must be a non-empty model name")
    active_capabilities = capabilities if capabilities is not None else provider.capabilities
    active_fix_capabilities = fix_capabilities if fix_capabilities is not None else active_capabilities
    if translation_backend == 1:
        effective_translation_model = translation_model if translation_model is not None else active_fix_capabilities.model
        if not isinstance(effective_translation_model, str) or not effective_translation_model.strip():
            raise ValueError("Agent chapter QA repair requires a non-empty translation_model")
        translation_model = effective_translation_model
    review_limits = provider_budgets(active_capabilities, language)
    budget = review_limits["review_batch_target_tokens"]
    for section in document.sections:
        if section_id is not None and section.section_id != section_id:
            continue
        translated = [unit for unit in document.units if unit.section_id == section.section_id and unit.translatable]
        if not translated:
            continue
        control = project / "qa" / "chapter-controls" / f"{section.section_id}.json"
        control_record = read_json(control) if control.exists() else {}
        rounds = control_record.get("rounds", [])
        if resume_fix_task_id is not None and load_translation_task(project, resume_fix_task_id)["chapter_id"] == section.section_id:
            record = next(row for row in rounds if resume_fix_task_id in row.get("fix_task_ids", []))
            document, applied = _agent_review_fixes(
                project, document, section.section_id, record["issues"], active_fix_capabilities, language, glossary,
                translation_executor, translation_owner_id, translation_model, record, rounds,
                resume_task_id=resume_fix_task_id,
            )
            record["fixes_applied"] = applied
            record["fixes_completed"] = True
            write_json(control, {"rounds": rounds, "latest_round_status": record["latest_round_status"]})
            resume_fix_task_id = None
            translated = [unit for unit in document.units if unit.section_id == section.section_id and unit.translatable]
        for _ in range(REVIEWS_PER_INVOCATION):
            context = json.dumps({"section_title": section.title}, ensure_ascii=False)
            learned_rules = load_defect_knowledge_rules(project)
            def task_for_batch(batch, batch_context, index, count):
                source_text = " ".join(unit.source_text.casefold() for unit in batch)
                capsule = {
                    "section_title": section.title,
                    "review_model": review_model,
                    "batch_context": json.loads(batch_context),
                    "glossary_slice": [term for term in glossary if term["source"].casefold() in source_text],
                    "review_batch": {"index": index, "count": count, "unit_ids": [unit.id for unit in batch]},
                }
                if learned_rules:
                    capsule["quality_rules"] = learned_rules
                if language.get("book_profile"):
                    start = translated.index(batch[0])
                    capsule["batch_context"] = json.loads(_neighbor_context(
                        translated, start, start + len(batch), context))
                    capsule["review_route"] = language["route_key"]
                    if language["book_profile"].compact_handoff:
                        # Flag possible conflicts for independent assessment during
                        # the full read, without replacing terms or inventing evidence.
                        hints = consistency_issues(batch, capsule["glossary_slice"])
                        if hints:
                            capsule["possible_term_conflicts"] = [
                                {"unit_id": h["unit_id"], "check": h["description"]} for h in hints]
                return create_review_task(
                    document, section.section_id, reviewer_id, translation_owner_id,
                    language["review_rubric"],
                    context_capsule=capsule,
                    unit_ids=[unit.id for unit in batch],
                )

            batches = fit_task_batches(
                translated, budget,
                lambda group: review_batches(group, active_capabilities, language, context, language["review_rubric"]),
                lambda batch, batch_context: task_for_batch(batch, batch_context, len(translated) - 1, len(translated)),
                consolidate=getattr(language.get("book_profile"), "continuous_handoff", False),
                review_output_budget=review_limits["max_output_tokens"],
            )
            expected_ids = [unit.id for unit in translated]
            batch_ids = [unit.id for batch, _ in batches for unit in batch]
            if batch_ids != expected_ids:
                raise ValueError("Agent review batches must cover the complete chapter exactly once")
            tasks = [task_for_batch(batch, batch_context, index, len(batches))
                     for index, (batch, batch_context) in enumerate(batches)]
            target_digest = review_target_digest([
                {"unit_id": unit.id, "target_text": unit.target_text or ""} for unit in translated
            ])
            passed = next((row for row in reversed(rounds) if
                           row.get("scope") == "FULL_CHAPTER"
                           and row.get("latest_round_status") == "PASS"
                           and row.get("issues_found") == 0
                           and row.get("coverage_status") == "FULL_CHAPTER_COVERAGE"
                           and row.get("target_digest") == target_digest
                           and row.get("review_model") == review_model
                           and len(row.get("evidence_task_ids", [])) == len(tasks)
                           and all(_review_task_matches(
                               read_json(project / "work/tasks/review" / f"{task_id}.json"), task)
                               and (not (project / "work/task-state/review" / f"{task_id}.json").exists()
                                    or read_json(project / "work/task-state/review" / f"{task_id}.json")["status"] == "completed")
                               for task_id, task in zip(row["evidence_task_ids"], tasks, strict=True))), None)
            if passed is not None:
                if control_record.get("latest_round_status") == "PASS" and all(
                    unit.qa_status == "passed" and unit.last_qa_target_hash == content_hash(unit.target_text)
                    and unit.last_error is None for unit in translated
                ):
                    break
                for unit in translated:
                    unit.qa_status = "passed"
                    unit.last_qa_target_hash = content_hash(unit.target_text)
                    unit.last_error = None
                write_json(control, {"rounds": rounds, "latest_round_status": "PASS"})
                _save_document(project, document)
                break
            if control_record.get("latest_round_status") == "PASS":
                control_record["latest_round_status"] = "STALE"
                write_json(control, control_record)
            if any(unit.qa_status != "pending" or unit.last_qa_target_hash is not None for unit in translated):
                for unit in translated:
                    unit.qa_status = "pending"
                    unit.last_qa_target_hash = None
                _save_document(project, document)
            evidence_task_ids = []
            issues = []
            if getattr(executor, "parallel_review", False) and hasattr(executor, "execute_many"):
                prepared = [_prepare_review_task(project, document, task, rounds) for task in tasks]
                pending_items = []
                results_by_id = {}
                for task, state, evidence_path in prepared:
                    if state["status"] == "completed" or evidence_path.exists():
                        results_by_id[task["task_id"]] = read_json(evidence_path)
                    else:
                        ensure_task_budget(task, budget)
                        pending_items.append(task)
                if pending_items:
                    for task, evidence in zip(pending_items, executor.execute_many(pending_items, model=review_model), strict=True):
                        results_by_id[task["task_id"]] = evidence
                for task, state, evidence_path in prepared:
                    evidence = _finalize_review_evidence(project, task, state, evidence_path, results_by_id[task["task_id"]])
                    evidence_task_ids.append(evidence["task_id"])
                    issues.extend(evidence["issues"])
            else:
                for task in tasks:
                    evidence = _agent_review_evidence(project, document, task, executor, review_model, budget)
                    evidence_task_ids.append(evidence["task_id"])
                    issues.extend(evidence["issues"])

            full_target_digest = review_target_digest([
                {"unit_id": unit.id, "target_text": unit.target_text or ""} for unit in translated
            ])
            if not issues:
                target_hashes = {unit.id: content_hash(unit.target_text or "") for unit in translated}
                record = {
                    "round": len(rounds) + 1, "scope": "FULL_CHAPTER",
                    "coverage_status": "FULL_CHAPTER_COVERAGE", "review_batch_count": len(batches),
                    "evidence_task_ids": evidence_task_ids, "reviewer_id": reviewer_id,
                    "translation_owner_id": translation_owner_id, "review_model": review_model,
                    "target_digest": full_target_digest, "issues_found": 0, "fixes_applied": 0,
                    "unresolved_blocking_issues": 0, "latest_round_status": "PASS", "allow_next_chapter": True,
                }
                record = _append_round(control, rounds, record)
                record.update(latest_round_status="PASS", allow_next_chapter=True, unresolved_blocking_issues=0)
                write_json(control, {"rounds": rounds, "latest_round_status": "PASS"})
                for unit in translated:
                    unit.qa_status = "passed"
                    unit.last_qa_target_hash = target_hashes[unit.id]
                    unit.last_error = None
                _save_document(project, document)
                break

            record = {
                "round": len(rounds) + 1, "scope": "FULL_CHAPTER",
                "coverage_status": "FULL_CHAPTER_COVERAGE", "review_batch_count": len(batches),
                "evidence_task_ids": evidence_task_ids, "reviewer_id": reviewer_id,
                "translation_owner_id": translation_owner_id, "review_model": review_model,
                "target_digest": full_target_digest, "issues_found": len(issues),
                "fixes_applied": 0, "unresolved_blocking_issues": len(issues),
                "latest_round_status": "FIXED_RECHECK_REQUIRED", "allow_next_chapter": False,
                "issues": issues,
            }
            record = _append_round(control, rounds, record)
            if record.get("fixes_completed") or record.get("fixes_applied", 0):
                raise RuntimeError("H3_FIX_NO_TARGET_CHANGE: completed fixes require a changed target before recheck")
            if translation_backend == 1:
                if translation_executor is None:
                    raise RuntimeError("AGENT_FIX_BACKEND_UNAVAILABLE: translation owner is unavailable")
                document, applied = _agent_review_fixes(
                    project, document, section.section_id, issues, active_fix_capabilities, language, glossary,
                    translation_executor, translation_owner_id, translation_model, record, rounds,
                    resume_task_id=resume_fix_task_id,
                )
                resume_fix_task_id = None
            else:
                issue_ids = {issue["unit_id"] for issue in issues}
                selected = [unit for unit in translated if unit.id in issue_ids]
                fixes = _translate_fixes(selected, provider, language, glossary, issues)
                applied = 0
                for unit in selected:
                    applied += fixes[unit.id] != unit.target_text
                    unit.target_text = fixes[unit.id]
                    unit.qa_status = "pending"
                    unit.last_qa_target_hash = None
                _save_document(project, document)
            record["fixes_applied"] = applied
            record["fixes_completed"] = True
            record["target_digest_after_fixes"] = review_target_digest([
                {"unit_id": unit.id, "target_text": unit.target_text or ""}
                for unit in document.units if unit.section_id == section.section_id and unit.translatable
            ])
            write_json(control, {"rounds": rounds, "latest_round_status": record["latest_round_status"]})
            document = Document.from_dict(read_json(project / "work" / "document.json"))
            translated = [unit for unit in document.units if unit.section_id == section.section_id and unit.translatable]
        else:
            for unit in translated:
                unit.qa_status = "failed"
            _save_document(project, document)
            raise RuntimeError(f"Chapter {section.section_id} still needs a zero-issue full recheck; resume to continue")
    return document


def _consistency_term_hashes(translated: list, glossary: list[dict]) -> tuple[str, dict[str, str]]:
    per_term: dict[str, str] = {}
    plain = [(unit, strip_inline_markers(unit.source_text), strip_inline_markers(unit.target_text or ""))
             for unit in translated]
    for term in glossary:
        pattern = term_source_pattern(term["source"])
        preferred = term.get("preferred_translation", "")
        forbidden = [value for value in term.get("forbidden_translations", "").split("|") if value]
        matched = []
        for unit, plain_source, plain_target in plain:
            if (
                pattern.search(plain_source)
                or (preferred and preferred in plain_target)
                or any(bad in plain_target for bad in forbidden)
            ):
                matched.append(unit)
        per_term[term["source"].casefold()] = content_hash(json.dumps(
            [(unit.id, unit.section_id, unit.source_hash, unit.target_text) for unit in matched],
            ensure_ascii=False))
    scope_hash = content_hash(json.dumps(sorted(per_term.items()), ensure_ascii=False))
    return scope_hash, per_term


def _consistency_candidates(project: Path, translated: list, glossary: list[dict]) -> tuple[list, list]:
    issues = consistency_issues(translated, glossary)
    occurrences = []
    candidates = []
    for term in glossary:
        pattern = term_source_pattern(term["source"])
        term_occurrences = []
        target_forms = set()
        for unit in translated:
            plain_source = strip_inline_markers(unit.source_text)
            found = list(pattern.finditer(plain_source))
            if not found:
                continue
            target = unit.target_text or ""
            plain_target = strip_inline_markers(target)
            expected = term["preferred_translation"]
            variants = [value for value in [expected, *term.get("forbidden_translations", "").split("|")] if value and value in plain_target]
            if not variants:
                variants = ["<preferred translation missing>"]
            target_forms.update(variants)
            term_occurrences.append({"unit_id": unit.id, "section_id": unit.section_id, "count": len(found),
                                     "source_text": unit.source_text, "target_text": target})
        if not term_occurrences:
            continue
        row = {"term": term["source"], "preferred_translation": term["preferred_translation"],
               "source_occurrences": term_occurrences, "target_variants": sorted(target_forms),
               "section_ids": sorted({item["section_id"] for item in term_occurrences}),
               "unit_ids": [item["unit_id"] for item in term_occurrences]}
        occurrences.append(row)
        if sum(item["count"] for item in term_occurrences) > 1:
            candidates.append(row)
    write_json(project / "qa/consistency/occurrences.json", {"terms": occurrences})
    write_json(project / "qa/consistency/candidates.json", {
        "candidates": [{key: row[key] for key in
                        ("term", "preferred_translation", "target_variants", "section_ids", "unit_ids")}
                       for row in candidates], "deterministic_issues": issues,
    })
    return issues, candidates


def run_book_consistency(project: Path, document: Document, provider: TranslationProvider, language: dict, glossary: list[dict[str, str]]) -> None:
    report_path = project / "qa" / "book-consistency.json"
    translated = [unit for unit in document.units if unit.translatable and unit.target_text is not None]
    translated_by_id = {unit.id: unit for unit in translated}
    current_hash = _target_hash(translated)
    glossary_hash = content_hash(json.dumps(glossary, ensure_ascii=False, sort_keys=True))
    previous = read_json(report_path) if report_path.exists() else {}
    rounds = previous.get("rounds", [])
    review_config = {"review_model": provider.capabilities.model, "rubric": language["consistency_rubric"]}
    for _ in range(REVIEWS_PER_INVOCATION):
        issues, candidates = _consistency_candidates(project, translated, glossary)
        if (previous.get("status") == "PASS" and previous.get("target_hash") == current_hash
                and previous.get("glossary_hash") == glossary_hash
                and previous.get("review_config") == review_config):
            return
        for candidate in candidates:
            candidate_units = [translated_by_id[unit_id] for unit_id in candidate["unit_ids"]]
            context = json.dumps({
                "candidate_term": candidate["term"],
                "preferred_translation": candidate["preferred_translation"],
                "target_variants": candidate["target_variants"],
                "occurrence_count": sum(item["count"] for item in candidate["source_occurrences"]),
            }, ensure_ascii=False)
            candidate_issues, _ = _review_issues(candidate_units, provider, language, context, language["consistency_rubric"])
            issues.extend(candidate_issues)
        current_round = len(rounds) + 1
        if not issues:
            rounds.append({"round": current_round, "issues_found": 0, "fixes_applied": 0, "status": "PASS"})
            write_json(report_path, {"status": "PASS", "target_hash": _target_hash(translated), "glossary_hash": glossary_hash,
                                     "review_config": review_config, "rounds": rounds})
            return
        ids = {issue["unit_id"] for issue in issues if issue.get("unit_id")}
        known_ids = set(translated_by_id)
        if ids - known_ids:
            raise ValueError("Book consistency review returned an unknown translation-unit id")
        selected_ids = ids or {unit_id for candidate in candidates for unit_id in candidate["unit_ids"]}
        selected = [unit for unit in translated if unit.id in selected_ids]
        if not selected:
            raise ValueError("Consistency findings must identify candidate units")
        fixes = _translate_fixes(selected, provider, language, glossary, issues)
        applied = 0
        affected_sections = set()
        for unit in selected:
            applied += fixes[unit.id] != unit.target_text
            unit.target_text = fixes[unit.id]
            unit.qa_status = "pending"
            unit.last_qa_target_hash = None
            affected_sections.add(unit.section_id)
        rounds.append({"round": current_round, "issues_found": len(issues), "fixes_applied": applied, "status": "FIXED_RECHECK_REQUIRED", "issues": issues})
        write_json(report_path, {"status": "RECHECK_REQUIRED", "target_hash": _target_hash(translated), "glossary_hash": glossary_hash, "rounds": rounds})
        _save_document(project, document)
        run_chapter_qa(project, document, provider, language, glossary, affected_sections)
        translated = [unit for unit in document.units if unit.translatable and unit.target_text is not None]
        translated_by_id = {unit.id: unit for unit in translated}
    write_json(report_path, {"status": "FAILED", "target_hash": _target_hash(translated), "glossary_hash": glossary_hash, "rounds": rounds})
    raise RuntimeError("Book-level consistency QA needs another correction and review round")


BOOK_CONSISTENCY_RESULT_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["schema_version", "task_id", "reviewer_id", "target_hash", "glossary_hash", "issues", "summary"],
    "properties": {
        "schema_version": {"const": 1}, "task_id": {"type": "string", "format": "uuid"},
        "reviewer_id": {"type": "string"}, "target_hash": {"type": "string"},
        "glossary_hash": {"type": "string"}, "issues": SCHEMAS["ReviewEvidence"]["properties"]["issues"],
        "summary": {"type": "string"},
    },
}


def consistency_snapshot(project: Path, document=None):
    if document is None:
        document = Document.from_dict(read_json(project / "work/document.json"))
    translated = [unit for unit in document.units if unit.translatable and unit.target_text is not None]
    glossary = load_glossary(project / "glossary/terms.csv")
    return (_target_hash(translated), content_hash(json.dumps(glossary, ensure_ascii=False, sort_keys=True)),
            {unit.id: unit for unit in translated})


def validate_book_consistency_task_current(project: Path, task: dict, *, snapshot=None) -> None:
    target_hash, glossary_hash, by_id = snapshot or consistency_snapshot(project)
    if target_hash != task["target_hash"] or glossary_hash != task["glossary_hash"]:
        raise PatchConflict("STALE_BOOK_CONSISTENCY: targets or approved glossary changed")
    if any(row["unit_id"] not in by_id or by_id[row["unit_id"]].source_hash != row["source_hash"]
           for row in task["source_units"]):
        raise PatchConflict("STALE_BOOK_CONSISTENCY: source units changed")


def validate_book_consistency_result(project: Path, result: dict, task: dict, *, snapshot=None) -> None:
    if not isinstance(result, dict) or set(result) != set(BOOK_CONSISTENCY_RESULT_SCHEMA["required"]):
        raise ValueError("Book consistency result contains missing or unknown fields")
    if type(result["schema_version"]) is not int or result["schema_version"] != 1:
        raise ValueError("Unsupported book consistency result schema")
    for key in ("task_id", "reviewer_id", "target_hash", "glossary_hash"):
        if result[key] != task[key]:
            raise ValueError(f"Book consistency result {key} does not match task")
    if not isinstance(result["issues"], list) or not isinstance(result["summary"], str):
        raise ValueError("Book consistency issues/summary have invalid types")
    properties = SCHEMAS["ReviewEvidence"]["properties"]["issues"]["items"]["properties"]
    unit_ids = {row["unit_id"] for row in task["source_units"]}
    for issue in result["issues"]:
        if not isinstance(issue, dict) or set(issue) != set(properties):
            raise ValueError("Book consistency issue contains missing or unknown fields")
        if not isinstance(issue["unit_id"], str) or issue["unit_id"] not in unit_ids:
            raise ValueError("Book consistency issue refers to an unknown or unassigned unit")
        if issue["category"] not in properties["category"]["enum"] or issue["severity"] not in properties["severity"]["enum"]:
            raise ValueError("Book consistency issue category/severity is invalid")
        if not isinstance(issue["description"], str) or not issue["description"].strip() or not isinstance(issue["suggested_fix"], str):
            raise ValueError("Book consistency issue description/suggested_fix is invalid")
    validate_book_consistency_task_current(project, task, snapshot=snapshot)


def validate_book_consistency_fix_current(project: Path, task: dict) -> None:
    document = Document.from_dict(read_json(project / "work/document.json"))
    context = task["context_capsule"]["batch"]
    glossary = load_glossary(project / "glossary/terms.csv")
    expected_targets = {context["book_target_hash"]}
    archive = project / "work/patches/translation" / f"{task['task_id']}.json"
    if archive.exists():
        record = read_json(archive)
        expected_targets = {record["after_target_hash"]}
        if record["application_status"] == "pending":
            expected_targets.add(record["before_target_hash"])
    if (_target_hash([unit for unit in document.units if unit.translatable and unit.target_text is not None])
            not in expected_targets
            or content_hash(json.dumps(glossary, ensure_ascii=False, sort_keys=True)) != context["glossary_hash"]):
        raise PatchConflict("STALE_BOOK_CONSISTENCY_FIX: targets or approved glossary changed")


def _review_fingerprint(task, result):
    return content_hash(json.dumps([task, result], sort_keys=True, ensure_ascii=False))


def _verified_pair(project, key, fingerprint):
    try:
        if str(uuid.UUID(key)) != key:
            return None
        task = read_json(project / "work/tasks/consistency" / f"{key}.json")
        result = read_json(project / "qa/consistency/evidence" / f"{key}.json")
        if (_review_fingerprint(task, result) == fingerprint
                and task["task_id"] == result["task_id"] == key and result["issues"] == []):
            return task
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        pass
    return None


def _clean_reviews(project, report, config, glossary_hash, hashes):
    """Only reuse a complete, validated term from the immediately preceding fix."""
    last = report.get("rounds", [])[-1] if report.get("rounds") else {}
    if (last.get("status") != "FIXED_RECHECK_REQUIRED" or report.get("actual_backend") != 1
            or report.get("review_config") != config or report.get("glossary_hash") != glossary_hash):
        return {}
    affected = {issue["unit_id"] for issue in last["issues"]}
    clean = {}
    for key, fingerprint in last.get("clean_evidence", {}).items():
        task = _verified_pair(project, key, fingerprint)
        if not task:
            continue
        ctx = task["context_capsule"]
        term = json.loads(ctx["batch"]["section_context"])["candidate_term"].casefold()
        if (term not in hashes or hashes[term] != last["per_term_hashes"].get(term)
                or any(row["unit_id"] in affected for row in task["source_units"])):
            continue
        clean.setdefault(term, []).append((task, fingerprint))
    return clean


def _matching_reviews(tasks, prior):
    # Compare every regenerated batch, including neighbors, schema and the entire term scope.
    # A local edit necessarily changed the global target hash and all new task UUIDs.
    if not prior or len(prior) != len(tasks):
        return {}
    matched = {}
    for new, (old, fingerprint) in zip(tasks, prior, strict=True):
        if new != {**old, "task_id": new["task_id"], "target_hash": new["target_hash"]}:
            return {}
        matched[old["task_id"]] = fingerprint
    return matched


def _check_reused(project, record):
    for key, fingerprint in record.get("reused_evidence", {}).items():
        if not _verified_pair(project, key, fingerprint):
            raise PatchConflict("STALE_BOOK_CONSISTENCY: reused evidence is missing or changed")


def run_book_consistency_agent(
    project: Path, document: Document, capabilities: ProviderCapabilities, language: dict,
    glossary: list[dict[str, str]], executor: ReviewExecutor, *, reviewer_id: str,
    translation_owner_id: str, review_model: str, translation_executor: ReviewExecutor,
    translation_model: str,
    fix_capabilities: ProviderCapabilities | None = None,
) -> Document:
    if reviewer_id == translation_owner_id:
        raise ValueError("Book consistency reviewer must differ from translation owner")
    if not isinstance(review_model, str) or not review_model.strip():
        raise ValueError("review_model must be a non-empty model name")
    if not isinstance(translation_model, str) or not translation_model.strip():
        raise ValueError("translation_model must be a non-empty model name")
    report_path = project / "qa/book-consistency.json"
    active_fix_capabilities = fix_capabilities if fix_capabilities is not None else capabilities
    budgets = provider_budgets(capabilities, language)
    review_budget = budgets["review_batch_target_tokens"]
    fix_budget = provider_budgets(active_fix_capabilities, language)["translation_batch_target_tokens"]
    translated = [unit for unit in document.units if unit.translatable and unit.target_text is not None]
    target_hash = _target_hash(translated)
    glossary_hash = content_hash(json.dumps(glossary, ensure_ascii=False, sort_keys=True))
    report = read_json(report_path) if report_path.exists() else {"rounds": []}
    review_config = {"reviewer_id": reviewer_id, "translation_owner_id": translation_owner_id,
                     "review_model": review_model, "rubric": language["consistency_rubric"]}
    if language.get("book_profile"):
        review_config["route"] = language["route_key"]
        review_config["source"] = content_hash(json.dumps(
            [(u.id, u.section_id, u.source_hash) for u in translated]))
    reuse = bool(language.get("book_profile") and language["book_profile"].reuse_clean_terms)
    if report.get("rounds") and report["rounds"][-1].get("status") == "PASS":
        _check_reused(project, report["rounds"][-1])
    if (report.get("status") == "PASS" and report.get("actual_backend") == 1
            and report["target_hash"] == target_hash and report["glossary_hash"] == glossary_hash
            and report.get("review_config") == review_config):
        return document
    active = report.get("active_round")
    if active is None:
        term_scope_hash, per_term_hashes = _consistency_term_hashes(translated, glossary)
    rounds_list = report.get("rounds", [])
    has_reusable_pass = (
        report.get("status") in {"PASS", "STALE"}
        and report.get("actual_backend") == 1
        and report.get("glossary_hash") == glossary_hash
        and report.get("review_config") == review_config
        and bool(rounds_list)
        and rounds_list[-1].get("status") == "PASS"
    )
    if (active is None and has_reusable_pass
            and report.get("term_scope_hash") == term_scope_hash
            and not consistency_issues(translated, glossary)):
        report["status"] = "PASS"
        report["target_hash"] = target_hash
        report.pop("stale_chapters", None)
        write_json(report_path, report)
        return document
    if active is None:
        issues, candidates = _consistency_candidates(project, translated, glossary)
        issue_unit_ids = {issue.get("unit_id") for issue in issues if issue.get("unit_id")}
        reusable_terms = report.get("passed_term_hashes", {}) if has_reusable_pass else {}
        clean = _clean_reviews(project, report, review_config, glossary_hash, per_term_hashes) if reuse else {}
        by_id = {unit.id: unit for unit in translated}
        active = {"round": len(report["rounds"]) + 1, "phase": "review", "task_ids": [],
                  "target_hash": target_hash, "glossary_hash": glossary_hash,
                  "term_scope_hash": term_scope_hash, "per_term_hashes": per_term_hashes,
                  "review_config": review_config,
                  "issues": issues, "fix_task_ids": [], "fixes_applied": 0}
        for candidate in candidates:
            term_key = candidate["term"].casefold()
            if (
                reusable_terms.get(term_key) == per_term_hashes.get(term_key)
                and not (issue_unit_ids & set(candidate["unit_ids"]))
            ):
                continue
            units = [by_id[unit_id] for unit_id in candidate["unit_ids"]]
            category = next(t.get("category") for t in glossary if t["source"] == candidate["term"])
            profile = language.get("book_profile")
            caps = capabilities
            if profile and profile.term_class(candidate["term"], category) == "difficult":
                caps = language["concept_caps"]
            context = json.dumps({"candidate_term": candidate["term"],
                                  **({"category": category} if profile else {}),
                                  "preferred_translation": candidate["preferred_translation"],
                                  "target_variants": candidate["target_variants"],
                                  "candidate_section_ids": candidate["section_ids"],
                                  "candidate_unit_count": len(candidate["unit_ids"]),
                                  "occurrence_count": sum(item["count"] for item in candidate["source_occurrences"])}, ensure_ascii=False)
            def task_for_batch(batch, batch_context, index, count):
                return {"schema_version": 1, "task_id": str(uuid.uuid4()), "task_type": "book_consistency",
                        "reviewer_id": reviewer_id, "translation_owner_id": translation_owner_id,
                        "target_hash": target_hash, "glossary_hash": glossary_hash,
                        "source_units": [{"unit_id": unit.id, "section_id": unit.section_id,
                                          "source_hash": unit.source_hash, "source_text": unit.source_text} for unit in batch],
                        "target_units": [{"unit_id": unit.id, "target_text": unit.target_text} for unit in batch],
                        "context_capsule": {"batch": json.loads(batch_context), "batch_index": index,
                                            "batch_count": count, "candidate_unit_count": len(candidate["unit_ids"]),
                                            "candidate_section_ids": candidate["section_ids"]},
                        "rubric": language["consistency_rubric"],
                        "required_result_schema": BOOK_CONSISTENCY_RESULT_SCHEMA}

            batches = fit_task_batches(
                units, provider_budgets(caps, language)["review_batch_target_tokens"],
                lambda group: review_batches(group, caps, language, context, language["consistency_rubric"]),
                lambda batch, batch_context: task_for_batch(batch, batch_context, len(units) - 1, len(units)),
            )
            fresh_tasks = [task_for_batch(batch, batch_context, index, len(batches))
                           for index, (batch, batch_context) in enumerate(batches)]
            matched = _matching_reviews(fresh_tasks, clean.get(term_key))
            if matched and not issue_unit_ids.intersection(candidate["unit_ids"]):
                active.setdefault("reused_evidence", {}).update(matched)
                continue
            for task in fresh_tasks:
                write_json(project / "work/tasks/consistency" / f"{task['task_id']}.json", task)
                active["task_ids"].append(task["task_id"])
        report.update(status="REVIEWING", target_hash=target_hash, glossary_hash=glossary_hash,
                      active_round=active, requested_backend=1, actual_backend=1, review_config=review_config)
        write_json(report_path, report)
    _check_reused(project, active)
    if active["review_config"] != review_config:
        raise PatchConflict("BOOK_CONSISTENCY_CONFIG_CHANGED: resume with the pending review configuration")
    if active["glossary_hash"] != glossary_hash:
        raise PatchConflict("STALE_BOOK_CONSISTENCY: approved glossary changed")
    if active["phase"] == "review":
        if active["target_hash"] != target_hash:
            raise PatchConflict("STALE_BOOK_CONSISTENCY: targets changed during review")
        issues = list(active["issues"])
        if getattr(executor, "parallel_review", False) and hasattr(executor, "execute_many"):
            task_entries = [
                (read_json(project / "work/tasks/consistency" / f"{task_id}.json"),
                 project / "qa/consistency/evidence" / f"{task_id}.json")
                for task_id in active["task_ids"]
            ]
            pending_consistency = []
            results_by_id = {}
            for task, evidence_path in task_entries:
                if evidence_path.exists():
                    results_by_id[task["task_id"]] = read_json(evidence_path)
                else:
                    caps = capabilities
                    if language.get("book_profile") and language["book_profile"].task_class(task) == "difficult":
                        caps = language["concept_caps"]
                    ensure_task_budget(task, provider_budgets(caps, language)["review_batch_target_tokens"])
                    pending_consistency.append(task)
            if pending_consistency:
                for task, result in zip(pending_consistency, executor.execute_many(pending_consistency, model=review_model), strict=True):
                    results_by_id[task["task_id"]] = result
            snapshot = consistency_snapshot(project)
            for task, evidence_path in task_entries:
                result = results_by_id[task["task_id"]]
                validate_book_consistency_result(project, result, task, snapshot=snapshot)
                if reuse and not result["issues"]:
                    active.setdefault("clean_evidence", {})[task["task_id"]] = _review_fingerprint(task, result)
                if not evidence_path.exists():
                    write_json(evidence_path, result)
                issues.extend(result["issues"])
        else:
            for task_id in active["task_ids"]:
                task = read_json(project / "work/tasks/consistency" / f"{task_id}.json")
                evidence_path = project / "qa/consistency/evidence" / f"{task_id}.json"
                if not evidence_path.exists():
                    ensure_task_budget(task, review_budget)
                result = read_json(evidence_path) if evidence_path.exists() else executor.execute(task, model=review_model)
                validate_book_consistency_result(project, result, task)
                if not evidence_path.exists():
                    write_json(evidence_path, result)
                issues.extend(result["issues"])
        if not issues:
            report["rounds"].append({"round": active["round"], "issues_found": 0, "fixes_applied": 0,
                                     "status": "PASS", "evidence_task_ids": active["task_ids"],
                                     "reused_evidence": active.get("reused_evidence", {}),
                                     "reviewer_id": reviewer_id, "review_model": review_model})
            report.pop("active_round")
            report.update(
                status="PASS", target_hash=target_hash, glossary_hash=glossary_hash,
                term_scope_hash=active.get("term_scope_hash"),
                passed_term_hashes=active.get("per_term_hashes", {}),
            )
            write_json(report_path, report)
            return document
        active.update(phase="fix", issues=issues, fix_batches=[], fix_index=0, pending_fix_task_id=None)
        selected_ids = {issue["unit_id"] for issue in issues}
        for section in document.sections:
            units = [unit for unit in translated if unit.section_id == section.section_id and unit.id in selected_ids]
            context = json.dumps({"purpose": "fix book consistency findings"}, ensure_ascii=False)
            def fix_context(batch, batch_context):
                batch_ids = {unit.id for unit in batch}
                return repair_context(document, batch, {"consistency_issues": [issue for issue in issues if issue["unit_id"] in batch_ids],
                        "consistency_round": active["round"], "translation_batch": json.loads(batch_context),
                        "book_target_hash": target_hash, "glossary_hash": glossary_hash}, language)

            batches = fit_task_batches(
                units, fix_budget,
                lambda group: [(batch, batch_context) for batch, batch_context, _ in
                               translation_batches(group, active_fix_capabilities, language, context, glossary)],
                lambda batch, batch_context: build_translation_task(
                    project, document, section.section_id,
                    language.get("assignments", {}).get(section.section_id, (translation_owner_id,))[0],
                    unit_ids=[unit.id for unit in batch], batch_context=fix_context(batch, batch_context),
                ),
                output_budget=translation_output_budget(active_fix_capabilities, language),
            )
            for batch, batch_context in batches:
                active["fix_batches"].append({"chapter_id": section.section_id,
                                              "unit_ids": [unit.id for unit in batch],
                                              "translation_batch": json.loads(batch_context)})
        report["status"] = "FIXING"
        write_json(report_path, report)
    while active["fix_index"] < len(active["fix_batches"]):
        batch = active["fix_batches"][active["fix_index"]]
        if active["pending_fix_task_id"] is None:
            task_path = create_translation_task(
                project, batch["chapter_id"],
                language.get("assignments", {}).get(batch["chapter_id"], (translation_owner_id,))[0],
                unit_ids=batch["unit_ids"],
                batch_context=repair_context(document, [u for u in document.units if u.id in batch["unit_ids"]],
                               {"consistency_issues": [issue for issue in active["issues"] if issue["unit_id"] in batch["unit_ids"]],
                               "consistency_round": active["round"], "translation_batch": batch["translation_batch"],
                               "book_target_hash": _target_hash([unit for unit in document.units if unit.translatable and unit.target_text is not None]),
                               "glossary_hash": glossary_hash}, language),
            )
            active["pending_fix_task_id"] = task_path.stem
            active["fix_task_ids"].append(task_path.stem)
            write_json(report_path, report)
        task = load_translation_task(project, active["pending_fix_task_id"])
        archive = project / "work/patches/translation" / f"{task['task_id']}.json"
        validate_book_consistency_fix_current(project, task)
        if not archive.exists():
            ensure_task_budget(task, fix_budget)
            patch = translation_executor.execute(task, model=translation_model)
            validate_translation_patch(project, patch)
            before = {unit.id: unit.target_text for unit in document.units if unit.id in batch["unit_ids"]}
            targets = {row["unit_id"]: row["target_text"] for row in patch["translations"]}
            changed = sum(targets[unit_id] != text for unit_id, text in before.items())
            translated = [unit for unit in document.units if unit.translatable and unit.target_text is not None]
            # Persist the existing patch archive before canonical writes, with exact replay states.
            write_json(archive, {"task_id": task["task_id"], "patch_id": patch["patch_id"],
                                 "chapter_id": task["chapter_id"], "owner_id": task["owner_id"],
                                 "requested_backend": 1, "actual_backend": 1, "model": translation_model,
                                 "patch": patch, "consistency_round": active["round"],
                                 "fixes_applied": changed, "application_status": "pending",
                                 "before_target_hash": _target_hash(translated),
                                 "after_target_hash": _target_hash([
                                     replace(unit, target_text=targets.get(unit.id, unit.target_text))
                                     for unit in translated
                                 ])})
        record = read_json(archive)
        if record["application_status"] == "pending":
            current_hash = _target_hash([unit for unit in document.units if unit.translatable and unit.target_text is not None])
            if current_hash == record["before_target_hash"]:
                document = apply_translation_patch(project, record["patch"])
            record["application_status"] = "applied"
            write_json(archive, record)
        active["fixes_applied"] += record["fixes_applied"]
        active["fix_index"] += 1
        active["pending_fix_task_id"] = None
        report["status"] = "FIXING"
        write_json(report_path, report)
    if not active["fixes_applied"]:
        raise RuntimeError("BOOK_CONSISTENCY_FIX_NO_TARGET_CHANGE: findings require a changed target before recheck")
    report["rounds"].append({"round": active["round"], "issues_found": len(active["issues"]),
                             "fixes_applied": active["fixes_applied"], "status": "FIXED_RECHECK_REQUIRED",
                             **({"clean_evidence": active.get("clean_evidence", {}),
                                 "per_term_hashes": active["per_term_hashes"],
                                 "reused_evidence": active.get("reused_evidence", {})} if reuse else {}),
                             "issues": active["issues"], "evidence_task_ids": active["task_ids"],
                             "fix_task_ids": active["fix_task_ids"], "reviewer_id": reviewer_id,
                             "review_model": review_model})
    report.pop("active_round")
    report.update(status="RECHECK_REQUIRED", target_hash=_target_hash(
        [unit for unit in document.units if unit.translatable and unit.target_text is not None]))
    write_json(report_path, report)
    return document


def validate_qa(project: Path, document: Document) -> None:
    failed = [unit.id for unit in document.units if unit.translatable and (
        unit.translation_status != "translated" or unit.qa_status != "passed" or not unit.target_text
        or unit.last_qa_target_hash != content_hash(unit.target_text)
    )]
    if failed:
        raise ValueError(f"Translation or chapter QA is incomplete for {len(failed)} units")
    report_path = project / "qa" / "book-consistency.json"
    if not report_path.exists():
        raise ValueError("Book-level consistency QA has not passed")
    report = read_json(report_path)
    if report.get("status") != "PASS":
        raise ValueError("Book-level consistency QA has not passed")
    if report.get("rounds"):
        _check_reused(project, report["rounds"][-1])
    translated = [unit for unit in document.units if unit.translatable and unit.target_text is not None]
    if report.get("target_hash") != _target_hash(translated):
        raise ValueError("Book-level consistency QA is stale for the current targets")
    glossary = load_glossary(project / "glossary/terms.csv")
    if report.get("glossary_hash") != content_hash(json.dumps(glossary, ensure_ascii=False, sort_keys=True)):
        raise ValueError("Book-level consistency QA is stale for the current approved glossary")
