"""Lossless host projections and exact, non-fuzzy repair edits."""
from copy import deepcopy
import uuid

from .batching import task_input_tokens
from .execution import _protected_tokens


def compact_task(task):
    """Project a persisted task for the worker. Never modify the archived contract."""
    task = deepcopy(task)
    kind = task["task_type"]
    if kind == "translation":
        task.pop("unit_ids")
        task.pop("required_unit_ids")
        for unit in task["units"]:
            for key in ("source_hash", "structure_hash", "source_parent_id", "chapter_id", "ordinal"):
                unit.pop(key)
            for mark in unit["metadata"].get("marks", []):
                mark.pop("relative_path", None)
        contract = task["output_contract"]
        contract.update(schema="CompactTranslation", translation_fields=["unit_id", "target_text"],
                        result_fields=["task_id", "translations"])
        if (task["context_capsule"].get("batch") or {}).get("current_targets"):
            contract["edit_option"] = (
                "Instead of target_text you may return edits: [[old, new], ...] for a unit. "
                "Each old fragment must be unique and spans must be disjoint in the supplied "
                "current target. Use full target_text for ambiguous or extensive changes.")
    elif kind == "terminology":
        task.pop("candidate_snapshots")
    elif kind in {"chapter_review", "book_consistency"}:
        for unit, target in zip(task["source_units"], task.pop("target_units"), strict=True):
            if unit["unit_id"] != target["unit_id"]:
                raise ValueError("Mismatched bilingual pair")
            unit.pop("source_hash")
            unit["target_text"] = target["target_text"]
    elif kind == "spotcheck":
        task.pop("source_hashes")
        task.pop("target_hashes")
    return task


def share_consistency_texts(tasks):
    """Share identical pairs while retaining each term's scope, order and result schema."""
    pairs = {}
    for task in tasks:
        for row in task.pop("source_units"):
            if pairs.setdefault(row["unit_id"], row) != row:
                raise ValueError("Inconsistent source or target snapshots")
            task.setdefault("unit_ids", []).append(row["unit_id"])
    return {"pairs": list(pairs.values()), "tasks": tasks,
            "instruction": "Return separate evidence for each task using every assigned unit ID in order."}


def consistency_groups(tasks, limits, *, compact=False):
    """Greedily share overlapping bilingual pairs without merging any evidence."""
    projected = {t["task_id"]: compact_task(t) for t in tasks}
    ids = {k: {row["unit_id"] for row in t["source_units"]} for k, t in projected.items()}
    costs = {k: task_input_tokens(t) for k, t in projected.items()}
    remaining = dict.fromkeys(sorted(ids, key=costs.get, reverse=True))
    while remaining:
        key = next(iter(remaining))
        del remaining[key]
        group = [key]
        covered = set(ids[key])
        size = costs[key]
        for candidate in sorted(remaining, key=lambda k: len(covered & ids[k]), reverse=True):
            overlap = covered & ids[candidate]
            if not compact and not overlap:
                continue
            keys = [*group, candidate]
            if sum(160 + 120 * len(ids[k]) for k in keys) > limits["max_output_tokens"]:
                continue
            shared = share_consistency_texts([dict(projected[k]) for k in keys])
            tokens = task_input_tokens(shared)
            if tokens > limits["review_batch_target_tokens"]:
                continue
            # A compact packet also shares the rubric and evidence schema across
            # short, disjoint terms. Never discard an assigned pair to make it fit.
            if tokens < size + costs[candidate] or (compact and not overlap):
                group = keys
                size = tokens
                covered.update(ids[candidate])
                del remaining[candidate]
        yield group


def _edited(original, edits):
    if not isinstance(original, str) or not isinstance(edits, list) or not edits:
        raise ValueError("Missing current target or edits")
    spans = []
    for edit in edits:
        if not isinstance(edit, list) or len(edit) != 2 or not all(isinstance(s, str) for s in edit):
            raise ValueError("Invalid edit pair")
        old, new = edit
        start = original.find(old)
        if not old or start < 0 or start != original.rfind(old) or old == new:
            raise ValueError("Edit requires one unique changed fragment")
        spans.append((start, start + len(old), new))
    boundary = len(original)
    target = original
    for start, end, new in sorted(spans, reverse=True):
        if end > boundary:
            raise ValueError("Overlapping edits")
        target = target[:start] + new + target[end:]
        boundary = start
    return target


def expand_translation(item, result, *, ordered=False):
    task = item["task"]
    if (task["task_type"] != "translation" or set(result) != {"task_id", "translations"}
            or task["task_id"] != result["task_id"] or not isinstance(result["translations"], list)):
        raise ValueError("Invalid compact translation")
    targets = (task["context_capsule"].get("batch") or {}).get("current_targets", {})
    hashes = {unit["id"]: unit["source_hash"] for unit in task["units"]}
    if ordered:
        expected = {unit["id"]: unit["protected_tokens"] for unit in task["units"]}
    rows = []
    for row in result["translations"]:
        if not isinstance(row, dict) or row.get("unit_id") not in hashes:
            raise ValueError("Invalid compact unit")
        key = row["unit_id"]
        if set(row) == {"unit_id", "edits"}:
            text = _edited(targets.get(key), row["edits"])
        elif set(row) == {"unit_id", "target_text"}:
            text = row["target_text"]
        else:
            raise ValueError("Expected text or edits")
        # Proper names may move with the target syntax. The canonical validator
        # independently checks multiplicity and rendering for every placeholder.
        if ordered and (not isinstance(text, str)
                        or [s for s in _protected_tokens(text) if s.startswith("⟦")]
                        != [s for s in expected[key] if s.startswith("⟦")]):
            raise ValueError("Missing or reordered protected tokens")
        rows.append(dict(unit_id=key, source_hash=hashes[key], target_text=text))
    # Deterministic identity for idempotent retries of this single-use task.
    patch = {key: task[key] for key in ("schema_version", "task_id", "task_type", "chapter_id",
                                      "owner_id", "base_chapter_digest", "base_document_revision")}
    patch.update(patch_id=str(uuid.uuid5(uuid.UUID(task["task_id"]), "compact-translation")),
                 model=item["model"], reasoning_effort=item["reasoning_effort"], translations=rows)
    return patch
