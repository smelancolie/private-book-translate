from __future__ import annotations

from dataclasses import replace
import json
import math
import re
import uuid
from typing import Callable

from .model import Document, TranslationUnit, content_hash
from .providers import ProviderCapabilities


_FORMAT_MARKER = re.compile(r"⟦(/?)([PK])(\d+)⟧")
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?。！？])(?=\s+)")
_REQUEST_OVERHEAD_TOKENS = 16


def estimate_tokens(value: str) -> int:
    return math.ceil(len(value.encode("utf-8")) / 3)


def provider_budgets(capabilities: ProviderCapabilities, language: dict[str, object]) -> dict[str, int]:
    if not isinstance(capabilities, ProviderCapabilities):
        raise TypeError("Expected ProviderCapabilities")
    configured = language["provider_limits"]
    max_output = min(int(configured["max_output_tokens"]), capabilities.max_output_tokens)
    max_input = min(int(configured["max_input_tokens"]), capabilities.max_context_tokens - max_output)
    if max_input < 1 or max_output < 1:
        raise ValueError("Provider token capabilities leave no usable input or output budget")
    translation = min(int(configured["translation_batch_target_tokens"]), max_input)
    review = min(int(configured["review_batch_target_tokens"]), max_input)
    return {"max_input_tokens": max_input, "max_output_tokens": max_output,
            "translation_batch_target_tokens": translation, "review_batch_target_tokens": review}


def task_input_tokens(task: dict) -> int:
    return estimate_tokens(json.dumps(task, ensure_ascii=False)) + _REQUEST_OVERHEAD_TOKENS


def ensure_task_budget(task: dict, budget: int) -> None:
    tokens = task_input_tokens(task)
    if tokens > budget:
        raise ValueError(f"Host {task['task_type']} task {task['task_id']} exceeds the configured input budget ({tokens} > {budget})")


def fit_task_batches(units: list[TranslationUnit], budget: int,
                     pack: Callable, build_task: Callable, *, output_budget=None,
                     consolidate=False, review_output_budget=None) -> list[tuple[list[TranslationUnit], str]]:
    """Fit the complete native task, keeping the existing bounded context packing."""
    def fits(batch, context):
        task = build_task(batch, context)
        # Reserve a full replacement even when compact edits are available.
        output = 220 + sum(60 + max(estimate_tokens(u.source_text), estimate_tokens(u.target_text or ""))
                           for u in batch) if output_budget is not None else 0
        if len(batch) == 1:
            ensure_task_budget(task, budget)
            if output_budget is not None and output > output_budget:
                raise ValueError(f"Single unit exceeds estimated output budget ({output} > {output_budget})")
            return True
        return task_input_tokens(task) <= budget and (output_budget is None or output <= output_budget)

    fitted = []
    for batch, context in pack(units):
        if fits(batch, context):
            fitted.append((batch, context))
        else:
            middle = len(batch) // 2
            fitted.extend(fit_task_batches(batch[:middle], budget, pack, build_task, output_budget=output_budget))
            fitted.extend(fit_task_batches(batch[middle:], budget, pack, build_task, output_budget=output_budget))
    if not consolidate or len(fitted) < 2:
        return fitted
    # Recursive bisection leaves small fragments at different split boundaries.
    # Only join intact, contiguous batches after rebuilding the full native task.
    merged = [fitted[0]]
    for batch, context in fitted[1:]:
        joined = merged[-1][0] + batch
        # Leave space for a finding per unit plus the coverage list and summary.
        # The estimate limits merging only. Never truncate a review to this count.
        if review_output_budget is not None and 220 + 160 * len(joined) > review_output_budget:
            merged.append((batch, context))
            continue
        candidate = pack(joined)
        if len(candidate) == 1 and candidate[0][0] == joined and fits(*candidate[0]):
            merged[-1] = candidate[0]
        else:
            merged.append((batch, context))
    return merged


def translation_output_budget(capabilities, language):
    if language.get("book_profile"):
        return provider_budgets(capabilities, language)["max_output_tokens"]
    return None


def draft_batch(chapter, pending, budget, output, build, instruction):
    """Fit the longest contiguous prefix of the pending queue for one host call.

    Check the full native envelope, even when the worker only sees compact rows.
    Keep real chapter neighbors across resumed calls and bisection boundaries.
    """
    start = chapter.index(pending[0])
    stop = start
    reserve = 220
    for unit in pending:
        if stop >= len(chapter) or chapter[stop].id != unit.id:
            break
        reserve += 60 + estimate_tokens(unit.source_text)
        if reserve > output:
            break
        stop += 1
    if stop == start:
        raise ValueError("Single unit exceeds estimated output budget")
    low, high = 1, stop - start
    size = high
    best = None
    while low <= high:
        rows = pending[:size]
        context = json.loads(_neighbor_context(chapter, start, start + size, instruction))
        context["reading_draft"] = True
        # New tasks leave render-only offsets on the document. Older pending
        # tasks lack this flag and must still reproduce their exact snapshots.
        context["host_mark_paths"] = True
        encoded = json.dumps(context, ensure_ascii=False)
        task = build(rows, encoded)
        if task_input_tokens(task) <= budget:
            best = (rows, encoded)
            low = size + 1
        else:
            if size == 1:
                ensure_task_budget(task, budget)
            high = size - 1
        size = (low + high) // 2
    return best


def repair_context(document, batch, context, language, previous=()):
    if not language.get("book_profile"):
        return context
    ids = {u.id for u in batch}
    chapter = [u for u in document.units if u.section_id == batch[0].section_id and u.translatable]
    neighbors = {}
    for i, unit in enumerate(chapter):
        if unit.id in ids:
            neighbors[unit.id] = json.loads(_neighbor_context(chapter, i, i + 1, ""))["neighbors"]
    return {**context, "translation_batch": {**context["translation_batch"], "neighbors": []},
            "current_targets": {u.id: u.target_text for u in batch},
            "adjacent": neighbors,
            "previous_issues": [issue for issue in previous if issue["unit_id"] in ids],
            "repair_rules": language["repair_rules"]}


def _markers_balanced_before(text: str, position: int) -> bool:
    stack = []
    for match in _FORMAT_MARKER.finditer(text, 0, position):
        closing, kind, ident = match.groups()
        if kind != "P":
            continue
        if closing:
            if not stack or stack[-1] != ident:
                return False
            stack.pop()
        else:
            stack.append(ident)
    return not stack


def _sentence_chunks(text: str) -> list[str]:
    cuts = [match.start() for match in _SENTENCE_BOUNDARY.finditer(text)
            if text[match.start():].strip() and _markers_balanced_before(text, match.start())]
    if not cuts:
        return [text]
    chunks = []
    start = 0
    for cut in cuts:
        if text[start:cut].strip():
            chunks.append(text[start:cut])
            start = cut
    if text[start:].strip():
        chunks.append(text[start:])
    return chunks or [text]


def _group_sentences(text: str, max_tokens: int) -> list[str]:
    sentences = _sentence_chunks(text)
    groups = []
    current = ""
    for sentence in sentences:
        if estimate_tokens(sentence) > max_tokens:
            raise ValueError("A source sentence exceeds the provider budget and cannot be split safely")
        if current and estimate_tokens(current + sentence) > max_tokens:
            groups.append(current)
            current = ""
        current += sentence
    if current:
        groups.append(current)
    return groups


def split_oversized_units(document: Document, max_tokens: int) -> None:
    units = []
    for unit in document.units:
        if not unit.translatable or estimate_tokens(unit.source_text) <= max_tokens:
            units.append(unit)
            continue
        groups = _group_sentences(unit.source_text, max_tokens)
        if len(groups) == 1:
            raise ValueError(f"Translation unit {unit.id} exceeds the provider budget without a safe sentence boundary")
        for index, source_text in enumerate(groups):
            metadata = {**unit.metadata, "_split_index": index, "_split_count": len(groups)}
            units.append(replace(
                unit, id=str(uuid.uuid4()), source_parent_id=unit.source_parent_id,
                source_text=source_text, source_hash=content_hash(source_text), metadata=metadata,
                target_text=None, translation_status="pending", qa_status="pending",
                last_qa_target_hash=None, last_error=None,
            ))
    document.units = units


def _join_split_targets(parts: list[str]) -> str:
    merged = ""
    for part in parts:
        if not part:
            continue
        if (
            merged
            and part[0].isascii()
            and part[0].isalnum()
            and ((merged[-1].isascii() and merged[-1].isalnum()) or merged[-1] in ".!?;:,")
        ):
            merged += " " + part
        else:
            merged += part
    return merged


def merge_split_units(units: list[TranslationUnit]) -> list[TranslationUnit]:
    """Recombine fragments created by split_oversized_units before format rendering."""
    groups: dict[tuple[str, str], list[TranslationUnit]] = {}
    order: list[tuple[str, tuple[str, str] | TranslationUnit]] = []
    for unit in units:
        if "_split_index" not in unit.metadata and "_split_count" not in unit.metadata:
            order.append(("single", unit))
            continue
        key = (
            unit.source_parent_id,
            json.dumps(unit.locator, sort_keys=True, ensure_ascii=False),
        )
        if key not in groups:
            groups[key] = []
            order.append(("group", key))
        groups[key].append(unit)

    merged_units: list[TranslationUnit] = []
    for kind, item in order:
        if kind == "single":
            merged_units.append(item)
            continue
        fragments = sorted(groups[item], key=lambda u: u.metadata.get("_split_index", -1))
        expected = fragments[0].metadata.get("_split_count")
        indices = [fragment.metadata.get("_split_index") for fragment in fragments]
        if (
            not isinstance(expected, int)
            or expected < 2
            or len(fragments) != expected
            or indices != list(range(expected))
            or any(fragment.metadata.get("_split_count") != expected for fragment in fragments)
        ):
            raise ValueError(f"Incomplete or corrupted split fragments for parent unit {fragments[0].source_parent_id}")
        targets = [fragment.target_text for fragment in fragments]
        if all(target is None for target in targets):
            merged_target = None
        elif any(target is None for target in targets):
            raise ValueError(f"Partially translated split unit cannot be rendered: {fragments[0].source_parent_id}")
        else:
            merged_target = _join_split_targets(targets)
        merged_source = "".join(fragment.source_text for fragment in fragments)
        merged_meta = {
            k: v for k, v in fragments[0].metadata.items()
            if k not in {"_split_index", "_split_count"}
        }
        merged_units.append(replace(
            fragments[0],
            source_text=merged_source,
            source_hash=content_hash(merged_source),
            target_text=merged_target,
            metadata=merged_meta,
        ))
    return merged_units


def maximum_unit_tokens(capabilities: ProviderCapabilities, language: dict[str, object]) -> int:
    budgets = provider_budgets(capabilities, language)
    return max(1, min(
        budgets["max_input_tokens"], budgets["translation_batch_target_tokens"],
        budgets["review_batch_target_tokens"], budgets["max_output_tokens"],
    ) // 3)


def _glossary_slice(units: list[TranslationUnit], glossary: list[dict[str, str]]) -> list[dict[str, str]]:
    source = " ".join(unit.source_text for unit in units).casefold()
    return [term for term in glossary if term["source"].casefold() in source]


def _neighbor_context(units: list[TranslationUnit], start: int, end: int, base_context: str) -> str:
    neighbors = []
    if start:
        previous = units[start - 1]
        neighbors.append({"position": "previous", "source": previous.source_text[-120:], "target": (previous.target_text or "")[-120:]})
    if end < len(units):
        following = units[end]
        neighbors.append({"position": "next", "source": following.source_text[:120], "target": (following.target_text or "")[:120]})
    return json.dumps({"section_context": base_context, "neighbors": neighbors}, ensure_ascii=False)


def translation_batches(units: list[TranslationUnit], capabilities: ProviderCapabilities, language: dict[str, object], context: str, glossary: list[dict[str, str]]):
    max_tokens = provider_budgets(capabilities, language)["translation_batch_target_tokens"]
    system_cost = estimate_tokens(language["translation_prompt"]) + _REQUEST_OVERHEAD_TOKENS
    result = []
    start = 0
    batch = []
    terms: list[dict[str, str]] = []
    batch_context = ""
    for index, unit in enumerate(units):
        candidate = batch + [unit]
        candidate_terms = _glossary_slice(candidate, glossary)
        candidate_context = _neighbor_context(units, start, index + 1, context)
        user_payload = {
            "context": candidate_context,
            "glossary": candidate_terms,
            "units": [{"id": row.id, "text": row.source_text} for row in candidate],
            "required_output": {"translations": [{"id": "unit id", "target_text": "translation"}]},
        }
        if system_cost + estimate_tokens(json.dumps(user_payload, ensure_ascii=False)) > max_tokens:
            if not batch:
                raise ValueError(f"Translation unit {unit.id} exceeds the configured input budget")
            result.append((batch, batch_context, terms))
            start = index
            batch = [unit]
            terms = _glossary_slice(batch, glossary)
            candidate_context = _neighbor_context(units, start, index + 1, context)
            user_payload = {
                "context": candidate_context,
                "glossary": terms,
                "units": [{"id": unit.id, "text": unit.source_text}],
                "required_output": {"translations": [{"id": "unit id", "target_text": "translation"}]},
            }
            if system_cost + estimate_tokens(json.dumps(user_payload, ensure_ascii=False)) > max_tokens:
                raise ValueError(f"Translation unit {unit.id} exceeds the configured input budget")
        else:
            batch.append(unit)
            terms = candidate_terms
        batch_context = candidate_context
    if batch:
        result.append((batch, batch_context, terms))
    return result


def review_batches(units: list[TranslationUnit], capabilities: ProviderCapabilities, language: dict[str, object], context: str, rubric: str):
    max_tokens = provider_budgets(capabilities, language)["review_batch_target_tokens"]
    system_cost = estimate_tokens(rubric) + _REQUEST_OVERHEAD_TOKENS
    result = []
    start = 0
    batch = []
    batch_context = ""
    for index, unit in enumerate(units):
        local_context = _neighbor_context(units, start, index + 1, context)
        candidate = batch + [unit]
        source = "\n\n".join(f"[{row.id}] {row.source_text}" for row in candidate if row.translatable)
        target = json.dumps({row.id: row.target_text for row in candidate}, ensure_ascii=False)
        payload = {
            "source": source, "target": target, "context": local_context,
            "required_output": {"issues": [{"unit_id": "unit id", "severity": "P1", "description": "issue"}]},
        }
        if system_cost + estimate_tokens(json.dumps(payload, ensure_ascii=False)) > max_tokens:
            if not batch:
                raise ValueError(f"Review unit {unit.id} exceeds the configured input budget")
            result.append((batch, batch_context))
            start = index
            batch = [unit]
            local_context = _neighbor_context(units, start, index + 1, context)
            payload = {
                "source": f"[{unit.id}] {unit.source_text}" if unit.translatable else "",
                "target": json.dumps({unit.id: unit.target_text}, ensure_ascii=False),
                "context": local_context,
                "required_output": {"issues": [{"unit_id": "unit id", "severity": "P1", "description": "issue"}]},
            }
            if system_cost + estimate_tokens(json.dumps(payload, ensure_ascii=False)) > max_tokens:
                raise ValueError(f"Review unit {unit.id} exceeds the configured input budget")
        else:
            batch.append(unit)
        batch_context = local_context
    if batch:
        result.append((batch, batch_context))
    return result
