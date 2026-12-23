from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import tempfile
import uuid

from .batching import _neighbor_context, provider_budgets, task_input_tokens, translation_batches
from .language import load_language_package
from .model import Document, TranslationUnit, content_hash
from .providers import ProviderCapabilities
from .state import read_json, write_json


FIELDS = ("source", "preferred_translation", "category", "status", "first_occurrence", "occurrence_count", "notes", "forbidden_translations")
_MARKERS = re.compile(r"⟦/?[PK]\d+⟧")


def _read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [{key: (value or "").strip() for key, value in row.items() if key} for row in csv.DictReader(stream)]


def _write_rows(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows({field: row.get(field, "") for field in FIELDS} for row in rows)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def load_glossary(path: Path) -> list[dict[str, str]]:
    result = []
    for row in _read_rows(path):
        status = row.get("status", "").casefold()
        legacy_approved = row.get("approved", "").casefold() in {"true", "yes", "1"}
        if status and status not in {"proposed", "approved", "rejected"}:
            raise ValueError(f"Unknown glossary status {status!r} for {row.get('source', '')!r}")
        if not (status == "approved" or legacy_approved) or not row.get("source") or not row.get("preferred_translation"):
            continue
        result.append({key: row[key] for key in ("source", "preferred_translation", "category", "forbidden_translations") if row.get(key)})
    return result


def discover_candidates(document: Document, language: dict | None = None) -> list[dict]:
    active_language = language or load_language_package(document.source_language, document.target_language)
    discovery = active_language["terminology_discovery"]
    names_re = re.compile(discovery["names_pattern"])
    specialist_re = re.compile(discovery["specialist_pattern"])
    words_re = re.compile(discovery["words_pattern"])
    stopwords = {word.casefold() for word in discovery["stopwords"]}
    edge_stopwords = {word.casefold() for word in discovery.get("edge_stopwords", discovery["stopwords"])}
    connectors = {word.casefold() for word in discovery["connectors"]}
    term_endings = tuple(discovery["term_endings"])
    long_book_unit_threshold = int(discovery.get("long_book_unit_threshold", 200))
    long_book_ngram_min_units = int(discovery.get("long_book_ngram_min_units", 3))
    long_book_ngram_min_occurrences = int(discovery.get("long_book_ngram_min_occurrences", 5))
    found: dict[str, dict] = {}
    translatable_units = sum(1 for unit in document.units if unit.translatable)
    long_book = translatable_units >= long_book_unit_threshold

    def record(
        source: str, category: str, unit: TranslationUnit, text: str, start: int,
        count: int = 1, *, origin: str = "ngram",
    ) -> None:
        source = " ".join(source.split())
        key = source.casefold()
        row = found.setdefault(key, {
            "source": source, "category": category, "occurrence_count": 0,
            "unit_ids": set(), "section_ids": set(), "source_occurrences": [],
            "source_occurrences_by_unit": {}, "notes": "", "origins": set(),
        })
        if category == "specialist_term" or (category == "book_concept" and row["category"] == "proper_name"):
            row["category"] = category
        row["origins"].add(origin)
        row["occurrence_count"] += count
        row["unit_ids"].add(unit.id)
        row["section_ids"].add(unit.section_id)
        existing = row["source_occurrences_by_unit"].get(unit.id)
        if existing:
            existing["count"] += count
        else:
            existing = {"unit_id": unit.id, "section_id": unit.section_id, "count": count}
            row["source_occurrences"].append(existing)
            row["source_occurrences_by_unit"][unit.id] = existing
        if not row["notes"]:
            left, right = max(0, start - 40), min(len(text), start + len(source) + 40)
            row["notes"] = " ".join(text[left:right].split())

    for unit in document.units:
        if not unit.translatable:
            continue
        text = _MARKERS.sub("", unit.source_text)
        for match in names_re.finditer(text):
            source = match.group(0)
            words = source.split()
            if words[0].casefold() in stopwords:
                continue
            if len(words) == 1:
                prefix = text[:match.start()].rstrip()
                if not prefix or prefix[-1] in ".!?。！？\n":
                    continue
            category = "book_concept" if any(word.casefold() in connectors for word in words) else "proper_name"
            record(source, category, unit, text, match.start(), origin=category)
        for match in specialist_re.finditer(text):
            record(match.group(0), "specialist_term", unit, text, match.start(), origin="pattern")
        words = list(words_re.finditer(text))
        for size in (2, 3):
            for index in range(len(words) - size + 1):
                group = words[index:index + size]
                tokens = [word.group(0) for word in group]
                if any(len(token) == 1 for token in tokens):
                    continue
                if tokens[0].casefold() in edge_stopwords or tokens[-1].casefold() in edge_stopwords:
                    continue
                if not any(token.casefold().endswith(term_endings) for token in tokens):
                    continue
                if sum(token.casefold() not in edge_stopwords for token in tokens) < 2:
                    continue
                record(" ".join(tokens), "specialist_term", unit, text, group[0].start(), origin="ngram")

    candidates = []
    for row in found.values():
        words = row["source"].split()
        units = len(row["unit_ids"])
        origins = row["origins"]
        eligible = False
        if "proper_name" in origins:
            eligible = eligible or (
                (len(words) > 1 and (units >= 2 or row["occurrence_count"] >= 3))
                or (len(words) == 1 and units >= 2 and row["occurrence_count"] >= 3)
            )
        if "book_concept" in origins:
            eligible = eligible or (units >= 2 or row["occurrence_count"] >= 3)
        if "pattern" in origins:
            eligible = eligible or (units >= 2 and row["occurrence_count"] >= 2)
        if "ngram" in origins:
            if long_book:
                eligible = eligible or (
                    units >= long_book_ngram_min_units
                    and row["occurrence_count"] >= long_book_ngram_min_occurrences
                )
            else:
                eligible = eligible or (units >= 2 and row["occurrence_count"] >= 2)
        if not eligible:
            continue
        occurrences = sorted(row["source_occurrences"], key=lambda item: (item["section_id"], item["unit_id"]))
        candidates.append({
            "source": row["source"], "category": row["category"],
            "first_occurrence": f"{occurrences[0]['section_id']}:{occurrences[0]['unit_id']}",
            "occurrence_count": str(row["occurrence_count"]), "notes": row["notes"],
            "unit_ids": sorted(row["unit_ids"]), "section_ids": sorted(row["section_ids"]),
            "source_occurrences": occurrences,
        })
    return sorted(candidates, key=lambda row: (row["category"], row["source"].casefold()))


_TERMINOLOGY_OWNER_ID = "agent:terminology-owner"
_TERMINOLOGY_RESULT_SCHEMA = {
    "type": "object",
    "required": ["schema_version", "task_id", "owner_id", "proposals"],
    "additionalProperties": False,
    "properties": {
        "schema_version": {"const": 1},
        "task_id": {"type": "string", "format": "uuid"},
        "owner_id": {"const": _TERMINOLOGY_OWNER_ID},
        "proposals": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["source", "preferred_translation"],
                "additionalProperties": False,
                "properties": {
                    "source": {"type": "string", "minLength": 1},
                    "preferred_translation": {"type": "string", "minLength": 1},
                },
            },
        },
    },
}
_MAX_CONTEXT_OCCURRENCES = 3


def _candidate_rows_by_source(path: Path) -> dict[str, dict[str, str]]:
    result = {}
    for row in _read_rows(path):
        source = row.get("source", "")
        status = row.get("status", "").casefold()
        if not source or status not in {"proposed", "approved", "rejected"}:
            raise ValueError(f"Invalid terminology candidate row for {source!r}")
        key = source.casefold()
        if key in result:
            raise ValueError(f"Duplicate terminology candidate {source!r}")
        result[key] = {field: row.get(field, "") for field in FIELDS}
    return result


def seed_decisions(project: Path, previous: Path) -> dict:
    """Import explicit human decisions before discovery, never suggestions or old locators."""
    project, previous = project.resolve(strict=True), previous.resolve(strict=True)
    if project == previous or (project / "work/document.json").exists() or (
            project / "work/host/request.json").exists() or any(
            _read_rows(project / "glossary" / name) for name in ("terms.csv", "candidates.csv")):
        raise ValueError("Expected a fresh project with an empty glossary")
    current, old = (read_json(p / "project.json") for p in (project, previous))
    if any(current[k] != old[k] for k in ("format", "source_language", "target_language")) or (
            (project / current["source_file"]).read_bytes() != (previous / old["source_file"]).read_bytes()):
        raise ValueError("Terminology decisions require identical source files and languages")
    decisions = _candidate_rows_by_source(previous / "glossary/candidates.csv")
    for row in _read_rows(previous / "glossary/terms.csv"):
        if row.get("status") != "approved":
            continue
        key = row["source"].casefold()
        other = decisions.get(key)
        if other and (other["status"] == "rejected" or any(
                other[k] and row[k] and row[k] != other[k] for k in
                ("source", "category", "preferred_translation", "forbidden_translations"))):
            raise ValueError("Conflicting prior terminology decisions")
        decisions[key] = {k: row[k] or (other or {}).get(k, "") for k in FIELDS}
    rows = []
    for row in decisions.values():
        if row["status"] not in {"approved", "rejected"}:
            continue
        if not row["source"] or (row["status"] == "approved" and not row["preferred_translation"]):
            raise ValueError("Incomplete prior terminology decision")
        rows.append(dict(row, first_occurrence="", occurrence_count=""))
    _write_rows(project / "glossary/candidates.csv", rows)
    return {status: sum(r["status"] == status for r in rows) for status in ("approved", "rejected")}


def _terminology_task_path(project: Path, task_id: str) -> Path:
    try:
        normalized = str(uuid.UUID(task_id))
    except (ValueError, AttributeError, TypeError) as error:
        raise ValueError("Invalid terminology task id") from error
    if normalized != task_id:
        raise ValueError("Invalid terminology task id")
    return project / "work" / "tasks" / "terminology" / f"{task_id}.json"


def _terminology_candidate_snapshot(
    candidate: dict | None, row: dict[str, str],
) -> dict:
    discovery = (
        {
            "category": candidate["category"],
            "first_occurrence": candidate["first_occurrence"],
            "occurrence_count": candidate["occurrence_count"],
            "notes": candidate["notes"],
            "was_discovered": True,
            "context_occurrences": candidate["source_occurrences"][:_MAX_CONTEXT_OCCURRENCES],
        }
        if candidate is not None else {
            "category": row["category"], "first_occurrence": row["first_occurrence"],
            "occurrence_count": row["occurrence_count"], "notes": row["notes"],
            "was_discovered": False, "context_occurrences": [],
        }
    )
    return {
        "source": candidate["source"] if candidate is not None else row["source"],
        "candidate_row": {field: row.get(field, "") for field in FIELDS},
        "discovery": discovery,
    }


def _terminology_task(
    project: Path, document: Document, language: dict, source_keys: list[str],
    snapshots: list[dict], batch_context: str, batch_index: int, batch_count: int,
) -> dict:
    context = json.loads(batch_context)
    manifest = read_json(project / "project.json")
    return {
        "schema_version": 1,
        "task_id": str(uuid.uuid4()),
        "task_type": "terminology",
        **({"reading_draft": True} if language.get("reading_draft") else {}),
        "owner_id": _TERMINOLOGY_OWNER_ID,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "project_id": manifest["project_id"],
        "source_language": document.source_language,
        "target_language": document.target_language,
        "source_keys": source_keys,
        "candidate_snapshots": snapshots,
        "context_capsule": {
            "translation_batch": context,
            "candidates": [
                {
                    "source": snapshot["source"],
                    "category": snapshot["candidate_row"]["category"] or snapshot["discovery"]["category"],
                    "first_occurrence": snapshot["discovery"]["first_occurrence"],
                    "occurrence_count": snapshot["discovery"]["occurrence_count"],
                    "notes": snapshot["candidate_row"]["notes"],
                    "source_occurrences": snapshot["discovery"]["context_occurrences"],
                }
                for snapshot in snapshots
            ],
            "batch": {"index": batch_index, "count": batch_count},
        },
        "rubric": language["terminology_proposal_rubric"],
        "required_result_schema": _TERMINOLOGY_RESULT_SCHEMA,
    }


def _validate_terminology_task_shape(task: object) -> dict:
    if not isinstance(task, dict):
        raise ValueError("Invalid terminology task")
    task_id = task.get("task_id")
    _terminology_task_path(Path("."), task_id)
    if (
        type(task.get("schema_version")) is not int
        or task["schema_version"] != 1
        or task.get("task_type") != "terminology"
        or task.get("owner_id") != _TERMINOLOGY_OWNER_ID
        or task.get("required_result_schema") != _TERMINOLOGY_RESULT_SCHEMA
    ):
        raise ValueError("Invalid terminology task")
    source_keys = task.get("source_keys")
    snapshots = task.get("candidate_snapshots")
    if (
        not isinstance(source_keys, list)
        or not source_keys
        or not all(isinstance(source, str) and source.strip() for source in source_keys)
        or len({source.casefold() for source in source_keys}) != len(source_keys)
        or not isinstance(snapshots, list)
        or not all(isinstance(snapshot, dict) for snapshot in snapshots)
        or [snapshot.get("source") for snapshot in snapshots if isinstance(snapshot, dict)] != source_keys
    ):
        raise ValueError("Invalid terminology task candidates")
    return task


def validate_terminology_task_current(
    project: Path, task: dict, *, applied_proposals: list[dict[str, str]] | None = None,
) -> None:
    task = _validate_terminology_task_shape(task)
    project = project.resolve(strict=True)
    task_path = _terminology_task_path(project, task["task_id"])
    if not task_path.is_file():
        raise ValueError(f"UNKNOWN_TERMINOLOGY_TASK: {task['task_id']}")
    if read_json(task_path) != task:
        raise ValueError("TERMINOLOGY_TASK_CHANGED: saved task differs from submitted task")

    manifest = read_json(project / "project.json")
    document = Document.from_dict(read_json(project / "work" / "document.json"))
    if (
        task.get("project_id") != manifest["project_id"]
        or task.get("source_language") != document.source_language
        or task.get("target_language") != document.target_language
    ):
        raise ValueError("STALE_TERMINOLOGY_TASK: project or language changed")

    candidate_rows = _candidate_rows_by_source(project / "glossary" / "candidates.csv")
    discovered = {row["source"].casefold(): row for row in discover_candidates(document)}
    expected_rows = {snapshot["source"].casefold(): snapshot["candidate_row"]
                     for snapshot in task["candidate_snapshots"]}
    if applied_proposals is not None:
        proposed_rows = {
            proposal["source"].casefold(): {
                **expected_rows[proposal["source"].casefold()],
                "preferred_translation": proposal["preferred_translation"],
            }
            for proposal in applied_proposals
        }
        # candidates.csv is replaced atomically: accept the complete before or after state.
        if all(candidate_rows.get(key) == row for key, row in proposed_rows.items()):
            expected_rows = proposed_rows
    for snapshot in task["candidate_snapshots"]:
        source = snapshot["source"]
        key = source.casefold()
        current_row = candidate_rows.get(key)
        current_discovery = discovered.get(key)
        if current_row != expected_rows[key]:
            raise ValueError(f"STALE_TERMINOLOGY_TASK: candidate row changed for {source!r}")
        if current_discovery is not None and current_discovery["source"] != source:
            raise ValueError(f"STALE_TERMINOLOGY_TASK: candidate source changed for {source!r}")
        current_snapshot = _terminology_candidate_snapshot(current_discovery, current_row)
        if current_snapshot != {**snapshot, "candidate_row": expected_rows[key]}:
            raise ValueError(f"STALE_TERMINOLOGY_TASK: source context changed for {source!r}")
        if current_row["status"] != "proposed" or (
            current_row["preferred_translation"] and applied_proposals is None
        ):
            raise ValueError(f"STALE_TERMINOLOGY_TASK: candidate is no longer pending for {source!r}")


def validate_terminology_result(
    project: Path, result: dict, task: dict, *, allow_applied: bool = False,
) -> list[dict[str, str]]:
    task = _validate_terminology_task_shape(task)
    if (
        not isinstance(result, dict)
        or set(result) != {"schema_version", "task_id", "owner_id", "proposals"}
        or type(result.get("schema_version")) is not int
        or result["schema_version"] != 1
        or result.get("task_id") != task["task_id"]
        or result.get("owner_id") != task["owner_id"]
        or not isinstance(result.get("proposals"), list)
    ):
        raise ValueError("Invalid terminology result identity or shape")

    expected = {source.casefold(): source for source in task["source_keys"]}
    proposals = {}
    for proposal in result["proposals"]:
        if not isinstance(proposal, dict) or set(proposal) != {"source", "preferred_translation"}:
            raise ValueError("Invalid terminology proposal")
        source = proposal.get("source")
        translation = proposal.get("preferred_translation")
        if not isinstance(source, str) or not source.strip() or not isinstance(translation, str) or not translation.strip():
            raise ValueError("Terminology proposals require non-empty source and preferred_translation")
        key = source.casefold()
        if key not in expected:
            raise ValueError(f"Unknown terminology source {source!r}")
        if key in proposals:
            raise ValueError(f"Duplicate terminology proposal for {source!r}")
        proposals[key] = translation.strip()
    if set(proposals) != set(expected):
        missing = [source for key, source in expected.items() if key not in proposals]
        raise ValueError(f"Missing terminology proposals: {', '.join(missing)}")
    proposals = [
        {"source": source, "preferred_translation": proposals[key]}
        for key, source in expected.items()
    ]
    validate_terminology_task_current(
        project, task, applied_proposals=proposals if allow_applied else None,
    )
    return proposals


def _pending_terminology_tasks(project: Path, pending_keys: set[str]):
    if not pending_keys:
        return
    task_dir = project / "work" / "tasks" / "terminology"
    covered = set()
    for path in sorted(task_dir.glob("*.json")):
        task = _validate_terminology_task_shape(read_json(path))
        keys = {source.casefold() for source in task["source_keys"]}
        if keys & pending_keys:
            if keys & covered:
                raise ValueError("Overlapping pending terminology tasks")
            validate_terminology_task_current(project, task)
            covered.update(keys)
            yield task


def _fit_terminology_batches(
    units: list[TranslationUnit], capabilities: ProviderCapabilities, language: dict,
    context: str, document: Document, project: Path,
    candidates_by_source: dict[str, dict], rows_by_source: dict[str, dict[str, str]],
) -> list[tuple[list[TranslationUnit], str, list[dict[str, str]]]]:
    limits = provider_budgets(capabilities, language)
    budget = limits["translation_batch_target_tokens"]
    compact = language.get("book_profile") and language["book_profile"].compact_handoff

    def overflow(batch, batch_context):
        source_keys = [unit.source_text for unit in batch]
        snapshots = [
            _terminology_candidate_snapshot(
                candidates_by_source.get(unit.source_text.casefold()),
                rows_by_source[unit.source_text.casefold()],
            )
            for unit in batch
        ]
        draft = _terminology_task(
            project, document, language, source_keys, snapshots, batch_context,
            len(units) - 1, len(units),
        )
        if task_input_tokens(draft) > budget:
            return "input"
        output = 120 + sum(80 + len(key.encode("utf-8")) for key in source_keys)
        if compact and output > limits["max_output_tokens"]:
            return "output"
        return None

    if compact and language.get("reading_draft"):
        # Already grouped by effort. Fill the available budget with intact
        # snapshots instead of recursively halving the remaining candidates.
        fitted = []
        start = 0
        while start < len(units):
            low, high = 1, min(len(units) - start, max(1, (limits["max_output_tokens"] - 120) // 80))
            best = None
            while low <= high:
                count = (low + high) // 2
                batch = units[start:start + count]
                encoded = _neighbor_context(units, start, start + count, context)
                exceeded = overflow(batch, encoded)
                if exceeded:
                    high = count - 1
                else:
                    best = (batch, encoded, [])
                    low = count + 1
            if best is None:
                raise ValueError(f"Terminology task for {units[start].source_text!r} exceeds the configured "
                                 f"{exceeded} budget")
            fitted.append(best)
            start += len(best[0])
        return fitted

    def fit(group: list[TranslationUnit]) -> list[tuple[list[TranslationUnit], str, list[dict[str, str]]]]:
        packed = translation_batches(group, capabilities, language, context, [])
        fitted = []
        for batch, batch_context, batch_glossary in packed:
            exceeded = overflow(batch, batch_context)
            if not exceeded:
                fitted.append((batch, batch_context, batch_glossary))
            elif len(batch) > 1:
                middle = len(batch) // 2
                fitted.extend(fit(batch[:middle]))
                fitted.extend(fit(batch[middle:]))
            else:
                raise ValueError(f"Terminology task for {batch[0].source_text!r} exceeds the configured "
                                 f"{exceeded} budget")
        return fitted

    return fit(units)


def _indexed_candidates(project, document, language):
    # Include the actual source and order, even after manual edits or reconciliation.
    key = content_hash(json.dumps([1, language["terminology_discovery"],
                                  [(u.id, u.section_id, u.source_text) for u in document.units if u.translatable]],
                                 ensure_ascii=False, sort_keys=True))
    path = project / "glossary/occurrences.json"
    if path.exists():
        cached = read_json(path)
        if cached.get("discovery_key") == key and cached.get("checksum") == content_hash(
                json.dumps(cached.get("terms"), ensure_ascii=False)):
            return cached["terms"]
    discovered = discover_candidates(document, language=language)
    write_json(path, {"discovery_key": key, "terms": discovered,
                      "checksum": content_hash(json.dumps(discovered, ensure_ascii=False))})
    return discovered


def _draft_priority(discovered, profile):
    return {
        term["source"].casefold() for term in discovered
        if profile.term_class(term["source"], term["category"]) in {"difficult", "polysemy"}
        or term["category"] == "book_concept"
        or int(term["occurrence_count"]) >= 8
        or (len(term["section_ids"]) >= 3 and int(term["occurrence_count"]) >= 5)
    }


def prepare_terminology(
    project: Path, document: Document, provider, language: dict, *,
    executor=None, model: str | None = None, capabilities: ProviderCapabilities | None = None,
) -> None:
    if executor is not None and (model is None or capabilities is None):
        raise ValueError("Host terminology execution requires model and capabilities")
    if executor is None and provider is None:
        raise ValueError("API terminology execution requires a provider")
    active_capabilities = capabilities if capabilities is not None else provider.capabilities
    glossary_dir = project / "glossary"
    candidate_path = glossary_dir / "candidates.csv"
    terms_path = glossary_dir / "terms.csv"
    discovered = _indexed_candidates(project, document, language)

    by_source = _candidate_rows_by_source(candidate_path)
    original_rows = [dict(row) for row in by_source.values()]

    for candidate in discovered:
        key = candidate["source"].casefold()
        row = by_source.get(key)
        if row is None:
            row = {
                **{field: "" for field in FIELDS}, "source": candidate["source"],
                "category": candidate["category"], "status": "proposed",
            }
            by_source[key] = row
        row["category"] = row["category"] or candidate["category"]
        row["first_occurrence"] = candidate["first_occurrence"]
        row["occurrence_count"] = candidate["occurrence_count"]
        row["notes"] = row["notes"] or candidate["notes"]

    if language.get("reading_draft"):
        profile = language["book_profile"]
        pinned = set(profile.difficult + profile.polysemous)
        # A rare book-specific concept may never reach the discovery threshold.
        # Preserve its first spelling and context as a manual candidate.
        for key in sorted(pinned - by_source.keys()):
            pattern = term_source_pattern(key)
            for unit in document.units:
                if not unit.translatable:
                    continue
                text = strip_inline_markers(unit.source_text)
                match = pattern.search(text)
                if match:
                    by_source[key] = {
                        **dict.fromkeys(FIELDS, ""), "source": match.group(),
                        "category": "difficult_concept" if key in profile.difficult else "polysemy",
                        "status": "proposed", "first_occurrence": f"{unit.section_id}:{unit.id}",
                        "notes": " ".join(text[max(0, match.start() - 40):match.end() + 40].split()),
                    }
                    break
    rows = sorted(by_source.values(), key=lambda row: row["source"].casefold())
    if not candidate_path.exists() or rows != original_rows:
        _write_rows(candidate_path, rows)
    pending = [row for row in rows if row["status"] == "proposed" and not row["preferred_translation"]]
    if language.get("reading_draft"):
        # Select from the entire discovery set, never the shrinking pending set.
        # A deferred row stays proposed and empty for the later strict run.
        priority = _draft_priority(discovered, profile)
        approved = {r["source"].casefold() for r in load_glossary(terms_path)}
        priority = (priority | pinned) - approved
        pending = [row for row in pending if row["source"].casefold() in priority]
    units = [TranslationUnit.create(
        section_id="terminology", type="terminology_candidate", source_text=row["source"],
        translatable=True, source_language=document.source_language, target_language=document.target_language,
        locator={"candidate": row["source"]}, metadata={"category": row["category"]},
    ) for row in pending]
    context = "Propose a consistent, concise Simplified Chinese glossary translation for each supplied English term. Preserve proper names where appropriate. These are unapproved proposals for human review."
    candidate_by_source = {candidate["source"].casefold(): candidate for candidate in discovered}
    row_by_source = {row["source"].casefold(): row for row in rows}
    profile = language.get("book_profile")
    parallel = executor is not None and profile and profile.compact_handoff
    resume_tasks = []
    staged = []
    if executor is None:
        batches = translation_batches(units, active_capabilities, language, context, [])
    else:
        saved = _pending_terminology_tasks(project, {unit.source_text.casefold() for unit in units})
        for task in saved:
            resume_tasks.append(task)
            if not parallel:
                break
        resume_keys = {source.casefold() for task in resume_tasks for source in task["source_keys"]}
        remaining = [unit for unit in units if unit.source_text.casefold() not in resume_keys]
        groups = {}
        for unit in remaining:
            category = unit.metadata["category"]
            group = profile.term_class(unit.source_text, category) if profile else "all"
            groups.setdefault(group, []).append(unit)
        batches = []
        for kind, group in groups.items():
            caps = language["concept_caps"] if kind == "difficult" else active_capabilities
            batches.extend(_fit_terminology_batches(
                group, caps, language, context, document, project,
                candidate_by_source, row_by_source,
            ))
        if resume_tasks:
            by_source_unit = {unit.source_text.casefold(): unit for unit in units}
            batches[:0] = [
                ([by_source_unit[source.casefold()] for source in task["source_keys"]],
                 json.dumps(task["context_capsule"]["translation_batch"], ensure_ascii=False), [])
                for task in resume_tasks
            ]
    for batch_index, (batch, batch_context, batch_glossary) in enumerate(batches):
        source_keys = [unit.source_text for unit in batch]
        if executor is None:
            translations = provider.translate(batch, batch_context, batch_glossary, language)
            if not isinstance(translations, dict) or set(translations) != {unit.id for unit in batch}:
                raise ValueError("Provider response must contain exactly one proposal per terminology candidate")
            proposals = []
            for unit in batch:
                translation = translations[unit.id]
                if not isinstance(translation, str) or not translation.strip():
                    raise ValueError(f"Provider returned an empty proposal for {unit.source_text!r}")
                proposals.append({"source": unit.source_text, "preferred_translation": translation.strip()})
        else:
            snapshots = [
                _terminology_candidate_snapshot(
                    candidate_by_source.get(unit.source_text.casefold()),
                    row_by_source[unit.source_text.casefold()],
                )
                for unit in batch
            ]
            existing = resume_tasks[batch_index] if batch_index < len(resume_tasks) else None
            task = existing or _terminology_task(
                project, document, language, source_keys, snapshots, batch_context,
                batch_index, len(batches),
            )
            if existing is None:
                task_path = _terminology_task_path(project, task["task_id"])
                task_path.parent.mkdir(parents=True, exist_ok=True)
                with task_path.open("x", encoding="utf-8", newline="\n") as stream:
                    json.dump(task, stream, ensure_ascii=False, indent=2)
                    stream.write("\n")
            if parallel:
                staged.append(task)
                if batch_index + 1 < len(batches):
                    continue
                results = executor.execute_many(staged, model=model)
                # Validate the entire wave before a single atomic candidates.csv replacement.
                proposals = [proposal for saved_task, result in zip(staged, results, strict=True)
                             for proposal in validate_terminology_result(project, result, saved_task)]
            else:
                result = executor.execute(task, model=model)
                proposals = validate_terminology_result(project, result, task)

        current_rows = _candidate_rows_by_source(candidate_path)
        for proposal in proposals:
            key = proposal["source"].casefold()
            row = current_rows[key]
            if row["status"] != "proposed" or row["preferred_translation"]:
                raise ValueError(f"Terminology candidate is no longer pending: {proposal['source']!r}")
            row["preferred_translation"] = proposal["preferred_translation"]
        _write_rows(candidate_path, sorted(current_rows.values(), key=lambda row: row["source"].casefold()))

    terms = _read_rows(terms_path)
    term_by_source = {}
    for row in terms:
        if not row.get("source"):
            continue
        normalized = {field: row.get(field, "") for field in FIELDS}
        normalized["status"] = normalized["status"] or (
            "approved" if row.get("approved", "").casefold() in {"true", "yes", "1"} else "proposed"
        )
        term_by_source[row["source"].casefold()] = normalized
    for row in rows:
        if row["status"] != "approved":
            continue
        if not row["preferred_translation"]:
            raise ValueError(f"Approved terminology candidate {row['source']!r} needs a preferred translation")
        existing = term_by_source.get(row["source"].casefold(), {})
        term_by_source[row["source"].casefold()] = {
            field: row.get(field) or existing.get(field, "") for field in FIELDS
        }
    approved = sorted(term_by_source.values(), key=lambda row: row.get("source", "").casefold())
    if not terms_path.exists() or approved != terms:
        _write_rows(terms_path, approved)


def term_source_pattern(source: str) -> re.Pattern[str]:
    flags = 0 if (source.isupper() and any(ch.isalpha() for ch in source) and len(source) <= 5) else re.IGNORECASE
    left = r"\b" if source and source[0].isalnum() else ""
    right = r"\b" if source and source[-1].isalnum() else ""
    return re.compile(left + re.escape(source) + right, flags)


def strip_inline_markers(text: str) -> str:
    return _MARKERS.sub("", text)


def consistency_issues(units: list[TranslationUnit], glossary: list[dict[str, str]]) -> list[dict[str, str]]:
    issues = []
    compiled = [
        (
            term["source"],
            term["preferred_translation"],
            term_source_pattern(term["source"]),
            [value.strip() for value in term.get("forbidden_translations", "").split("|") if value.strip()],
        )
        for term in glossary
    ]
    for unit in units:
        if not unit.translatable or unit.target_text is None:
            continue
        plain_source = strip_inline_markers(unit.source_text)
        plain_target = strip_inline_markers(unit.target_text)
        for source, target, pattern, forbidden in compiled:
            if not pattern.search(plain_source):
                continue
            if target not in plain_target or any(value in plain_target for value in forbidden):
                issues.append({
                    "unit_id": unit.id,
                    "severity": "P1",
                    "description": f"Glossary consistency: translate {source!r} as {target!r}.",
                })
    return issues
