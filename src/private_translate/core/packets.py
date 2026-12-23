"""Short worker-only views. The canonical request and evidence always use full IDs."""
from copy import deepcopy
import json
from pathlib import Path
import re
import uuid

from .batching import task_input_tokens
from .execution import _protected_tokens
from .language import passage_checks
from .model import content_hash
from .state import read_json, write_json


def _digest(value):
    return content_hash(json.dumps(value, ensure_ascii=False, sort_keys=True))


def _unit_map(task):
    if task.get("task_type") == "translation":
        ids = [row["id"] for row in task["units"]]
    elif task.get("task_type") == "chapter_review":
        ids = [row["unit_id"] for row in task["source_units"]]
    else:
        return {}
    return {key: f"u{i}" for i, key in enumerate(ids, 1)}


def _remap(task, mapping):
    # Only remap contract fields. Literal text, markers, snippets and metadata are opaque.
    if task["task_type"] == "translation":
        for row in task["units"]:
            row["id"] = mapping[row["id"]]
        for row in task["proper_noun_occurrences"]:
            row["unit_id"] = mapping[row["unit_id"]]
        contract = task["output_contract"]
        contract["required_unit_ids"] = [mapping[key] for key in contract["required_unit_ids"]]
        batch = task["context_capsule"].get("batch") or {}
        for field in ("current_targets", "adjacent"):
            if field in batch:
                batch[field] = {mapping[key]: value for key, value in batch[field].items()}
        for field in ("review_issues", "previous_issues", "consistency_issues"):
            for issue in batch.get(field, []):
                issue["unit_id"] = mapping[issue["unit_id"]]
        for finding in batch.get("spotcheck_findings", []):
            finding["reported_issue_unit_ids"] = [
                mapping.get(key, key) for key in finding["reported_issue_unit_ids"]]
    else:
        for row in task["source_units"]:
            row["unit_id"] = mapping[row["unit_id"]]
        for hint in task["context_capsule"].get("possible_term_conflicts", []):
            hint["unit_id"] = mapping[hint["unit_id"]]
        batch = task["context_capsule"]["review_batch"]
        batch["unit_ids"] = [mapping[key] for key in batch["unit_ids"]]


def worker_view(payload, worker, *, known_rules=None):
    """Only acknowledge a rules version actually available in this live worker context."""
    view = deepcopy(payload)
    mapping = _unit_map(view)
    if not mapping:
        return view
    _remap(view, mapping)
    fields = ("style_rules", "translation_quality_rules", "rubric", "required_evidence_schema")
    rules = {key: view[key] for key in fields if key in view}
    batch = view.get("context_capsule", {}).get("batch") or {}
    if batch.get("reading_draft") and "section_context" in batch:
        # A draft's section_context is the common instruction, not the title
        # or the adjacent excerpts. Include its exact content in the live key.
        rules["section_context"] = batch["section_context"]
    version = _digest([worker, view["task_type"], rules])
    if known_rules == version:
        for key in fields:
            view.pop(key, None)
        if "section_context" in rules:
            del batch["section_context"]
        view["use_loaded_rules"] = version
    else:
        view["rules_version"] = version
    return view


def _pack_terms(view):
    # The worker returns source spellings, not unit IDs. Preserve every occurrence
    # and keep repeated section/unit pairs unambiguous in this packet.
    locations = {}
    for candidate in view["context_capsule"]["candidates"]:
        rows = candidate.pop("source_occurrences")
        refs = []
        for row in rows:
            key = (row["section_id"], row["unit_id"])
            refs.append([locations.setdefault(key, len(locations) + 1), row["count"]])
        candidate["location_counts"] = refs
        if rows and candidate["first_occurrence"] == f'{rows[0]["section_id"]}:{rows[0]["unit_id"]}':
            candidate["first_occurrence"] = refs[0][0]
    view["locations_by_number"] = {str(n): list(key) for key, n in locations.items()}


def _pack_units(view):
    batch = view["context_capsule"].get("batch") or {}
    targets = batch.get("current_targets", {})
    units = view["units"]
    columns = {}
    for index, row in enumerate(units):
        marks = row["metadata"].get("marks", [])
        if marks:
            for mark in marks:
                fields = tuple(mark)
                columns.setdefault(fields, len(columns))
        # The adjacent excerpt is already visible in full for consecutive repairs.
        for neighbor in batch.get("adjacent", {}).get(row["id"], []):
            previous = neighbor["position"] == "previous"
            other = index - 1 if previous else index + 1
            if not 0 <= other < len(units):
                continue
            unit = units[other]
            span = slice(-120, None) if previous else slice(None, 120)
            if (unit["id"] in targets and neighbor["source"] == unit["source_text"][span]
                    and neighbor["target"] == targets[unit["id"]][span]):
                del neighbor["source"], neighbor["target"]
                neighbor["last_120_of" if previous else "first_120_of"] = unit["id"]
    if columns:
        view["mark_columns_by_type"] = {str(n): list(keys) for keys, n in columns.items()}
        for row in units:
            metadata = row["metadata"]
            if metadata.get("marks"):
                metadata["marks_by_type"] = [[columns[tuple(m)], *m.values()] for m in metadata.pop("marks")]


def _pack_consistency(view):
    tasks = view.get("tasks", [view])
    rows = view["pairs"] if "pairs" in view else view["source_units"]
    aliases = {row["unit_id"]: f"u{i}" for i, row in enumerate(rows, 1)}
    for row in rows:
        row["unit_id"] = aliases[row["unit_id"]]
    if "pairs" in view:
        for task in tasks:
            task["unit_ids"] = [aliases[key] for key in task["unit_ids"]]
        common = ("rubric", "required_result_schema", "reviewer_id", "translation_owner_id",
                  "target_hash", "glossary_hash")
        shared = {k: tasks[0][k] for k in common if all(t[k] == tasks[0][k] for t in tasks)}
        for task in tasks:
            for key in shared:
                del task[key]
        view["shared_task_fields"] = shared


def compact_view(payload, worker, *, known_rules=None):
    """Keep the original projection if packing would increase the cold input."""
    plain = worker_view(payload, worker, known_rules=known_rules)
    kind = plain.get("task_type")
    if kind == "spotcheck":
        return plain
    view = deepcopy(plain)
    if kind == "terminology":
        _pack_terms(view)
    elif kind == "translation":
        _pack_units(view)
    elif kind == "chapter_review":
        rows = view["source_units"]
        fields = ["unit_id", "source_text", "target_text"]
        if all(set(row) == set(fields) for row in rows):
            view["bilingual_columns"] = fields
            view["bilingual_rows"] = [[row[k] for k in fields] for row in view.pop("source_units")]
    elif kind == "book_consistency" or "pairs" in view:
        _pack_consistency(view)
        return view
    return min((plain, view), key=task_input_tokens)


def add_passage_checks(payload, checks):
    """Freeze cues in the hashed packet. Never inject them into evidence."""
    if payload.get("task_type") not in {"translation", "chapter_review"}:
        return
    aliases = _unit_map(payload)
    rows = [(aliases[row.get("id") or row["unit_id"]], row["source_text"])
            for row in payload.get("units", payload.get("source_units"))]
    hints = passage_checks(rows, checks)
    if hints:
        payload["read_also"] = hints


def _pack_marks(view):
    # Keep every definition (including node attributes and links), in source order.
    # Identical mark bodies can share a template even when local mark IDs differ.
    templates = {}
    packed = deepcopy(view)
    for row in packed["units"]:
        meta = row["metadata"]
        if not meta.get("marks") or not all("id" in m for m in meta["marks"]):
            continue
        refs = []
        for mark in meta.pop("marks"):
            key = mark.pop("id")
            body = json.dumps(mark, ensure_ascii=False, sort_keys=True)
            refs.append([key, templates.setdefault(body, len(templates))])
        if ((view["context_capsule"].get("batch") or {}).get("reading_draft")
                and all(key == str(i) for i, (key, _) in enumerate(refs))):
            meta["template_by_mark_id_0_based"] = [index for _, index in refs]
        else:
            meta["mark_id_template_index"] = refs
    if not templates:
        return view
    bodies = [json.loads(body) for body in templates]
    if (view["context_capsule"].get("batch") or {}).get("reading_draft"):
        # Collapse an identical template shape only when every field round-trips.
        tags = []
        for body in bodies:
            node = body.get("node")
            data = node.get("c") if isinstance(node, dict) else None
            if not isinstance(data, list) or len(data) != 2 or not isinstance(data[1], str):
                break
            tag = data[1]
            if body != {"kind": "keep", "node": {"t": "RawInline", "c": ["html", tag]}}:
                break
            tags.append(tag)
        else:
            packed["keep_raw_html_templates_zero_based"] = tags
            return packed
    packed["mark_templates_zero_based"] = bodies
    return packed


def _stream_translation(view):
    for key in ("created_at", "project_id", "owner_id", "base_document_revision", "base_chapter_digest"):
        view.pop(key, None)
    for key in ("proper_noun_slice", "proper_noun_occurrences", "polysemy_watchlist", "glossary_slice"):
        if view.get(key) == []:
            del view[key]
    if all(row.get("protected_tokens") == _protected_tokens(row["source_text"]) for row in view["units"]):
        for row in view["units"]:
            del row["protected_tokens"]
        view["preserve_exactly"] = "All ⟦…⟧ and {{pn:…}} tokens in each source. Preserve ⟦…⟧ order and nesting."
    contract = view["output_contract"]
    if "edit_option" in contract:
        contract["edit_option"] = (
            "Prefer edits: [[old, new], ...] instead of target_text for local fixes. Each old must be "
            "unique in the current target and spans disjoint. Use target_text for ambiguous or extensive changes.")
    # Compare like for like, including any shared adjacent excerpts.
    alternative = _pack_marks(view)
    _pack_units(view)
    if alternative is not view:
        _pack_units(alternative)
    return min((view, alternative), key=task_input_tokens)


_REVIEW_HEADER = ("schema_version", "chapter_id", "reviewer_id", "translation_owner_id",
                  "base_chapter_digest", "target_digest")
_ISSUE_COLUMNS = ("unit_id", "category", "severity", "description", "suggested_fix")


_INLINE = re.compile(r"⟦(K|/?P)([0-9]+)⟧")
_SHORT = re.compile(r"~([+-]?)([0-9]+);")
_SIGNS = {"K": "", "P": "+", "/P": "-"}
_KINDS = {v: k for k, v in _SIGNS.items()}
_LEGEND = "In bilingual rows ~3; = ⟦K3⟧, ~+3; = ⟦P3⟧, ~-3; = ⟦/P3⟧. Keep IDs and nesting."


def _shorten(text):
    return _INLINE.sub(lambda m: "~" + _SIGNS[m[1]] + m[2] + ";", text)


def _restore_marks(text):
    return _SHORT.sub(lambda m: "⟦" + _KINDS[m[1]] + m[2] + "⟧", text)


def _prepare_inline_marks(payload, texts, legend):
    if _SHORT.search(json.dumps(payload, ensure_ascii=False)):
        return
    saved = 0
    for text in texts:
        short = _shorten(text)
        if _restore_marks(short) != text:
            return
        saved += len(text.encode()) - len(short.encode())
    if saved > len(json.dumps({"inline_marks": legend}, ensure_ascii=False).encode()) + 8:
        payload["inline_marks"] = legend


def prepare_draft(payload):
    """Opt in per packet. Old reservations and literal shorthand stay canonical."""
    legend = "In source_rows and output copy ~3; (⟦K3⟧), ~+3; (⟦P3⟧), ~-3; (⟦/P3⟧) intact, in order."
    _prepare_inline_marks(payload, (row["source_text"] for row in payload["units"]), legend)


def prepare_refinement(payload):
    """Freeze the wire format before hashing. Never rewrite the canonical texts."""
    payload["efficient_refinement"] = True
    if payload["task_type"] != "chapter_review":
        return
    texts = (row[key] for row in payload["source_units"] for key in ("source_text", "target_text"))
    _prepare_inline_marks(payload, texts, _LEGEND)


def _pack_repair(view):
    batch = view["context_capsule"]["batch"]
    view["output_contract"] = {
        "required_unit_ids": view["output_contract"]["required_unit_ids"],
        "prefer": "Return task_id and changes: [[unit_id, unique_old, new], ...]. Cover all IDs. "
                  "Use disjoint original spans. An ID list may share a change after checking each context.",
        "fallback": "For ambiguity return task_id and translations, one {unit_id, target_text} per required ID.",
    }
    for field in ("review_issues", "previous_issues", "consistency_issues"):
        issues = batch.get(field)
        if issues == []:
            del batch[field]
        elif issues and all(set(x) == set(_ISSUE_COLUMNS) for x in issues):
            batch["issue_columns"] = list(_ISSUE_COLUMNS)
            batch[field] = [[x[k] for k in _ISSUE_COLUMNS] for x in issues]
    neighbors = batch.get("adjacent", {})
    if neighbors and all(set(row) == {"position", "source", "target"}
                         for rows in neighbors.values() for row in rows):
        batch["adjacent_columns"] = ["position", "source", "target"]
        batch["adjacent"] = {key: [[r[k] for k in batch["adjacent_columns"]] for r in rows]
                             for key, rows in neighbors.items()}


def _repair_changes(payload, result):
    targets = (payload["context_capsule"].get("batch") or {}).get("current_targets")
    if (not targets or set(result) != {"task_id", "changes"} or result["task_id"] != payload["task_id"]
            or not isinstance(result["changes"], list)):
        raise ValueError("Expected changes for a pending repair")
    aliases = _unit_map(payload)
    edits = {aliases[key]: [] for key in payload["output_contract"]["required_unit_ids"]}
    for row in result["changes"]:
        if not isinstance(row, list) or len(row) != 3:
            raise ValueError("Expected [unit_id, unique_old, new]")
        keys, old, new = row
        keys = keys if isinstance(keys, list) else [keys]
        if (not keys or any(not isinstance(key, str) or key not in edits for key in keys)
                or len(set(keys)) != len(keys)):
            raise ValueError("Duplicate or unknown repair ID")
        for key in keys:
            edits[key].append([old, new])
    if any(not spans for spans in edits.values()):
        raise ValueError("Missing required repair units")
    # Expansion uses the same unique-match, non-overlap and marker checks as ordinary edits.
    return dict(task_id=result["task_id"], translations=[dict(unit_id=k, edits=v) for k, v in edits.items()])


def _draft_view(view):
    view["context_capsule"]["batch"].pop("host_mark_paths", None)
    rows = view.pop("units")
    if view.get("inline_marks"):
        for row in rows:
            row["source_text"] = _shorten(row["source_text"])
        view["preserve_exactly"] = "Keep all inline marks and {{pn:…}} tokens in order and nested."
    fields = [k for k in ("id", "type", "source_text", "metadata", "protected_tokens")
              if any(row.get(k) for row in rows)]
    view["source_columns"] = fields
    view["source_rows"] = [[row.get(k) for k in fields] for row in rows]
    terms = view.pop("glossary_slice", [])
    if terms:
        keys = list(dict.fromkeys(k for row in terms for k in row))
        view["term_columns"] = keys
        view["term_rows"] = [[row.get(k, "") for k in keys] for row in terms]
    view["output_contract"] = "Return task_id and rows: [[id, target_text], ...]. All IDs once, in source order."
    return view


def continuous_view(payload, worker, *, known_rules=None):
    """One full reading per packet. Only the host copies identity and revision fields."""
    if payload.get("task_type") == "terminology" and payload.get("reading_draft"):
        # Keep occurrence IDs and snapshots on the host. Always supply the
        # original spelling, frequency, category and occurrence excerpt.
        fields = ["source", "category", "occurrence_count", "notes"]
        return dict(task_type="terminology", task_id=payload["task_id"], rubric=payload["rubric"],
                    term_columns=fields,
                    term_rows=[[row[k] for k in fields] for row in payload["context_capsule"]["candidates"]],
                    output_contract="Return task_id and rows: [[source, preferred_translation], ...]. "
                                    "Copy every source exactly in order. Proposals require human approval.")
    if payload.get("task_type") not in {"translation", "chapter_review"}:
        return compact_view(payload, worker, known_rules=known_rules)
    view = worker_view(payload, worker, known_rules=known_rules)
    efficient = view.pop("efficient_refinement", False)
    if view["task_type"] == "translation":
        view = _stream_translation(view)
        if (view["context_capsule"].get("batch") or {}).get("reading_draft"):
            return _draft_view(view)
        if efficient:
            _pack_repair(view)
        return view
    for field in _REVIEW_HEADER:
        if field != "chapter_id":
            del view[field]
    context = view["context_capsule"]
    for field in ("chapter_target_digest", "review_route", "review_model"):
        context.pop(field, None)
    rows = view.pop("source_units")
    fields = ["unit_id", "source_text", "target_text"]
    if any(set(row) != set(fields) for row in rows):
        raise ValueError("Unexpected bilingual columns")
    view["bilingual_columns"] = fields
    view["bilingual_rows"] = [[row[k] for k in fields] for row in rows]
    if efficient and "inline_marks" in view:
        for row in view["bilingual_rows"]:
            row[1:] = [_shorten(text) for text in row[1:]]
    if context["review_batch"]["unit_ids"] != [row[0] for row in view["bilingual_rows"]]:
        raise ValueError("Review order differs from batch")
    del context["review_batch"]["unit_ids"]
    if "required_evidence_schema" in view:
        schema = view.pop("required_evidence_schema")["properties"]["issues"]["items"]["properties"]
        view["output_contract"] = {
            "return_only": ["task_id", "reviewed", "issues", "summary"],
            "reviewed": "Read every bilingual row in full. Return all unit IDs in order, even after repairs.",
            "issues": "One array per finding, [] only when none. Include all findings. Hints are not evidence.",
            "issue_columns": list(_ISSUE_COLUMNS), "category": schema["category"]["enum"],
            "severity": schema["severity"]["enum"], "summary": "Concise text",
        }
        if efficient:
            view["output_contract"]["reviewed"] = (
                "Read ALL rows in full every round. List every ID in order as one space-separated string.")
    return view


def _expand_review(payload, result):
    reviewed = result.get("reviewed")
    if payload.get("efficient_refinement") and isinstance(reviewed, str):
        reviewed = reviewed.split()
    if (set(result) != {"task_id", "reviewed", "issues", "summary"}
            or result["task_id"] != payload["task_id"]
            or reviewed != list(_unit_map(payload).values())
            or not isinstance(result["issues"], list) or not isinstance(result["summary"], str)):
        raise ValueError("Expected complete ordered review coverage and task identity")
    issues = []
    for row in result["issues"]:
        if not isinstance(row, list) or len(row) != len(_ISSUE_COLUMNS) or not all(isinstance(s, str) for s in row):
            raise ValueError("Expected one complete review issue array")
        if payload.get("inline_marks"):
            row = [*row[:3], _restore_marks(row[3]), _restore_marks(row[4])]
        issues.append(dict(zip(_ISSUE_COLUMNS, row, strict=True)))
    header = {k: payload[k] for k in _REVIEW_HEADER}
    summary = _restore_marks(result["summary"]) if payload.get("inline_marks") else result["summary"]
    return dict(header, task_id=result["task_id"], issues=issues, summary=summary)


def restore_result(payload, result, *, compact=False, continuous=False):
    terms = payload.get("reading_draft") and payload.get("task_type") == "terminology"
    if continuous and (terms or (payload.get("context_capsule", {}).get("batch") or {}).get("reading_draft")):
        rows = result.get("rows")
        expected = payload["source_keys"] if terms else list(_unit_map(payload).values())
        if (set(result) != {"task_id", "rows"} or result["task_id"] != payload["task_id"]
                or not isinstance(rows, list)
                or any(not isinstance(row, list) or len(row) != 2 or not isinstance(row[1], str)
                       for row in rows)
                or [row[0] for row in rows] != expected):
            raise ValueError("Expected complete ordered draft rows")
        if terms:
            return dict(schema_version=payload["schema_version"], task_id=payload["task_id"],
                        owner_id=payload["owner_id"], proposals=[
                            dict(source=key, preferred_translation=text) for key, text in rows])
        result = dict(task_id=result["task_id"], translations=[
            dict(unit_id=key, target_text=_restore_marks(text) if payload.get("inline_marks") else text)
            for key, text in rows])
    if continuous and payload.get("task_type") == "chapter_review":
        result = _expand_review(payload, result)
    elif (continuous and payload.get("efficient_refinement") and payload.get("task_type") == "translation"
          and "changes" in result):
        result = _repair_changes(payload, result)
    mapping = {alias: key for key, alias in _unit_map(payload).items()}
    if compact and (payload.get("task_type") == "book_consistency" or "pairs" in payload):
        pairs = payload.get("pairs", payload.get("source_units"))
        mapping = {f"u{i}": row["unit_id"] for i, row in enumerate(pairs, 1)}
    if not mapping:
        return result
    restored = deepcopy(result)
    field = "translations" if payload.get("task_type") == "translation" else "issues"
    if not isinstance(restored.get(field), list):
        raise ValueError("Missing worker result rows")
    for row in restored[field]:
        if not isinstance(row, dict) or row.get("unit_id") not in mapping:
            raise ValueError("Worker result references an unassigned short unit ID")
        row["unit_id"] = mapping[row["unit_id"]]
    return restored


def packet_path(project, packet_id, *, output=False):
    if str(uuid.UUID(packet_id)) != packet_id:
        raise ValueError("Invalid packet ID")
    suffix = ".out.json" if output else ".json"
    return Path(project) / "work/host/packets" / (packet_id + suffix)


def save_packet(project, payload):
    packet_id = str(uuid.uuid4())
    write_json(packet_path(project, packet_id), payload)
    return {"packet_id": packet_id, "packet_hash": _digest(payload)}


def load_packet(project, call):
    payload = read_json(packet_path(project, call["packet_id"]))
    if _digest(payload) != call["packet_hash"]:
        raise ValueError("Worker packet changed after reservation")
    return payload
