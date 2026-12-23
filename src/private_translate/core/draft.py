"""Reading-copy checks. None of these records confer chapter or book QA."""
from collections import Counter, defaultdict
from dataclasses import replace
import json
import re

from .execution import _protected_tokens, chapter_digest, load_translation_task
from .glossary import consistency_issues, strip_inline_markers
from .language import DRAFT_CHECKS, DRAFT_REFERENCES, NUMBER_CHECKS, load_language_package
from .model import content_hash
from .project import _markers_balanced
from .qa import _agent_review_fixes
from .state import read_json, write_json
from .worker import _edited


def draft_progress(project, document, window):
    rules = load_language_package(document.source_language, document.target_language)["draft_audit"]
    total = done = 0
    for unit in document.units:
        if unit.translatable:
            count = len(re.findall(rules["source_word"], strip_inline_markers(unit.source_text)))
            total += count
            if unit.translation_status == "translated" and unit.target_text:
                done += count
    result = dict(words=total, translated_words=done, window=window)
    if window["status"] != "unmetered":
        calls = read_json(project / "state/host-window.json")["calls"]
        result["calls_by_kind"] = dict(Counter(call["kind"] for call in calls))
        sessions = Counter((c["worker"], c["session_id"]) for c in calls
                           if c["kind"] == "translation" and c.get("session_id"))
        if sessions:
            result["translation_packets_per_session"] = list(sessions.values())
        if window["cold_start"] and done and window["five_used"] > 0:
            # Linear scenario only. Includes startup, excludes future unobserved repair costs.
            result["linear_five_points"] = round(window["five_used"] * total / done, 2)
    return result


def _validate_pair(key, source, target, rules):
    if not target or not target.strip():
        raise ValueError(f"Empty draft unit {key}")
    if _protected_tokens(source) != _protected_tokens(target) or not _markers_balanced(target):
        raise ValueError(f"Draft marker order or nesting changed in {key}")
    plain = strip_inline_markers(source).strip()
    text = strip_inline_markers(target).strip()
    if plain and not text:
        raise ValueError(f"Missing draft text in {key}")
    if (plain.casefold() == text.casefold() and not re.search(rules["target_script"], text)
            and len(re.findall(rules["source_word"], plain)) >= rules["long_copy_words"]):
        raise ValueError(f"Long passage copied without translation in {key}")


def validate_draft_patch(task, result, *, checking_packet=False):
    rules = load_language_package(task["source_language"], task["target_language"])["draft_audit"]
    targets = {row["unit_id"]: row["target_text"] for row in result["translations"]}
    pairs = {}
    for unit in task["units"]:
        key = unit["id"]
        _validate_pair(key, unit["source_text"], targets[key], rules)
        if not checking_packet:
            pairs[key] = (strip_inline_markers(unit["source_text"]).strip(), strip_inline_markers(targets[key]).strip())
    if pairs:
        check = DRAFT_CHECKS[rules["required_check"]]
        for key, reason in check(pairs, rules, task["glossary_slice"]).items():
            raise ValueError(f"Draft correction required in {key}: {reason}")


def inspect_units(units, glossary, rules):
    issues = consistency_issues(units, glossary)
    sections = defaultdict(dict)
    previous = None
    for unit in units:
        if unit.translation_status != "translated":
            raise ValueError(f"Incomplete reading draft at {unit.id}")
        _validate_pair(unit.id, unit.source_text, unit.target_text, rules)
        source = strip_inline_markers(unit.source_text).strip()
        target = strip_inline_markers(unit.target_text).strip()
        sections[unit.section_id][unit.id] = (source, target)
        words = len(re.findall(rules["source_word"], source))
        flags = []
        if words >= rules["min_words"] and not rules["min_ratio"] <= len(target) / words <= rules["max_ratio"]:
            flags.append("unusual length")
        if (re.search(rules["residual"], target) or (words >= 3 and source.casefold() == target.casefold())
                or (words >= rules["min_words"] and not re.search(rules["target_script"], target))):
            flags.append("possible untranslated passage")
        if not NUMBER_CHECKS[rules["number_check"]](source, target, rules["numbers"]):
            flags.append("numeric mismatch")
        if previous and previous[0] != source and previous[1] == target and words >= 5:
            flags.append("repeated target for different adjacent sources")
        previous = source, target
        if flags:
            issues.append(dict(unit_id=unit.id, description=", ".join(flags)))
    for pairs in sections.values():
        for key, reason in DRAFT_CHECKS[rules["required_check"]](pairs, rules, glossary).items():
            issues.append(dict(unit_id=key, description=reason, required=True))
    return issues


def _check_key(unit, findings):
    return content_hash(json.dumps([unit.section_id, unit.id, unit.source_text, unit.target_text,
                                    findings], sort_keys=True, ensure_ascii=False))


def correction_rows(result, scope):
    """Reconstruct a full candidate from a bounded retry. Never trust a new baseline."""
    if "updates" in result:
        if not scope or set(result) != {"task_id", "updates"} or not isinstance(result["updates"], list):
            raise ValueError("Expected an active draft correction and updates only")
        baseline = dict(scope["rows"])
        changes = {}
        for row in result["updates"]:
            if (not isinstance(row, list) or len(row) != 2 or not isinstance(row[0], str)
                    or row[0] in changes or row[0] not in scope["allowed"]):
                raise ValueError("Expected unique updates to flagged rows only")
            key, update = row
            changes[key] = update if isinstance(update, str) else _edited(baseline[key], update)
        return dict(task_id=result["task_id"],
                    rows=[[key, changes.get(key, text)] for key, text in scope["rows"]])
    if scope and isinstance(result.get("rows"), list):
        fixed = {key: text for key, text in scope["rows"] if key not in scope["allowed"]}
        for row in result["rows"]:
            if isinstance(row, list) and len(row) == 2 and row[0] in fixed and row[1] != fixed[row[0]]:
                raise ValueError(f"Unflagged draft row changed: {row[0]}")
    return result


def packet_checks(document, payload, patch, retained, *, required=None):
    """Flag ambiguous rows while the owner still has the full passage in context."""
    rules = load_language_package(document.source_language, document.target_language)["draft_audit"]
    targets = {row["unit_id"]: row["target_text"] for row in patch["translations"]}
    units = [replace(u, target_text=targets[u.id], translation_status="translated")
             for u in document.units if u.id in targets]
    grouped = defaultdict(list)
    blocked = set()
    for issue in inspect_units(units, payload["glossary_slice"], rules):
        grouped[issue["unit_id"]].append(issue["description"])
        if issue.get("required"):
            blocked.add(issue["unit_id"])
    # Packet-only title prompts aren't reproducible during the chapter scan.
    chapter_checks = {key: list(values) for key, values in grouped.items()}
    if examples := payload.get("prior_usage_examples"):
        _, warning = DRAFT_REFERENCES[rules["required_check"]]
        for unit in units:
            if reason := warning(unit, examples):
                grouped[unit.id].append(reason)
    aliases = {f"u{i}": u for i, u in enumerate(units, 1) if u.id in grouped}
    checks = {key: grouped[u.id] for key, u in aliases.items()}
    if blocked:
        if required is not None:
            required.extend(key for key, u in aliases.items() if u.id in blocked)
        return checks, None
    if (not isinstance(retained, dict) or retained.keys() != aliases.keys()
            or any(not isinstance(value, str) or not value.strip() for value in retained.values())):
        return checks, None
    records = {u.id: dict(reason=retained[key], signature=_check_key(u, chapter_checks.get(u.id, [])))
               for key, u in aliases.items()}
    return checks, records


def check_and_repair(project, document, routing, language, glossary, executor, resume_id):
    """One bounded owner pass per affected section. Keep ambiguous warnings visible."""
    rules = language["draft_audit"]
    signature = content_hash(json.dumps([glossary, rules], sort_keys=True))
    sections = defaultdict(list)
    for unit in document.units:
        if unit.translatable:
            sections[unit.section_id].append(unit)
    if not sections:
        raise ValueError("No translatable draft units")
    pending = load_translation_task(project, resume_id)["chapter_id"] if resume_id else None
    if pending and pending not in sections:
        raise ValueError("Missing draft correction chapter")
    warnings = []
    checked = 0
    confirmations = {}
    for file in (project / "qa/draft-confirmations").glob("*.json"):
        if (project / "work/patches/translation" / file.name).is_file():
            confirmations.update(read_json(file))
    retained = {}
    for chapter in sorted(sections, key=lambda key: key != pending):
        units = sections[chapter]
        path = project / "qa/draft-controls" / f"{chapter}.json"
        saved = read_json(path) if path.exists() else {}
        if (saved.get("signature") == signature and saved.get("digest") == chapter_digest(document, chapter)
                and (chapter != pending or (project / "work/patches/translation" / f"{resume_id}.json").exists())):
            warnings.extend(saved["warnings"])
            checked += saved["checked"]
            retained.update(saved.get("retained", {}))
            continue
        issues = inspect_units(units, glossary, rules)
        blocked = {i["unit_id"] for i in issues if i.get("required")}
        grouped = defaultdict(list)
        for issue in issues:
            grouped[issue["unit_id"]].append(issue["description"])
        matched = {u.id: confirmations[u.id]["reason"] for u in units
                   if u.id in grouped and u.id in confirmations and u.id not in blocked
                   and confirmations[u.id]["signature"] == _check_key(u, grouped[u.id])}
        retained.update(matched)
        needs_check = [issue for issue in issues if issue["unit_id"] not in matched]
        rounds = []
        if chapter == pending:
            rounds = saved["rounds"]
            if rounds[0]["signature"] != signature or resume_id not in rounds[0]["fix_task_ids"]:
                raise ValueError("Stale draft correction or changed glossary")
        elif needs_check:
            rounds = [dict(round=1, issues=needs_check, fixes_applied=0, signature=signature,
                           latest_round_status="DRAFT_CHECK", evidence_task_ids=[])]
        if rounds:
            owner, _ = language["assignments"][chapter]
            document, _ = _agent_review_fixes(
                project, document, chapter, rounds[0]["issues"], routing.repair.capabilities,
                language, glossary, executor, owner, routing.repair.model, rounds[0], rounds,
                resume_task_id=resume_id if chapter == pending else None,
            )
            units = [u for u in document.units if u.translatable and u.section_id == chapter]
            issues = inspect_units(units, glossary, rules)
        for issue in issues:
            if issue.get("required"):
                raise ValueError(f"Unresolved draft correction in {issue['unit_id']}: {issue['description']}")
        count = len(matched) + len({i["unit_id"] for r in rounds for i in r["issues"]})
        checked += count
        warnings.extend(issues)
        write_json(path, dict(rounds=rounds, signature=signature, digest=chapter_digest(document, chapter),
                              checked=count, warnings=issues, retained=matched))
    if not any(re.search(rules["target_script"], u.target_text) for u in document.units if u.translatable):
        raise ValueError("Reading draft contains no target-language text")
    return document, dict(units=sum(map(len, sections.values())), owner_checked_units=checked,
                          warnings=warnings, retained=retained, strict_qa="pending")
