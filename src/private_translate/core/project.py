from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import subprocess
import uuid
from urllib.parse import unquote, urlsplit

from .glossary import FIELDS
from .model import Document, TranslationUnit
from .state import read_json, write_json


SUPPORTED_FORMATS = {".md": "markdown", ".epub": "epub"}
DEFAULT_PROJECTS_DIR = Path("projects")
DEFAULT_INPUTS_DIR = Path("inputs")
DEFAULT_KNOWLEDGE_DIR = Path("knowledge")
PROJECT_MANIFEST_SCHEMA_VERSION = 1


def _read_project_manifest(path: Path) -> dict | None:
    manifest_path = path / "project.json"
    if not path.is_dir() or not manifest_path.is_file():
        return None
    try:
        manifest = read_json(manifest_path)
    except (OSError, json.JSONDecodeError, ValueError):
        return None
    if not isinstance(manifest, dict):
        return None
    project_id = manifest.get("project_id")
    source_file = manifest.get("source_file")
    if (
        not isinstance(project_id, str)
        or not project_id.strip()
        or manifest.get("format") not in {"epub", "markdown"}
        or not isinstance(source_file, str)
        or not source_file.strip()
    ):
        return None
    return manifest


def is_project_dir(path: Path) -> bool:
    """Return True when path is a valid translation project workspace directory."""
    return _read_project_manifest(path) is not None


def list_projects(projects_dir: Path = DEFAULT_PROJECTS_DIR) -> list[dict]:
    """List valid translation project workspaces directly under projects_dir."""
    if not projects_dir.is_dir():
        return []
    records = []
    for entry in projects_dir.iterdir():
        manifest = _read_project_manifest(entry)
        if manifest is None:
            continue
        records.append({
            "project_id": manifest["project_id"],
            "display_name": manifest.get("display_name") or Path(manifest["source_file"]).stem,
            "path": str(entry.resolve()),
            "format": manifest["format"],
            "source_language": manifest.get("source_language", "en"),
            "target_language": manifest.get("target_language", "zh-Hans"),
            "source_file": manifest["source_file"],
            "bilingual": bool(manifest.get("bilingual", False)),
            "created_at": manifest.get("created_at"),
        })
    records.sort(key=lambda item: (item["created_at"] or "", item["project_id"]), reverse=True)
    return records


def find_non_project_entries(projects_dir: Path = DEFAULT_PROJECTS_DIR) -> list[Path]:
    """Return direct children of projects_dir that are not translation projects."""
    if not projects_dir.is_dir():
        return []
    return sorted(entry for entry in projects_dir.iterdir() if not is_project_dir(entry))


def defect_knowledge_path(project: Path, knowledge_dir: Path | None = None) -> Path:
    """Return the cross-project defect knowledge markdown path outside projects/."""
    if knowledge_dir is not None:
        base = knowledge_dir.resolve()
    else:
        parent = project.resolve(strict=True).parent
        base = (parent.parent if parent.name == "projects" else parent) / DEFAULT_KNOWLEDGE_DIR.name
    return base / "en_zh_hans" / "defect_families.md"


def load_defect_knowledge_rules(project: Path, knowledge_dir: Path | None = None) -> list[str]:
    """Read validated reusable defect rules for shift-left injection into translation and review."""
    path = defect_knowledge_path(project, knowledge_dir=knowledge_dir)
    if not path.is_file():
        return []
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("- ")]


def _assert_not_inside_project(projects_dir: Path) -> None:
    resolved = projects_dir.resolve()
    for candidate in (resolved, *resolved.parents):
        if is_project_dir(candidate):
            raise ValueError(f"Cannot create a project inside an existing project workspace: {candidate}")


def create_project(
    source_path: Path,
    projects_dir: Path = DEFAULT_PROJECTS_DIR,
    source_language: str = "en",
    target_language: str = "zh-Hans",
    *,
    display_name: str | None = None,
) -> Path:
    source_path = source_path.resolve(strict=True)
    _assert_not_inside_project(projects_dir)
    try:
        source_format = SUPPORTED_FORMATS[source_path.suffix.lower()]
    except KeyError as error:
        raise ValueError("Input must be an EPUB or Markdown (.md) file") from error
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", source_path.stem).strip("-").lower()[:48] or "book"
    project = projects_dir / f"{slug}-{uuid.uuid4().hex[:8]}"
    projects_dir.mkdir(parents=True, exist_ok=True)
    staging = projects_dir / f".{uuid.uuid4().hex}.init"
    assets = []
    if source_format == "markdown":
        from private_translate.formats.markdown import MarkdownAdapter

        assets = MarkdownAdapter().import_file(source_path, source_language, target_language).assets
    else:
        from private_translate.formats.epub import EpubAdapter

        EpubAdapter().import_file(source_path, source_language, target_language)
    staging.mkdir()
    try:
        (staging / ".gitignore").write_text("*\n!.gitignore\n", encoding="utf-8")
        source_dir = staging / "source"
        source_dir.mkdir()
        for directory in ("work", "glossary", "qa", "state", "output"):
            (staging / directory).mkdir()
        source_file = source_dir / source_path.name
        shutil.copy2(source_path, source_file)
        for asset in assets:
            parsed = urlsplit(asset.path)
            if parsed.scheme or parsed.netloc or not parsed.path or parsed.path.startswith("/"):
                continue
            relative = Path(unquote(parsed.path))
            original = (source_path.parent / relative).resolve(strict=True)
            original.relative_to(source_path.parent.resolve())
            destination = (source_dir / relative).resolve()
            destination.relative_to(staging.resolve())
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(original, destination)
        write_json(staging / "project.json", {
            "schema_version": PROJECT_MANIFEST_SCHEMA_VERSION,
            "project_id": project.name,
            "display_name": (display_name or source_path.stem).strip() or project.name,
            "format": source_format,
            "source_language": source_language,
            "target_language": target_language,
            "bilingual": False,
            "source_file": f"source/{source_path.name}",
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        })
        glossary_header = ",".join(FIELDS) + "\n"
        (staging / "glossary" / "terms.csv").write_text(glossary_header, encoding="utf-8-sig")
        (staging / "glossary" / "candidates.csv").write_text(glossary_header, encoding="utf-8-sig")
        if shutil.which("git"):
            git_root = subprocess.run(
                ["git", "-C", str(staging), "rev-parse", "--show-toplevel"],
                capture_output=True, text=True,
            )
            if git_root.returncode == 0:
                repo_root = Path(git_root.stdout.strip()).resolve()
                relative_private_path = (staging.resolve() / "work" / "private-state.json").relative_to(repo_root)
                ignored = subprocess.run(
                    ["git", "-C", str(repo_root), "check-ignore", "--quiet", "--no-index", "--", relative_private_path.as_posix()]
                )
                if ignored.returncode == 1:
                    raise ValueError(f"Private project workspace is not ignored by Git: {project}")
                ignored.check_returncode()
        staging.rename(project)
        return project
    except BaseException:
        if staging.exists() and staging.resolve().is_relative_to(projects_dir.resolve()):
            shutil.rmtree(staging)
        raise


_PROTECTED_TOKEN = re.compile(r"⟦(/?)([PK])(\d+)⟧")


def _protected_tokens(text: str) -> list[str]:
    return [m.group(0) for m in _PROTECTED_TOKEN.finditer(text)]


def _markers_balanced(text: str) -> bool:
    stack: list[str] = []
    for match in _PROTECTED_TOKEN.finditer(text):
        closing, kind, ident = match.group(1), match.group(2), match.group(3)
        if kind == "K":
            if closing:
                return False
            continue
        if closing:
            if not stack or stack[-1] != ident:
                return False
            stack.pop()
        else:
            stack.append(ident)
    return not stack


def _mark_signature(mark: dict) -> str:
    payload = {k: v for k, v in mark.items() if k not in {"id", "xpath", "relative_path"}}
    return json.dumps(payload, sort_keys=True, ensure_ascii=False)


def _locator_key(unit: TranslationUnit) -> str:
    return json.dumps(unit.locator, sort_keys=True, ensure_ascii=False)


def _align_draft_target(source_unit: TranslationUnit, draft_unit: TranslationUnit) -> tuple[str | None, str]:
    draft_text = draft_unit.source_text
    if not draft_text or not draft_text.strip():
        return None, "unmatched"
    source_tokens = _protected_tokens(source_unit.source_text)
    draft_tokens = _protected_tokens(draft_text)
    source_marks = source_unit.metadata.get("marks") or []
    draft_marks = draft_unit.metadata.get("marks") or []

    if not source_marks and not draft_marks:
        if Counter(source_tokens) == Counter(draft_tokens) and _markers_balanced(draft_text):
            return draft_text, "exact"
        return None, "marker_mismatch"

    if (
        [(m["id"], _mark_signature(m)) for m in source_marks] == [(m["id"], _mark_signature(m)) for m in draft_marks]
        and Counter(source_tokens) == Counter(draft_tokens)
        and _markers_balanced(draft_text)
    ):
        return draft_text, "exact"

    src_by_sig: dict[str, list[str]] = {}
    dst_by_sig: dict[str, list[str]] = {}
    for mark in source_marks:
        src_by_sig.setdefault(_mark_signature(mark), []).append(mark["id"])
    for mark in draft_marks:
        dst_by_sig.setdefault(_mark_signature(mark), []).append(mark["id"])

    if set(src_by_sig) != set(dst_by_sig) or any(len(src_by_sig[sig]) != len(dst_by_sig[sig]) for sig in src_by_sig):
        return None, "marker_mismatch"

    id_map: dict[str, str] = {}
    for sig, src_ids in src_by_sig.items():
        for dst_id, src_id in zip(dst_by_sig[sig], src_ids, strict=True):
            id_map[dst_id] = src_id

    try:
        remapped = _PROTECTED_TOKEN.sub(
            lambda match: f"⟦{match.group(1)}{match.group(2)}{id_map[match.group(3)]}⟧",
            draft_text,
        )
    except KeyError:
        return None, "marker_mismatch"

    if Counter(_protected_tokens(remapped)) != Counter(source_tokens) or not _markers_balanced(remapped):
        return None, "marker_mismatch"
    return remapped, "remapped"


def import_draft_translation(
    project: Path,
    draft_path: Path,
    *,
    overwrite_existing: bool = False,
) -> dict:
    """Import an already-translated EPUB/Markdown draft into work/document.json so QA can start at Stage 3."""
    project = project.resolve(strict=True)
    draft_path = draft_path.resolve(strict=True)
    manifest = read_json(project / "project.json")
    expected_format = manifest["format"]
    draft_format = SUPPORTED_FORMATS.get(draft_path.suffix.lower())
    if draft_format != expected_format:
        raise ValueError(f"Draft file format ({draft_path.suffix}) must match project format ({expected_format})")

    request_path = project / "work" / "host" / "request.json"
    if request_path.is_file() and read_json(request_path).get("status") in {"awaiting_host", "results_ready"}:
        raise ValueError("Cannot import a draft translation while a host request is pending")

    if expected_format == "markdown":
        from private_translate.formats.markdown import MarkdownAdapter

        adapter = MarkdownAdapter()
    else:
        from private_translate.formats.epub import EpubAdapter

        adapter = EpubAdapter()

    document_path = project / "work" / "document.json"
    if document_path.is_file():
        document = Document.from_dict(read_json(document_path))
    else:
        source_file = project / manifest["source_file"]
        document = adapter.import_file(source_file, manifest["source_language"], manifest["target_language"])

    draft_doc = adapter.import_file(draft_path, manifest["source_language"], manifest["target_language"])
    draft_counts = Counter(_locator_key(unit) for unit in draft_doc.units)
    draft_by_locator = {
        _locator_key(unit): unit
        for unit in draft_doc.units
        if draft_counts[_locator_key(unit)] == 1
    }

    total_translatable = 0
    imported_exact = 0
    imported_remapped = 0
    unmatched = 0
    marker_mismatch = 0
    skipped_existing = 0
    changed_chapters: set[str] = set()

    for unit in document.units:
        if not unit.translatable:
            continue
        total_translatable += 1
        if unit.translation_status == "translated" and unit.target_text and not overwrite_existing:
            skipped_existing += 1
            continue
        draft_unit = draft_by_locator.get(_locator_key(unit))
        if draft_unit is None:
            unmatched += 1
            continue
        target, status = _align_draft_target(unit, draft_unit)
        if target is None:
            if status == "marker_mismatch":
                marker_mismatch += 1
            else:
                unmatched += 1
            continue
        if unit.target_text != target or unit.translation_status != "translated":
            changed_chapters.add(unit.section_id)
        unit.target_text = target
        unit.translation_status = "translated"
        unit.qa_status = "pending"
        unit.last_qa_target_hash = None
        unit.last_error = None
        if status == "exact":
            imported_exact += 1
        else:
            imported_remapped += 1

    write_json(document_path, document.to_dict())
    for chapter_id in changed_chapters:
        control = project / "qa" / "chapter-controls" / f"{chapter_id}.json"
        if control.is_file():
            record = read_json(control)
            record["latest_round_status"] = "STALE"
            write_json(control, record)
    consistency = project / "qa" / "book-consistency.json"
    if changed_chapters and consistency.is_file():
        report = read_json(consistency)
        report["status"] = "STALE"
        report["stale_chapters"] = sorted(set(report.get("stale_chapters", [])) | changed_chapters)
        write_json(consistency, report)

    state_path = project / "state" / "state.json"
    state = read_json(state_path) if state_path.is_file() else {}
    state.update({
        "last_run": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "status": "draft_imported",
        "draft_import": {
            "imported": imported_exact + imported_remapped,
            "imported_exact": imported_exact,
            "imported_remapped": imported_remapped,
            "pending": sum(
                1 for u in document.units
                if u.translatable and (u.target_text is None or u.translation_status != "translated")
            ),
        },
    })
    write_json(state_path, state)

    pending = sum(
        1 for u in document.units
        if u.translatable and (u.target_text is None or u.translation_status != "translated")
    )
    return {
        "project_id": manifest["project_id"],
        "draft_file": str(draft_path),
        "total_translatable": total_translatable,
        "imported": imported_exact + imported_remapped,
        "imported_exact": imported_exact,
        "imported_remapped": imported_remapped,
        "pending": pending,
        "unmatched": unmatched,
        "marker_mismatch": marker_mismatch,
        "skipped_existing": skipped_existing,
    }
