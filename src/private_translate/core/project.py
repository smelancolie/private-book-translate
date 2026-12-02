from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import subprocess
import uuid
from urllib.parse import unquote, urlsplit

from .glossary import FIELDS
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
        (staging / "glossary" / "terms.csv").write_text(glossary_header, encoding="utf-8")
        (staging / "glossary" / "candidates.csv").write_text(glossary_header, encoding="utf-8")
        if shutil.which("git"):
            git_root = subprocess.run(
                ["git", "-C", str(staging), "rev-parse", "--show-toplevel"],
                capture_output=True, text=True,
            )
            if git_root.returncode == 0:
                relative_private_path = (staging / "work" / "private-state.json").relative_to(git_root.stdout.strip())
                ignored = subprocess.run(
                    ["git", "-C", git_root.stdout.strip(), "check-ignore", "--quiet", "--no-index", "--", relative_private_path.as_posix()]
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
