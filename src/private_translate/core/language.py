from __future__ import annotations

import json
import re
from pathlib import Path

from ..languages.en_zh_hans.draft import prior_usage, required_fixes, title_warning
from ..languages.en_zh_hans.numbers import reference_numbers_match


NUMBER_CHECKS = {"en_zh_hans_references_v1": reference_numbers_match}
DRAFT_CHECKS = {"en_zh_hans_reading_v2": required_fixes}
DRAFT_REFERENCES = {"en_zh_hans_reading_v2": (prior_usage, title_warning)}


def passage_checks(rows, checks):
    """Source cues for a full read. These are never issues or automatic edits."""
    return [{"units": ids, "check": hint} for pattern, hint in checks
            if (ids := [key for key, text in rows if re.search(pattern, text, re.IGNORECASE)])]


def load_language_package(source_language: str, target_language: str) -> dict:
    root = Path(__file__).resolve().parents[1] / "languages"
    for config_path in root.glob("*/config.json"):
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if (config["source_language"], config["target_language"]) == (source_language, target_language):
            config["package_path"] = str(config_path.parent)
            rule_names = ("translation", "review", "terminology", "proper_names", "style", "typography", "polysemy")
            rules = {
                name: (config_path.parent / f"{name}.md").read_text(encoding="utf-8").strip()
                for name in rule_names
            }
            config["language_rules"] = rules
            config["translation_prompt"] = "\n\n".join(rules[name] for name in rule_names if name != "review")
            config["review_rubric"] = "\n\n".join(rules[name] for name in rule_names if name != "translation")
            config["consistency_rubric"] = "\n\n".join(rules[name] for name in ("terminology", "proper_names", "style", "typography"))
            proposal_prompt = str(config.get("terminology_proposal_prompt", "")).strip()
            config["terminology_proposal_rubric"] = (
                f"{proposal_prompt}\n\n{rules['terminology']}" if proposal_prompt else rules["terminology"]
            )
            return config
    raise ValueError(f"No language package for {source_language} → {target_language}")
