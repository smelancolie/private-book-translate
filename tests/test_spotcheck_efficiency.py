import csv
import json
from pathlib import Path
import tempfile
import unittest
import uuid

from private_translate.core.execution import build_translation_task
from private_translate.core.glossary import FIELDS
from private_translate.core.language import load_language_package
from private_translate.core.model import Document, content_hash
from private_translate.core.pipeline import build_project, validate_project
from private_translate.core.project import create_project, defect_knowledge_path
from private_translate.core.providers import ProviderCapabilities
from private_translate.core.qa import validate_qa
from private_translate.core.spotcheck import (
    DEFAULT_PLANNED_ROUNDS, _stratum, close_spotcheck_defect_families,
)
from private_translate.core.state import read_json, write_json
from private_translate.host import (
    ModelRouting, advance_host_run, build_spotcheck_closure,
    finish_host_spotcheck, finish_host_spotcheck_repair,
    start_host_spotcheck, start_host_spotcheck_repair, submit_host_result,
)

import test_host_consistency as host_fixture


FAST_CAPS = ProviderCapabilities("local-host", "model-fast", 4000, 512, True, True)
STRONG_CAPS = ProviderCapabilities("local-host", "model-strong", 12000, 2048, True, True)


class EfficiencyWorker:
    def __init__(self):
        self.dispatched = []

    def execute(self, item, *, repair_prefix="精修："):
        task = item["task"]
        model = item["model"]
        self.dispatched.append((task["task_type"], model, item.get("tier"), task))
        task_type = task["task_type"]
        if task_type == "terminology":
            return {
                "schema_version": 1, "task_id": task["task_id"], "owner_id": task["owner_id"],
                "proposals": [{"source": s, "preferred_translation": f"术语：{s}"} for s in task["source_keys"]],
            }
        if task_type == "translation":
            units = {u["id"]: u for u in task["units"]}
            batch = task["context_capsule"].get("batch") or {}
            is_repair = bool(batch.get("spotcheck_findings") or batch.get("review_issues") or batch.get("consistency_issues"))
            prefix = repair_prefix if is_repair else ""
            return {
                "schema_version": 1, "patch_id": str(uuid.uuid4()),
                "task_id": task["task_id"], "task_type": "translation",
                "chapter_id": task["chapter_id"], "owner_id": task["owner_id"],
                "base_document_revision": task["base_document_revision"],
                "base_chapter_digest": task["base_chapter_digest"],
                "translations": [
                    {
                        "unit_id": uid,
                        "source_hash": units[uid]["source_hash"],
                        "target_text": f"{prefix}{self._translate(units[uid]['source_text'])}",
                    }
                    for uid in task["required_unit_ids"]
                ],
                "model": model,
            }
        if task_type == "chapter_review":
            return {
                "schema_version": 1, "task_id": task["task_id"],
                "chapter_id": task["chapter_id"], "reviewer_id": task["reviewer_id"],
                "translation_owner_id": task["translation_owner_id"],
                "base_chapter_digest": task["base_chapter_digest"],
                "target_digest": task["target_digest"],
                "issues": [], "summary": "Chapter review passed.",
            }
        if task_type == "book_consistency":
            return host_fixture.consistency_result(task, issues=[])
        raise AssertionError(f"Unexpected task type: {task_type}")

    @staticmethod
    def _translate(source_text: str) -> str:
        text = source_text.replace("North Star", "北极星").replace("Harbor Bell", "港钟")
        if text == source_text:
            return f"译文：{source_text}"
        return f"中文：{text}"


class SpotcheckEfficiencyTests(unittest.TestCase):
    def setUp(self):
        self.repo = Path(__file__).parents[1]
        temp_base = self.repo / ".test-tmp"
        temp_base.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="spotcheck-efficiency-", dir=temp_base)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.routing = ModelRouting.balanced(fast=FAST_CAPS, strong=STRONG_CAPS)

    def _create_project(self, markdown: str, terms: list[tuple[str, str]] | None = None) -> Path:
        source = self.root / f"book-{uuid.uuid4().hex}.md"
        source.write_text(markdown, encoding="utf-8")
        project = create_project(source, self.root / "projects")
        if terms:
            rows = [
                {
                    "source": src, "preferred_translation": pref, "category": "proper_name",
                    "status": "approved", "first_occurrence": "", "occurrence_count": "",
                    "notes": "", "forbidden_translations": "",
                }
                for src, pref in terms
            ]
            for name in ("terms.csv", "candidates.csv"):
                with (project / "glossary" / name).open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.DictWriter(stream, fieldnames=FIELDS)
                    writer.writeheader()
                    writer.writerows(rows)
        return project

    def _run_to_spotcheck_pending(self, project: Path, worker: EfficiencyWorker) -> dict:
        request = advance_host_run(project, routing=self.routing)
        for _ in range(120):
            if request["status"] == "terminology_ready":
                request = advance_host_run(project)
                continue
            if request["status"] != "awaiting_host":
                break
            for item in request["tasks"]:
                submit_host_result(project, worker.execute(item))
            request = advance_host_run(project)
        self.assertEqual(request["status"], "spotcheck_pending")
        return request

    def test_shift_left_injects_defect_knowledge_into_translation_and_chapter_review(self):
        project = self._create_project("# Chapter 1\n\nThe morning light reached the harbour.\n")
        knowledge_path = defect_knowledge_path(project)
        knowledge_path.parent.mkdir(parents=True, exist_ok=True)
        rule_line = "- **mechanical_literalism**: Prefer natural Chinese motion verbs such as 洒过 instead of literal 到达."
        knowledge_path.write_text(f"# Validated rules\n\n{rule_line}\n", encoding="utf-8")

        worker = EfficiencyWorker()
        self._run_to_spotcheck_pending(project, worker)

        translation_tasks = [task for ttype, _, _, task in worker.dispatched if ttype == "translation"]
        review_tasks = [task for ttype, _, _, task in worker.dispatched if ttype == "chapter_review"]
        self.assertTrue(translation_tasks)
        self.assertTrue(review_tasks)
        self.assertIn(rule_line, translation_tasks[0]["translation_quality_rules"])
        self.assertIn(rule_line, review_tasks[0]["context_capsule"]["quality_rules"])
        rubric = load_language_package("en", "zh-Hans")["review_rubric"]
        for keyword in ("mechanical_literalism", "source_syntax", "dialogue_stiffness"):
            self.assertIn(keyword, rubric)

    def test_advisory_finding_passes_without_rework_loop_when_scores_meet_threshold(self):
        project = self._create_project("# Chapter 1\n\nThe lantern shone beside the bridge.\n\nThe water stayed calm.\n")
        worker = EfficiencyWorker()
        self._run_to_spotcheck_pending(project, worker)

        req = start_host_spotcheck(project, seed=17, reviewer_a_id="worker:a", reviewer_b_id="worker:b")
        self.assertEqual(read_json(project / "qa/spotcheck/active.json")["planned_rounds"], DEFAULT_PLANNED_ROUNDS)
        for index, item in enumerate(req["tasks"]):
            task = item["task"]
            sample_id = task["assigned_samples"][0]["unit_id"]
            findings = []
            if index == 0:
                findings = [{
                    "unit_id": sample_id,
                    "family_id": "minor-cadence-note",
                    "category": "style",
                    "severity": "advisory",
                    "description": "Slightly tighter rhythm is possible, though current phrasing is already natural.",
                    "reusable_rule": "",
                }]
            submit_host_result(project, {
                "schema_version": 1, "task_id": task["task_id"], "round_id": task["round_id"],
                "reviewer_id": task["reviewer_id"],
                "scores": {s["unit_id"]: 95 for s in task["assigned_samples"]},
                "findings": findings, "style_debt_count": 0,
            })
        finished = finish_host_spotcheck(project)
        self.assertEqual(finished["result"]["status"], "PASS")
        self.assertEqual(len(finished["result"]["advisory_findings"]), 1)
        round_dir = project / "qa/spotcheck/runs" / read_json(project / "qa/spotcheck/active.json")["run_id"] / "round-0001"
        self.assertFalse((round_dir / "closure-required.json").exists())

        # An advisory finding cannot bypass a failing score (< 88).
        req2 = start_host_spotcheck(project, seed=18, reviewer_a_id="worker:a", reviewer_b_id="worker:b", planned_rounds=8)
        self.assertEqual(read_json(project / "qa/spotcheck/active.json")["planned_rounds"], 8)
        for index, item in enumerate(req2["tasks"]):
            task = item["task"]
            scores = {s["unit_id"]: 95 for s in task["assigned_samples"]}
            findings = []
            if index == 0:
                low_id = task["assigned_samples"][0]["unit_id"]
                scores[low_id] = 85
                findings = [{
                    "unit_id": low_id, "family_id": "low-score-note", "category": "style",
                    "severity": "advisory", "description": "Score fell below minimum threshold.", "reusable_rule": "",
                }]
            submit_host_result(project, {
                "schema_version": 1, "task_id": task["task_id"], "round_id": task["round_id"],
                "reviewer_id": task["reviewer_id"], "scores": scores, "findings": findings, "style_debt_count": 0,
            })
        self.assertEqual(finish_host_spotcheck(project)["result"]["status"], "FAIL")

    def test_incremental_book_consistency_skips_non_term_edits_and_unchanged_terms(self):
        markdown = (
            "# Chapter 1\n\n"
            "North Star shines over the bay.\n\n"
            "North Star guides every vessel.\n\n"
            "An ordinary sentence without any glossary term.\n\n"
            "# Chapter 2\n\n"
            "Harbor Bell rings at dawn.\n\n"
            "Harbor Bell rings at dusk.\n"
        )
        project = self._create_project(markdown, terms=[("North Star", "北极星"), ("Harbor Bell", "港钟")])
        worker1 = EfficiencyWorker()
        self._run_to_spotcheck_pending(project, worker1)

        # Edit ONLY the non-term ordinary sentence in Chapter 1.
        document = Document.from_dict(read_json(project / "work/document.json"))
        ordinary = next(u for u in document.units if "ordinary sentence" in u.source_text)
        ordinary.target_text = "普通句子的润色版本。"
        ordinary.qa_status = "pending"
        ordinary.last_qa_target_hash = None
        write_json(project / "work/document.json", document.to_dict())

        worker2 = EfficiencyWorker()
        self._run_to_spotcheck_pending(project, worker2)
        dispatched_types_2 = [ttype for ttype, _, _, _ in worker2.dispatched]
        self.assertEqual(set(dispatched_types_2), {"chapter_review"})
        self.assertNotIn("book_consistency", dispatched_types_2)
        validate_qa(project, Document.from_dict(read_json(project / "work/document.json")))

        # Edit ONLY one North Star sentence; Harbor Bell must not be re-dispatched.
        document = Document.from_dict(read_json(project / "work/document.json"))
        ns_unit = next(u for u in document.units if "North Star shines" in u.source_text)
        ns_unit.target_text = "中文：北极星照耀海湾。"
        ns_unit.qa_status = "pending"
        ns_unit.last_qa_target_hash = None
        write_json(project / "work/document.json", document.to_dict())

        worker3 = EfficiencyWorker()
        self._run_to_spotcheck_pending(project, worker3)
        consistency_terms = [
            json.loads(task["context_capsule"]["batch"]["section_context"])["candidate_term"]
            for ttype, _, _, task in worker3.dispatched if ttype == "book_consistency"
        ]
        self.assertEqual(consistency_terms, ["North Star"])

    def test_scoped_strata_and_host_batch_repair_close_defect_without_auditing_unrelated_strata(self):
        markdown = (
            "# Chapter 1\n\n"
            "The quiet road wound past the stone bridge.\n\n"
            "| Column | Value |\n"
            "| --- | --- |\n"
            "| Alpha | 10 |\n"
        )
        project = self._create_project(markdown)
        worker = EfficiencyWorker()
        self._run_to_spotcheck_pending(project, worker)

        # Round 1: report a blocking paragraph defect.
        req = start_host_spotcheck(project, seed=21, reviewer_a_id="worker:a", reviewer_b_id="worker:b")
        para_sample = next(
            s for item in req["tasks"] for s in item["task"]["assigned_samples"]
            if s["stratum"] == "paragraph"
        )
        for item in req["tasks"]:
            task = item["task"]
            sample_ids = {s["unit_id"] for s in task["assigned_samples"]}
            findings = []
            if para_sample["unit_id"] in sample_ids:
                findings = [{
                    "unit_id": para_sample["unit_id"],
                    "family_id": "literal-winding-verb",
                    "category": "mechanical_literalism",
                    "severity": "blocking",
                    "description": "Mechanical verb calque in narrative paragraph.",
                    "reusable_rule": "Render spatial motion verbs idiomatically in Chinese prose.",
                }]
            submit_host_result(project, {
                "schema_version": 1, "task_id": task["task_id"], "round_id": task["round_id"],
                "reviewer_id": task["reviewer_id"],
                "scores": {s["unit_id"]: 90 for s in task["assigned_samples"]},
                "findings": findings, "style_debt_count": 1 if findings else 0,
            })
        finished = finish_host_spotcheck(project)
        self.assertEqual(finished["result"]["round_status"], "DEFECT_FOUND")

        # Batch repair via host helper uses the strong repair slot.
        repair_req = start_host_spotcheck_repair(project)
        self.assertEqual(repair_req["operation"], "spotcheck_repair")
        self.assertTrue(repair_req["tasks"])
        for item in repair_req["tasks"]:
            self.assertEqual(item["model"], "model-strong")
            self.assertEqual(item["tier"], "strong")
            submit_host_result(project, worker.execute(item, repair_prefix="润色修复："))
        repair_done = finish_host_spotcheck_repair(project)
        self.assertIn(para_sample["unit_id"], repair_done["fixed_units"])

        # Incremental Stage 3 recheck passes after repair.
        self._run_to_spotcheck_pending(project, worker)

        # Build closure automatically scoped ONLY to ["paragraph"] (tables are not forced into audit_results).
        round_dir, closure = build_spotcheck_closure(
            project,
            audit_method="Audited all narrative paragraphs across the book for spatial motion calques.",
        )
        family = closure["families"][0]
        self.assertEqual(family["scope_strata"], ["paragraph"])
        document = Document.from_dict(read_json(project / "work/document.json"))
        table_unit_ids = {u.id for u in document.units if _stratum(u) == "table"}
        self.assertTrue(table_unit_ids)
        self.assertFalse(table_unit_ids & set(family["audit_results"]))

        # Omitting the reported stratum is still rejected.
        bad_closure = {**closure, "families": [{**family, "scope_strata": ["table"]}]}
        with self.assertRaisesRegex(ValueError, "must cover every reported defect stratum"):
            close_spotcheck_defect_families(project, document, round_dir, bad_closure)

        closed = close_spotcheck_defect_families(project, document, round_dir, closure)
        self.assertEqual(closed["round_status"], "DEFECT_FOUND")
        self.assertEqual(closed["quality_rules_added"], 1)

        # Two consecutive clean rounds then pass build + validate.
        for seed in (22, 23):
            r = start_host_spotcheck(project, seed=seed, reviewer_a_id="worker:a", reviewer_b_id="worker:b")
            for item in r["tasks"]:
                task = item["task"]
                submit_host_result(project, {
                    "schema_version": 1, "task_id": task["task_id"], "round_id": task["round_id"],
                    "reviewer_id": task["reviewer_id"],
                    "scores": {s["unit_id"]: 96 for s in task["assigned_samples"]},
                    "findings": [], "style_debt_count": 0,
                })
            self.assertEqual(finish_host_spotcheck(project)["result"]["status"], "PASS")
        build_project(project)
        validate_project(project)


if __name__ == "__main__":
    unittest.main()
