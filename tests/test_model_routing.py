from collections import defaultdict
from pathlib import Path
import tempfile
import unittest
import uuid

from private_translate.core.batching import provider_budgets, task_input_tokens
from private_translate.core.language import load_language_package
from private_translate.core.pipeline import build_project, validate_project
from private_translate.core.project import create_project
from private_translate.core.providers import ProviderCapabilities
from private_translate.core.routing import (
    ModelRouting, ModelSlot, load_project_routing, save_project_routing,
)
from private_translate.core.state import read_json
from private_translate.host import (
    advance_host_run, finish_host_spotcheck, start_host_spotcheck, submit_host_result,
)

import test_host_consistency as host_fixture


FAST_CAPS = ProviderCapabilities("local-host", "model-fast", 3000, 256, True, True)
STANDARD_CAPS = ProviderCapabilities("local-host", "model-standard", 6000, 1024, True, True)
STRONG_CAPS = ProviderCapabilities("local-host", "model-strong", 12000, 2048, True, True)


class RoutingWorker:
    def __init__(self, *, trigger_chapter_issue=True, trigger_consistency_issue=True):
        self.trigger_chapter_issue = trigger_chapter_issue
        self.trigger_consistency_issue = trigger_consistency_issue
        self.dispatched = []

    def execute(self, item):
        task = item["task"]
        model = item["model"]
        tier = item.get("tier")
        self.dispatched.append((self._slot_key(task), model, tier, task))
        task_type = task["task_type"]
        if task_type == "terminology":
            return {
                "schema_version": 1, "task_id": task["task_id"], "owner_id": task["owner_id"],
                "proposals": [
                    {"source": source, "preferred_translation": host_fixture.PREFERRED if source.casefold() == host_fixture.TERM.casefold() else f"术语：{source}"}
                    for source in task["source_keys"]
                ],
            }
        if task_type == "translation":
            batch = task["context_capsule"].get("batch", {})
            units = {unit["id"]: unit for unit in task["units"]}
            if batch.get("consistency_issues"):
                prefix = "统一："
            elif batch.get("review_issues"):
                prefix = "精修："
            else:
                prefix = ""
            return {
                "schema_version": 1,
                "patch_id": str(uuid.uuid4()),
                "task_id": task["task_id"],
                "task_type": "translation",
                "chapter_id": task["chapter_id"],
                "owner_id": task["owner_id"],
                "base_document_revision": task["base_document_revision"],
                "base_chapter_digest": task["base_chapter_digest"],
                "translations": [
                    {
                        "unit_id": unit_id,
                        "source_hash": units[unit_id]["source_hash"],
                        "target_text": f"{prefix}{host_fixture.translate(units[unit_id]['source_text'], preferred=True)}",
                    }
                    for unit_id in task["required_unit_ids"]
                ],
                "model": model,
            }
        if task_type == "chapter_review":
            issues = []
            if self.trigger_chapter_issue:
                self.trigger_chapter_issue = False
                issues = [{
                    "unit_id": task["target_units"][0]["unit_id"],
                    "category": "readability",
                    "severity": "major",
                    "description": "Needs higher-tier polish",
                    "suggested_fix": "Polish phrasing in natural Simplified Chinese.",
                }]
            return {
                "schema_version": 1,
                "task_id": task["task_id"],
                "chapter_id": task["chapter_id"],
                "reviewer_id": task["reviewer_id"],
                "translation_owner_id": task["translation_owner_id"],
                "base_chapter_digest": task["base_chapter_digest"],
                "target_digest": task["target_digest"],
                "issues": issues,
                "summary": "Reviewed chapter quality.",
            }
        if task_type == "book_consistency":
            issues = []
            if self.trigger_consistency_issue:
                self.trigger_consistency_issue = False
                issues = [{
                    "unit_id": task["target_units"][0]["unit_id"],
                    "category": "terminology",
                    "severity": "major",
                    "description": "Term rendering needs consistency adjustment",
                    "suggested_fix": f"Ensure consistent use of {host_fixture.PREFERRED}.",
                }]
            return host_fixture.consistency_result(task, issues=issues)
        if task_type == "spotcheck":
            return {
                "schema_version": 1, "task_id": task["task_id"], "round_id": task["round_id"],
                "reviewer_id": task["reviewer_id"],
                "scores": {sample["unit_id"]: 96 for sample in task["assigned_samples"]},
                "findings": [], "style_debt_count": 0,
            }
        raise AssertionError(f"Unexpected task type: {task_type}")

    @staticmethod
    def _slot_key(task):
        task_type = task["task_type"]
        if task_type == "translation":
            batch = task["context_capsule"].get("batch", {})
            if batch.get("review_issues"):
                return "repair_chapter"
            if batch.get("consistency_issues"):
                return "repair_consistency"
        return task_type


class ModelRoutingTests(unittest.TestCase):
    def setUp(self):
        self.repo = Path(__file__).parents[1]
        temp_base = self.repo / ".test-tmp"
        temp_base.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="model-routing-", dir=temp_base)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def _project(self, counts=(4, 4), *, approved_term=True, with_unproposed_term=False):
        markdown = host_fixture.HostConsistencyTests._book(counts)
        if with_unproposed_term:
            markdown += "\n\nSilver Harbor welcomed ships. Silver Harbor stayed bright. Silver Harbor closed at dusk.\n"
        source = self.root / f"book-{uuid.uuid4().hex}.md"
        source.write_text(markdown, encoding="utf-8")
        project = create_project(source, self.root / "projects")
        if approved_term:
            host_fixture.HostConsistencyTests._write_glossary(project, host_fixture.PREFERRED)
        return project

    def _run_to_spotcheck_pending(self, project, routing, worker, *, reuse_saved_after_first=False):
        request = advance_host_run(project, routing=routing)
        for _ in range(120):
            if request["status"] == "terminology_ready":
                request = advance_host_run(project) if reuse_saved_after_first else advance_host_run(project, routing=routing)
                continue
            if request["status"] != "awaiting_host":
                break
            for item in request["tasks"]:
                submit_host_result(project, worker.execute(item))
            request = advance_host_run(project) if reuse_saved_after_first else advance_host_run(project, routing=routing)
        self.assertEqual(request["status"], "spotcheck_pending")
        return request

    def test_balanced_preset_routes_all_six_slots_and_persists_spotcheck_model(self):
        routing = ModelRouting.balanced(fast=FAST_CAPS, standard=STANDARD_CAPS, strong=STRONG_CAPS)
        self.assertEqual(routing.preset, "balanced")
        self.assertEqual(routing.terminology.model, "model-fast")
        self.assertEqual(routing.book_consistency.model, "model-fast")
        self.assertEqual(routing.translation.model, "model-standard")
        self.assertEqual(routing.chapter_review.model, "model-strong")
        self.assertEqual(routing.repair.model, "model-strong")
        self.assertEqual(routing.spotcheck.model, "model-strong")

        project = self._project(with_unproposed_term=True)
        worker = RoutingWorker(trigger_chapter_issue=True, trigger_consistency_issue=True)
        self._run_to_spotcheck_pending(project, routing, worker, reuse_saved_after_first=True)

        loaded = load_project_routing(project)
        self.assertEqual(loaded, routing)

        seen_by_slot = defaultdict(set)
        for slot_key, model, tier, _ in worker.dispatched:
            seen_by_slot[slot_key].add((model, tier))

        self.assertEqual(seen_by_slot["terminology"], {("model-fast", "fast")})
        self.assertEqual(seen_by_slot["translation"], {("model-standard", "standard")})
        self.assertEqual(seen_by_slot["chapter_review"], {("model-strong", "strong")})
        self.assertEqual(seen_by_slot["book_consistency"], {("model-fast", "fast")})
        self.assertEqual(seen_by_slot["repair_chapter"], {("model-strong", "strong")})
        self.assertEqual(seen_by_slot["repair_consistency"], {("model-strong", "strong")})

        # Spotcheck inherits routing.spotcheck without needing an explicit model= argument.
        for seed in (17, 18):
            spot_req = start_host_spotcheck(
                project, seed=seed, reviewer_a_id="worker:spot-a", reviewer_b_id="worker:spot-b",
            )
            self.assertEqual(len(spot_req["tasks"]), 2)
            for item in spot_req["tasks"]:
                self.assertEqual(item["model"], "model-strong")
                self.assertEqual(item["tier"], "strong")
                self.assertEqual(item["task"]["model"], "model-strong")
                submit_host_result(project, worker.execute(item))
            self.assertEqual(finish_host_spotcheck(project)["result"]["status"], "PASS")

        build_project(project)
        validate_project(project)
        self.assertEqual(read_json(project / "state/state.json")["status"], "complete")

    def test_economy_preset_translates_with_fast_and_repairs_with_strong_under_own_budgets(self):
        routing = ModelRouting.economy(fast=FAST_CAPS, strong=STRONG_CAPS)
        project = self._project(counts=(10, 10))
        worker = RoutingWorker(trigger_chapter_issue=True, trigger_consistency_issue=True)
        self._run_to_spotcheck_pending(project, routing, worker)

        language = load_language_package("en", "zh-Hans")
        fast_trans_budget = provider_budgets(FAST_CAPS, language)["translation_batch_target_tokens"]
        fast_review_budget = provider_budgets(FAST_CAPS, language)["review_batch_target_tokens"]
        strong_review_budget = provider_budgets(STRONG_CAPS, language)["review_batch_target_tokens"]
        strong_fix_budget = provider_budgets(STRONG_CAPS, language)["translation_batch_target_tokens"]

        by_slot = defaultdict(list)
        for slot_key, model, tier, task in worker.dispatched:
            by_slot[slot_key].append((model, tier, task))

        self.assertTrue(all(model == "model-fast" and tier == "fast" for model, tier, _ in by_slot["translation"]))
        self.assertTrue(all(model == "model-fast" and tier == "fast" for model, tier, _ in by_slot["book_consistency"]))
        self.assertTrue(all(model == "model-strong" and tier == "strong" for model, tier, _ in by_slot["chapter_review"]))
        self.assertTrue(all(model == "model-strong" and tier == "strong" for model, tier, _ in by_slot["repair_chapter"]))
        self.assertTrue(all(model == "model-strong" and tier == "strong" for model, tier, _ in by_slot["repair_consistency"]))

        for _, _, task in by_slot["translation"]:
            self.assertLessEqual(task_input_tokens(task), fast_trans_budget)
        for _, _, task in by_slot["book_consistency"]:
            self.assertLessEqual(task_input_tokens(task), fast_review_budget)
        for _, _, task in by_slot["chapter_review"]:
            self.assertLessEqual(task_input_tokens(task), strong_review_budget)
        for _, _, task in by_slot["repair_chapter"] + by_slot["repair_consistency"]:
            self.assertLessEqual(task_input_tokens(task), strong_fix_budget)

    def test_changing_consistency_model_only_reaudits_book_consistency_not_chapters(self):
        fast_v1 = ProviderCapabilities("local-host", "model-fast-v1", 4000, 512, True, True)
        fast_v2 = ProviderCapabilities("local-host", "model-fast-v2", 4000, 512, True, True)
        routing_v1 = ModelRouting.balanced(fast=fast_v1, standard=STANDARD_CAPS, strong=STRONG_CAPS)
        routing_v2 = ModelRouting.balanced(fast=fast_v2, standard=STANDARD_CAPS, strong=STRONG_CAPS)

        project = self._project(with_unproposed_term=True)
        worker_v1 = RoutingWorker(trigger_chapter_issue=False, trigger_consistency_issue=False)
        self._run_to_spotcheck_pending(project, routing_v1, worker_v1)

        worker_v2 = RoutingWorker(trigger_chapter_issue=False, trigger_consistency_issue=False)
        self._run_to_spotcheck_pending(project, routing_v2, worker_v2)

        dispatched_types = {slot_key for slot_key, _, _, _ in worker_v2.dispatched}
        self.assertEqual(dispatched_types, {"book_consistency"})
        self.assertTrue(all(model == "model-fast-v2" and tier == "fast" for _, model, tier, _ in worker_v2.dispatched))

    def test_legacy_capabilities_inherit_model_without_hardcoded_luna_fallback(self):
        project = self._project(counts=(2,))
        caps = ProviderCapabilities("custom-host", "my-custom-model", 8000, 1024, True, True)
        request = advance_host_run(project, capabilities=caps)
        self.assertEqual(request["status"], "awaiting_host")
        self.assertEqual(request["tasks"][0]["model"], "my-custom-model")
        self.assertEqual(request["tasks"][0]["tier"], "strong")
        self.assertNotEqual(request["tasks"][0]["model"], "gpt-6-luna-max")

        fresh_project = self._project(counts=(2,))
        with self.assertRaisesRegex(ValueError, "Spotcheck requires model= or a configured project ModelRouting"):
            start_host_spotcheck(
                fresh_project, seed=17, reviewer_a_id="worker:a", reviewer_b_id="worker:b",
            )

        with self.assertRaisesRegex(ValueError, "not both"):
            advance_host_run(project, capabilities=caps, routing=ModelRouting.single(caps))

    def test_routing_overrides_and_serialization_roundtrip(self):
        custom_term = ProviderCapabilities("local-host", "model-lite", 4000, 512, True, True)
        routing = ModelRouting.from_preset(
            "balanced", fast=FAST_CAPS, strong=STRONG_CAPS,
            terminology=ModelSlot("fast", custom_term),
        )
        self.assertEqual(routing.preset, "balanced+custom")
        self.assertEqual(routing.terminology.model, "model-lite")
        self.assertEqual(routing.translation.model, "model-strong")
        self.assertEqual(routing.translation.tier, "strong")

        project = self._project(counts=(2,))
        save_project_routing(project, routing)
        self.assertEqual(load_project_routing(project), routing)


if __name__ == "__main__":
    unittest.main()
