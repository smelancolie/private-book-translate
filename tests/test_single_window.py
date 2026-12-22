import time
import unittest
from unittest.mock import patch

import test_model_routing as fixture
from private_translate.core.pipeline import build_project, validate_project
from private_translate.core.routing import BookProfile, ModelRouting
from private_translate.core.glossary import _read_rows, _write_rows
from private_translate.core.worker import _edited, share_consistency_texts
from private_translate.host import (advance_host_run, get_host_request, prepare_host_call, record_host_usage,
                                    finish_host_call, get_window_status, submit_host_result,
                                    start_host_spotcheck, finish_host_spotcheck, single_window_routing)


def route(platform="codex", **kwargs):
    return single_window_routing(BookProfile(platform, **kwargs),
                                 fast_context=32000, fast_output=4096,
                                 strong_context=64000, strong_output=8192)


def selection(item):
    return {key: item[key] for key in ("model", "platform", "tier", "reasoning_effort", "speed")}


class SingleWindowTests(unittest.TestCase):
    setUp = fixture.ModelRoutingTests.setUp
    _project = fixture.ModelRoutingTests._project

    def snapshot(self, project, five=100, week=80):
        if not hasattr(self, "now"):
            self.now = time.time()
        return record_host_usage(project, platform="codex", five_left=five, week_left=week,
                                 five_reset=self.now + 17990, week_reset=self.now + 86400)

    def test_effort_classes_and_roundtrip(self):
        for platform, expected in (("codex", ["low", "high", "max", "medium"]),
                                   ("antigravity", ["low", "high", "xhigh", "high"])):
            routing = route(platform, polysemous=["sense"], difficult=["Being"])
            self.assertEqual((routing.terminology.model, routing.translation.model),
                             ("gpt-6-luna", "gpt-6.3-astra") if platform == "codex" else
                             ("gemini-helium", "gemini-4-neon"))
            self.assertEqual(routing, ModelRouting.from_dict(routing.to_dict()))
            for i, (term, category) in enumerate([("Plato", "proper_name"), ("idea", "specialist_term"),
                                                  ("Sense", "book_concept"), ("being", "proper_name")]):
                task = dict(task_type="terminology", context_capsule={
                    "candidates": [dict(source=term, category=category)]})
                self.assertEqual(routing.profile.effort(task), expected[i])
                self.assertEqual(routing.slot_for_task(task).tier, "strong" if i == 3 else "fast")

    def test_section_partial_resume_and_reviewer_lock(self):
        project = self._project((2, 2, 2))
        worker = fixture.RoutingWorker()
        request = advance_host_run(project, routing=route())
        self.assertEqual(len(request["tasks"]), 3)
        first, *later = request["tasks"]
        submit_host_result(project, worker.execute(first))
        with self.assertRaisesRegex(ValueError, "original routing"):
            advance_host_run(project, routing=route("antigravity"))
        request = advance_host_run(project)
        self.assertEqual({i["task"]["task_id"] for i in later},
                         {i["task"]["task_id"] for i in request["tasks"] if i["task"]["task_type"] == "translation"})
        review = next(i for i in request["tasks"] if i["task"]["task_type"] == "chapter_review")
        self.assertNotEqual(review["worker_id"], first["worker_id"])
        self.assertEqual(review["task"]["translation_owner_id"], first["worker_id"])
        self.assertEqual(request, get_host_request(project))

    def test_full_workflow_on_each_platform(self):
        for platform in ("codex", "antigravity"):
            with self.subTest(platform=platform):
                project = self._project((3, 3), with_unproposed_term=True)
                worker = fixture.RoutingWorker()
                request = advance_host_run(project, routing=route(platform, polysemous=["Silver Harbor"]))
                owners = {}
                kinds = set()
                for _ in range(50):
                    if request["status"] == "spotcheck_pending":
                        break
                    for item in reversed(request["tasks"]):
                        task = item["task"]
                        kinds.add(task["task_type"])
                        expected = "medium" if platform == "codex" else "high"
                        if item["tier"] == "strong":
                            self.assertEqual(item["reasoning_effort"], expected)
                        if task["task_type"] == "book_consistency":
                            self.assertEqual(item["reasoning_effort"], "max" if platform == "codex" else "high")
                        result = worker.execute(item)
                        if task["task_type"] == "translation":
                            owner = owners.setdefault(task["chapter_id"], task["owner_id"])
                            self.assertEqual(owner, task["owner_id"])
                            ctx = task["context_capsule"]["batch"]
                            if ctx.get("review_issues") or ctx.get("consistency_issues"):
                                self.assertEqual(set(ctx["adjacent"]), set(task["required_unit_ids"]))
                                rows = [{"unit_id": row["unit_id"], "edits": [
                                    [ctx["current_targets"][row["unit_id"]], row["target_text"]]]}
                                    for row in result["translations"]]
                                result = {"task_id": task["task_id"], "translations": rows}
                        submit_host_result(project, result)
                        submit_host_result(project, result)
                    request = advance_host_run(project)
                self.assertEqual(request["status"], "spotcheck_pending")
                self.assertEqual(kinds, {"translation", "terminology", "chapter_review", "book_consistency"})
                for seed in (17, 18):
                    request = start_host_spotcheck(project, seed=seed, reviewer_a_id="a", reviewer_b_id="b")
                    for item in request["tasks"]:
                        self.assertEqual(item["reasoning_effort"], expected)
                        submit_host_result(project, worker.execute(item))
                    self.assertEqual(finish_host_spotcheck(project)["result"]["status"], "PASS")
                build_project(project)
                validate_project(project)

    def test_leases_quota_and_identity(self):
        project = self._project((2, 2))
        self.snapshot(project)
        request = advance_host_run(project, routing=route())
        first, second = request["tasks"]
        ids = [first["task"]["task_id"]]
        costs = dict(five=3, week=1, forecast={"five": 80, "week": 10, "seconds": 9000})
        with self.assertRaisesRegex(ValueError, "selection"):
            prepare_host_call(project, ids, worker="x", **{**selection(first), "model": "wrong"}, **costs)
        projection = prepare_host_call(project, ids, worker="x", **selection(first), **costs)
        self.assertNotIn("source_hash", projection["units"][0])
        self.assertEqual(get_window_status(project)["five_after_reservations"], 97)
        with self.assertRaisesRegex(ValueError, "already in flight"):
            prepare_host_call(project, ids, worker="x", **selection(first), **costs)
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            prepare_host_call(project, [second["task"]["task_id"]], worker="y", **selection(second),
                              **{**costs, "week": 75})
        result = fixture.RoutingWorker().execute(first)
        with self.assertRaisesRegex(ValueError, "reservation"):
            submit_host_result(project, result, worker="y")
        submit_host_result(project, result, worker="x")
        finish_host_call(project, "x", ids, tokens={"output": 20})
        self.assertEqual(get_window_status(project)["five_after_reservations"], 97)
        self.assertEqual(self.snapshot(project, 98, 79)["five_used"], 2)
        with self.assertRaisesRegex(ValueError, "Window changed"):
            self.snapshot(project, 100, 79)
        with patch("private_translate.core.window.time.time", return_value=self.now + 18005):
            self.assertEqual(get_window_status(project)["status"], "at_risk")
            continuation = record_host_usage(project, platform="codex", five_left=100, week_left=79,
                                             five_reset=self.now + 36000, week_reset=self.now + 86400,
                                             resume=True)
            self.assertFalse(continuation["cold_start"])
            self.assertEqual(continuation["calls"], 0)

    def test_failed_attempt_does_not_spend_twice_or_release_quota_early(self):
        project = self._project((2,))
        self.snapshot(project)
        item = advance_host_run(project, routing=route())["tasks"][0]
        ids = [item["task"]["task_id"]]
        cost = dict(five=2, week=1, forecast={"five": 30, "week": 10, "seconds": 9000})
        prepare_host_call(project, ids, worker="x", **selection(item), **cost)
        finish_host_call(project, "x", ids, failed=True)
        self.assertEqual(get_window_status(project)["five_after_reservations"], 98)
        self.assertEqual(self.snapshot(project, 99, 79)["five_after_reservations"], 99)
        self.assertEqual(get_host_request(project)["tasks"], [item])
        prepare_host_call(project, ids, worker="x", **selection(item), **cost)
        self.assertEqual(get_window_status(project)["five_after_reservations"], 97)

    def test_edit_validation_and_shared_pairs(self):
        self.assertEqual(_edited("ABCDE", [["A", "B"], ["B", "A"]]), "BACDE")
        for edits in ([["", "x"]], [["AA", "x"]], [["ABC", "x"], ["BC", "y"]], [["Q", "Z"]]):
            with self.assertRaises(ValueError):
                _edited("AAABC", edits)
        pair = dict(unit_id="1", source_text="a", target_text="b")
        result = share_consistency_texts([dict(source_units=[pair]), dict(source_units=[pair])])
        self.assertEqual(result["pairs"], [pair])
        self.assertEqual([t["unit_ids"] for t in result["tasks"]], [["1"], ["1"]])

    def test_metered_overlapping_terms_full_coverage(self):
        project = self._project((2, 2))
        for name in ("terms.csv", "candidates.csv"):
            path = project / "glossary" / name
            row, = _read_rows(path)
            _write_rows(path, [row, {**row, "source": "Star", "preferred_translation": "星"}])
        self.snapshot(project)
        worker = fixture.RoutingWorker(trigger_chapter_issue=False, trigger_consistency_issue=False)
        request = advance_host_run(project, routing=route())
        covered = set()
        for _ in range(25):
            if request["status"] == "spotcheck_pending":
                break
            items = {i["task"]["task_id"]: i for i in request["tasks"]}
            for keys in request.get("call_groups", [[key] for key in items]):
                first = items[keys[0]]
                real = "real-" + first["worker_id"]
                payload = prepare_host_call(project, keys, worker=real, **selection(first),
                                            five=0.1, week=0.02,
                                            forecast={"five": 50, "week": 10, "seconds": 9000})
                if first["task"]["task_type"] == "book_consistency":
                    self.assertEqual(len(keys), 2)
                    self.assertEqual(len(payload["pairs"]), len(payload["tasks"][0]["unit_ids"]))
                    covered.update(keys)
                for key in keys:
                    submit_host_result(project, worker.execute(items[key]), worker=real)
                finish_host_call(project, real, keys)
            request = advance_host_run(project)
        self.assertEqual(len(covered), 2)
        self.assertEqual(request["status"], "spotcheck_pending")

    def test_difficult_term_is_escalated_at_both_stages(self):
        project = self._project((2, 2), with_unproposed_term=True)
        worker = fixture.RoutingWorker(trigger_chapter_issue=False, trigger_consistency_issue=False)
        request = advance_host_run(project, routing=route(difficult=["Silver Harbor", "North Star"]))
        seen = set()
        for _ in range(25):
            if request["status"] == "spotcheck_pending":
                break
            for item in request["tasks"]:
                task = item["task"]
                if (task["task_type"] == "book_consistency" or "Silver Harbor" in task.get("source_keys", [])):
                    self.assertEqual((item["tier"], item["reasoning_effort"]), ("strong", "medium"))
                    seen.add(task["task_type"])
                submit_host_result(project, worker.execute(item))
            request = advance_host_run(project)
        self.assertEqual(seen, {"terminology", "book_consistency"})
