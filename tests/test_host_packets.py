import json
import unittest
from copy import deepcopy

import test_model_routing as fixture
import test_single_window as window
from private_translate.core.execution import PatchConflict
from private_translate.core.glossary import _read_rows, _write_rows
from private_translate.core.model import Document
from private_translate.core.packets import _unit_map, packet_path, worker_view
from private_translate.core.pipeline import build_project, validate_project
from private_translate.core.project import create_project
from private_translate.core.qa import _matching_reviews
from private_translate.core.state import read_json, write_json
from private_translate.host import (advance_host_run, estimate_host_work, finish_host_spotcheck,
                                    get_host_calibration, get_host_request,
                                    host_cycle, read_worker_packet, start_host_spotcheck,
                                    submit_host_result)


def plan(info):
    return dict(worker="physical-" + info["worker_id"], **window.selection(info),
                five=0.5, week=0.1, forecast=dict(five=25, week=15, seconds=1000))


class PacketTests(unittest.TestCase):
    setUp = fixture.ModelRoutingTests.setUp
    _project = fixture.ModelRoutingTests._project
    snapshot = window.SingleWindowTests.snapshot

    def _begin(self, **kw):
        project = self._project((4, 2, 1), **kw)
        self.snapshot(project)
        advance_host_run(project, routing=window.route(balance_sections=True, reuse_clean_terms=True))
        return project

    def test_quota_deferral_restart_and_binding(self):
        p = self._begin()
        req = get_host_request(p)
        cycle = host_cycle(p, plan=lambda info: {**plan(info), "week": 75})
        self.assertEqual(len(cycle["deferred"]), 2)
        self.assertEqual(cycle["deferred"][0]["reason"], "at_risk")
        self.assertEqual(get_host_request(p), req)
        with self.assertRaisesRegex(ValueError, "selection"):
            host_cycle(p, plan=lambda info: {**plan(info), "model": "unavailable"})
        cycle = host_cycle(p, plan=plan)
        self.assertEqual(len(cycle["dispatch"]), 2)
        self.assertNotIn("source_text", json.dumps(cycle))
        repeat = host_cycle(p, plan=plan)
        self.assertFalse(repeat["dispatch"])
        self.assertEqual(len(repeat["waiting"]), 2)
        notice = repeat["waiting"][0]
        with self.assertRaisesRegex(ValueError, "incorrect worker"):
            host_cycle(p, completed=[{**notice, "worker": "wrong"}])
        packet = read_worker_packet(p, **notice)
        self.assertIn("style_rules", packet)
        self.assertNotIn("style_rules", read_worker_packet(p, known_rules=packet["rules_version"], **notice))
        self.assertIn("style_rules", read_worker_packet(p, known_rules="another version", **notice))
        path = packet_path(p, notice["packet_id"])
        original = read_json(path)
        edited = deepcopy(original)
        edited["translation_quality_rules"].append("new")
        self.assertIn("style_rules", worker_view(edited, notice["worker"], known_rules=packet["rules_version"]))
        self.assertIn("style_rules", worker_view(original, "other", known_rules=packet["rules_version"]))
        write_json(path, edited)
        with self.assertRaisesRegex(ValueError, "changed"):
            read_worker_packet(p, **notice)
        write_json(path, original)
        write_json(packet_path(p, notice["packet_id"], output=True), dict(
            task_id=original["task_id"], translations=[{"unit_id": "unassigned", "target_text": "x"}]))
        with self.assertRaisesRegex(ValueError, "unassigned"):
            host_cycle(p, completed=[notice])
        self.assertEqual(req, get_host_request(p))
        replacement = host_cycle(p, completed=[{**notice, "failed": True}], plan=plan)
        self.assertEqual(len(replacement["dispatch"]), 1)
        self.assertNotEqual(replacement["dispatch"][0]["packet_id"], notice["packet_id"])

    def test_isolated_calibration_and_accounting(self):
        project = self._begin(with_unproposed_term=True)
        info, = host_cycle(project)["deferred"]
        tail = dict(five=10, week=2, seconds=60)
        self.assertIsNone(estimate_host_work(info, [], remaining=[], tail=tail))
        job, = host_cycle(project, plan=plan)["dispatch"]
        item, = get_host_request(project)["tasks"]
        write_json(project / job["output"], fixture.RoutingWorker().execute(item))
        notice = {k: job[k] for k in ("worker", "packet_id")}
        usage = dict(platform="codex", five_left=97, week_left=79, five_reset=self.now + 17990,
                     week_reset=self.now + 86400, controller_tokens={"input": 40, "cached_input": 30})
        with self.assertRaisesRegex(ValueError, "token counts"):
            host_cycle(project, completed=[dict(**notice, tokens={"output": 1, "reasoning": 2})])
        self.assertEqual(host_cycle(project)["status"], "completion_required")
        status = host_cycle(project, completed=[notice], usage=usage)
        readings = get_host_calibration(project)
        self.assertEqual(len(readings), 1)
        quote = estimate_host_work(info, readings, remaining=[info], tail=tail)
        self.assertEqual((quote["five"], quote["week"]), (3, 1))
        self.assertEqual(quote["forecast"]["five"], 13)
        self.assertGreater(quote["forecast"]["seconds"], 60)
        self.assertIsNone(estimate_host_work(dict(info, model="other"), readings, remaining=[], tail=tail))
        self.assertEqual(host_cycle(project, completed=[notice]), status)
        self.assertEqual(read_json(project / "state/host-window.json")["samples"][-1]["controller_tokens"],
                         usage["controller_tokens"])

    def test_incomplete_sample_and_overlap_not_used_for_calibration(self):
        p = self._begin()
        jobs = host_cycle(p, plan=plan)["dispatch"]
        self.snapshot(p, 98, 79)
        self.assertEqual(get_host_calibration(p), [])
        by_key = {i["task"]["task_id"]: i for i in get_host_request(p)["tasks"]}
        notices = []
        for job in jobs:
            notice = {k: job[k] for k in ("worker", "packet_id")}
            view = read_worker_packet(p, **notice)
            task = by_key[view["task_id"]]
            result = fixture.RoutingWorker().execute(task)
            rows = [{"unit_id": _unit_map(task["task"])[row["unit_id"]], "target_text": row["target_text"]}
                    for row in result["translations"]]
            write_json(p / job["output"], dict(task_id=view["task_id"], translations=rows))
            notices.append(notice)
        host_cycle(p, completed=notices)
        self.snapshot(p, 97, 78)
        self.assertEqual(get_host_calibration(p), [])

    def _drain(self, project, worker):
        cycle = host_cycle(project, plan=plan)
        for _ in range(60):
            if not cycle["dispatch"]:
                return cycle["status"]
            notices = []
            items = {i["task"]["task_id"]: i for i in get_host_request(project)["tasks"]}
            for job in cycle["dispatch"]:
                notice = {k: job[k] for k in ("worker", "packet_id")}
                packet = read_worker_packet(project, **notice)
                results = []
                for part in packet.get("tasks", [packet]):
                    item = items[part["task_id"]]
                    task = item["task"]
                    result = worker.execute(item)
                    aliases = _unit_map(task)
                    if task["task_type"] == "translation":
                        rows = []
                        current = part["context_capsule"]["batch"].get("current_targets", {})
                        for row in result["translations"]:
                            key = aliases[row["unit_id"]]
                            text = row["target_text"]
                            rows.append(dict(unit_id=key, edits=[[current[key], text]]) if current
                                        else dict(unit_id=key, target_text=text))
                        result = dict(task_id=part["task_id"], translations=rows)
                    elif task["task_type"] == "chapter_review":
                        self.assertEqual([u["source_text"] for u in part["source_units"]],
                                         [u["source_text"] for u in task["source_units"]])
                        self.assertEqual([u["target_text"] for u in part["source_units"]],
                                         [u["target_text"] for u in task["target_units"]])
                        for issue in result["issues"]:
                            issue["unit_id"] = aliases[issue["unit_id"]]
                    results.append(result)
                write_json(project / job["output"], results)
                notices.append(dict(**notice, tokens={"input": 550, "cached_input": 200, "output": 90}))
            cycle = host_cycle(project, completed=notices[::-1], plan=plan)
        self.fail("Cycle stalled")

    def test_packets_full_offline_path_including_manual_gate(self):
        p = self._begin(with_unproposed_term=True)
        worker = fixture.RoutingWorker()
        self.assertEqual(self._drain(p, worker), "terminology_ready")
        self.assertEqual(host_cycle(p, plan=plan)["status"], "terminology_ready")
        advance_host_run(p)
        self.assertEqual(self._drain(p, worker), "spotcheck_pending")
        for seed in (13, 14):
            start_host_spotcheck(p, seed=seed, reviewer_a_id="alice", reviewer_b_id="bob")
            self.assertEqual(self._drain(p, worker), "results_ready")
            self.assertEqual(finish_host_spotcheck(p)["result"]["status"], "PASS")
        build_project(p)
        validate_project(p)
        calls = read_json(p / "state/host-window.json")["calls"]
        self.assertTrue(all(c["tokens"]["output"] == 90 for c in calls))
        self.assertTrue(any(c["kind"] == "repair" for c in calls))

    def test_balanced_assignments_ignore_targets_and_legacy_serialization(self):
        p = self._begin()
        doc = Document.from_dict(read_json(p / "work/document.json"))
        profile = window.route(balance_sections=True).profile
        self.assertNotIn("balance_sections", window.route().profile.to_dict())
        owners = profile.assignments(doc)
        for unit in doc.units:
            unit.target_text = "长" * 999
        self.assertEqual(profile.assignments(doc), owners)
        self.assertEqual(owners[doc.sections[1].section_id], owners[doc.sections[2].section_id])

    def test_matching_reviews_reject_partial_or_changed_context(self):
        old = dict(task_id="old", target_hash="previous", context_capsule={"neighbor": "original"})
        new = dict(old, task_id="new", target_hash="after")
        self.assertEqual(_matching_reviews([new], [(old, "proof")]), {"old": "proof"})
        self.assertFalse(_matching_reviews([new, new], [(old, "proof")]))
        self.assertFalse(_matching_reviews([dict(new, context_capsule={})], [(old, "proof")]))

    def _consistency_case(self, *, reuse, corrupt=False):
        source = self.root / "terms.md"
        source.write_text("# Chapter 1\n\nThe North Star guides us.\n\nThe North Star guides us."
                          "\n\n# Chapter 2\n\nThe river is quiet.\n\nThe river is quiet.", encoding="utf-8")
        p = create_project(source, self.root / ("projects-" + str(reuse) + str(corrupt)))
        fixture.host_fixture.HostConsistencyTests._write_glossary(p, "北极星")
        for file in ("terms.csv", "candidates.csv"):
            path = p / "glossary" / file
            row, = _read_rows(path)
            _write_rows(path, [row, dict(row, source="river", preferred_translation="河水",
                                         forbidden_translations="")])
        worker = fixture.RoutingWorker(trigger_chapter_issue=False)
        request = advance_host_run(p, routing=window.route(reuse_clean_terms=reuse))
        clean_key = None
        for _ in range(40):
            if request["status"] == "spotcheck_pending":
                return p, read_json(p / "qa/book-consistency.json")
            for item in request["tasks"]:
                result = worker.execute(item)
                if item["task"]["task_type"] == "book_consistency" and not result["issues"]:
                    clean_key = result["task_id"]
                submit_host_result(p, result)
            if corrupt and clean_key and (p / "qa/consistency/evidence" / f"{clean_key}.json").exists():
                path = p / "qa/consistency/evidence" / f"{clean_key}.json"
                write_json(path, dict(read_json(path), summary="tampered"))
                corrupt = False
            request = advance_host_run(p)
        self.fail("Never passed consistency")

    def test_only_unchanged_complete_terms_reused_after_fixes(self):
        full, baseline = self._consistency_case(reuse=False)
        p, report = self._consistency_case(reuse=True)
        self.assertEqual(len(baseline["rounds"][-1]["evidence_task_ids"]), 2)
        last = report["rounds"][-1]
        self.assertEqual(len(last["evidence_task_ids"]), 1)
        self.assertEqual(last["status"], "PASS")
        key, = last["reused_evidence"]
        self.assertIn(key, report["rounds"][0]["evidence_task_ids"])
        targets = lambda path: [r["target_text"] for r in read_json(path / "work/document.json")["units"]]
        self.assertEqual(targets(p), targets(full))
        write_json(p / "qa/consistency/evidence" / f"{key}.json", {})
        with self.assertRaisesRegex(PatchConflict, "reused evidence"):
            advance_host_run(p)

    def test_changed_evidence_before_recheck_forces_new_work(self):
        _, report = self._consistency_case(reuse=True, corrupt=True)
        self.assertEqual(len(report["rounds"][-1]["evidence_task_ids"]), 2)
        self.assertFalse(report["rounds"][-1]["reused_evidence"])
