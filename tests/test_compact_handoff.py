import json
import time
import unittest

import test_host_packets as previous
import test_model_routing as fixture
import test_single_window as window

from private_translate.core.glossary import _read_rows, _write_rows
from private_translate.core.packets import _unit_map, compact_view, load_packet, restore_result
from private_translate.core.worker import consistency_groups, share_consistency_texts, compact_task
from private_translate.core.project import create_project
from private_translate.core.state import read_json, write_json
from private_translate.host import (advance_host_run, record_host_usage, finish_host_spotcheck,
                                    get_host_request, handle_host_event, host_cycle, read_worker_packet,
                                    preflight_worker_result, seed_terminology_decisions, start_host_spotcheck)
from private_translate.core.pipeline import build_project, validate_project


def plan(info):
    return dict(previous.plan(info), context_tokens=900)


class CompactHandoffTests(unittest.TestCase):
    setUp = fixture.ModelRoutingTests.setUp
    _project = fixture.ModelRoutingTests._project
    snapshot = window.SingleWindowTests.snapshot

    def _terms_project(self):
        p = self._project((2, 1))
        rows = [dict(source=term, category=category, status="proposed") for term, category in (
            ("Mercury", "proper_name"), ("Interpretation", "specialist_term"),
            ("Sense", "book_concept"), ("Being", "book_concept"))]
        path = p / "glossary/candidates.csv"
        _write_rows(path, _read_rows(path) + rows)
        self.snapshot(p)
        advance_host_run(p, routing=window.route(compact_handoff=True, polysemous=["sense"], difficult=["being"]))
        return p

    def test_partial_wave_restart_preserves_ids_and_approval_gate(self):
        p = self._terms_project()
        queue = []
        enqueue = lambda job: queue.append(job) is None
        tasks = {i["task"]["task_id"]: i for i in get_host_request(p)["tasks"]}
        self.assertEqual(len(tasks), 4)
        self.assertEqual({i["reasoning_effort"] for i in tasks.values()}, {"medium", "low", "high", "max"})
        worker = fixture.RoutingWorker()
        seen = set()
        notifications = []
        for iteration in range(5):
            result = handle_host_event(p, enqueue=enqueue, plan=plan, completed=notifications, max_in_flight=2)
            if result is not None:
                break
            self.assertLessEqual(len(queue), 2)
            job = queue.pop()
            notice = {k: job[k] for k in ("worker", "packet_id")}
            packet = read_worker_packet(p, **notice)
            key = packet["task_id"]
            self.assertNotIn(key, seen)
            seen.add(key)
            write_json(p / job["output"], worker.execute(tasks[key]))
            notifications = [notice]
            self.assertFalse(any(row["preferred_translation"] for row in
                                 _read_rows(p / "glossary/candidates.csv") if row["status"] == "proposed"))
        self.assertEqual(result["status"], "terminology_ready")
        self.assertEqual(seen, set(tasks))
        self.assertEqual(len([r for r in _read_rows(p / "glossary/candidates.csv")
                              if r["status"] == "proposed" and r["preferred_translation"]]), 4)
        self.assertEqual(len(_read_rows(p / "glossary/terms.csv")), 1)

    def test_context_limit_and_uncertain_delivery_preserve_binding(self):
        p = self._terms_project()
        original = get_host_request(p)
        for settings, reason in (({}, "context_unknown"), ({"context_tokens": 63000}, "context_full"),
                                 ({"context_tokens": 20, "context_limit": 300}, "context_full")):
            result = host_cycle(p, plan=lambda info: {**previous.plan(info), **settings})
            self.assertFalse(result["dispatch"])
            self.assertEqual({x["reason"] for x in result["deferred"]}, {reason})
        self.assertEqual(original, get_host_request(p))
        result = handle_host_event(p, plan=plan, enqueue=lambda _: False, max_in_flight=1)
        self.assertEqual(result["status"], "check_delivery")
        retry = host_cycle(p, plan=plan, max_in_flight=1)
        self.assertFalse(retry["dispatch"])
        self.assertEqual(retry["waiting"][0]["packet_id"], result["unconfirmed"][0]["packet_id"])
        self.assertEqual(read_json(p / "state/host-window.json")["calls"][0]["context_tokens"], 900)

    def test_continuous_limit_retries_same_task_with_full_rules(self):
        project = self._project((2, 1))
        self.snapshot(project)
        advance_host_run(project, routing=window.route(compact_handoff=True, continuous_handoff=True,
                                                        translators=1, reviewers=1))
        def reserve(session):
            def choose(info):
                if info["kind"] == "translation":
                    return dict(plan(info), session_id=session, max_session_packets=1)
            return host_cycle(project, plan=choose)
        job, = reserve("first")["dispatch"]
        packet = read_worker_packet(project, job["packet_id"], worker=job["worker"])
        item = next(t for t in get_host_request(project)["tasks"] if t["task"]["task_id"] == packet["task_id"])
        aliases = _unit_map(item["task"])
        answer = fixture.RoutingWorker().execute(item)
        rows = [dict(unit_id=aliases[t["unit_id"]], target_text=t["target_text"]) for t in answer["translations"]]
        write_json(project / job["output"], dict(task_id=packet["task_id"], translations=rows))
        host_cycle(project, completed=[dict(worker=job["worker"], packet_id=job["packet_id"])])
        request = get_host_request(project)
        blocked = reserve("first")
        self.assertIn("session_limit", [d.get("reason") for d in blocked["deferred"]])
        self.assertEqual(get_host_request(project), request)
        with self.assertRaisesRegex(ValueError, "shared across"):
            host_cycle(project, plan=lambda info: dict(plan(info), session_id="first")
                       if info["kind"] == "chapter_review" else None)
        another, = reserve("next")["dispatch"]
        self.assertEqual(another["worker"], job["worker"])
        self.assertNotIn("continue_from", another)
        new = read_worker_packet(project, another["packet_id"], worker=job["worker"],
                                 continue_from=job["packet_id"])
        self.assertIn("style_rules", new)
        self.assertIn(new["task_id"], [t["task"]["task_id"] for t in request["tasks"]])

    def test_disjoint_terms_share_schema_and_preserve_scope_within_output_budget(self):
        tasks = [dict(task_id=str(i), task_type="book_consistency", reviewer_id="review",
                      translation_owner_id="owner", rubric="check scope", required_result_schema={},
                      target_hash="t", glossary_hash="g",
                      source_units=[dict(unit_id=key, source_hash="s", source_text="same")],
                      target_units=[dict(unit_id=key, target_text="相同")])
                 for i, key in enumerate(("left", "right"))]
        limits = dict(max_output_tokens=560, review_batch_target_tokens=1000)
        self.assertEqual(len(list(consistency_groups(tasks, limits, compact=True))), 1)
        limits["max_output_tokens"] -= 1
        self.assertEqual(len(list(consistency_groups(tasks, limits, compact=True))), 2)
        payload = share_consistency_texts([compact_task(t) for t in tasks])
        view = compact_view(payload, "person")
        self.assertEqual(view["shared_task_fields"]["rubric"], "check scope")
        self.assertEqual([t["unit_ids"] for t in view["tasks"]], [["u1"], ["u2"]])
        result = restore_result(payload, {"issues": [{"unit_id": "u2"}]}, compact=True)
        self.assertEqual(result["issues"][0]["unit_id"], "right")
        with self.assertRaisesRegex(ValueError, "unassigned"):
            restore_result(payload, {"issues": [{"unit_id": "u3"}]}, compact=True)

    def test_context_excerpt_requires_both_texts_and_preserves_markers(self):
        token = "⟦K1⟧"
        row = dict(id="left", source_text="A" * 120, metadata={"marks": []})
        other = dict(id="right", source_text="B" * 120 + token, metadata={"marks": []})
        excerpt = dict(position="next", source="B" * 120, target="乙" * 120)
        task = dict(task_type="translation", units=[row, other], proper_noun_occurrences=[],
                    output_contract={"required_unit_ids": ["left", "right"]},
                    context_capsule={"batch": dict(current_targets={"left": "甲", "right": "乙" * 120 + token},
                                                   adjacent={"left": [excerpt]})})
        view = compact_view(task, "owner")
        self.assertEqual(view["context_capsule"]["batch"]["adjacent"]["u1"][0]["first_120_of"], "u2")
        self.assertTrue(view["units"][1]["source_text"].endswith(token))
        excerpt["target"] = "different"
        new = compact_view(task, "owner")
        self.assertEqual(new["context_capsule"]["batch"]["adjacent"]["u1"][0], excerpt)
        self.assertEqual(row["id"], "left")

    def test_previous_decisions_require_identical_book_and_never_approve_proposals(self):
        p = self._terms_project()
        candidates = p / "glossary/candidates.csv"
        rows = _read_rows(candidates)
        for row in rows:
            if row["source"] == "Mercury":
                row["status"] = "rejected"
            if row["source"] == "Sense":
                row["preferred_translation"] = "pending"
        _write_rows(candidates, rows)
        source = p / read_json(p / "project.json")["source_file"]
        new = create_project(source, self.root / "copies")
        self.assertEqual(seed_terminology_decisions(new, previous=p), {"approved": 1, "rejected": 1})
        self.assertEqual({r["source"] for r in _read_rows(new / "glossary/candidates.csv")},
                         {"Mercury", "North Star"})
        with self.assertRaisesRegex(ValueError, "fresh"):
            seed_terminology_decisions(new, previous=p)
        other = self._project((3, 5), approved_term=False)
        with self.assertRaisesRegex(ValueError, "identical"):
            seed_terminology_decisions(other, previous=p)
        self.assertFalse(_read_rows(other / "glossary/candidates.csv"))

    def _simulate(self, p, worker, *, continuous=False):
        queue = []
        notices = []
        def choose(info):
            return dict(plan(info), session_id=info["worker_id"], context_through=info.get("last_packet_id"))
        for _ in range(60):
            gate = handle_host_event(p, plan=choose if continuous else plan, enqueue=lambda job: queue.append(job) is None,
                                     completed=notices, max_in_flight=3)
            if gate:
                self.assertNotIn("source_text", json.dumps(gate))
                return gate["status"]
            self.assertTrue(queue)
            tasks = {item["task"]["task_id"]: item for item in get_host_request(p)["tasks"]}
            calls = {c["packet_id"]: c for c in read_json(p / "state/host-window.json")["calls"]}
            notices = []
            while queue:
                job = queue.pop()
                notice = {k: job[k] for k in ("worker", "packet_id")}
                packet = read_worker_packet(p, **notice, continue_from=job.get("continue_from"))
                if "continue_from" in job:
                    self.assertIn("use_loaded_rules", packet)
                    self.assertIn("rules_version", read_worker_packet(p, **notice, continue_from="wrong"))
                stored = load_packet(p, calls[job["packet_id"]])
                results = []
                for entry in packet.get("tasks", [packet]):
                    item = tasks[entry["task_id"]]
                    task = item["task"]
                    answer = worker.execute(item)
                    aliases = _unit_map(task)
                    efficient = stored.get("efficient_refinement")
                    if task["task_type"] == "translation":
                        current = entry["context_capsule"]["batch"].get("current_targets", {})
                        rows = []
                        for row in answer["translations"]:
                            key = aliases[row["unit_id"]]
                            text = row["target_text"]
                            rows.append(dict(unit_id=key, edits=[[current[key], text]]) if current
                                        else dict(unit_id=key, target_text=text))
                        answer = dict(task_id=task["task_id"], translations=rows)
                        if efficient and current:
                            answer = dict(task_id=task["task_id"], changes=[
                                [row["unit_id"], *row["edits"][0]] for row in rows])
                    elif task["task_type"] == "chapter_review":
                        bilingual = entry.get("source_units") or [
                            dict(zip(entry["bilingual_columns"], row, strict=True))
                            for row in entry["bilingual_rows"]]
                        self.assertEqual([u["source_text"] for u in bilingual],
                                         [u["source_text"] for u in task["source_units"]])
                        self.assertEqual([u["target_text"] for u in bilingual],
                                         [u["target_text"] for u in task["target_units"]])
                    elif task["task_type"] == "book_consistency":
                        original = stored["pairs"] if "pairs" in stored else stored["source_units"]
                        aliases = {row["unit_id"]: f"u{i}" for i, row in enumerate(original, 1)}
                    for issue in answer.get("issues", []):
                        issue["unit_id"] = aliases[issue["unit_id"]]
                    if continuous and task["task_type"] == "chapter_review":
                        fields = ("unit_id", "category", "severity", "description", "suggested_fix")
                        answer = dict(task_id=task["task_id"], reviewed=list(aliases.values()),
                                      issues=[[r[k] for k in fields] for r in answer["issues"]],
                                      summary=answer["summary"])
                        if efficient:
                            answer["reviewed"] = " ".join(answer["reviewed"])
                    results.append(answer)
                write_json(p / job["output"], results)
                if calls[job["packet_id"]].get("preflight"):
                    self.assertEqual(preflight_worker_result(p, **notice)["status"], "ready")
                notices.append(notice)
        self.fail("Incomplete event sequence")

    def test_two_platforms_offline_all_gates(self):
        self._both_platforms(False)

    def test_continuous_two_platforms_offline_all_gates(self):
        self._both_platforms(True)

    def test_refinement_two_platforms_offline_all_gates(self):
        self._both_platforms(True, efficient=True)

    def _both_platforms(self, continuous, efficient=False):
        for platform in ("codex", "antigravity"):
            with self.subTest(platform=platform):
                p = self._project((6, 3), with_unproposed_term=True)
                worker = fixture.RoutingWorker()
                now = time.time()
                record_host_usage(p, platform=platform, five_left=100, week_left=90,
                                  five_reset=now + 17990, week_reset=now + 86400)
                advance_host_run(p, routing=window.route(platform, compact_handoff=True, balance_sections=True,
                                                         continuous_handoff=continuous,
                                                         efficient_refinement=efficient,
                                                         reuse_clean_terms=True))
                self.assertEqual(self._simulate(p, worker, continuous=continuous), "terminology_ready")
                advance_host_run(p)
                self.assertEqual(self._simulate(p, worker, continuous=continuous), "spotcheck_pending")
                if continuous:
                    calls = read_json(p / "state/host-window.json")["calls"]
                    self.assertTrue(any(c.get("previous_rules") and c["kind"] == "chapter_review" for c in calls))
                    self.assertTrue(any(c.get("previous_rules") and c["kind"] == "repair" for c in calls))
                for seed in (41, 52):
                    start_host_spotcheck(p, seed=seed, reviewer_a_id="alice", reviewer_b_id="bob")
                    self.assertEqual(self._simulate(p, worker, continuous=continuous), "results_ready")
                    self.assertEqual(finish_host_spotcheck(p)["result"]["status"], "PASS")
                build_project(p)
                validate_project(p)
