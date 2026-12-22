from copy import deepcopy
import unittest

import test_model_routing as fixture
import test_single_window as window
from test_compact_handoff import plan

from private_translate.core.execution import SCHEMAS
from private_translate.core.packets import (continuous_view, prepare_refinement, restore_result, _restore_marks)
from private_translate.core.routing import BookProfile
from private_translate.core.state import read_json, write_json
from private_translate.core.worker import expand_translation
from private_translate.host import (advance_host_run, get_host_request, handle_host_event, host_cycle,
                                    preflight_worker_result, read_worker_packet)


def select(info):
    return dict(plan(info), session_id=info["worker_id"])


class RefinementTests(unittest.TestCase):
    setUp = fixture.ModelRoutingTests.setUp
    _project = fixture.ModelRoutingTests._project
    snapshot = window.SingleWindowTests.snapshot

    def _begin(self):
        p = self._project((2,))
        self.snapshot(p)
        advance_host_run(p, routing=window.route(compact_handoff=True, continuous_handoff=True,
                                                 efficient_refinement=True))
        job, = host_cycle(p, plan=select)["dispatch"]
        return p, job

    def _answer(self, project):
        item, = get_host_request(project)["tasks"]
        answer = fixture.RoutingWorker().execute(item)
        rows = [dict(unit_id=f"u{i}", target_text=row["target_text"])
                for i, row in enumerate(answer["translations"], 1)]
        return dict(task_id=answer["task_id"], translations=rows)

    def test_strict_preflight_is_read_only_and_rechecks_at_collection(self):
        p, job = self._begin()
        notice = {k: job[k] for k in ("worker", "packet_id")}
        path = p / job["output"]
        before = get_host_request(p)
        with self.assertRaisesRegex(ValueError, "active packet"):
            preflight_worker_result(p, job["packet_id"], worker="other")
        self.assertEqual(preflight_worker_result(p, **notice)["status"], "correction_required")
        for raw in (b'{"issues":[["x"],"summary":"ok"}', b'{"a":1,"a":2}', b'{"a":NaN}',
                    b'{"a":1e9999}', b'{"a":"\\ud800"}', b'\xff', b'[]', b'{"task_id":[]}'):
            path.write_bytes(raw)
            result = preflight_worker_result(p, **notice)
            self.assertEqual(result["status"], "correction_required", raw)
            self.assertEqual(path.read_bytes(), raw)
        answer = self._answer(p)
        write_json(path, answer)
        self.assertEqual(preflight_worker_result(p, **notice)["status"], "ready")
        self.assertFalse((p/"work/host/results"/(answer["task_id"]+".json")).exists())
        self.assertEqual(get_host_request(p), before)
        path.write_text('{"issues":[["u1"],"summary":"ok"}', encoding="utf-8")
        reports = []
        cycle = handle_host_event(p, plan=select, completed=[notice], enqueue=self.fail,
                                  notify_correction=reports.append)
        self.assertEqual(cycle["status"], "correction_required")
        self.assertEqual(cycle["waiting"], [notice])
        self.assertEqual(reports[0]["line"], 1)
        self.assertGreater(reports[0]["column"], 10)
        self.assertEqual(get_host_request(p), before)
        self.assertEqual(len(read_json(p/"state/host-window.json")["calls"]), 1)
        write_json(path, answer)
        review, = host_cycle(p, completed=[notice], plan=select)["dispatch"]
        self.assertNotEqual(review["worker"], job["worker"])
        self.assertEqual(review["kind"], "chapter_review")

    def test_review_coverage_errors_retain_pending_task(self):
        p, job = self._begin()
        write_json(p / job["output"], self._answer(p))
        notice = {k:job[k] for k in ("worker","packet_id")}
        rev, = host_cycle(p, completed=[notice], plan=select)["dispatch"]
        notice = {k:rev[k] for k in ("worker","packet_id")}
        v = read_worker_packet(p, **notice)
        ids = " ".join(row[0] for row in v["bilingual_rows"])
        answer = dict(task_id=v["task_id"], reviewed=ids, issues=[], summary="checked")
        for update in (dict(reviewed="u1"), dict(reviewed=ids+" u1"),
                       dict(issues=[["u1","fidelity","bad","error","fix"]]),
                       dict(issues=[["u1","fidelity","major","error"]])):
            write_json(p/rev["output"], dict(answer, **update))
            self.assertEqual(host_cycle(p, completed=[notice])["status"],"correction_required")
        self.assertEqual(host_cycle(p)["waiting"],[notice])
        write_json(p/rev["output"], answer)
        self.assertEqual(preflight_worker_result(p, **notice)["status"],"ready")

    def test_exact_shared_changes_are_revalidated_per_unit(self):
        with self.assertRaises(ValueError):
            BookProfile("codex", efficient_refinement=True)
        task = dict(task_type="translation", task_id="00000000-0000-4000-8000-000000000001",
                    schema_version=1, chapter_id="sec", owner_id="tx", base_chapter_digest="b"*64,
                    base_document_revision="a"*64,output_contract=dict(required_unit_ids=["one","two"]),
                    units=[dict(id=k,source_hash="x",protected_tokens=["⟦K0⟧"]) for k in ("one","two")],
                    context_capsule=dict(batch=dict(current_targets={"one":"原句甲⟦K0⟧","two":"原句乙⟦K0⟧"})))
        prepare_refinement(task)
        def apply(changes):
            restored = restore_result(task,dict(task_id=task["task_id"], changes=changes),
                                      compact=True,continuous=True)
            return expand_translation(dict(task=task,model="worker",reasoning_effort="medium"),
                                      restored, ordered=True)["translations"]
        pair = [["u1","u2"],"原句","修订"]
        self.assertEqual([x["target_text"] for x in apply([pair,["u2","乙","丙"]])],
                         ["修订甲⟦K0⟧","修订丙⟦K0⟧"])
        for bad in ([["u1","原句","译"]], [pair,["u1","原","替"]], [pair,["u2","⟦K0⟧",""]],
                    [[["u1","u1"],"句","话"]], [pair,["u3","原","译"]], [pair,["u2","修订","新"]],
                    [[["u1","u2"],"甲","乙"]]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                apply(bad)
        task["context_capsule"]["batch"]["current_targets"]["two"] += "原句"
        with self.assertRaisesRegex(ValueError, "unique"):
            apply([pair])
        task["context_capsule"]["batch"].clear()
        with self.assertRaisesRegex(ValueError, "pending repair"):
            apply([pair])

    def test_review_inline_aliases_roundtrip_without_collisions(self):
        text = "⟦K01⟧⟦P2⟧source⟦/P2⟧" * 25
        task = dict(task_type="chapter_review",task_id="t",chapter_id="c",reviewer_id="r",
                    translation_owner_id="tx",base_chapter_digest="b",target_digest="d",schema_version=1,
                    source_units=[dict(unit_id="one",source_text=text,target_text=text+"译")],
                    context_capsule=dict(review_batch=dict(unit_ids=["one"])),rubric="read all",
                    required_evidence_schema=SCHEMAS["ReviewEvidence"])
        other=deepcopy(task)
        prepare_refinement(task)
        self.assertIn("inline_marks",task)
        v=continuous_view(task,"r")
        key,source,target=v["bilingual_rows"][0]
        self.assertEqual((_restore_marks(source),_restore_marks(target)),(text,text+"译"))
        self.assertIn("~01;~+2;",source)
        answer=dict(task_id="t",reviewed=key,summary="~01;",issues=[
            [key,"fidelity","major","~+2;word~-2;","~+2;字~-2;"]])
        full=restore_result(task,answer,continuous=True)
        self.assertEqual(full["issues"][0]["suggested_fix"],"⟦P2⟧字⟦/P2⟧")
        self.assertEqual(full["summary"],"⟦K01⟧")
        other["source_units"][0]["target_text"] += "~01;"
        prepare_refinement(other)
        self.assertNotIn("inline_marks",other)
        self.assertEqual(continuous_view(other,"r")["bilingual_rows"][0][1],text)
