from pathlib import Path
from types import SimpleNamespace
import re
import unittest
from unittest.mock import patch

import test_model_routing as fixture
import test_single_window as window
from test_epub import make_epub
from test_refinement import select

from private_translate.core.glossary import _read_rows, load_glossary
from private_translate.core.language import NUMBER_CHECKS, load_language_package, passage_checks
from private_translate.core.packets import continuous_view, prepare_draft, restore_result
from private_translate.core.worker import compact_task
from private_translate.core.pipeline import build_project, validate_draft, validate_project
from private_translate.core.project import create_project
from private_translate.core.state import read_json, write_json
from private_translate.host import (advance_host_run, get_host_request, get_draft_progress, host_cycle, read_worker_packet,
                                    submit_host_result, start_host_spotcheck, finish_host_spotcheck,
                                    draft_exchange, handle_draft_event, preflight_worker_result)


def route(platform="codex", **kwargs):
    return window.route(platform, compact_handoff=True, continuous_handoff=True,
                        efficient_refinement=True, **kwargs)


class ReadingDraftTests(unittest.TestCase):
    setUp = fixture.ModelRoutingTests.setUp
    _project = fixture.ModelRoutingTests._project
    snapshot = window.SingleWindowTests.snapshot

    def answer(self, item):
        response = fixture.RoutingWorker(trigger_chapter_issue=False, trigger_consistency_issue=False).execute(item)
        if item["task"]["task_type"] == "translation":
            for row, source in zip(response["translations"], item["task"]["units"], strict=True):
                heading = re.fullmatch(r"Chapter (\d+)", source["source_text"])
                row["target_text"] = (f"第{heading[1]}章" if heading else "译文北极星" +
                                      "".join(re.findall(r"⟦[^⟧]+⟧|\d+", source["source_text"])))
        return response

    def drain(self, p, req):
        kinds = []
        for _ in range(50):
            if req["status"] not in {"awaiting_host", "terminology_ready"}:
                return req, kinds
            for item in req["tasks"]:
                kinds.append(item["task"]["task_type"])
                submit_host_result(p, self.answer(item))
            req = advance_host_run(p)
        self.fail("Host loop did not finish")

    def test_isolated_reading_copy_then_real_strict_gates(self):
        p = self._project((2, 2, 2))
        req = advance_host_run(p, phase="draft", routing=route(translators=1))
        self.assertEqual(len(req["tasks"]), 1)
        with self.assertRaisesRegex(ValueError, "phase"):
            advance_host_run(p, phase="refine")
        self.assertEqual(req, get_host_request(p))
        req, kinds = self.drain(p, req)
        self.assertEqual(kinds, ["translation"] * 3)
        self.assertEqual(req["status"], "draft_ready")
        self.assertEqual(advance_host_run(p), req)
        with self.assertRaisesRegex(ValueError, "strict refinement"):
            start_host_spotcheck(p, seed=3, reviewer_a_id="left", reviewer_b_id="right")
        self.assertTrue(validate_draft(p)["current_revision"])
        draft = Path(req["outputs"][0])
        self.assertTrue(draft.name.endswith(".draft.md"))
        original = draft.read_bytes()
        self.assertFalse((p/"qa/book-consistency.json").exists())
        for gate in (build_project, validate_project):
            with self.assertRaises(ValueError):
                gate(p)
        req, kinds = self.drain(p, advance_host_run(p, phase="refine"))
        self.assertIn("chapter_review", kinds)
        self.assertIn("book_consistency", kinds)
        self.assertNotIn("translation", kinds)
        self.assertEqual(req["status"], "spotcheck_pending")
        with self.assertRaises(ValueError):
            build_project(p)
        for seed in (17, 18):
            check = start_host_spotcheck(p, seed=seed, reviewer_a_id="left", reviewer_b_id="right")
            for item in check["tasks"]:
                submit_host_result(p, self.answer(item))
            self.assertEqual(finish_host_spotcheck(p)["result"]["status"], "PASS")
        build_project(p)
        validate_project(p)
        self.assertEqual(original, draft.read_bytes())
        draft.write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "stale"):
            validate_draft(p)

    def test_deferred_terms_survive_manual_gate(self):
        source = self.root / "terms.md"
        source.write_text("We visit Silver Harbor. We visit Green Harbor.\n\nWe visit Green Harbor.", encoding="utf-8")
        p = create_project(source, self.root/"projects")
        req = advance_host_run(p, phase="draft", routing=route(difficult=["Silver Harbor"]))
        item, = req["tasks"]
        self.assertEqual(item["task"]["source_keys"], ["Silver Harbor"])
        self.assertEqual(item["tier"], "strong")
        submit_host_result(p, self.answer(item))
        self.assertEqual(advance_host_run(p)["status"], "terminology_ready")
        self.assertFalse(load_glossary(p/"glossary/terms.csv"))
        rows = {r["source"]: r for r in _read_rows(p/"glossary/candidates.csv")}
        self.assertFalse(rows["Green Harbor"]["preferred_translation"])
        req, _ = self.drain(p, advance_host_run(p))
        self.assertEqual(req["status"], "draft_ready")
        req = advance_host_run(p, phase="refine")
        self.assertEqual(req["tasks"][0]["task"]["source_keys"], ["Green Harbor"])

    def test_only_suspect_unit_goes_back_to_owner(self):
        p = self._project((2,))
        item, = advance_host_run(p, phase="draft", routing=route())["tasks"]
        response = self.answer(item)
        row = response["translations"][-1]
        row["target_text"] = "错误译名。"
        submit_host_result(p, response)
        fix, = advance_host_run(p)["tasks"]
        self.assertEqual(fix["worker_id"], item["worker_id"])
        self.assertEqual(fix["task"]["unit_ids"], [row["unit_id"]])
        self.assertEqual(advance_host_run(p)["tasks"], [fix])
        submit_host_result(p, self.answer(fix))
        with patch("private_translate.core.pipeline._build_draft", side_effect=OSError("interrupted")):
            with self.assertRaisesRegex(OSError, "interrupted"):
                advance_host_run(p)
        self.assertEqual(get_host_request(p)["status"], "results_ready")
        self.assertEqual(advance_host_run(p)["status"], "draft_ready")
        report = read_json(p/"qa/draft.json")
        self.assertEqual((report["owner_checked_units"], report["warnings"]), (1, []))
        self.assertFalse((p/"qa/chapter-controls").exists())
        before = read_json(p/"qa/draft.json")
        chapter = fix["task"]["chapter_id"]
        draft_control = p/"qa/draft-controls"/f"{chapter}.json"
        original = draft_control.read_bytes()
        review, = advance_host_run(p, phase="refine")["tasks"]
        submit_host_result(p, fixture.RoutingWorker().execute(review))
        strict_fix, = advance_host_run(p)["tasks"]
        self.assertIn("review_issues", strict_fix["task"]["context_capsule"]["batch"])
        self.assertEqual(draft_control.read_bytes(), original)
        self.assertTrue((p/"qa/chapter-controls"/f"{chapter}.json").exists())
        self.assertEqual(before, read_json(p/"qa/draft.json"))

    def test_packet_preflight_and_event_completion(self):
        p = self._project((2,))
        self.snapshot(p)
        advance_host_run(p, phase="draft", routing=route())
        job, = host_cycle(p, plan=select)["dispatch"]
        notice = {k: job[k] for k in ("worker", "packet_id")}
        view = read_worker_packet(p, **notice)
        rows = [[r[0], "第一章" if i == 0 else "北极星"] for i, r in enumerate(view["source_rows"])]
        for bad in (rows[:-1], list(reversed(rows)), [rows[0]] * len(rows)):
            write_json(p/job["output"], dict(task_id=view["task_id"], rows=bad))
            self.assertEqual(host_cycle(p, completed=[notice])["status"], "correction_required")
        write_json(p/job["output"], dict(task_id=view["task_id"], rows=rows))
        self.assertEqual(host_cycle(p, completed=[notice])["status"], "draft_ready")
        self.snapshot(p, five=97)
        progress = get_draft_progress(p)
        self.assertEqual(progress["translated_words"], progress["words"])
        self.assertEqual(progress["linear_five_points"], 3)
        self.assertEqual(progress["calls_by_kind"], {"translation": 1})

    def test_compact_terminology_retains_proposal_and_requires_approval(self):
        p = self._project((2,), approved_term=False)
        self.snapshot(p)
        advance_host_run(p, phase="draft", routing=route(difficult=["North Star"]))
        job, = host_cycle(p, plan=select)["dispatch"]
        notice = {k: job[k] for k in ("worker", "packet_id")}
        view = read_worker_packet(p, **notice)
        self.assertEqual(view["term_rows"][0][0], "North Star")
        self.assertTrue(view["term_rows"][0][-1])
        for key, status in (("other", "correction_required"), ("North Star", "terminology_ready")):
            write_json(p/job["output"], dict(task_id=view["task_id"], rows=[[key, "北极星"]]))
            self.assertEqual(host_cycle(p, completed=[notice])["status"], status)
        self.assertFalse(load_glossary(p/"glossary/terms.csv"))

    def test_owner_checks_in_context_and_confirms_only_remaining_warnings(self):
        p = self._project((2,))
        self.snapshot(p)
        advance_host_run(p, phase="draft", routing=route())
        job, = host_cycle(p, plan=select)["dispatch"]
        notice = {k: job[k] for k in ("worker", "packet_id")}
        view = read_worker_packet(p, **notice)
        result = dict(task_id=view["task_id"], rows=[["u1","首章"],["u2","误译"],["u3","北极星"]])
        write_json(p/job["output"], result)
        report = preflight_worker_result(p, **notice)
        self.assertEqual(set(report["checks"]), {"u1","u2"})
        self.assertFalse((p/"qa/draft-confirmations").exists())
        result["rows"][1][1] = "北极星指引我们。"
        for reasons in ({"u1":""}, {"u2":"wrong"}, {"u1":"ok","u2":"stale"}):
            write_json(p/job["output"], dict(result, retained=reasons))
            self.assertEqual(host_cycle(p, completed=[notice])["status"], "correction_required")
        reason = "首章即第一章。"
        write_json(p/job["output"], dict(result, retained={"u1":reason}))
        self.assertEqual(host_cycle(p, completed=[notice])["status"], "draft_ready")
        report = validate_draft(p)
        self.assertEqual(len(report["warnings"]), 1)
        self.assertEqual(list(report["retained"].values()), [reason])
        self.assertEqual(get_draft_progress(p)["calls_by_kind"], {"translation":1})

    def test_scoped_updates_and_full_retries_after_restart(self):
        p = self._project((2,))
        self.snapshot(p)
        advance_host_run(p, phase="draft", routing=route(translators=1))
        def exchange(completed=None):
            return draft_exchange(p, plan=lambda info: dict(select(info), worker="tx", session_id="s"),
                                  worker="tx", session_id="s", completed=completed)
        job = exchange()
        key, file = job["packet_id"], p/job["output"]
        task = job["view"]["task_id"]
        rows = [["u1", "标题"], ["u2", "误译"], ["u3", "北极星"]]
        write_json(file, dict(task_id=task, rows=rows))
        scope = file.with_name(key + ".scope.json")
        self.assertIn("checks", preflight_worker_result(p, key, worker="tx"))
        self.assertFalse(scope.exists())
        self.assertEqual(exchange(key)["allowed"], ["u1", "u2"])
        with self.assertRaisesRegex(ValueError, "reserved draft packet"):
            submit_host_result(p, self.answer(get_host_request(p)["tasks"][0]), worker="tx")
        original = scope.read_bytes()
        for bad in (dict(rows=rows[:2]+[["u3","北极星！"]]), dict(updates=[["u3","北极星！"]]),
                    dict(updates=[["u3", [["北", "南"]]]]), dict(updates=[["u2", [["不存在", "北"]]]]),
                    dict(updates=[["u2", [["误", "北"], ["误译", "南"]]]]),
                    dict(updates=[["u2","北极星"]]*2), dict(updates=[], rows=rows)):
            write_json(file, dict(task_id=task, **bad))
            self.assertEqual(exchange(key)["status"], "correction_required")
            self.assertEqual(scope.read_bytes(), original)
        write_json(file, dict(task_id=task, updates=[["u2", [["误", "北极"], ["译", "星。"]]]]))
        self.assertEqual(set(exchange(key)["checks"]), {"u1"})
        write_json(file, dict(task_id=task, updates=[["u1", "第1章"]]))
        self.assertEqual(preflight_worker_result(p, key, worker="tx")["status"], "ready")
        self.assertEqual(exchange(key)["status"], "draft_ready")
        self.assertFalse(validate_draft(p)["warnings"])
        self.assertEqual(get_draft_progress(p)["calls_by_kind"], {"translation":1})

    def test_exchange_five_packets_cold_restart_and_wrong_session(self):
        p = self._project((2,)*6)
        self.snapshot(p)
        advance_host_run(p, phase="draft", routing=route(translators=1))
        def exchange(key=None, session="a"):
            return draft_exchange(p, worker="tx", session_id=session, completed=key,
                                  plan=lambda info: dict(select(info), worker="tx", session_id=session))
        job = exchange()
        self.assertIn("rules_version", job["view"])
        self.assertEqual(exchange()["waiting"][0]["packet_id"], job["packet_id"])
        with self.assertRaisesRegex(ValueError, "session"):
            exchange(job["packet_id"], "other")
        for i in range(1, 7):
            view = job["view"]
            self.assertEqual("use_loaded_rules" in view, 1 < i <= 5)
            rows = [[r[0], f"第{i}章" if n == 0 else "北极星"] for n, r in enumerate(view["source_rows"])]
            write_json(p/job["output"], dict(task_id=view["task_id"], rows=rows))
            job = exchange(job["packet_id"], "a" if i <= 5 else "b")
            if i == 5:
                self.assertEqual(job["deferred"][0]["reason"], "session_limit")
                job = exchange(session="b")
        self.assertEqual(job["status"], "draft_ready")
        self.assertEqual(get_draft_progress(p)["calls_by_kind"], {"translation":6})
        self.assertEqual(get_draft_progress(p)["translation_packets_per_session"], [5, 1])

    def test_event_routes_mandatory_correction_once_and_blocks_waiver(self):
        source = self.root / "quote.md"
        quote = "La veille est anonyme. Il n’y a pas ma vigilance à la nuit. Ça veille."
        source.write_text(quote + "\n\nA small river flows.", encoding="utf-8")
        p = create_project(source, self.root/"projects")
        self.snapshot(p)
        advance_host_run(p, phase="draft", routing=route(translators=1))
        sent = []

        def event(key=None):
            return handle_draft_event(
                p, worker="owner", session_id="live", completed=key,
                plan=lambda info: dict(select(info), worker="owner", session_id="live"),
                enqueue=lambda job: sent.append(job) is None)

        self.assertIsNone(event())
        job, = sent
        key, task, file = job["packet_id"], job["view"]["task_id"], p/job["output"]
        rows = [["u1", quote], ["u2", "小河流淌。"]]
        write_json(file, dict(task_id=task, rows=rows, retained={"u1": "原文照录"}))
        preview = preflight_worker_result(p, key, worker="owner")
        self.assertEqual(preview["must_fix"], ["u1"])
        self.assertIsNone(event(key))
        self.assertEqual(sent[1]["must_fix"], ["u1"])
        self.assertNotIn("view", sent[1])
        self.assertEqual(sent[1]["output"], job["output"])
        write_json(file, dict(task_id=task, updates=[], retained={"u1": "下段有解释"}))
        self.assertEqual(event(key)["status"], "correction_required")
        self.assertEqual(len(sent), 2)
        self.assertEqual(get_draft_progress(p)["translated_words"], 0)
        write_json(file, dict(task_id=task, updates=[["u1", "警醒是无名的。夜里并没有我的警醒。醒着。"]]))
        self.assertEqual(event(key)["status"], "draft_ready")
        self.assertFalse(validate_draft(p)["warnings"])
        self.assertEqual(get_draft_progress(p)["calls_by_kind"], {"translation": 1})

    def test_draft_event_is_quiet_and_does_not_repeat_unconfirmed_jobs(self):
        p = self._project((2, 2))
        self.snapshot(p)
        advance_host_run(p, phase="draft", routing=route(translators=1))
        jobs = []

        def event(completed=None):
            return handle_draft_event(
                p, worker="tx", session_id="a", completed=completed,
                plan=lambda info: dict(select(info), worker="tx", session_id="a"),
                enqueue=lambda event: jobs.append(event) is None and len(jobs) == 1)

        self.assertIsNone(event())
        job, = jobs
        self.assertIn("section_context", job["view"]["context_capsule"]["batch"])
        write_json(p/job["output"], dict(task_id=job["view"]["task_id"],
                                         rows=[["u1", "第一章"], ["u2", "北极星"], ["u3", "北极星"]]))
        notice = event(job["packet_id"])
        self.assertEqual(notice, dict(status="check_delivery", packet_id=jobs[1]["packet_id"], worker="tx"))
        self.assertNotIn("section_context", jobs[1]["view"]["context_capsule"]["batch"])
        self.assertIn("section_context", read_worker_packet(
            p, notice["packet_id"], worker="tx")["context_capsule"]["batch"])
        self.assertEqual(event()["waiting"][0]["packet_id"], notice["packet_id"])
        self.assertEqual(len(jobs), 2)

    def test_rotation_reserves_one_cold_packet_and_rejects_recycled_context(self):
        p = self._project((2, 2, 2))
        self.snapshot(p)
        advance_host_run(p, phase="draft", routing=route(translators=1))
        jobs = []

        def plan(session):
            return lambda info: dict(select(info), worker="tx", session_id=session, max_session_packets=1)

        def event(session, completed=None):
            return handle_draft_event(
                p, worker="tx", session_id=session, completed=completed, plan=plan(session),
                next_session=lambda info: ("b", plan("b")),
                enqueue=lambda job: jobs.append(job) is None)

        self.assertIsNone(event("a"))
        for n, session in enumerate(("a", "b"), 1):
            job = jobs[-1]
            self.assertEqual(job["session_id"], session)
            self.assertIn("section_context", job["view"]["context_capsule"]["batch"])
            self.assertNotIn("continue_from", job)
            write_json(p/job["output"], dict(task_id=job["view"]["task_id"],
                                             rows=[["u1", f"第{n}章"], ["u2", "北极星"], ["u3", "北极星"]]))
            if n == 1:
                self.assertIsNone(event(session, job["packet_id"]))
            else:
                with self.assertRaisesRegex(ValueError, "unused draft"):
                    event(session, job["packet_id"])
        self.assertEqual(len(jobs), 2)
        self.assertEqual(get_draft_progress(p)["calls_by_kind"], {"translation": 2})

    def test_analogy_is_not_an_attribution(self):
        from private_translate.languages.en_zh_hans.draft import required_fix
        rules = load_language_package("en", "zh-Hans")["draft_audit"]
        source = "Analogous to what Nietzsche writes about appearance, such an image both shows and hides."
        glossary = [{"source": "Nietzsche", "preferred_translation": "尼采"}]
        wrong = "尼采谈到的这种作用有两个方面，既显露又隐藏。"
        self.assertIn("类比", required_fix(source, wrong, rules, glossary))
        self.assertIsNone(required_fix(source, "与尼采的论述类似，这种形象既显露又隐藏。", rules, glossary))
        self.assertIsNone(required_fix("Nietzsche writes that an image both shows and hides.", wrong, rules, glossary))

    def test_scoped_fragment_needs_one_exact_match(self):
        from private_translate.core.draft import correction_rows
        scope = dict(rows=[["u1", "死去与死去"]], allowed=["u1"])
        for edits in ([["死去", "死亡"]], [["死去与", "死去与"]], [], None):
            with self.assertRaises(ValueError):
                correction_rows(dict(task_id="a", updates=[["u1", edits]]), scope)
        patch = dict(task_id="a", updates=[["u1", [["与死去", "与死亡"]]]])
        self.assertEqual(correction_rows(patch, scope)["rows"], [["u1", "死去与死亡"]])
        self.assertEqual(scope["rows"], [["u1", "死去与死去"]])

    def test_rotation_still_checks_fresh_budget_and_does_not_retry(self):
        p = self._project((2, 2))
        self.snapshot(p)
        advance_host_run(p, phase="draft", routing=route(translators=1))
        plan = lambda info: dict(select(info), worker="tx", session_id="a", max_session_packets=1)
        job = draft_exchange(p, worker="tx", session_id="a", plan=plan)
        write_json(p/job["output"], dict(task_id=job["view"]["task_id"],
                                         rows=[["u1", "第一章"], ["u2", "北极星"], ["u3", "北极星"]]))
        notice = handle_draft_event(
            p, worker="tx", session_id="a", plan=plan, completed=job["packet_id"], enqueue=self.fail,
            next_session=lambda info: ("b", lambda i: dict(plan(i), session_id="b", five=200)))
        self.assertEqual(notice["deferred"][0]["reason"], "at_risk")
        self.assertEqual(get_draft_progress(p)["translation_packets_per_session"], [1])

    def test_only_unambiguous_preceding_examples_and_no_glossary_override(self):
        from private_translate.languages.en_zh_hans.draft import prior_usage, title_warning

        def unit(key, source, target):
            return SimpleNamespace(id=key, source_text=f"⟦K0⟧{source}⟦K1⟧", target_text=f"⟦K0⟧{target}⟦K1⟧",
                                   translatable=True, translation_status="translated")
        one = unit("a", "La Mort,", "《死》")
        two = unit("b", "le mourir", "死去（le mourir）")
        current = unit("c", "La Mort", "《死亡》（La Mort）")
        doc = SimpleNamespace(units=[one, two, current])
        payload = dict(units=[dict(id="c", source_text=current.source_text + " and dying")], glossary_slice=[])
        examples = prior_usage(doc, payload)
        self.assertEqual(examples, {"la mort": "《死》", "le mourir": "死去（le mourir）"})
        self.assertIn("《死》", title_warning(current, examples))
        self.assertIsNone(title_warning(unit("d", "La Mort?", "《死亡？》"), examples))
        payload["glossary_slice"] = [{"source": "Le Mourir"}]
        doc.units.insert(1, unit("other", "La Mort", "《死亡》"))
        self.assertFalse(prior_usage(doc, payload))

    def test_draft_metadata_preserves_original_and_legacy_requests(self):
        from private_translate.core.execution import _task_metadata
        meta = {"marks": [{"id": "0", "child_path": [1], "relative_path": "text/a.html"}]}
        batch = dict(reading_draft=True)
        self.assertIs(_task_metadata(meta, batch), meta)
        compact = _task_metadata(meta, dict(batch, host_mark_paths=True))
        self.assertEqual(compact, {"marks": [{"id": "0", "child_path": [1]}]})
        self.assertEqual(meta["marks"][0]["relative_path"], "text/a.html")

    def test_direct_draft_rejects_assumed_identity_and_accepts_explicit_person(self):
        source = self.root / "other.md"
        source.write_text("What is a future? The future of an other. But what or who is the other?",
                          encoding="utf-8")
        p = create_project(source, self.root/"projects")
        item, = advance_host_run(p, phase="draft", routing=route())["tasks"]
        response = self.answer(item)
        row, = response["translations"]
        row["target_text"] = "未来是什么？是另一个人的未来。可是，他者是什么，或是谁？"
        with self.assertRaisesRegex(ValueError, "correction required"):
            submit_host_result(p, response)
        row["target_text"] = "未来是什么？是某个他者的未来。可是，他者是什么，或是谁？"
        submit_host_result(p, response)
        self.assertEqual(advance_host_run(p)["status"], "draft_ready")
        from private_translate.languages.en_zh_hans.draft import required_fix
        rules = load_language_package("en", "zh-Hans")["draft_audit"]
        for text in ("(DEE 111/EE 66)", "The Concept of Anxiety", "S. Smith, The life of thought, 1985.",
                     "J. Smith. London: University Press, 1948."):
            self.assertIsNone(required_fix(text, text, rules))
        self.assertIsNone(required_fix("The future of another person.", "另一个人的未来。", rules))
        self.assertIsNone(required_fix("La veille est anonyme.", "警醒是无名的。La veille est anonyme.", rules))
        self.assertTrue(required_fix("La veille est anonyme.", "原文：La veille est anonyme.", rules))

    def test_lagged_measurement_still_reserves_whole_previous_generation(self):
        from private_translate.host import _session_budget
        prior = dict(packet_id="p", session_id="s", session_packets=4, input_estimate=8000,
                     output_reserve=8192, context_tokens=75000, rules_version="v")
        args = dict(session_id="s", context_before_packet="p")
        self.assertEqual(_session_budget(args, prior, 46000, single_delivery=True)[0], 62192)
        self.assertEqual(_session_budget(args, prior, 46000)[0], 91192)
        self.assertEqual(_session_budget(dict(args, context_before_packet="stale"), prior,
                                         46000, single_delivery=True)[0], 91192)

    def test_paired_verse_needs_both_lines_of_translation(self):
        from private_translate.languages.en_zh_hans.draft import required_fixes
        rules = load_language_package("en", "zh-Hans")["draft_audit"]
        rows = {1: ("Hier ist die Zeit.",)*2, 2: ("Sprich und bekenn.",)*2,
                3: ("(Here is the time.", "（此刻就在这里。"),
                4: ("Speak and proclaim.)", "说出来，并作证。）")}
        self.assertEqual(required_fixes(rows, rules), {})
        rows[4] = ("Speak and proclaim.)", "Speak and proclaim.)")
        self.assertTrue({1, 2}.issubset(required_fixes(rows, rules)))
        rows[3] = ("(DEE 111/EE 66)", "（第111页）")
        rows[4] = ("The words have many senses.", "这些词有多个义项。")
        self.assertEqual(set(required_fixes(rows, rules)), {1, 2})

    def test_draft_term_batches_cover_each_route_and_keep_native_budgets(self):
        from private_translate.core.batching import task_input_tokens
        terms = ["term" + chr(97 + i//26) + chr(97 + i%26) for i in range(70)]
        source = self.root / "many.md"
        source.write_text(" ".join(terms), encoding="utf-8")
        p = create_project(source, self.root/"projects")
        req = advance_host_run(p, phase="draft", routing=route(difficult=terms[:2], polysemous=terms[2:]))
        keys = []
        self.assertGreater(len(req["tasks"]), 2)
        for item in req["tasks"]:
            task = item["task"]
            group = task["source_keys"]
            keys.extend(group)
            self.assertLessEqual(task_input_tokens(task), 12000)
            self.assertLessEqual(120 + sum(80 + len(k.encode()) for k in group),
                                 8192 if item["tier"] == "strong" else 4096)
            self.assertTrue(all((k in terms[:2]) == (item["tier"] == "strong") for k in group))
            self.assertEqual(len(task["candidate_snapshots"]), len(group))
        self.assertCountEqual(keys, terms)
        self.assertEqual(advance_host_run(p), req)
        self.assertFalse(load_glossary(p/"glossary/terms.csv"))

    def test_draft_mark_roundtrip_and_literal_collision(self):
        p = self._project((2,))
        item, = advance_host_run(p, phase="draft", routing=route())["tasks"]
        payload = compact_task(item["task"])
        unit = payload["units"][0]
        text = "⟦P1⟧⟦K0⟧⟦/P1⟧" * 20
        unit.update(source_text=text, protected_tokens=re.findall(r"⟦[^⟧]+⟧", text))
        unit["metadata"]["marks"] = [dict(id=str(n), kind="keep") for n in range(20)]
        prepare_draft(payload)
        view = continuous_view(payload, "tx")
        row = view["source_rows"][0]
        self.assertEqual(row[2], "~+1;~0;~-1;" * 20)
        self.assertEqual(row[3]["template_by_mark_id_0_based"], [0]*20)
        unit["metadata"]["marks"] = [
            dict(id=str(n), kind="keep", node=dict(t="RawInline", c=["html", "<b>"])) for n in range(20)]
        html = continuous_view(payload, "tx", known_rules=view["rules_version"])
        self.assertEqual(html["keep_raw_html_templates_zero_based"], ["<b>"])
        self.assertNotIn("section_context", html["context_capsule"]["batch"])
        payload["context_capsule"]["batch"]["section_context"] = "changed"
        unit["metadata"]["marks"][0]["extra"] = "preserve this"
        changed = continuous_view(payload, "tx", known_rules=view["rules_version"])
        self.assertEqual(changed["context_capsule"]["batch"]["section_context"], "changed")
        self.assertNotIn("keep_raw_html_templates_zero_based", changed)
        self.assertEqual(changed["mark_templates_zero_based"][0]["extra"], "preserve this")
        result = dict(task_id=view["task_id"], rows=[r[:1]+[r[2]] for r in view["source_rows"]])
        restored = restore_result(payload, result, continuous=True, compact=True)
        self.assertEqual(restored["translations"][0]["target_text"], text)
        del payload["inline_marks"]
        unit["source_text"] += " ~9;"
        prepare_draft(payload)
        self.assertNotIn("inline_marks", payload)

    def test_dates_are_typed_and_other_numbers_remain_checked(self):
        language = load_language_package("en", "zh-Hans")
        rules = language["draft_audit"]
        def match(a, b):
            return NUMBER_CHECKS[rules["number_check"]](a, b, rules["numbers"])
        self.assertTrue(match("January 1948", "1948年1月"))
        self.assertTrue(match("the January 1948 number of Critique, p. 6", "《批评》1948年1月号，第6页"))
        self.assertTrue(match("Sep. 3, 1948", "1948年九月3日"))
        self.assertTrue(match("31 December 1948", "1948 年 12 月 31 日"))
        self.assertTrue(match("Nov. 1948", "Nov. 1948"))
        for target in ("1948年2月，第6页", "1949年1月，第6页", "1948年，第6页",
                       "1948年1月，第7页", "1948年1月6日", "1948年1月，第6页，第6页"):
            self.assertFalse(match("January 1948, p. 6", target))
        self.assertFalse(match("January 1948, April 1950", "1948年4月，1950年1月"))
        self.assertFalse(match("June 4, 1950", "1950年6月5号"))
        self.assertTrue(match("Lecture 2 in February 1994", "1994年2月的第二讲"))
        self.assertTrue(match("Chapter 21, Lecture 10", "第二十一章，第十讲"))
        self.assertFalse(match("Lecture 2 in February 1994", "1994年2月"))
        self.assertFalse(match("Lecture 2, p. 3", "第三讲，第2页"))
        self.assertFalse(match("Chapter 2", "第二讲"))
        self.assertFalse(match("Chapter 1", "第一章1"))
        rows = [("a","January 1948 number of Critique"), ("b","will not die"),
                ("c","Ça veille"), ("d","Platonic quarrel"), ("e","(" + "a"*105 + ")")]
        cues = passage_checks(rows, language["draft_checks"])
        self.assertEqual({key for cue in cues for key in cue["units"]}, set("abcde"))

    def test_batch_resume_preserves_context_and_bounds(self):
        from private_translate.core.batching import task_input_tokens, estimate_tokens
        p = self._project((110,))
        req = advance_host_run(p, phase="draft", routing=route())
        ids = []
        while req["status"] == "awaiting_host":
            item, = req["tasks"]
            task = item["task"]
            self.assertLessEqual(task_input_tokens(task), 12000)
            self.assertLessEqual(220 + sum(60 + estimate_tokens(u["source_text"]) for u in task["units"]), 8192)
            if ids:
                context = task["context_capsule"]["batch"]
                self.assertTrue(context["neighbors"][0]["target"])
            ids.extend(task["unit_ids"])
            submit_host_result(p, self.answer(item))
            req = advance_host_run(p)
        self.assertEqual(req["status"], "draft_ready")
        self.assertEqual(len(ids), 111)
        self.assertEqual(len(set(ids)), len(ids))

    def test_only_one_pass_for_ambiguous_warnings(self):
        p = self._project((2,))
        req = advance_host_run(p, phase="draft", routing=route())
        for _ in range(2):
            item, = req["tasks"]
            response = self.answer(item)
            response["translations"][-1]["target_text"] = "外文引文 1987"
            submit_host_result(p, response)
            req = advance_host_run(p)
        self.assertEqual(req["status"], "draft_ready")
        self.assertEqual(req["warnings"], 2)
        self.assertEqual(len(validate_draft(p)["warnings"]), 2)

    def test_long_untranslated_copy_rejected_before_merge(self):
        source = self.root / "prose.md"
        source.write_text("A river flows. " * 22, encoding="utf-8")
        p = create_project(source, self.root/"projects")
        item, = advance_host_run(p, phase="draft", routing=route())["tasks"]
        response = self.answer(item)
        row, = response["translations"]
        row["target_text"] = item["task"]["units"][0]["source_text"]
        with self.assertRaisesRegex(ValueError, "copied"):
            submit_host_result(p, response)
        self.assertEqual(get_host_request(p)["tasks"], [item])
        self.assertEqual(get_draft_progress(p)["translated_words"], 0)
        self.assertFalse((p/"qa/draft.json").exists())

    def test_epub_and_parallel_resume(self):
        source = self.root / "test.epub"
        make_epub(source, obfuscated_font=True)
        p = create_project(source, self.root/"projects")
        req, kinds = self.drain(p, advance_host_run(p, phase="draft", routing=route("antigravity")))
        self.assertNotIn("chapter_review", kinds)
        self.assertTrue(validate_draft(p)["target_only"].endswith(".draft.epub"))
        p = self._project((2, 2, 2))
        first, second = advance_host_run(p, phase="draft", routing=route())["tasks"]
        submit_host_result(p, self.answer(first))
        req = advance_host_run(p)
        self.assertIn(second, req["tasks"])
        self.assertEqual(self.drain(p, req)[0]["status"], "draft_ready")
