from copy import deepcopy
import unittest

from private_translate.core.batching import fit_task_batches, task_input_tokens
from private_translate.core.execution import SCHEMAS
from private_translate.core.language import load_language_package
from private_translate.core.packets import (add_passage_checks, compact_view, continuous_view,
                                            restore_result)
from private_translate.core.routing import BookProfile
from private_translate.core.worker import expand_translation
from private_translate.host import _session_budget
import test_batching


class ContinuousHandoffTests(unittest.TestCase):
    def setUp(self):
        self.checks = load_language_package("en", "zh-Hans")["passage_checks"]
        self.rows = [
            ("Not X but rather Y.", "不是甲，还想乙。", "转折"),
            ("Being detached from beings", "摆脱了存在者之后", "限定"),
            ("stronger than death, namely dying itself", "比死亡更强的是濒死", "过程"),
            ("Mon père y tient l’urne fatale.", "父亲决定生死。", "引文"),
            ("not even in death", "连死也逃不脱", "否定"),
            ("Le parti pris des choses", "站在事物一边", "作品名"),
        ]
        rows = [dict(unit_id=str(i), source_text=s, target_text=t) for i, (s,t,_) in enumerate(self.rows)]
        self.payload = dict(task_id="task", task_type="chapter_review", schema_version=1,
                            chapter_id="section", reviewer_id="reviewer", translation_owner_id="owner",
                            base_chapter_digest="b"*64, target_digest="c"*64, rubric="review all",
                            source_units=rows, required_evidence_schema=SCHEMAS["ReviewEvidence"],
                            context_capsule=dict(review_batch=dict(index=0, count=1,
                                unit_ids=[row["unit_id"] for row in rows]),
                                quality_rules=["do not omit"], glossary_slice=[{"source":"Being"}]))
        self.ids = [f"u{i+1}" for i in range(len(rows))]

    def test_full_review_with_cues_and_scoped_rules(self):
        original = deepcopy(self.payload)
        add_passage_checks(self.payload, self.checks)
        first = continuous_view(self.payload, "worker")
        version = first["rules_version"]
        second = continuous_view(self.payload, "worker", known_rules=version)
        self.assertNotIn("rubric", second)
        self.assertLess(task_input_tokens(second), task_input_tokens(compact_view(original, "worker")))
        for key, (src, tgt, hint), row in zip(self.ids, self.rows, second["bilingual_rows"], strict=True):
            self.assertEqual(row, [key, src, tgt])
            self.assertTrue(any(key in cue["units"] and hint in cue["check"] for cue in first["read_also"]))
        self.assertEqual(second["context_capsule"]["quality_rules"], ["do not omit"])
        self.assertEqual(second["context_capsule"]["glossary_slice"], [{"source":"Being"}])
        self.assertEqual(first["output_contract"]["severity"], ["critical","major","minor","suggestion"])
        self.assertIn("rubric", continuous_view(self.payload, "another", known_rules=version))
        self.payload["rubric"] = "changed"
        self.assertIn("rubric", continuous_view(self.payload, "worker", known_rules=version))
        self.assertEqual(original["source_units"], self.payload["source_units"])

    def test_review_coverage_and_no_fabricated_findings(self):
        result = dict(task_id="task", reviewed=self.ids, summary="ok", issues=[])
        def restore(**changes):
            return restore_result(self.payload, {**result, **changes}, compact=True, continuous=True)
        self.assertEqual(restore()["issues"], [])
        row = ["u3", "fidelity", "major", "process", "dying"]
        expanded = restore(issues=[row])
        self.assertEqual(expanded["issues"][0]["unit_id"], "2")
        self.assertEqual(expanded["issues"][0]["suggested_fix"], "dying")
        self.assertEqual(expanded["target_digest"], self.payload["target_digest"])
        for bad in (dict(task_id="other"), dict(reviewed=self.ids[:-1]), dict(reviewed=self.ids[::-1]),
                    dict(reviewed=["u1"]*len(self.ids)), dict(target_digest="forged"), dict(issues=[row[:-1]]),
                    dict(issues=[["u0", *row[1:]]]), dict(issues=[row+[1]]), dict(issues=[{}])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                restore(**bad)

    def test_mark_templates_keep_attributes_and_reject_wrong_order_even_for_edits(self):
        marks = [dict(id=str(n), kind="keep", node=dict(t="RawInline", c=["html", "<b title='a'>"]))
                 for n in range(10)]
        tokens = [f"⟦K{n}⟧" for n in range(10)]
        text = "text" + "".join(tokens)
        task = dict(task_id="test", task_type="translation", proper_noun_occurrences=[],
                    units=[dict(id="long", metadata=dict(marks=marks), source_text=text,
                                protected_tokens=tokens, source_hash="x")],
                    context_capsule=dict(batch=dict(current_targets={"long": text})),
                    output_contract={"required_unit_ids":["long"]})
        v = continuous_view(task, "tx")
        meta = v["units"][0]["metadata"]
        templates = v["mark_templates_zero_based"]
        self.assertEqual([dict(templates[n], id=i) for i,n in meta["mark_id_template_index"]], marks)
        self.assertEqual(v["units"][0]["source_text"], text)
        for row in (dict(target_text="译"), dict(target_text="".join(reversed(tokens))),
                    dict(edits=[[tokens[0]+tokens[1],tokens[1]+tokens[0]]])):
            with self.assertRaisesRegex(ValueError, "protected"):
                expand_translation({"task":task}, dict(task_id="test",translations=[dict(row,unit_id="long")]),
                                   ordered=True)

    def test_lag_and_session_change(self):
        with self.assertRaises(ValueError):
            BookProfile("codex", continuous_handoff=True)
        prior = dict(packet_id="p", session_id="s", session_packets=2, input_estimate=8000,
                     output_reserve=4096, context_tokens=9000, rules_version="v")
        args = dict(session_id="s")
        used, meta = _session_budget(args, prior, 10000)
        self.assertEqual(used, 21096)
        self.assertEqual(meta["previous_rules"], "v")
        self.assertEqual(meta["session_packets"], 3)
        prior["tokens"] = {"output":1800}
        self.assertEqual(_session_budget(args, prior, 10000)[0], 18800)
        self.assertEqual(_session_budget(dict(args,context_through="p"), prior, 18000)[0], 18000)
        self.assertEqual(_session_budget(dict(session_id="next"), prior, 1500),
                         (1500,dict(session_id="next",session_packets=1)))
        self.assertNotIn("previous", _session_budget(args, dict(prior,failed=True), 19000)[1])

    def test_adjacent_fragments_join_only_when_both_budgets_fit(self):
        make = test_batching.BatchingTests().unit
        units = [make("A"*n, str(i)) for i,n in enumerate([210, 45, 45, 210])]
        def pack(group):
            return [(group,"")]
        def draft(group, context):
            return {"task_type":"translation", "text":"".join(u.source_text for u in group)}
        budget = task_input_tokens(draft(units[:1], ""))
        def run(output):
            return fit_task_batches(units,budget,pack,draft,consolidate=True,output_budget=output)
        self.assertEqual([len(g) for g,_ in run(370)], [1,2,1])
        self.assertEqual([u.id for g,_ in run(370) for u in g], [u.id for u in units])
        self.assertEqual([len(g) for g,_ in run(369)], [1,1,1,1])
        bounded = fit_task_batches(units, budget, pack, draft, consolidate=True, review_output_budget=539)
        self.assertEqual([len(g) for g, _ in bounded], [1,1,1,1])
