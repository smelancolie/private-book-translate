import csv
import json
from pathlib import Path
import tempfile
import unittest
import uuid
import zipfile

from private_translate.core.batching import (
    merge_split_units, provider_budgets, split_oversized_units, task_input_tokens,
)
from private_translate.core.execution import (
    apply_translation_patch, create_translation_task, load_translation_task,
)
from private_translate.core.glossary import FIELDS
from private_translate.core.language import load_language_package
from private_translate.core.model import Document
from private_translate.core.pipeline import build_project, validate_project
from private_translate.core.project import create_project
from private_translate.core.providers import ProviderCapabilities
from private_translate.core.qa import validate_qa
from private_translate.core.routing import ModelRouting
from private_translate.core.spotcheck import create_spotcheck_round, create_spotcheck_tasks
from private_translate.core.state import read_json
from private_translate.formats.epub import EpubAdapter
from private_translate.formats.markdown import MarkdownAdapter
from private_translate.host import (
    advance_host_run, finish_host_spotcheck, finish_host_spotcheck_repair,
    start_host_spotcheck, start_host_spotcheck_repair, submit_host_result,
)

import test_spotcheck_efficiency as eff_fixture


FAST_CAPS = ProviderCapabilities("local-host", "model-fast", 4000, 512, True, True)
STANDARD_CAPS = ProviderCapabilities("local-host", "model-standard", 8000, 1024, True, True)
STRONG_CAPS = ProviderCapabilities("local-host", "model-strong", 12000, 2048, True, True)


def _write_epub(path: Path, files: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("mimetype", b"application/epub+zip", compress_type=zipfile.ZIP_STORED)
        for name, data in files.items():
            archive.writestr(name, data)


def _minimal_epub_with_non_spine_note(path: Path) -> None:
    container = b"""<?xml version="1.0" encoding="UTF-8"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles>
</container>"""
    opf = b"""<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:identifier id="uid">urn:uuid:11111111-1111-1111-1111-111111111111</dc:identifier>
    <dc:title>Harbor Book</dc:title>
    <dc:language>en</dc:language>
    <meta property="dcterms:modified">2026-01-01T00:00:00Z</meta>
  </metadata>
  <manifest>
    <item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>
    <item id="ch1" href="ch1.xhtml" media-type="application/xhtml+xml"/>
    <item id="notes" href="notes.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine>
    <itemref idref="ch1"/>
  </spine>
</package>"""
    nav = b"""<?xml version="1.0" encoding="UTF-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" xml:lang="en">
<head><title>Navigation</title></head>
<body><nav epub:type="toc"><h1>Contents</h1><ol><li><a href="ch1.xhtml">Chapter One</a></li></ol></nav></body>
</html>"""
    ch1 = b"""<?xml version="1.0" encoding="UTF-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="en">
<head><title>Chapter One</title></head>
<body>
  <h1>Chapter One</h1>
  <p>The first long sentence describes the harbor in quiet detail. The second long sentence traces the <em>bright lantern</em> across the stone bridge. The third long sentence closes the evening walk safely <a href="notes.xhtml#n1">note 1</a>.</p>
</body>
</html>"""
    notes = b"""<?xml version="1.0" encoding="UTF-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="en">
<head><title>Endnotes</title></head>
<body>
  <h1>Endnotes</h1>
  <p id="n1">This linked non-spine endnote explains the harbor lantern history.</p>
</body>
</html>"""
    _write_epub(path, {
        "META-INF/container.xml": container,
        "OEBPS/content.opf": opf,
        "OEBPS/nav.xhtml": nav,
        "OEBPS/ch1.xhtml": ch1,
        "OEBPS/notes.xhtml": notes,
    })


class ArchitectureReviewFixesTests(unittest.TestCase):
    def setUp(self):
        self.repo = Path(__file__).parents[1]
        temp_base = self.repo / ".test-tmp"
        temp_base.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="arch-fixes-", dir=temp_base)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def _create_md_project(self, markdown: str, terms: list[tuple[str, str]] | None = None) -> Path:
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

    def _run_to_spotcheck_pending(self, project: Path, routing: ModelRouting, worker: eff_fixture.EfficiencyWorker):
        request = advance_host_run(project, routing=routing)
        for _ in range(150):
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

    def test_split_oversized_paragraph_renders_all_fragments_in_markdown_and_epub(self):
        # 1) Markdown target-only + bilingual
        md_source = self.root / "long.md"
        md_source.write_text(
            "# Chapter 1\n\n"
            "First detailed sentence about the quiet river harbor. "
            "Second detailed sentence about the bright stone bridge. "
            "Third detailed sentence about the evening tide.\n",
            encoding="utf-8",
        )
        md_adapter = MarkdownAdapter()
        md_doc = md_adapter.import_file(md_source, "en", "zh-Hans")
        split_oversized_units(md_doc, max_tokens=20)
        para_frags = [u for u in md_doc.units if u.type == "paragraph"]
        self.assertEqual(len(para_frags), 3)
        for u in md_doc.units:
            if u.type == "heading":
                u.target_text = "第一章"
        para_frags[0].target_text = "第一句译文。"
        para_frags[1].target_text = "第二句译文。"
        para_frags[2].target_text = "第三句译文。"

        md_target = md_adapter.render(md_doc, self.root / "out.zh-Hans.md", bilingual=False)
        md_text = md_target.read_text(encoding="utf-8")
        self.assertIn("第一句译文。第二句译文。第三句译文。", md_text)

        md_bi = md_adapter.render(md_doc, self.root / "out.bilingual.md", bilingual=True)
        md_bi_text = md_bi.read_text(encoding="utf-8")
        self.assertIn("第一句译文。第二句译文。第三句译文。", md_bi_text)
        self.assertIn("First detailed sentence", md_bi_text)

        # 2) EPUB target-only + bilingual + linked non-spine XHTML (#1 & #2 together)
        epub_source = self.root / "harbor.epub"
        _minimal_epub_with_non_spine_note(epub_source)
        epub_adapter = EpubAdapter()
        epub_doc = epub_adapter.import_file(epub_source, "en", "zh-Hans")
        # Verify linked non-spine notes.xhtml was imported (#2)
        note_units = [u for u in epub_doc.units if u.locator.get("item_path") == "OEBPS/notes.xhtml"]
        self.assertTrue(any("non-spine endnote" in u.source_text for u in note_units))

        split_oversized_units(epub_doc, max_tokens=32)
        ch1_paras = [u for u in epub_doc.units if u.locator.get("item_path") == "OEBPS/ch1.xhtml" and u.type == "paragraph"]
        self.assertEqual(len(ch1_paras), 3)
        for u in epub_doc.units:
            if u.translatable and u not in ch1_paras:
                u.target_text = f"译：{u.source_text}"
        ch1_paras[0].target_text = "首句译文。"
        # Preserve inline emphasis markers in fragment 2
        ch1_paras[1].target_text = ch1_paras[1].source_text.replace("The second long sentence traces the ", "次句描绘").replace("bright lantern", "明亮灯笼").replace(" across the stone bridge.", "。")
        ch1_paras[2].target_text = ch1_paras[2].source_text.replace("The third long sentence closes the evening walk safely ", "末句收束").replace("note 1", "注1").replace(".", "。")

        out_epub = epub_adapter.render(epub_doc, self.root / "out.zh-Hans.epub", bilingual=False, source_path=epub_source)
        with zipfile.ZipFile(out_epub) as archive:
            ch1_xml = archive.read("OEBPS/ch1.xhtml").decode("utf-8")
            notes_xml = archive.read("OEBPS/notes.xhtml").decode("utf-8")
        self.assertIn("首句译文。", ch1_xml)
        self.assertIn("次句描绘", ch1_xml)
        self.assertIn("明亮灯笼", ch1_xml)
        self.assertIn("末句收束", ch1_xml)
        self.assertIn("译：This linked non-spine endnote", notes_xml)

        out_bi = epub_adapter.render(epub_doc, self.root / "out.bilingual.epub", bilingual=True, source_path=epub_source)
        with zipfile.ZipFile(out_bi) as archive:
            bi_ch1_xml = archive.read("OEBPS/ch1.xhtml").decode("utf-8")
        # Bilingual mode emits 1 original <p> + 1 merged translated <p>, not 3 separate clones
        self.assertEqual(bi_ch1_xml.count("<p"), 2)
        self.assertIn("首句译文。", bi_ch1_xml)
        self.assertIn("末句收束", bi_ch1_xml)

    def test_spotcheck_multi_batch_repair_continues_until_all_chapter_units_fixed(self):
        lines = ["# Chapter 1"] + [
            f"Sentence {i:02d} describes the old harbor wall and evening wind across the bay in steady detail."
            for i in range(1, 25)
        ]
        project = self._create_md_project("\n\n".join(lines) + "\n")
        routing = ModelRouting.balanced(fast=FAST_CAPS, strong=STRONG_CAPS)
        worker = eff_fixture.EfficiencyWorker()
        self._run_to_spotcheck_pending(project, routing, worker)

        req = start_host_spotcheck(project, seed=31, reviewer_a_id="worker:a", reviewer_b_id="worker:b")
        para_sample = next(
            s for item in req["tasks"] for s in item["task"]["assigned_samples"]
            if s["type"] == "paragraph"  # The paragraph stratum also contains the heading.
        )
        for item in req["tasks"]:
            task = item["task"]
            sample_ids = {s["unit_id"] for s in task["assigned_samples"]}
            findings = []
            if para_sample["unit_id"] in sample_ids:
                findings = [{
                    "unit_id": para_sample["unit_id"], "family_id": "multi-batch-family",
                    "category": "mechanical_literalism", "severity": "blocking",
                    "description": "Systematic literalism across chapter.",
                    "reusable_rule": "Rewrite spatial idioms naturally in Chinese.",
                }]
            submit_host_result(project, {
                "schema_version": 1, "task_id": task["task_id"], "round_id": task["round_id"],
                "reviewer_id": task["reviewer_id"],
                "scores": {s["unit_id"]: 90 for s in task["assigned_samples"]},
                "findings": findings, "style_debt_count": 1 if findings else 0,
            })
        self.assertEqual(finish_host_spotcheck(project)["result"]["round_status"], "DEFECT_FOUND")

        document = Document.from_dict(read_json(project / "work/document.json"))
        all_para_ids = [u.id for u in document.units if u.type == "paragraph"]
        # Use a tight repair capability budget so 24 paragraphs split into multiple batches.
        tight_repair_caps = ProviderCapabilities("local-host", "model-strong", 2600, 256, True, True)
        seen_dispatched_ids = set()
        waves = 0
        while True:
            waves += 1
            repair_req = start_host_spotcheck_repair(
                project,
                unit_ids=all_para_ids if waves == 1 else None,
                capabilities=tight_repair_caps,
            )
            self.assertEqual(repair_req["status"], "awaiting_host")
            batch_ids = {uid for item in repair_req["tasks"] for uid in item["task"]["required_unit_ids"]}
            self.assertFalse(seen_dispatched_ids & batch_ids, "Repair wave must not re-dispatch already completed units")
            seen_dispatched_ids.update(batch_ids)
            for item in repair_req["tasks"]:
                submit_host_result(project, worker.execute(item, repair_prefix=f"第{waves}批修复："))
            done = finish_host_spotcheck_repair(project)
            if done["status"] == "spotcheck_repairs_applied":
                self.assertEqual(done["remaining_unit_ids"], [])
                break
            self.assertEqual(done["status"], "spotcheck_repairs_more_pending")
            self.assertTrue(done["remaining_unit_ids"])
            self.assertLess(waves, 20)

        self.assertGreater(waves, 1)
        self.assertEqual(seen_dispatched_ids, set(all_para_ids))
        self.assertEqual(set(done["fixed_units"]), set(all_para_ids))

    def test_spotcheck_batches_tasks_within_budget_and_aggregates_evidence(self):
        lines = ["# Chapter 1"] + [
            f"Paragraph {i:02d} records how travelers crossed the northern stone bridge before sunset in clear autumn weather."
            for i in range(1, 21)
        ]
        project = self._create_md_project("\n\n".join(lines) + "\n")
        tight_spot_caps = ProviderCapabilities("local-host", "model-spot-tight", 2800, 256, True, True)
        routing = ModelRouting.balanced(fast=FAST_CAPS, strong=STRONG_CAPS, spotcheck=tight_spot_caps)
        worker = eff_fixture.EfficiencyWorker()
        self._run_to_spotcheck_pending(project, routing, worker)

        language = load_language_package("en", "zh-Hans")
        spot_budget = provider_budgets(tight_spot_caps, language)["review_batch_target_tokens"]

        for seed in (41, 42):
            req = start_host_spotcheck(project, seed=seed, reviewer_a_id="worker:a", reviewer_b_id="worker:b")
            # Must split beyond 2 total tasks to honor the tight spotcheck budget!
            self.assertGreater(len(req["tasks"]), 2)
            for item in req["tasks"]:
                task = item["task"]
                self.assertLessEqual(task_input_tokens(task), spot_budget)
                submit_host_result(project, {
                    "schema_version": 1, "task_id": task["task_id"], "round_id": task["round_id"],
                    "reviewer_id": task["reviewer_id"],
                    "scores": {s["unit_id"]: 96 for s in task["assigned_samples"]},
                    "findings": [], "style_debt_count": 0,
                })
            finished = finish_host_spotcheck(project)
            self.assertEqual(finished["result"]["status"], "PASS")

        build_project(project)
        validate_project(project)

        # Impossibly small budget rejects before leaving a broken round directory behind.
        tiny_caps = ProviderCapabilities("local-host", "model-tiny", 300, 64, True, True)
        with self.assertRaisesRegex(ValueError, "exceeds the configured review input budget"):
            start_host_spotcheck(
                project, seed=43, reviewer_a_id="worker:a", reviewer_b_id="worker:b",
                model="model-tiny", capabilities=tiny_caps,
            )

    def test_normal_patch_application_reuses_incremental_book_consistency_cache(self):
        markdown = (
            "# Chapter 1\n\n"
            "North Star shines over the bay.\n\n"
            "North Star guides every vessel.\n\n"
            "An ordinary sentence without any glossary term.\n\n"
            "# Chapter 2\n\n"
            "Harbor Bell rings at dawn.\n\n"
            "Harbor Bell rings at dusk.\n"
        )
        project = self._create_md_project(markdown, terms=[("North Star", "北极星"), ("Harbor Bell", "港钟")])
        routing = ModelRouting.balanced(fast=FAST_CAPS, strong=STRONG_CAPS)
        worker1 = eff_fixture.EfficiencyWorker()
        self._run_to_spotcheck_pending(project, routing, worker1)

        # Apply a REAL TranslationPatch to the ordinary non-term sentence (marks book-consistency.json STALE).
        document = Document.from_dict(read_json(project / "work/document.json"))
        ordinary = next(u for u in document.units if "ordinary sentence" in u.source_text)
        task_path = create_translation_task(project, ordinary.section_id, "agent:translation-owner", unit_ids=[ordinary.id])
        task = load_translation_task(project, task_path.stem)
        apply_translation_patch(project, {
            "schema_version": 1, "patch_id": str(uuid.uuid4()), "task_id": task["task_id"],
            "task_type": "translation", "chapter_id": task["chapter_id"], "owner_id": task["owner_id"],
            "base_document_revision": task["base_document_revision"],
            "base_chapter_digest": task["base_chapter_digest"],
            "translations": [{"unit_id": ordinary.id, "source_hash": ordinary.source_hash, "target_text": "普通句子的真实补丁修订。"}],
            "model": "model-strong",
        })
        self.assertEqual(read_json(project / "qa/book-consistency.json")["status"], "STALE")

        worker2 = eff_fixture.EfficiencyWorker()
        self._run_to_spotcheck_pending(project, routing, worker2)
        dispatched_types = {ttype for ttype, _, _, _ in worker2.dispatched}
        self.assertEqual(dispatched_types, {"chapter_review"})
        self.assertEqual(read_json(project / "qa/book-consistency.json")["status"], "PASS")
        validate_qa(project, Document.from_dict(read_json(project / "work/document.json")))

        # Apply a REAL TranslationPatch to ONE North Star sentence; only North Star should re-audit, not Harbor Bell.
        document = Document.from_dict(read_json(project / "work/document.json"))
        ns_unit = next(u for u in document.units if "North Star shines" in u.source_text)
        task_path = create_translation_task(project, ns_unit.section_id, "agent:translation-owner", unit_ids=[ns_unit.id])
        task = load_translation_task(project, task_path.stem)
        apply_translation_patch(project, {
            "schema_version": 1, "patch_id": str(uuid.uuid4()), "task_id": task["task_id"],
            "task_type": "translation", "chapter_id": task["chapter_id"], "owner_id": task["owner_id"],
            "base_document_revision": task["base_document_revision"],
            "base_chapter_digest": task["base_chapter_digest"],
            "translations": [{"unit_id": ns_unit.id, "source_hash": ns_unit.source_hash, "target_text": "中文：北极星照耀海湾。"}],
            "model": "model-strong",
        })
        self.assertEqual(read_json(project / "qa/book-consistency.json")["status"], "STALE")

        worker3 = eff_fixture.EfficiencyWorker()
        self._run_to_spotcheck_pending(project, routing, worker3)
        consistency_terms = [
            json.loads(task["context_capsule"]["batch"]["section_context"])["candidate_term"]
            for ttype, _, _, task in worker3.dispatched if ttype == "book_consistency"
        ]
        self.assertEqual(consistency_terms, ["North Star"])

    def test_economy_preset_rubric_clarity_and_language_package_rules(self):
        # #6: economy preset keeps chapter_review on strong even when standard is supplied.
        economy = ModelRouting.economy(fast=FAST_CAPS, standard=STANDARD_CAPS, strong=STRONG_CAPS)
        self.assertEqual(economy.terminology.tier, "fast")
        self.assertEqual(economy.translation.tier, "fast")
        self.assertEqual(economy.book_consistency.tier, "fast")
        self.assertEqual((economy.chapter_review.model, economy.chapter_review.tier), ("model-strong", "strong"))
        self.assertEqual((economy.repair.model, economy.repair.tier), ("model-strong", "strong"))
        self.assertEqual((economy.spotcheck.model, economy.spotcheck.tier), ("model-strong", "strong"))

        # #7: spotcheck rubric explicitly forbids omitting severity on a finding.
        project = self._create_md_project("# Chapter 1\n\nA calm evening beside the stone wall.\n")
        worker = eff_fixture.EfficiencyWorker()
        self._run_to_spotcheck_pending(project, economy, worker)
        document = Document.from_dict(read_json(project / "work/document.json"))
        round_dir = create_spotcheck_round(project, document, seed=55)
        tasks = create_spotcheck_tasks(project, document, round_dir, "worker:a", "worker:b", model="model-strong")
        rubric = tasks["reviewer_1"]["rubric"]
        self.assertIn("never omit the severity field", rubric)
        self.assertIn("missing severity defaults to 'blocking'", rubric)

        # #8: language-specific rules live in the en -> zh-Hans language package.
        pkg = load_language_package("en", "zh-Hans")
        self.assertIn("names_pattern", pkg["terminology_discovery"])
        self.assertIn("Simplified Chinese", pkg["terminology_proposal_rubric"])
        self.assertTrue(any("Simplified Chinese" in rule for rule in pkg["translation_quality_rules"]))


if __name__ == "__main__":
    unittest.main()
