from pathlib import Path
import tempfile
import unittest
import zipfile

from private_translate.core.model import Document
from private_translate.core.project import create_project, import_draft_translation
from private_translate.core.providers import ProviderCapabilities
from private_translate.core.state import read_json
from private_translate.formats.epub import EpubAdapter
from private_translate.host import (
    ModelRouting, advance_host_run, get_project_status, submit_host_result,
)

import test_spotcheck_efficiency as eff_fixture


FAST_CAPS = ProviderCapabilities("local-host", "model-fast", 4000, 512, True, True)
STRONG_CAPS = ProviderCapabilities("local-host", "model-strong", 12000, 2048, True, True)


def _write_epub(path: Path, files: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("mimetype", b"application/epub+zip", compress_type=zipfile.ZIP_STORED)
        for name, data in files.items():
            archive.writestr(name, data)


def _epub_pair(root: Path, *, drop_em_in_draft: bool = False) -> tuple[Path, Path]:
    container = b"""<?xml version="1.0" encoding="UTF-8"?>
<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">
  <rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles>
</container>"""
    opf = b"""<?xml version="1.0" encoding="UTF-8"?>
<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid">
  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
    <dc:identifier id="uid">urn:uuid:22222222-2222-2222-2222-222222222222</dc:identifier>
    <dc:title>Draft Book</dc:title>
    <dc:language>en</dc:language>
    <meta property="dcterms:modified">2026-01-01T00:00:00Z</meta>
  </metadata>
  <manifest>
    <item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>
    <item id="ch1" href="ch1.xhtml" media-type="application/xhtml+xml"/>
  </manifest>
  <spine><itemref idref="ch1"/></spine>
</package>"""
    nav_src = b"""<?xml version="1.0" encoding="UTF-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" xml:lang="en">
<head><title>Contents</title></head>
<body><nav epub:type="toc"><h1>Contents</h1><ol><li><a href="ch1.xhtml">Chapter One</a></li></ol></nav></body>
</html>"""
    nav_dst = """<?xml version="1.0" encoding="UTF-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" xml:lang="zh-Hans">
<head><title>目录</title></head>
<body><nav epub:type="toc"><h1>目录</h1><ol><li><a href="ch1.xhtml">第一章</a></li></ol></nav></body>
</html>""".encode("utf-8")
    ch1_src = b"""<?xml version="1.0" encoding="UTF-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="en">
<head><title>Chapter One</title></head>
<body>
  <h1>Chapter One</h1>
  <p>Read the <em>quiet harbor</em> passage before checking <a href="#n1">note 1</a>.</p>
  <p id="n1">This footnote clarifies the harbor metaphor.</p>
</body>
</html>"""
    if drop_em_in_draft:
        ch1_dst_p = '<p>查看<a href="#n1">注1</a>前，请先读宁静的港口段落。</p>'
    else:
        # Deliberately swap <a> before <em> to exercise lossless inline mark remapping!
        ch1_dst_p = '<p>查看<a href="#n1">注1</a>之前，先读这段<em>宁静的港口</em>文字。</p>'
    ch1_dst = f"""<?xml version="1.0" encoding="UTF-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xml:lang="zh-Hans">
<head><title>第一章</title></head>
<body>
  <h1>第一章</h1>
  {ch1_dst_p}
  <p id="n1">这条脚注阐明了港口的隐喻。</p>
</body>
</html>""".encode("utf-8")

    opf_dst = opf.replace(b"<dc:title>Draft Book</dc:title>", "<dc:title>初翻之书</dc:title>".encode("utf-8"))
    src_path = root / "source.epub"
    dst_path = root / "draft.zh-Hans.epub"
    _write_epub(src_path, {
        "META-INF/container.xml": container, "OEBPS/content.opf": opf,
        "OEBPS/nav.xhtml": nav_src, "OEBPS/ch1.xhtml": ch1_src,
    })
    _write_epub(dst_path, {
        "META-INF/container.xml": container, "OEBPS/content.opf": opf_dst,
        "OEBPS/nav.xhtml": nav_dst, "OEBPS/ch1.xhtml": ch1_dst,
    })
    return src_path, dst_path


class DraftImportTests(unittest.TestCase):
    def setUp(self):
        self.repo = Path(__file__).parents[1]
        temp_base = self.repo / ".test-tmp"
        temp_base.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="draft-import-", dir=temp_base)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_import_draft_epub_remaps_reordered_marks_and_skips_stage2(self):
        src_epub, dst_epub = _epub_pair(self.root)
        project = create_project(src_epub, self.root / "projects")
        report = import_draft_translation(project, dst_epub)

        self.assertEqual(report["imported"], report["total_translatable"])
        self.assertGreaterEqual(report["imported_remapped"], 1)
        self.assertEqual(report["pending"], 0)
        self.assertEqual(report["marker_mismatch"], 0)
        self.assertEqual(get_project_status(project)["status"], "draft_imported")

        routing = ModelRouting.balanced(fast=FAST_CAPS, strong=STRONG_CAPS)
        worker = eff_fixture.EfficiencyWorker()
        request = advance_host_run(project, routing=routing, bilingual=True)
        for _ in range(100):
            if request["status"] == "terminology_ready":
                request = advance_host_run(project)
                continue
            if request["status"] != "awaiting_host":
                break
            for item in request["tasks"]:
                submit_host_result(project, worker.execute(item))
            request = advance_host_run(project)

        self.assertEqual(request["status"], "spotcheck_pending")
        dispatched_types = {ttype for ttype, _, _, _ in worker.dispatched}
        self.assertNotIn("translation", dispatched_types)
        self.assertIn("chapter_review", dispatched_types)

        # Verify rendered EPUB preserves the remapped <a> link and <em> tag accurately.
        document = Document.from_dict(read_json(project / "work/document.json"))
        out_epub = EpubAdapter().render(
            document, self.root / "rendered.zh-Hans.epub", bilingual=False,
            source_path=project / "source" / src_epub.name,
        )
        with zipfile.ZipFile(out_epub) as archive:
            ch1_xml = archive.read("OEBPS/ch1.xhtml").decode("utf-8")
        self.assertIn("<em>宁静的港口</em>", ch1_xml)
        self.assertIn('href="#n1"', ch1_xml)
        self.assertIn("这条脚注阐明了港口的隐喻。", ch1_xml)

    def test_import_draft_leaves_marker_mismatched_unit_pending(self):
        src_epub, dst_epub = _epub_pair(self.root, drop_em_in_draft=True)
        project = create_project(src_epub, self.root / "projects")
        report = import_draft_translation(project, dst_epub)

        self.assertEqual(report["marker_mismatch"], 1)
        self.assertEqual(report["pending"], 1)
        self.assertEqual(report["imported"], report["total_translatable"] - 1)

    def test_import_draft_markdown_and_reject_format_mismatch(self):
        src_md = self.root / "book.md"
        dst_md = self.root / "book.zh-Hans.md"
        src_md.write_text("# Chapter 1\n\nThe harbor stays quiet.\n", encoding="utf-8")
        dst_md.write_text("# 第一章\n\n港口保持宁静。\n", encoding="utf-8")
        project = create_project(src_md, self.root / "projects")
        report = import_draft_translation(project, dst_md)
        self.assertEqual(report["imported"], report["total_translatable"])
        self.assertEqual(report["pending"], 0)

        src_epub, _ = _epub_pair(self.root)
        with self.assertRaisesRegex(ValueError, "must match project format"):
            import_draft_translation(project, src_epub)


if __name__ == "__main__":
    unittest.main()
