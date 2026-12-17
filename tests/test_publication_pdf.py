"""Every published paper ships an up-to-date A4 PDF.

website/scripts/build-pdfs.mts typesets the PDFs and records, per slug, the SHA-256 of the
source text (title, abstract and manuscript joined by newlines; see website/lib/pdf-source.ts)
and of the PDF itself. These tests fail when a manuscript changes without a rebuild.
"""
import hashlib
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "website" / "public"


def source_sha256(p: dict) -> str:
    text = "\n".join([p["title"], p["abstract"], p["manuscript"]])
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class PublicationPdfTests(unittest.TestCase):
    def setUp(self):
        self.bundle = json.loads((PUBLIC / "data.json").read_text(encoding="utf-8"))
        self.manifest = json.loads((PUBLIC / "pdf" / "manifest.json").read_text(encoding="utf-8"))
        self.published = [p for p in self.bundle.get("publications", []) if p["status"] == "published"]

    def test_every_published_paper_has_a_pdf(self):
        for p in self.published:
            with self.subTest(slug=p["slug"]):
                self.assertIn(p["slug"], self.manifest, "run: cd website && node scripts/build-pdfs.mts")

    def test_pdf_built_from_current_manuscript(self):
        for p in self.published:
            entry = self.manifest.get(p["slug"])
            if entry is None:
                continue
            with self.subTest(slug=p["slug"]):
                self.assertEqual(entry["source_sha256"], source_sha256(p),
                                 "manuscript changed since the PDF was built; rebuild it")

    def test_pdf_file_matches_manifest(self):
        for slug, entry in self.manifest.items():
            with self.subTest(slug=slug):
                data = (PUBLIC / entry["file"]).read_bytes()
                self.assertTrue(data.startswith(b"%PDF-"))
                self.assertEqual(hashlib.sha256(data).hexdigest(), entry["sha256"])
                self.assertEqual(len(data), entry["bytes"])
                self.assertEqual(entry["format"], "ISO 216 A4")

    def test_no_pdf_for_unpublished_paper(self):
        published = {p["slug"] for p in self.published}
        self.assertLessEqual(set(self.manifest), published, "drafts must not ship a public PDF")


if __name__ == "__main__":
    unittest.main()
