"""Every published paper ships an up-to-date A4 PDF.

website/scripts/build-pdfs.mts typesets the PDFs and records, per slug, the SHA-256 of the
source record (the whole publication entry as canonical JSON; see website/lib/pdf-source.ts)
and of the PDF itself. These tests fail when any rendered field changes without a rebuild.
"""
import hashlib
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "website" / "public"


def source_sha256(p: dict) -> str:
    # Must match pdfSourceText in website/lib/pdf-source.ts: the whole record, canonical JSON.
    text = json.dumps(p, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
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
                                 "publication record changed since the PDF was built; rebuild it")

    def test_pdf_file_matches_manifest(self):
        for slug, entry in self.manifest.items():
            with self.subTest(slug=slug):
                data = (PUBLIC / entry["file"]).read_bytes()
                self.assertTrue(data.startswith(b"%PDF-"))
                self.assertEqual(hashlib.sha256(data).hexdigest(), entry["sha256"])
                self.assertEqual(len(data), entry["bytes"])
                self.assertEqual(entry["format"], "ISO 216 A4")

    def test_source_hash_covers_metadata(self):
        p = dict(self.published[0]) if self.published else {"title": "t", "disclosure": "a"}
        changed = dict(p, disclosure=str(p.get("disclosure", "")) + " corrected")
        self.assertNotEqual(source_sha256(p), source_sha256(changed))

    def test_no_pdf_for_unpublished_paper(self):
        published = {p["slug"] for p in self.published}
        self.assertLessEqual(set(self.manifest), published, "drafts must not ship a public PDF")


if __name__ == "__main__":
    unittest.main()
