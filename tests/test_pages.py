import json
import shutil
import sys
import tempfile
import unittest
import xml.dom.minidom
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "infrastructure"))
import build_pages  # noqa: E402


class PageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        (self.tmp / "website").mkdir()
        shutil.copy(ROOT / "website" / "data.json", self.tmp / "website" / "data.json")
        self.data = json.loads((ROOT / "website" / "data.json").read_text(encoding="utf-8"))

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_every_record_gets_a_permanent_page(self):
        written = build_pages.build(self.tmp)
        for key in ("experiments", "projects", "problems"):
            for rec in self.data[key]:
                self.assertIn(f"/r/{rec['id']}/", written)
                page = (self.tmp / "website" / "r" / rec["id"] / "index.html").read_text(encoding="utf-8")
                self.assertIn('rel="canonical"', page)
                self.assertIn(build_pages.esc(rec["title"]), page)

    def test_feeds_are_well_formed_xml(self):
        build_pages.build(self.tmp)
        rss = xml.dom.minidom.parse(str(self.tmp / "website" / "feed.xml"))
        self.assertGreaterEqual(len(rss.getElementsByTagName("item")), len(self.data["experiments"]))
        xml.dom.minidom.parse(str(self.tmp / "website" / "sitemap.xml"))

    def test_graph_series_results_are_rendered(self):
        build_pages.build(self.tmp)
        page = (self.tmp / "website" / "r" / "EXP-002" / "index.html").read_text(encoding="utf-8")
        self.assertIn("<h2>Results</h2>", page)
        self.assertIn("Initial residual", page)

    def test_retraction_is_shown_on_the_record_itself(self):
        (self.tmp / "research").mkdir()
        (self.tmp / "research" / "corrections.json").write_text(json.dumps([
            {"date": "2026-12-20", "record": "EXP-002", "kind": "retraction", "summary": "Test retraction."}]))
        build_pages.build(self.tmp)
        page = (self.tmp / "website" / "r" / "EXP-002" / "index.html").read_text(encoding="utf-8")
        self.assertIn("This record has been retracted", page)
        other = (self.tmp / "website" / "r" / "EXP-001" / "index.html").read_text(encoding="utf-8")
        self.assertNotIn("has been retracted", other)

    def test_untrusted_text_is_escaped(self):
        rec = {"id": "EXP-999", "title": "<script>alert(1)</script>", "status": "Preliminary", "method": "m",
               "metrics": {"a": {"mean": 0.5}}, "seeds": [1], "source_ids": []}
        page = build_pages.experiment_page(rec, {}, "2026")
        self.assertNotIn("<script>alert", page)


if __name__ == "__main__":
    unittest.main()
