import json
import unittest

from lab.io import ROOT
from lab.pipeline import export


class ExportTests(unittest.TestCase):
    def test_export_refreshes_bundle_without_touching_the_registry(self):
        index = ROOT / "experiments" / "registry.jsonl"
        runs = sorted(p.name for p in (ROOT / "experiments" / "runs").rglob("*.json"))
        before = index.read_bytes()
        first = export()
        second = export()
        self.assertEqual(index.read_bytes(), before, "export must never append to the registry")
        self.assertEqual(sorted(p.name for p in (ROOT / "experiments" / "runs").rglob("*.json")), runs)
        self.assertEqual(first, second, "export is idempotent")
        bundle = json.loads((ROOT / "website" / "public" / "data.json").read_text(encoding="utf-8"))
        self.assertEqual({f["id"] for f in bundle["findings"]},
                         {p.stem for p in (ROOT / "experiments" / "summaries").glob("*.json")})


if __name__ == "__main__":
    unittest.main()
