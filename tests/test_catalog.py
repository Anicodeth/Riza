"""Integrity checks for the curated literature catalog (stdlib only)."""
import dataclasses
import json
import re
import unittest
from pathlib import Path

from lab.models import Paper

ROOT = Path(__file__).resolve().parents[1]
KB = ROOT / "knowledge-base"


def load(name):
    return json.loads((KB / name).read_text(encoding="utf-8"))


class CatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.papers = load("papers.json")
        cls.graph = load("graph.json")
        cls.ids = [p["id"] for p in cls.papers]

    def test_entries_validate_with_paper_model(self):
        fields = {f.name for f in dataclasses.fields(Paper)}
        for p in self.papers:
            with self.subTest(paper=p.get("id")):
                self.assertEqual(set(p), fields, "entries must contain exactly the Paper fields")
                Paper(**p).validate()

    def test_ids_unique(self):
        self.assertEqual(len(self.ids), len(set(self.ids)))

    def test_seed_ids_stable(self):
        for pid in ["guo2017", "vaswani2017", "oono2020", "lake2018", "shumailov2024", "shumailov2025"]:
            self.assertIn(pid, self.ids)

    def test_catalog_size(self):
        self.assertGreaterEqual(len(self.papers), 50)

    def test_graph_edges_reference_nodes(self):
        node_ids = [n["id"] for n in self.graph["nodes"]]
        self.assertEqual(len(node_ids), len(set(node_ids)))
        nodes = set(node_ids)
        allowed = set(self.graph["schema"]["edge_types"])
        for e in self.graph["edges"]:
            with self.subTest(edge=(e["source"], e["type"], e["target"])):
                self.assertIn(e["source"], nodes)
                self.assertIn(e["target"], nodes)
                self.assertIn(e["type"], allowed)
                self.assertTrue(e.get("evidence"))

    def test_every_paper_in_graph_and_linked_to_problem(self):
        nodes = {n["id"] for n in self.graph["nodes"]}
        linked = {e["source"] for e in self.graph["edges"] if e["type"] == "addresses-problem"}
        for pid in self.ids:
            self.assertIn(pid, nodes)
            self.assertIn(pid, linked, f"{pid} must address an open problem or project")

    def test_bibtex_keys_match_ids(self):
        bib = (KB / "references.bib").read_text(encoding="utf-8")
        keys = re.findall(r"^@\w+\{([^,\s]+),", bib, flags=re.M)
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(set(keys), set(self.ids))


if __name__ == "__main__":
    unittest.main()
