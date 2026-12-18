"""Research program manifests (lab/programs.py, docs/adr/0005)."""
import copy
import json
import unittest
from pathlib import Path

from lab import programs

ROOT = Path(__file__).resolve().parents[1]


class ProgramRulesTests(unittest.TestCase):
    def setUp(self):
        self.root = ROOT
        self.manifests = {
            "alpha": {"schema": programs.SCHEMA, "id": "alpha", "title": "Alpha", "domain": "A", "status": "active",
                      "question": "q", "routes": [],
                      "owns": {"problems": ["Q-001"], "projects": ["R-001"], "experiments": ["EXP-001"],
                               "publications": ["pub-a"], "paths": ["lab"]}},
            "beta": {"schema": programs.SCHEMA, "id": "beta", "title": "Beta", "domain": "B", "status": "planned",
                     "question": "q", "routes": [],
                     "owns": {"problems": ["Q-002"], "projects": ["R-002"], "experiments": [],
                              "publications": [], "paths": []}},
        }
        self.data = dict(
            problems=[{"id": "Q-001", "domain": "A"}, {"id": "Q-002", "domain": "B"}],
            projects=[{"id": "R-001", "domain": "A", "stage": "Active"}, {"id": "R-002", "domain": "B", "stage": "Planned"}],
            experiment_ids=["EXP-001", "EXP-001.loop1", "EXP-001-replication"],
            publications={"pub-a": ["EXP-001"]},
            summaries=[{"id": "EXP-001", "domain": "A"}],
            root=self.root)

    def problems(self, manifests=None, **overrides):
        data = {**self.data, **overrides}
        return programs.validate(manifests if manifests is not None else self.manifests, **data)

    def test_valid_manifests_pass(self):
        self.assertEqual(self.problems(), [])

    def test_family_matching(self):
        fams = ["EXP-001", "EXP-0010"]
        self.assertEqual(programs.family_of("EXP-001.loop1", fams), ["EXP-001"])
        self.assertEqual(programs.family_of("EXP-0010", fams), ["EXP-0010"])
        self.assertEqual(programs.family_of("EXP-002", fams), [])

    def test_unowned_and_doubly_owned_problem(self):
        m = copy.deepcopy(self.manifests)
        m["beta"]["owns"]["problems"] = []
        self.assertTrue(any("Q-002 must be owned by exactly one" in p for p in self.problems(m)))
        m["beta"]["owns"]["problems"] = ["Q-001", "Q-002"]
        self.assertTrue(any("Q-001 must be owned by exactly one" in p for p in self.problems(m)))

    def test_domain_mismatch(self):
        problems = [{"id": "Q-001", "domain": "B"}, {"id": "Q-002", "domain": "B"}]
        self.assertTrue(any("has domain 'B' but is owned by alpha" in p for p in self.problems(problems=problems)))

    def test_unowned_experiment_and_dead_family(self):
        out = self.problems(experiment_ids=["EXP-001", "EXP-777"])
        self.assertTrue(any("EXP-777 must belong to exactly one program" in p for p in out))
        m = copy.deepcopy(self.manifests)
        m["beta"]["owns"]["experiments"] = ["EXP-555"]
        self.assertTrue(any("EXP-555 has no registered run" in p for p in self.problems(m)))

    def test_publication_must_cite_its_own_programs_experiments(self):
        m = copy.deepcopy(self.manifests)
        m["beta"]["owns"]["experiments"] = ["EXP-002"]
        out = self.problems(m, experiment_ids=["EXP-001", "EXP-002"], publications={"pub-a": ["EXP-002"]})
        self.assertTrue(any("cites EXP-002, which belongs to beta" in p for p in out))

    def test_status_follows_projects(self):
        m = copy.deepcopy(self.manifests)
        m["beta"]["status"] = "active"
        self.assertTrue(any("beta: status 'active' but no owned project is Active" in p for p in self.problems(m)))

    def test_schema_and_shape(self):
        m = copy.deepcopy(self.manifests)
        m["alpha"]["extra"] = 1
        self.assertTrue(any("unknown fields ['extra']" in p for p in self.problems(m)))
        m = copy.deepcopy(self.manifests)
        m["alpha"]["id"] = "other"
        self.assertTrue(any("equal the file name" in p for p in self.problems(m)))

    def test_paths_and_routes_must_exist(self):
        m = copy.deepcopy(self.manifests)
        m["alpha"]["owns"]["paths"] = ["no/such/dir"]
        m["alpha"]["routes"] = ["/no-such-route"]
        out = self.problems(m)
        self.assertTrue(any("path no/such/dir does not exist" in p for p in out))
        self.assertTrue(any("route /no-such-route has no website/app" in p for p in out))

    def test_summary_domain_must_match_owner(self):
        out = self.problems(summaries=[{"id": "EXP-001.loop1", "domain": "B"}])
        self.assertTrue(any("summary EXP-001.loop1 has domain 'B'" in p for p in out))


class RepositoryProgramTests(unittest.TestCase):
    def test_charter_programs_validate(self):
        count, problems = programs.check(ROOT)
        self.assertEqual(problems, [])
        self.assertEqual(sorted(programs.load(ROOT)),
                         ["architectures", "graphs", "reasoning", "reliability", "self-improvement", "synthetic-data"])
        self.assertEqual(count, 6)

    def test_every_backlog_problem_has_a_program(self):
        backlog = json.loads((ROOT / "research/open-problems/backlog.json").read_text(encoding="utf-8"))
        owned = {q for m in programs.load(ROOT).values() for q in m["owns"]["problems"]}
        self.assertEqual(owned, {q["id"] for q in backlog})


if __name__ == "__main__":
    unittest.main()
