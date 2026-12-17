"""`python -m lab integrity` (lab/integrity.py)."""
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from lab import integrity

ROOT = Path(__file__).resolve().parents[1]


class RepositoryIntegrityTests(unittest.TestCase):
    def test_every_check_passes_on_the_repository(self):
        results = integrity.run_all(ROOT)
        self.assertEqual([c.name for c in results], [name for name, _, _ in integrity.CHECKS])
        failed = {c.name: c.problems for c in results if not c.ok}
        self.assertEqual(failed, {})

    def test_cli_exit_code_and_json(self):
        out = subprocess.run([sys.executable, "-m", "lab", "integrity", "--json"], cwd=ROOT,
                             capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        rows = json.loads(out.stdout)
        self.assertTrue(all(r["ok"] for r in rows))


class BundleCheckTests(unittest.TestCase):
    """The bundle check works on a copy of the records it compares, never on the repository."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        for rel in ("research/active/projects.json", "research/open-problems/backlog.json",
                    "research/corrections.json", "knowledge-base/graph.json", "website/public"):
            src, dst = ROOT / rel, self.root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.is_dir():
                shutil.copytree(src, dst, ignore=shutil.ignore_patterns("images", "video"))
            else:
                shutil.copy2(src, dst)
        for rel in ("experiments", "publications"):
            shutil.copytree(ROOT / rel, self.root / rel, ignore=shutil.ignore_patterns("calibration", "gnn", "*.py"))

    def tearDown(self):
        self.tmp.cleanup()

    def bundle_problems(self):
        c = integrity.Check("bundle", "")
        integrity.check_bundle(self.root, c)
        return c.problems

    def edit_bundle(self, fn):
        path = self.root / integrity.BUNDLE
        data = json.loads(path.read_text(encoding="utf-8"))
        fn(data)
        path.write_text(json.dumps(data), encoding="utf-8")

    def test_copy_is_consistent(self):
        self.assertEqual(self.bundle_problems(), [])

    def test_stale_problem_list_is_detected(self):
        backlog = self.root / "research/open-problems/backlog.json"
        problems = json.loads(backlog.read_text(encoding="utf-8"))
        problems[0]["status"] = "Closed"
        backlog.write_text(json.dumps(problems), encoding="utf-8")
        self.assertTrue(any("bundle.problems differs" in p for p in self.bundle_problems()))

    def test_unexpected_key_and_wrong_count(self):
        self.edit_bundle(lambda d: d.update(private_drafts=[]))
        self.assertTrue(any("unexpected keys" in p for p in self.bundle_problems()))
        self.edit_bundle(lambda d: (d.pop("private_drafts"), d["counts"].update(open_problems=99)))
        self.assertTrue(any("counts.open_problems" in p for p in self.bundle_problems()))

    def test_manifest_artifact_must_be_indexed(self):
        self.edit_bundle(lambda d: d["artifact_manifest"][0].update(sha256="0" * 64))
        self.assertTrue(any("not indexed in the registry" in p for p in self.bundle_problems()))


class CrashingCheckTests(unittest.TestCase):
    def test_a_crashing_check_fails(self):
        def boom(root, c):
            raise RuntimeError("bad")
        saved = integrity.CHECKS
        try:
            integrity.CHECKS = (("boom", "always crashes", boom),)
            (result,) = integrity.run_all(ROOT)
        finally:
            integrity.CHECKS = saved
        self.assertFalse(result.ok)
        self.assertIn("check crashed", result.problems[0])


if __name__ == "__main__":
    unittest.main()
