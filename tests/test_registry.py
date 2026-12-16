import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
import uuid
from pathlib import Path

from lab.io import ROOT
from lab.registry import Dataset, Registry, canonical_bytes, environment


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.reg = Registry(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def run_ok(self, **kw):
        with self.reg.run("EXP-900", day="2026-12-16", hypothesis="R-001", sources=["guo2017"],
                          open_problems=["Q-001"], config={"lr": 0.1}, seeds=[1, 2], **kw) as run:
            run.log_metric("nll", 0.5, seed=1, split="test")
            run.log_metric("nll", 0.6, seed=2, split="test")
            run.set_uncertainty("nll", mean=0.55, sd=0.07, n=2, method="sd across seeds")
        return run

    def test_completed_run_is_content_addressed_and_indexed(self):
        run = self.run_ok()
        self.assertEqual(run.record["status"], "completed")
        data = run.path.read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(), run.sha256)
        self.assertEqual(run.path.name, f"EXP-900-{run.sha256[:16]}.json")
        self.assertEqual(run.path.parent.name, "2026-12-16")
        self.assertEqual(data, canonical_bytes(json.loads(data)))
        [line] = self.reg.entries()
        self.assertEqual(set(line), {"id", "path", "sha256", "status", "commit", "created_at"})
        self.assertEqual(line["path"], f"experiments/runs/2026-12-16/{run.path.name}")
        self.assertEqual(line["sha256"], run.sha256)
        self.assertEqual(line["commit"], run.record["git"]["commit"])

    def test_record_has_required_fields(self):
        rec = self.run_ok(datasets=[Dataset("synthetic", "1", "0" * 64)], packages=["definitely-not-installed-pkg"]).record
        for key in ("experiment_id", "hypothesis", "open_problems", "sources", "git", "environment", "datasets",
                    "config", "seeds", "metrics", "uncertainty", "resources", "status", "failures",
                    "limitations", "started_at", "finished_at"):
            self.assertIn(key, rec)
        self.assertEqual(set(rec["git"]), {"commit", "dirty"})
        self.assertEqual(rec["environment"]["packages"], {"definitely-not-installed-pkg": None})
        self.assertEqual(rec["datasets"], [{"name": "synthetic", "version": "1", "sha256": "0" * 64}])
        self.assertGreaterEqual(rec["resources"]["wall_time_s"], 0)
        self.assertEqual(len(rec["metrics"]), 2)

    def test_failed_run_recorded_then_reraised(self):
        with self.assertRaises(ZeroDivisionError):
            with self.reg.run("EXP-901", day="2026-12-16", seeds=[3]) as run:
                run.log_metric("loss", 1.0, step=0)
                1 / 0
        [line] = self.reg.entries()
        self.assertEqual(line["status"], "failed")
        rec = json.loads((self.root / line["path"]).read_text(encoding="utf-8"))
        self.assertEqual(rec["failures"][-1]["type"], "ZeroDivisionError")
        self.assertEqual(rec["metrics"][0]["value"], 1.0)
        self.assertEqual(self.reg.verify(), [])

    def test_noted_failure_makes_run_partial(self):
        with self.reg.run("EXP-902", day="2026-12-16") as run:
            run.note_failure("seed 3 diverged", seed=3)
        self.assertEqual(self.reg.entries()[0]["status"], "partial")

    def test_repeated_runs_are_both_kept(self):
        self.run_ok()
        self.run_ok()  # identical inputs; run_uuid keeps each record distinct
        self.assertEqual(len({e["path"] for e in self.reg.entries()}), 2)

    def test_refuses_overwrite(self):
        from unittest.mock import patch
        with patch("lab.registry._now", return_value="2026-12-16T00:00:00Z"),              patch("lab.registry.time.perf_counter", return_value=1.0),              patch("lab.registry.uuid.uuid4", return_value=uuid.UUID(int=7)):
            self.run_ok(memory="off")
            with self.assertRaises(FileExistsError):
                self.run_ok(memory="off")
        self.assertEqual(len(self.reg.entries()), 1)  # no index line for the refused write

    def test_rejects_non_finite_metrics_and_bad_inputs(self):
        with self.reg.run("EXP-903", day="2026-12-16") as run:
            with self.assertRaises(ValueError):
                run.log_metric("nll", float("nan"))
            with self.assertRaises(TypeError):
                run.log_metric("nll", "0.5")
        with self.assertRaises(ValueError):
            Dataset("d", "1", "abc").validate()
        with self.assertRaises(ValueError):
            with self.reg.run("../escape"):
                pass

    def test_non_finite_uncertainty_fails_inside_block_and_is_recorded(self):
        with self.assertRaises(ValueError):
            with self.reg.run("EXP-904", day="2026-12-16") as run:
                run.set_uncertainty("nll", mean=0.5, sd=float("nan"), n=5)
        [line] = self.reg.entries()
        self.assertEqual(line["status"], "failed")
        rec = json.loads((self.root / line["path"]).read_text(encoding="utf-8"))
        self.assertEqual(rec["uncertainty"], {})
        self.assertIn("finite", rec["failures"][-1]["message"])
        self.assertEqual(self.reg.verify(), [])
        with self.reg.run("EXP-905", day="2026-12-16") as run:
            run.set_uncertainty("nll", mean=0.5, ci95=[0.4, 0.6], n=5, method="BCa", extra=None)
            for bad in ({"sd": float("inf")}, {"ci95": [0.1, float("nan")]}, {"flag": True}, {"obj": object()}):
                with self.assertRaises(ValueError):
                    run.set_uncertainty("x", **bad)
        self.assertEqual(self.reg.entries()[-1]["status"], "completed")

    def test_original_exception_preserved_when_record_unserializable(self):
        # NaN in config bypasses call-time checks; the run must still be recorded and the
        # experiment's own exception must reach the caller unmasked.
        with self.assertRaises(KeyError) as ctx:
            with self.reg.run("EXP-906", day="2026-12-16", config={"lr": float("nan")}) as run:
                run.attach_result({"obj": object()})
                raise KeyError("boom")
        self.assertEqual(ctx.exception.args, ("boom",))
        self.assertTrue(any("lab.registry" in n for n in getattr(ctx.exception, "__notes__", [])))
        [line] = self.reg.entries()
        self.assertEqual(line["status"], "failed")
        rec = json.loads((self.root / line["path"]).read_text(encoding="utf-8"))
        self.assertEqual([f["type"] for f in rec["failures"]], ["KeyError", "ValueError"])
        self.assertEqual(rec["config"]["lr"], "nan")
        self.assertEqual(self.reg.verify(), [])

    def test_unserializable_completed_run_is_recorded_as_failed(self):
        with self.assertRaises(ValueError):
            with self.reg.run("EXP-907", day="2026-12-16") as run:
                run.attach_result({"value": float("inf")})
        self.assertEqual(self.reg.entries()[0]["status"], "failed")

    def test_git_state_sampled_per_run(self):
        repo = self.root / "code"
        repo.mkdir()
        def git(*args):
            subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.org", *args],
                           cwd=repo, check=True, capture_output=True)
        git("init", "-q")
        (repo / "model.py").write_text("x = 1\n", encoding="utf-8")
        git("add", "model.py")
        git("commit", "-q", "-m", "one")
        reg = Registry(self.root / "out", code_root=repo)  # one long-lived registry
        def record():
            with reg.run("EXP-908", day="2026-12-16", memory="off") as run:
                pass
            return run.record["git"]
        first = record()
        self.assertFalse(first["dirty"])
        (repo / "model.py").write_text("x = 2\n", encoding="utf-8")
        second = record()
        self.assertTrue(second["dirty"])
        self.assertEqual(second["commit"], first["commit"])
        git("commit", "-q", "-am", "two")
        third = record()
        self.assertFalse(third["dirty"])
        self.assertNotEqual(third["commit"], first["commit"])
        # Registry outputs inside the code tree never make the tree dirty.
        reg_in_tree = Registry(repo, code_root=repo)
        (repo / "experiments").mkdir()
        (repo / "experiments/registry.jsonl").write_text("", encoding="utf-8")
        git("add", "experiments/registry.jsonl")
        git("commit", "-q", "-m", "index")
        with reg_in_tree.run("EXP-909", day="2026-12-16", memory="off"):
            pass
        with reg_in_tree.run("EXP-909", day="2026-12-16", memory="off") as run:
            pass
        self.assertFalse(run.record["git"]["dirty"])

    def test_verify_detects_tampering_and_missing(self):
        run = self.run_ok()
        self.assertEqual(self.reg.verify(), [])
        run.path.write_bytes(run.path.read_bytes() + b" ")
        self.assertTrue(any("mismatch" in p for p in self.reg.verify()))
        run.path.unlink()
        self.assertTrue(any("missing" in p for p in self.reg.verify()))

    def test_verify_detects_corrupt_index(self):
        self.run_ok()
        with self.reg.index_path.open("a", encoding="utf-8") as f:
            f.write("{not json\n")
        self.assertTrue(self.reg.verify())

    def test_register_existing_and_orphans(self):
        legacy = self.root / "experiments/runs/2026-01-01/EXP-001-legacy.json"
        legacy.parent.mkdir(parents=True)
        legacy.write_text(json.dumps({"id": "EXP-001"}), encoding="utf-8")
        self.assertEqual(self.reg.orphans(), ["experiments/runs/2026-01-01/EXP-001-legacy.json"])
        entry = self.reg.register_existing(legacy, status="completed", commit="unknown",
                                           created_at="2026-01-01T00:00:00Z")
        self.assertEqual(entry["id"], "EXP-001")
        self.assertEqual(self.reg.orphans(), [])
        self.assertEqual(self.reg.verify(), [])
        with self.assertRaises(FileExistsError):
            self.reg.register_existing(legacy, status="completed", commit="unknown", created_at="x")

    def test_environment_reports_installed_package(self):
        env = environment(["pip"])
        self.assertEqual(env["python"].split(".")[0], "3")
        self.assertIn("pip", env["packages"])


class RepositoryRegistryTests(unittest.TestCase):
    def test_repository_registry_verifies(self):
        self.assertEqual(Registry(ROOT).verify(), [])

    def test_backfilled_runs_are_listed(self):
        listed = {e["path"] for e in Registry(ROOT).entries()}
        for p in (ROOT / "experiments/runs/2026-12-16").glob("*.json"):
            self.assertIn(p.relative_to(ROOT).as_posix(), listed)

    def test_cli_verify_exit_codes(self):
        ok = subprocess.run([sys.executable, "-m", "lab", "verify"], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(ok.returncode, 0, ok.stderr)
        with tempfile.TemporaryDirectory() as tmp:
            index = Path(tmp) / "experiments/registry.jsonl"
            index.parent.mkdir(parents=True)
            index.write_text(json.dumps({"id": "X", "path": "experiments/runs/x.json", "sha256": "0" * 64,
                                         "status": "completed", "commit": "unknown",
                                         "created_at": "2026-12-16T00:00:00Z"}) + "\n", encoding="utf-8")
            bad = subprocess.run([sys.executable, "-m", "lab", "verify", "--root", tmp], cwd=ROOT,
                                 capture_output=True, text=True)
            self.assertEqual(bad.returncode, 1)
            self.assertIn("missing", bad.stderr)


if __name__ == "__main__":
    unittest.main()
