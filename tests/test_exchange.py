import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from lab import artifacts
from lab.artifacts import (ExperimentProposal, Handoff, Hypothesis, ResearchNote, ReviewFinding,
                           from_dict, load, validate_all, write)
from lab.io import ROOT

TS = "2026-12-16T05:00:00Z"


def samples():
    return [
        ResearchNote(id="n1", author="claude", title="Note", created_at=TS, body="Observed X.",
                     source_ids=["guo2017"]),
        Hypothesis(id="h1", author="chatgpt", title="Shift breaks scaling", created_at=TS,
                   statement="Validation-fitted T increases shifted NLL when shift_factor < 0.5.",
                   falsification="Shifted NLL improves for all 5 seeds.", predictions=["NLL rises"],
                   source_ids=["guo2017"], open_problems=["Q-001"]),
        ExperimentProposal(id="p1", author="claude/statistician", title="Shift sweep", created_at=TS,
                           hypothesis_id="h1", question="Where does it break?", method="Sweep shift.",
                           baselines=["T=1"], metrics=["nll"], seeds=5, splits="val/test locked",
                           falsification="No break point.", compute_estimate="CPU, 2 min",
                           deliverables=["registry run"]),
        ReviewFinding(id="r1", author="human:octocat", title="Check EXP-001", created_at=TS,
                      claim_id="EXP-001", verdict="CONFIRMED",
                      evidence=["experiments/runs/2026-12-16/EXP-001-c29ef035c89fb69d.json"],
                      rationale="Re-ran; NLL decreased.", independent=True),
        Handoff(id="hf1", author="claude", title="Hand over", created_at=TS, from_agent="claude",
                to_agent="chatgpt", summary="Registry landed.", artifact_refs=["lab/registry.py"],
                open_questions=["Next?"], issue="#1", branch="research/x"),
    ]


class ExchangeTests(unittest.TestCase):
    def test_round_trip_all_kinds(self):
        with tempfile.TemporaryDirectory() as tmp:
            for rec in samples():
                path = write(rec, Path(tmp))
                self.assertEqual(path.name, f"{rec.kind}-{rec.id}.json")
                self.assertEqual(path.parent.name, "2026-12-16")
                self.assertEqual(load(path), rec)
            self.assertEqual(validate_all(root=Path(tmp)), [])
            with self.assertRaises(FileExistsError):
                write(samples()[0], Path(tmp))

    def test_validation_rules(self):
        h = samples()[1]
        h.evidence_status = "Experimentally supported"
        with self.assertRaises(ValueError):
            h.validate()  # promotion needs evidence
        r = samples()[3]
        r.evidence = []
        with self.assertRaises(ValueError):
            r.validate()
        r.verdict = "MAYBE"
        with self.assertRaises(ValueError):
            r.validate()
        hf = samples()[4]
        hf.to_agent = "claude"
        with self.assertRaises(ValueError):
            hf.validate()
        with self.assertRaises(ValueError):
            ResearchNote(id="bad id", author="claude", title="t", body="b").validate()
        with self.assertRaises(ValueError):
            ResearchNote(id="n", author="gpt-intern", title="t", body="b").validate()

    def test_from_dict_rejects_unknown(self):
        d = samples()[0].to_dict()
        with self.assertRaises(ValueError):
            from_dict({**d, "kind": "memo"})
        with self.assertRaises(ValueError):
            from_dict({**d, "surprise": 1})
        with self.assertRaises(ValueError):
            from_dict({**d, "schema": "other"})

    def test_misnamed_file_and_duplicates_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write(samples()[0], Path(tmp))
            dup = path.with_name("research-note-other.json")
            dup.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
            problems = validate_all(root=Path(tmp))
            self.assertTrue(any("named" in p for p in problems))

    def test_repository_exchange_is_valid(self):
        self.assertEqual(validate_all(root=ROOT), [])
        out = subprocess.run([sys.executable, "-m", "lab", "exchange", "list"], cwd=ROOT,
                             capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIsInstance(json.loads(out.stdout), list)
        val = subprocess.run([sys.executable, "-m", "lab", "exchange", "validate"], cwd=ROOT,
                             capture_output=True, text=True)
        self.assertEqual(val.returncode, 0, val.stderr)

    def test_kinds_registry(self):
        self.assertEqual(set(artifacts.KINDS),
                         {"research-note", "hypothesis", "experiment-proposal", "review-finding", "handoff"})


if __name__ == "__main__":
    unittest.main()
