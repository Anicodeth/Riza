"""Research lifecycle state machine (lab/lifecycle.py, docs/adr/0004)."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from lab import lifecycle
from lab.lifecycle import RANK, STATES, TRANSITIONS, Evidence, derive

ROOT = Path(__file__).resolve().parents[1]
PROBLEMS = [{"id": "Q-001", "title": "one"}, {"id": "Q-002", "title": "two"}]


def ev(states, day, source="x", subject="Q-001", kind="k"):
    return Evidence(subject, tuple(states), day, source, kind)


class StateMachineTests(unittest.TestCase):
    def test_transition_table_is_closed_and_forward_only_except_revision(self):
        self.assertEqual(set(TRANSITIONS), set(STATES))
        for frm, targets in TRANSITIONS.items():
            self.assertTrue(targets <= set(STATES), frm)
            for to in targets:
                # Every edge moves one stage forward, except the single revision edge.
                self.assertTrue(RANK[to] == RANK[frm] + 1 or (frm, to) == ("in-review", "result"), (frm, to))

    def test_every_state_is_reachable_from_question(self):
        seen, frontier = {"question"}, ["question"]
        while frontier:
            for to in TRANSITIONS[frontier.pop()]:
                if to not in seen:
                    seen.add(to)
                    frontier.append(to)
        self.assertEqual(seen, set(STATES))


class DeriveTests(unittest.TestCase):
    def test_full_path_with_no_violations(self):
        evidence = [
            ev(["hypothesis", "preregistered"], "2026-01-01", "prereg"),
            ev(["running", "result"], "2026-01-02", "run"),
            ev(["in-review"], "2026-01-03", "pub"),
            ev(["published"], "2026-01-04", "pub"),
        ]
        subjects, violations = derive(PROBLEMS, evidence)
        self.assertEqual(violations, [])
        q1 = subjects[0]
        self.assertEqual(q1.state, "published")
        self.assertEqual([t.to for t in q1.history],
                         ["hypothesis", "preregistered", "running", "result", "in-review", "published"])
        self.assertEqual(subjects[1].state, "question")

    def test_result_without_preregistration_is_a_skip(self):
        subjects, violations = derive(PROBLEMS, [ev(["running", "result"], "2026-01-02", "run")])
        self.assertEqual([v.rule for v in violations], ["LC-SKIP"])
        self.assertIn("skips hypothesis, preregistered", violations[0].message)
        self.assertEqual(subjects[0].state, "result")

    def test_preregistration_dated_after_the_run_is_a_skip(self):
        evidence = [ev(["running", "result"], "2026-01-02", "run"),
                    ev(["hypothesis", "preregistered"], "2026-01-05", "late-prereg")]
        _, violations = derive(PROBLEMS, evidence)
        self.assertEqual(len(violations), 1)

    def test_same_day_records_are_ordered_by_stage(self):
        evidence = [ev(["running", "result"], "2026-01-02", "run"),
                    ev(["hypothesis", "preregistered"], "2026-01-02", "prereg")]
        self.assertEqual(derive(PROBLEMS, evidence)[1], [])

    def test_undated_record_takes_the_earliest_position_its_stage_allows(self):
        evidence = [ev(["running", "result"], "2026-01-02", "run"),
                    ev(["hypothesis", "preregistered"], None, "undated-prereg")]
        subjects, violations = derive(PROBLEMS, evidence)
        self.assertEqual(violations, [])
        self.assertEqual(subjects[0].history[0].source, "undated-prereg")

    def test_failed_run_reaches_running_only(self):
        evidence = [ev(["hypothesis", "preregistered"], "2026-01-01"), ev(["running"], "2026-01-02")]
        self.assertEqual(derive(PROBLEMS, evidence)[0][0].state, "running")

    def test_discard_returns_to_result_and_later_records_do_not_move_state_back(self):
        evidence = [
            ev(["hypothesis", "preregistered"], "2026-01-01"),
            ev(["running", "result"], "2026-01-02"),
            ev(["in-review"], "2026-01-03", "pub-a"),
            ev(["result"], "2026-01-04", "pub-a/decision.json", kind="decision"),
        ]
        subjects, violations = derive(PROBLEMS, evidence)
        self.assertEqual((subjects[0].state, violations), ("result", []))
        evidence += [ev(["in-review"], "2026-01-05", "pub-b"), ev(["published"], "2026-01-06", "pub-b"),
                     ev(["running", "result"], "2026-01-07", "more-runs")]
        subjects, violations = derive(PROBLEMS, evidence)
        self.assertEqual((subjects[0].state, violations), ("published", []))

    def test_ordinary_result_during_review_does_not_leave_in_review(self):
        # Regression (PR #60 review): only a review decision takes the in-review -> result edge.
        evidence = [
            ev(["hypothesis", "preregistered"], "2026-01-01"),
            ev(["running", "result"], "2026-01-02", "run-1"),
            ev(["in-review"], "2026-01-03", "pub"),
            ev(["running", "result"], "2026-01-04", "run-2-during-review", kind="run"),
            ev(["result"], "2026-01-04", "summary-during-review", kind="summary"),
        ]
        subjects, violations = derive(PROBLEMS, evidence)
        self.assertEqual((subjects[0].state, violations), ("in-review", []))
        self.assertEqual([t.to for t in subjects[0].history][-1], "in-review")

    def test_same_day_discard_follows_same_day_review(self):
        # Regression (PR #60 review): a decision on the day of the first review must not be
        # sorted before the in-review evidence, or the discard is lost.
        evidence = [
            ev(["hypothesis", "preregistered"], "2026-01-01"),
            ev(["running", "result"], "2026-01-02"),
            ev(["result"], "2026-01-03", "pub/decision.json", kind="decision"),
            ev(["in-review"], "2026-01-03", "pub/meta.json", kind="publication"),
        ]
        subjects, violations = derive(PROBLEMS, evidence)
        self.assertEqual((subjects[0].state, violations), ("result", []))
        self.assertEqual([(t.frm, t.to) for t in subjects[0].history][-2:],
                         [("result", "in-review"), ("in-review", "result")])
        # An undated decision also comes after the review it answers.
        evidence[2] = ev(["result"], None, "pub/decision.json", kind="decision")
        self.assertEqual(derive(PROBLEMS, evidence)[0][0].state, "result")

    def test_retraction_only_from_published(self):
        base = [ev(["hypothesis", "preregistered"], "2026-01-01"), ev(["running", "result"], "2026-01-02"),
                ev(["in-review"], "2026-01-03"), ev(["published"], "2026-01-04")]
        subjects, violations = derive(PROBLEMS, base + [ev(["retracted"], "2026-01-05")])
        self.assertEqual((subjects[0].state, violations), ("retracted", []))
        _, violations = derive(PROBLEMS, base[:2] + [ev(["retracted"], "2026-01-05")])
        self.assertEqual([v.rule for v in violations], ["LC-SKIP"])

    def test_unknown_problem_is_reported(self):
        _, violations = derive(PROBLEMS, [ev(["hypothesis"], "2026-01-01", subject="Q-999")])
        self.assertEqual([v.rule for v in violations], ["LC-UNKNOWN"])


def _minimal_repo(tmp: Path) -> Path:
    """A repository skeleton with one problem and the files collect() reads."""
    (tmp / "research/open-problems").mkdir(parents=True)
    (tmp / "research/open-problems/backlog.json").write_text(json.dumps(PROBLEMS), encoding="utf-8")
    (tmp / "experiments/summaries").mkdir(parents=True)
    (tmp / "publications").mkdir()
    return tmp


class CollectTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = _minimal_repo(Path(self.tmp.name))

    def tearDown(self):
        self.tmp.cleanup()

    def run_for(self, problems, status="completed", day="2026-12-17"):
        from lab.registry import Registry
        reg = Registry(self.root)
        try:
            with reg.run("EXP-900", open_problems=problems, day=day, memory="off") as run:
                if status == "failed":
                    raise RuntimeError("boom")
        except RuntimeError:
            pass
        return run

    def test_preregistration_header_links_problem_and_date(self):
        d = self.root / "research/active/study"
        d.mkdir(parents=True)
        (d / "PREREGISTRATION.md").write_text("# Study\n\n- **Open problems:** Q-001\n- **Registered:** 2026-12-16\n",
                                              encoding="utf-8")
        self.run_for(["Q-001"])
        report = lifecycle.check(self.root)
        q1 = report.subjects[0]
        self.assertEqual(q1.state, "result")
        self.assertEqual(q1.history[0].day, "2026-12-16")
        self.assertEqual(report.violations, [])

    def test_undated_preregistration_warns(self):
        d = self.root / "research/active/study"
        d.mkdir(parents=True)
        (d / "PREREGISTRATION.md").write_text("Open problems: Q-001.\n", encoding="utf-8")
        report = lifecycle.check(self.root)
        self.assertTrue(any("unverified" in w for w in report.warnings))

    def test_waivers_cover_violations_and_stale_waivers_are_reported(self):
        self.run_for(["Q-001"])
        report = lifecycle.check(self.root)
        self.assertEqual([v.subject for v in report.violations], ["Q-001"])
        waivers = {"waivers": [
            {"subject": "Q-001", "rule": "LC-SKIP", "reason": "legacy", "recorded": "2026-12-17"},
            {"subject": "Q-002", "rule": "LC-SKIP", "reason": "nothing to waive", "recorded": "2026-12-17"}]}
        (self.root / "research/lifecycle-waivers.json").write_text(json.dumps(waivers), encoding="utf-8")
        report = lifecycle.check(self.root)
        self.assertEqual(report.violations, [])
        self.assertEqual([v.subject for v, _ in report.waived], ["Q-001"])
        self.assertEqual([w["subject"] for w in report.stale_waivers], ["Q-002"])

    def test_waiver_needs_a_reason_and_known_rule(self):
        path = self.root / "research/lifecycle-waivers.json"
        path.write_text(json.dumps({"waivers": [{"subject": "Q-001", "rule": "LC-SKIP", "reason": "",
                                                 "recorded": "2026-12-17"}]}), encoding="utf-8")
        with self.assertRaises(ValueError):
            lifecycle.load_waivers(self.root)
        path.write_text(json.dumps({"waivers": [{"subject": "Q-001", "rule": "LC-NOPE", "reason": "r",
                                                 "recorded": "2026-12-17"}]}), encoding="utf-8")
        with self.assertRaises(ValueError):
            lifecycle.load_waivers(self.root)

    def test_publication_links_through_its_artifacts(self):
        d = self.root / "research/active/study"
        d.mkdir(parents=True)
        (d / "PREREGISTRATION.md").write_text("Open problems: Q-002\nRegistered: 2026-12-16\n", encoding="utf-8")
        run = self.run_for(["Q-002"])
        pub = self.root / "publications/p"
        (pub / "reviews/round-1").mkdir(parents=True)
        (pub / "meta.json").write_text(json.dumps({"slug": "p", "status": "in-review", "artifacts": [
            {"path": run.path.relative_to(self.root).as_posix(), "sha256": run.sha256}]}), encoding="utf-8")
        (pub / "reviews/round-1/r1.json").write_text(json.dumps({"date": "2026-12-18"}), encoding="utf-8")
        report = lifecycle.check(self.root)
        self.assertEqual(report.subjects[1].state, "in-review")
        self.assertEqual(report.subjects[1].history[-1].day, "2026-12-18")


class RepositoryLifecycleTests(unittest.TestCase):
    def test_repository_has_no_unwaived_violations_or_stale_waivers(self):
        report = lifecycle.check(ROOT)
        self.assertEqual(report.violations, [])
        self.assertEqual(report.stale_waivers, [])

    def test_published_publication_problems_are_published(self):
        states = {s.id: s.state for s in lifecycle.check(ROOT).subjects}
        self.assertEqual(states["Q-001"], "published")  # calibration-under-shift cites EXP-004 runs

    def test_cli_lifecycle(self):
        out = subprocess.run([sys.executable, "-m", "lab", "lifecycle", "Q-001", "--history"], cwd=ROOT,
                             capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        rows = json.loads(out.stdout)
        self.assertEqual([r["id"] for r in rows], ["Q-001"])
        self.assertTrue(rows[0]["history"])


if __name__ == "__main__":
    unittest.main()
