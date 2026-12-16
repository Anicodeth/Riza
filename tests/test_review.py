import json
import shutil
import tempfile
import unittest
from pathlib import Path

from lab.review import ReviewError, load_publication, public_publications


def review(rid, expertise, rec="accept", rnd=1, concerns=()):
    return {"reviewer": {"id": rid, "expertise": expertise, "kind": "ai-agent", "model": "claude-opus-5-5"},
            "round": rnd, "recommendation": rec, "confidence": 4, "summary": "s", "strengths": ["x"],
            "concerns": list(concerns), "checks_performed": ["re-ran the code"], "date": "2026-12-16"}


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.pub = self.root / "publications" / "p1"
        (self.pub / "reviews" / "round-1").mkdir(parents=True)
        (self.pub / "manuscript.md").write_text("# Title\n")
        self.meta = {"slug": "p1", "title": "T", "abstract": "A", "type": "reproduction", "status": "in-review",
                     "disclosure": "Written by AI agents.", "evidence_status": "Preliminary", "authors": [], "artifacts": []}
        self.write("meta.json", self.meta)

    def tearDown(self):
        shutil.rmtree(self.root)

    def write(self, rel, data):
        path = self.pub / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))

    def publish(self):
        self.meta["status"] = "published"
        self.write("meta.json", self.meta)
        self.write("decision.json", {"decision": "publish", "rationale": "ok", "round": 2})

    def test_in_review_is_not_public(self):
        self.assertEqual(public_publications(self.root), [])

    def test_publish_requires_three_distinct_experts(self):
        self.write("reviews/round-1/a.json", review("a", "ml"))
        self.write("reviews/round-1/b.json", review("b", "ml"))
        self.write("reviews/round-1/c.json", review("c", "statistics"))
        self.publish()
        with self.assertRaises(ReviewError):
            load_publication(self.pub, self.root)

    def test_major_concern_needs_answer_before_publication(self):
        major = {"severity": "major", "text": "confounded baseline"}
        self.write("reviews/round-1/a.json", review("a", "ml", "major-revision", concerns=[major]))
        for rid, ex in (("a", "ml"), ("b", "statistics"), ("c", "replication")):
            self.write(f"reviews/round-2/{rid}.json", review(rid, ex, rnd=2))
        self.publish()
        with self.assertRaises(ReviewError):
            load_publication(self.pub, self.root)
        self.write("responses/round-1.json", {"answers": [{"reviewer": "a", "concern": 0, "action": "fixed",
                                                            "text": "Added matched baseline (Table 2)."}]})
        (self.root / "run.json").write_text("{}")
        from lab.io import sha256
        self.meta["artifacts"] = [{"path": "run.json", "sha256": sha256(self.root / "run.json")}]
        self.write("meta.json", self.meta)
        self.assertEqual(load_publication(self.pub, self.root)["status"], "published")
        self.assertEqual(len(public_publications(self.root)), 1)

    def test_cannot_publish_over_a_reject(self):
        for rid, ex, rec in (("a", "ml", "accept"), ("b", "statistics", "reject"), ("c", "replication", "accept")):
            self.write(f"reviews/round-1/{rid}.json", review(rid, ex, rec))
        self.publish()
        with self.assertRaises(ReviewError):
            load_publication(self.pub, self.root)

    def test_internal_review_cannot_claim_peer_review(self):
        self.meta["evidence_status"] = "Peer-reviewed"
        self.write("meta.json", self.meta)
        with self.assertRaises(ReviewError):
            load_publication(self.pub, self.root)

    def test_promoted_status_needs_its_evidence(self):
        for rid, ex in (("a", "ml"), ("b", "statistics"), ("c", "replication")):
            self.write(f"reviews/round-1/{rid}.json", review(rid, ex))
        self.meta["evidence_status"] = "Replicated"
        self.publish()
        with self.assertRaises(ReviewError):
            load_publication(self.pub, self.root)
        self.meta["evidence_status"] = "Formally verified"
        self.write("meta.json", self.meta)
        with self.assertRaises(ReviewError):
            load_publication(self.pub, self.root)
        self.meta["evidence_status"] = "Preliminary"
        self.write("meta.json", self.meta)
        with self.assertRaises(ReviewError):  # Preliminary still needs a registered artifact
            load_publication(self.pub, self.root)

    def test_discard_needs_decision(self):
        self.meta["status"] = "discarded"
        self.write("meta.json", self.meta)
        with self.assertRaises(ReviewError):
            load_publication(self.pub, self.root)
        self.write("decision.json", {"decision": "discard", "rationale": "Central claim did not survive replication."})
        self.assertEqual(public_publications(self.root), [])


if __name__ == "__main__":
    unittest.main()
