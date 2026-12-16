import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from lab.agents import consult, validate_draft
from lab.experiments import calibration, graph_diffusion, metrics, sigmoid, diffusion_step
from lab.io import read_json, write_json, sha256, ROOT
from lab.models import Claim, Paper
from lab.pipeline import run
from lab.sources import parse_arxiv

class ModelTests(unittest.TestCase):
    def test_paper_validation(self):
        p=Paper("p","Test","Author",2020,"Venue","Preprint","https://arxiv.org/abs/x","AI","c","l","2026-12-16")
        p.validate()
        with self.assertRaises(ValueError): Paper(**{**p.to_dict(),"url":"http://example.org"}).validate()
    def test_claim_requires_replication(self):
        with self.assertRaises(ValueError): Claim("c","claim","Replicated",("result",),"limits").validate()
        Claim("c","claim","Replicated",("result",),"limits",independent_review=True).validate()
    def test_claim_no_evidence(self):
        with self.assertRaises(ValueError): Claim("c","claim","Preliminary",(),"limits").validate()
    def test_claim_formal(self):
        with self.assertRaises(ValueError): Claim("c","claim","Formally verified",("proof",),"limits").validate()
    def test_claim_review(self):
        with self.assertRaises(ValueError): Claim("c","claim","Peer-reviewed",("paper",),"limits").validate()
class ExperimentTests(unittest.TestCase):
    def test_sigmoid_stability(self):
        self.assertEqual(sigmoid(1000),1)
        self.assertEqual(sigmoid(-1000),0)
        self.assertAlmostEqual(sigmoid(0),.5)
    def test_metrics_known(self):
        m=metrics([(0,1),(0,0)],1)
        self.assertAlmostEqual(m["nll"], math.log(2))
        self.assertAlmostEqual(m["brier"],.25)
        self.assertAlmostEqual(m["accuracy"],.5)
        self.assertAlmostEqual(m["ece"],0)
    def test_calibration(self):
        r=calibration()
        self.assertEqual(len(r["runs"]),5)
        self.assertLess(r["metrics"]["scaled"]["nll"]["mean"],r["metrics"]["baseline"]["nll"]["mean"])
        self.assertAlmostEqual(r["metrics"]["scaled"]["accuracy"]["mean"],r["metrics"]["baseline"]["accuracy"]["mean"])
    def test_graph(self):
        r=graph_diffusion()
        end={x["method"]:x["mean"] for x in r["series"] if x["depth"]==64}
        self.assertGreater(end["Initial residual"],end["Plain diffusion"])
        self.assertEqual(r,graph_diffusion())
    def test_diffusion_constant(self):
        self.assertEqual(diffusion_step([2,2,2],0,[2,2,2]),[2,2,2])
class SourcesTests(unittest.TestCase):
    def test_parser(self):
        xml=b"""<feed xmlns="http://www.w3.org/2005/Atom"><entry><id>http://arxiv.org/abs/1234.1234v1</id><title> A title </title><published>2020-03-01T00:00:00Z</published><author><name>A. Scientist</name></author><category term="cs.AI"/></entry></feed>"""
        p=parse_arxiv(xml,today="2026-12-16")[0]
        self.assertEqual(p.status,"Preprint")
        self.assertEqual(p.url,"https://arxiv.org/abs/1234.1234v1")
    def test_reject_entities(self):
        with self.assertRaises(ValueError): parse_arxiv(b"<!DOCTYPE fake>",today="2026-12-16")
class AgentTests(unittest.TestCase):
    def test_draft_rejects_fake_source(self):
        with self.assertRaises(ValueError): validate_draft({"proposal":"x","limitations":"y","next_test":"z","source_ids":["fake"]},{"p"})
    def test_independent_drafts(self):
        class Fake:
            def complete(self,system,payload):
                self.assert_only=tuple(payload.keys())
                return {"proposal":"Test","limitations":"Synthetic","next_test":"Reproduce","source_ids":["p"]}
        r=consult(Fake(),{"id":"p"},["statistician","ml_scientist"],2)
        self.assertEqual([x["status"] for x in r],["Draft","Draft"])
    def test_failure_report(self):
        class Bad:
            def complete(self,system,payload): return {"not":"valid"}
        self.assertEqual(consult(Bad(),{"id":"p"},["statistician"],1)[0]["status"],"Failed")
    def test_budget(self):
        with self.assertRaises(ValueError): consult(None,{},["statistician","ml_scientist"],1)
class IntegrationTests(unittest.TestCase):
    def test_atomic_json(self):
        with tempfile.TemporaryDirectory() as temp:
            p=Path(temp)/"foo.json"
            write_json(p,{"ok":True})
            self.assertEqual(read_json(p),{"ok":True})
            self.assertEqual(len(sha256(p)),64)
    def test_catalog_links(self):
        papers=read_json(ROOT/"knowledge-base/papers.json")
        ids={p["id"] for p in papers}
        self.assertEqual(len(ids),len(papers))
        for project in read_json(ROOT/"research/active/projects.json"):
            self.assertIn(project["source_id"],ids)
        for problem in read_json(ROOT/"research/open-problems/backlog.json"):
            self.assertIn(problem["source_id"],ids)
    def test_offline_pipeline(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            bundle=run(day="2026-12-16",output=root)
            self.assertEqual(bundle["counts"]["open_problems"],20)
            self.assertEqual(bundle["counts"]["independent_replications"],0)
            self.assertTrue((root/"website/public/data.json").exists())
            for artifact in bundle["artifact_manifest"]:
                self.assertEqual(sha256(root/artifact["path"]),artifact["sha256"])
            self.assertFalse((root/"private-drafts").exists())
    def test_offline_fallback(self):
        with tempfile.TemporaryDirectory() as temp, patch("lab.pipeline.discover",side_effect=TimeoutError):
            result=run(day="2026-12-16",output=Path(temp),live=True)
            self.assertIn("source unavailable",result["journal"][0]["status"]["discovery"])

if __name__=="__main__": unittest.main()
