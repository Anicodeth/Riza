"""Unit tests for experiments/gnn. Skipped cleanly when torch is unavailable (CI has no torch)."""
import importlib.util
import pickle
import unittest

HAS_TORCH = all(importlib.util.find_spec(m) is not None for m in ("torch", "numpy", "scipy"))


def _toy_graph():
    import numpy as np
    from experiments.gnn.data import Graph
    rng = np.random.default_rng(0)
    n = 12
    src = np.arange(n)
    dst = (src + 1) % n
    edges = np.hstack([np.vstack([src, dst]), np.vstack([dst, src])])
    order = np.lexsort((edges[1], edges[0]))
    labels = (np.arange(n) // 4).astype(np.int64)
    feats = (rng.random((n, 5)) > 0.5).astype(np.float32)
    return Graph("toy", feats, labels, edges[:, order], np.arange(0, n, 2), np.arange(1, n, 4),
                 np.arange(3, n, 4))


@unittest.skipUnless(HAS_TORCH, "torch/numpy/scipy not importable")
class GNNTests(unittest.TestCase):
    def test_restricted_unpickler_blocks_arbitrary_classes(self):
        from experiments.gnn.data import safe_unpickle
        payload = pickle.dumps(len)  # references builtins.len, not on the allow-list
        with self.assertRaises(pickle.UnpicklingError):
            safe_unpickle(payload)
        import numpy as np
        self.assertTrue(np.array_equal(safe_unpickle(pickle.dumps(np.arange(3))), np.arange(3)))

    def test_adjacency_symmetric_normalized(self):
        import numpy as np
        from experiments.gnn.models import gcn_adjacency
        a = gcn_adjacency(_toy_graph()).to_dense()
        self.assertTrue(np.allclose(a, a.T))
        self.assertAlmostEqual(float(np.linalg.eigvalsh(a).max()), 1.0, places=5)

    def test_sparse_op_gradient(self):
        import numpy as np
        import scipy.sparse as sp
        import torch
        from experiments.gnn.models import SparseOp
        m = sp.random(7, 5, density=0.4, random_state=0, dtype=np.float32)
        op = SparseOp(m)
        x = torch.randn(5, 3, requires_grad=True)
        out = op.mm(x)
        self.assertTrue(torch.allclose(out, torch.from_numpy(m.toarray()) @ x, atol=1e-5))
        g = torch.randn(7, 3)
        (gx,) = torch.autograd.grad((out * g).sum(), x)
        self.assertTrue(torch.allclose(gx, torch.from_numpy(m.toarray()).T @ g, atol=1e-5))

    def test_edge_spmm_matches_index_add(self):
        import torch
        from experiments.gnn.models import EdgePattern, edge_spmm, edges_with_self_loops
        g = _toy_graph()
        ei = edges_with_self_loops(g)
        pat = EdgePattern(ei, g.num_nodes)
        a = torch.rand(ei.shape[1], 2, dtype=torch.float32, requires_grad=True)
        h = torch.rand(g.num_nodes, 2, 3, requires_grad=True)
        ref = torch.zeros_like(h).index_add(0, ei[1], a.unsqueeze(-1) * h[ei[0]])
        out = edge_spmm(a, h, pat)
        self.assertTrue(torch.allclose(ref, out, atol=1e-6))
        w = torch.rand_like(out)
        g1 = torch.autograd.grad((ref * w).sum(), (a, h))
        g2 = torch.autograd.grad((out * w).sum(), (a, h))
        for u, v in zip(g1, g2):
            self.assertTrue(torch.allclose(u, v, atol=1e-5))

    def test_gat_attention_rows_sum_to_one(self):
        import torch
        from experiments.gnn.models import GATLayer, edges_with_self_loops, features_op
        g = _toy_graph()
        layer = GATLayer(5, 4, 2, True, 0.0, 0.0).eval()
        # with identical h on every node, attention-weighted mean returns that h exactly
        x = torch.ones(g.num_nodes, 5)
        out = layer(x, edges_with_self_loops(g))
        self.assertTrue(torch.allclose(out, out[0].expand_as(out), atol=1e-5))
        layer(features_op(g.features), edges_with_self_loops(g))  # sparse input path runs

    def test_collapse_metrics(self):
        import numpy as np
        import torch
        from experiments.gnn.metrics import dirichlet_energy, effective_rank, numerical_rank
        from experiments.gnn.models import gcn_adjacency
        g = _toy_graph()
        adj = gcn_adjacency(g)
        deg = np.bincount(g.edges[0], minlength=g.num_nodes) + 1.0
        collapsed = torch.from_numpy(np.sqrt(deg)[:, None] * np.ones((1, 4)))  # top eigvec of Â
        self.assertAlmostEqual(dirichlet_energy(collapsed, adj), 0.0, places=6)  # float32 Â
        self.assertEqual(numerical_rank(collapsed), 1)
        self.assertAlmostEqual(effective_rank(collapsed), 1.0, places=6)
        self.assertAlmostEqual(effective_rank(torch.eye(6)), 6.0, places=6)
        rough = torch.from_numpy(np.where(np.arange(g.num_nodes) % 2 == 0, 1.0, -1.0)[:, None])
        self.assertGreater(dirichlet_energy(rough, adj), 1.0)

    def test_glorot_per_head(self):
        import torch
        from experiments.gnn.models import glorot
        t = glorot(torch.empty(8, 1000, 8))
        bound = (6 / (1000 + 8)) ** 0.5
        self.assertLessEqual(float(t.abs().max()), bound)
        self.assertGreater(float(t.abs().max()), 0.9 * bound)

    def test_gat_logit_bias_matters_only_across_the_leaky_relu_kink(self):
        import numpy as np
        import torch
        from experiments.gnn.data import Graph
        from experiments.gnn.models import GATLayer, edges_with_self_loops
        # star: node 0 attends to itself and to nodes 1, 2; score_ij = x_i + x_j (+ b)
        edges = np.array([[1, 2, 0, 0], [0, 0, 1, 2]])
        g = Graph("star", np.zeros((3, 1), np.float32), np.zeros(3, np.int64), edges,
                  np.arange(1), np.arange(1), np.arange(1))
        ei = edges_with_self_loops(g)
        layer = GATLayer(1, 1, 1, True, 0.0, 0.0).eval()
        with torch.no_grad():
            layer.weight.fill_(1.0)
            layer.att_src.fill_(1.0)
            layer.att_dst.fill_(1.0)

        def out(x, b):
            with torch.no_grad():
                layer.att_src_bias.fill_(b)
                return layer(torch.tensor(x).view(3, 1), ei)

        straddle = [0.0, -1.0, 1.0]  # node-0 scores -1, 0, 1 straddle zero
        self.assertFalse(torch.allclose(out(straddle, 0.0), out(straddle, 1.0), atol=1e-4))
        positive = [1.0, 2.0, 3.0]  # all scores > 0: a shift stays in the linear region and cancels
        self.assertTrue(torch.allclose(out(positive, 0.0), out(positive, 0.5), atol=1e-5))
        names = {n for n, _ in layer.named_parameters()}
        self.assertTrue({"att_src_bias", "att_dst_bias"} <= names)

    def test_gat_heads_draw_independent_input_dropout_masks(self):
        import torch
        from experiments.gnn.models import GATLayer, seed_dropout
        layer = GATLayer(40, 3, 4, True, 0.5, 0.0)
        with torch.no_grad():
            layer.weight.copy_(layer.weight[0].expand_as(layer.weight))  # identical heads
        x = torch.ones(10, 40)
        seed_dropout(0)
        h = layer.train().project(x)
        self.assertFalse(torch.allclose(h[:, 0], h[:, 1]))  # different masks per head
        h_eval = layer.eval().project(x)
        self.assertTrue(torch.allclose(h_eval[:, 0], h_eval[:, 1]))

    def test_unclean_training_status_becomes_a_registry_failure(self):
        from experiments.gnn.run import training_failures
        done = [{"job": {"seed": 0}, "result": {"status": "ok"}},
                {"job": {"seed": 1}, "result": {"status": "non-finite training loss"}},
                {"job": {"seed": 2, "reused": True}, "result": {"status": "non-finite training loss"}},
                {"job": {"seed": 3}, "result": {}}]
        out = training_failures(done)
        self.assertEqual([s for _, s in out], [1, 2])
        self.assertTrue(out[1][0].startswith("reused run"))

    def test_h4_requires_full_coverage_unless_refuted(self):
        from experiments.gnn.run import DEPTHS, evaluate_hypotheses

        def runs(model, depth, acc, n=5):
            return [{"job": {"dataset": "texas", "model": model, "depth": depth, "seed": s},
                     "result": {"test_acc": acc}} for s in range(n)]

        fams = ("gcn", "gat", "gcn_res", "gcnii", "gcn_pairnorm")
        planned = {("texas", "mlp", 2): 5, **{("texas", k, L): 5 for k in fams for L in DEPTHS if L >= 8}}
        mlp = runs("mlp", 2, 0.8)
        partial = mlp + runs("gcn", 8, 0.5)
        self.assertEqual(evaluate_hypotheses(partial, planned)["H4"]["verdict"], "incomplete")
        short = mlp + [r for k in fams for L in DEPTHS if L >= 8 for r in runs(k, L, 0.5)][:-1]
        self.assertEqual(evaluate_hypotheses(short, planned)["H4"]["verdict"], "incomplete")
        counter = partial + runs("gat", 16, 0.9, n=2)
        self.assertEqual(evaluate_hypotheses(counter, planned)["H4"]["verdict"], "refuted")
        full = mlp + [r for k in fams for L in DEPTHS if L >= 8 for r in runs(k, L, 0.5)]
        self.assertEqual(evaluate_hypotheses(full, planned)["H4"]["verdict"], "supported")

    def test_bootstrap_ci_brackets_mean(self):
        from experiments.gnn.metrics import summarize
        s = summarize([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertLess(s["ci95_low"], s["mean"])
        self.assertGreater(s["ci95_high"], s["mean"])
        self.assertAlmostEqual(s["mean"], 3.0)

    def test_all_depth_models_train_and_report(self):
        import torch
        from experiments.gnn.train import DepthConfig, train_depth
        torch.set_num_threads(1)
        g = _toy_graph()
        cfg = DepthConfig(hidden=8, max_epochs=3, patience=2, heads=2, pe_dim=4)
        for kind in ("mlp", "gcn", "gat", "gcn_res", "gcnii", "gcn_pairnorm", "transformer"):
            r = train_depth(g, kind, 3, 0, cfg)
            self.assertEqual(r["model"], kind)
            for key in ("test_acc", "dirichlet", "eff_rank", "num_rank", "init_dirichlet"):
                self.assertIn(key, r)
            self.assertTrue(0.0 <= r["test_acc"] <= 1.0)

    def test_paper_protocols_run(self):
        import torch
        from experiments.gnn.train import GATConfig, GCNConfig, train_kipf_gcn, train_paper_gat
        torch.set_num_threads(1)
        g = _toy_graph()
        a = train_kipf_gcn(g, 0, GCNConfig(epochs=15))
        b = train_kipf_gcn(g, 0, GCNConfig(epochs=15))
        self.assertEqual(a["test_acc"], b["test_acc"])  # seeded determinism
        r = train_paper_gat(g, 0, GATConfig(max_epochs=5))
        self.assertLessEqual(r["best_epoch"], r["epochs"])

    def test_registry_payload_is_strict_json(self):
        import json
        import numpy as np
        from experiments.gnn.run import _finite_only
        out = _finite_only({"a": float("nan"), "b": [np.float32(1.5), np.bool_(True)], "c": np.int64(3)})
        self.assertEqual(out, {"a": None, "b": [1.5, True], "c": 3})
        json.dumps(out, allow_nan=False)

    def test_plan_priorities(self):
        from experiments.gnn.run import plan_exp003, plan_exp005
        jobs = plan_exp005(5)
        self.assertEqual(jobs[0]["tier"], 1)
        self.assertTrue(all(a["tier"] <= b["tier"] for a, b in zip(jobs, jobs[1:])))
        self.assertFalse(any(j["model"] == "gat" and j["depth"] == 64 and j["dataset"] != "texas" for j in jobs))
        self.assertEqual(len(plan_exp003(100, 20)), 3 * 100 + 3 * 20)


if __name__ == "__main__":
    unittest.main()
