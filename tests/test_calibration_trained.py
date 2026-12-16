"""Unit tests for experiments/calibration (EXP-004). Skipped when torch is unavailable (e.g. CI)."""
import importlib.util
import math
import tempfile
import unittest
from pathlib import Path

HAS_DEPS = all(importlib.util.find_spec(m) is not None for m in ("torch", "numpy", "scipy"))


@unittest.skipUnless(HAS_DEPS, "torch/numpy/scipy not installed (research extras)")
class MetricTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from experiments.calibration import metrics

        self.np, self.m = np, metrics

    def test_hand_computed_values(self):
        np, m = self.np, self.m
        # Two binary-ish examples over 2 classes; probs hand-picked.
        p = np.array([[0.8, 0.2], [0.6, 0.4]])
        y = np.array([0, 1])
        r = m.all_metrics(p, y, n_bins=15)
        self.assertAlmostEqual(r["accuracy"], 0.5)
        self.assertAlmostEqual(r["nll"], (-math.log(0.8) - math.log(0.4)) / 2)
        # Brier: ((0.2^2+0.2^2) + (0.6^2+0.6^2)) / 2 = (0.08 + 0.72) / 2
        self.assertAlmostEqual(r["brier"], 0.4)
        # ECE 15 bins: conf 0.8 -> bin (11/15, 12/15], correct; conf 0.6 -> bin (8/15, 9/15], wrong.
        # |0.8 - 1| / 2 + |0.6 - 0| / 2 = 0.1 + 0.3
        self.assertAlmostEqual(r["ece"], 0.4)
        # Two examples, 15 equal-mass bins -> each example alone in a bin -> same value.
        self.assertAlmostEqual(r["ace"], 0.4)

    def test_ece_shared_bin_cancels(self):
        np, m = self.np, self.m
        conf = np.array([0.9, 0.9, 0.9, 0.9])
        correct = np.array([1.0, 1.0, 1.0, 0.0])
        # one bin: |3.6 - 3| / 4 = 0.15
        self.assertAlmostEqual(m.ece(conf, correct, 15), 0.15)
        # equal-width bin edges are right-closed: 1/15 belongs to bin 0, conf 0 to bin 0
        self.assertEqual(m.equal_width_bins(np.array([0.0, 1 / 15, 1.0]), 15).tolist(), [0, 0, 14])

    def test_adaptive_ece_equal_mass(self):
        np, m = self.np, self.m
        conf = np.array([0.1, 0.2, 0.3, 0.4])
        correct = np.array([0.0, 1.0, 0.0, 1.0])
        # 2 equal-mass bins: {0.1,0.2}: |0.3-1|/4 ; {0.3,0.4}: |0.7-1|/4 -> 0.175 + 0.075
        self.assertAlmostEqual(m.adaptive_ece(conf, correct, 2), 0.25)

    def test_bootstrap_identity_weights_match_point(self):
        np, m = self.np, self.m
        rng = np.random.default_rng(0)
        p = rng.dirichlet(np.ones(10), size=200)
        y = rng.integers(0, 10, 200)
        w = np.ones((1, 200))
        br = m.bootstrap_metrics(p, y, w)
        for k in m.METRICS:
            self.assertAlmostEqual(float(br.draws[k][0]), br.point[k])
        wb = m.bootstrap_weights(200, 5, 1)
        self.assertEqual(wb.shape, (5, 200))
        self.assertTrue(np.all(wb.sum(1) == 200))


@unittest.skipUnless(HAS_DEPS, "torch/numpy/scipy not installed (research extras)")
class CalibratorTests(unittest.TestCase):
    def test_temperature_recovers_known_value(self):
        import numpy as np
        from experiments.calibration.calibrators import TemperatureScaling

        rng = np.random.default_rng(0)
        true = rng.normal(size=(4000, 10)) * 2.0
        y = np.array([rng.choice(10, p=np.exp(r) / np.exp(r).sum()) for r in true])
        ts = TemperatureScaling().fit(true * 3.0, y)  # logits 3x too sharp -> T ~ 3
        self.assertAlmostEqual(ts.temperature, 3.0, delta=0.3)

    def test_binning_methods_return_distributions(self):
        import numpy as np
        from experiments.calibration.calibrators import HistogramBinning, Isotonic, VectorScaling

        rng = np.random.default_rng(1)
        z = rng.normal(size=(500, 10)) * 3
        y = z.argmax(1)
        for cal in (HistogramBinning(15), Isotonic(), VectorScaling()):
            p = cal.fit(z, y).predict_proba(z)
            self.assertTrue(np.allclose(p.sum(1), 1.0))
            self.assertTrue((p >= 0).all())

    def test_confidence_matching_and_atc(self):
        import numpy as np
        from experiments.calibration.calibrators import ATCTemperature, mean_confidence, temperature_for_confidence

        rng = np.random.default_rng(2)
        z = rng.normal(size=(1000, 10)) * 4
        t = temperature_for_confidence(z, 0.5)
        self.assertAlmostEqual(mean_confidence(z, t), 0.5, places=4)
        y = z.argmax(1)
        y[:300] = (y[:300] + 1) % 10  # 70% accuracy
        atc = ATCTemperature().fit(z, y, 1.0)
        self.assertAlmostEqual(atc.estimate_accuracy(z), 0.7, delta=0.01)


@unittest.skipUnless(HAS_DEPS, "torch/numpy/scipy not installed (research extras)")
class CorruptionAndDataTests(unittest.TestCase):
    def test_corruptions_shape_dtype_determinism(self):
        import numpy as np
        from experiments.calibration.corruptions import CORRUPTIONS, corrupt

        x = np.random.default_rng(0).integers(0, 256, (6, 32, 32, 3), dtype=np.uint8)
        for name in CORRUPTIONS:
            for sev in (1, 5):
                a = corrupt(x, name, sev, seed=7)
                self.assertEqual(a.shape, x.shape)
                self.assertEqual(a.dtype, np.uint8)
                self.assertTrue(np.array_equal(a, corrupt(x, name, sev, seed=7)))

    def test_severity_constants_match_source(self):
        from experiments.calibration.corruptions import SEVERITY_PARAMS

        # Verbatim from make_cifar_c.py (hendrycks/robustness @ ca360085d578), all six corruptions used.
        self.assertEqual(SEVERITY_PARAMS, {
            "gaussian_noise": (0.04, 0.06, 0.08, 0.09, 0.10),
            "shot_noise": (500, 250, 100, 75, 50),
            "gaussian_blur": (0.4, 0.6, 0.7, 0.8, 1.0),
            "contrast": (0.75, 0.5, 0.4, 0.3, 0.15),
            "brightness": (0.05, 0.1, 0.15, 0.2, 0.3),
            "pixelate": (0.95, 0.9, 0.85, 0.75, 0.65),
        })

    def test_contrast_and_brightness_hand_values(self):
        import colorsys

        import numpy as np
        from experiments.calibration.corruptions import brightness, contrast

        x = np.zeros((1, 2, 2, 3), dtype=np.uint8)
        x[0, 0, 0] = [200, 100, 50]
        x[0, 1, 1] = [100, 50, 25]
        out = contrast(x, 2)  # c = 0.5 around per-channel mean
        r_mean = 300 / 4 / 255
        self.assertEqual(int(out[0, 0, 0, 0]), int(np.uint8(((200 / 255 - r_mean) * 0.5 + r_mean) * 255)))
        b = brightness(x, 5)  # +0.3 on V
        h, s, v = colorsys.rgb_to_hsv(*(x[0, 0, 0] / 255))
        ref = np.uint8(np.clip(np.array(colorsys.hsv_to_rgb(h, s, min(v + 0.3, 1))), 0, 1) * 255)
        self.assertTrue(np.all(np.abs(b[0, 0, 0].astype(int) - ref.astype(int)) <= 1))
        self.assertTrue(np.all(b[0, 0, 1] == np.uint8(0.3 * 255)))  # black -> gray at V = 0.3

    def test_pixelate_matches_pillow_when_available(self):
        import numpy as np
        from experiments.calibration.corruptions import SEVERITY_PARAMS, pixelate

        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow not installed")
        x = np.random.default_rng(3).integers(0, 256, (4, 32, 32, 3), dtype=np.uint8)
        for sev in range(1, 6):
            c = SEVERITY_PARAMS["pixelate"][sev - 1]
            ref = np.stack([np.array(Image.fromarray(im).resize((int(32 * c),) * 2, Image.BOX).resize((32, 32), Image.BOX)) for im in x])
            self.assertTrue(np.array_equal(ref, pixelate(x, sev)))

    def test_checksum_verification(self):
        from experiments.calibration.data import ChecksumError, split_train_val, verify_md5

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "f.bin"
            p.write_bytes(b"abc")
            self.assertEqual(verify_md5(p, "900150983cd24fb0d6963f7d28e17f72"),
                             "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
            with self.assertRaises(ChecksumError):
                verify_md5(p)
        tr, va = split_train_val(100, 10, 0)
        self.assertEqual(len(set(tr) | set(va)), 100)
        self.assertEqual(len(va), 10)

    def test_model_forward_and_augment(self):
        import torch
        from experiments.calibration.models import ResNetCifar
        from experiments.calibration.train import augment

        torch.set_num_threads(1)
        x = torch.randn(4, 3, 32, 32)
        self.assertEqual(ResNetCifar(20, 4)(x).shape, (4, 10))
        a = augment(x, torch.Generator().manual_seed(0), 4)
        self.assertEqual(a.shape, x.shape)

    def test_kendall_w(self):
        import numpy as np
        from experiments.calibration.analysis import kendall_w

        self.assertAlmostEqual(kendall_w(np.array([[1, 2, 3], [1, 2, 3]])), 1.0)
        self.assertAlmostEqual(kendall_w(np.array([[1, 2, 3], [3, 2, 1]])), 0.0)


@unittest.skipUnless(HAS_DEPS, "torch/numpy/scipy not installed (research extras)")
class RunReuseTests(unittest.TestCase):
    """Cached output directories must match the requested configuration before anything is touched."""

    def _meta(self, out, **over):
        import json
        from experiments.calibration.run import expected_meta
        from experiments.calibration.train import TrainConfig

        meta = {"seeds": {}, "skipped_seeds": [], "dataset_sha256": "a" * 64, "dataset_md5": "b" * 32,
                **expected_meta(TrainConfig(epochs=10, width=8), (11, 23)), **over}
        (out / "train_meta.json").write_text(json.dumps(meta))
        return meta

    def test_fresh_and_matching_dirs_are_accepted(self):
        from experiments.calibration.run import check_compatible
        from experiments.calibration.train import TrainConfig

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self.assertIsNone(check_compatible(out, TrainConfig(), (11, 23)))
            meta = self._meta(out)
            self.assertEqual(check_compatible(out, TrainConfig(epochs=10, width=8), (11, 23)), meta)

    def test_mismatches_are_rejected(self):
        from experiments.calibration.run import IncompatibleOutputError, check_compatible
        from experiments.calibration.train import TrainConfig

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self._meta(out)
            for cfg, seeds, word in ((TrainConfig(epochs=12, width=8), (11, 23), "epochs"),
                                     (TrainConfig(epochs=10, width=16), (11, 23), "width"),
                                     (TrainConfig(epochs=10, width=8), (11, 37), "seeds_requested")):
                with self.assertRaises(IncompatibleOutputError) as ctx:
                    check_compatible(out, cfg, seeds)
                self.assertIn(word, str(ctx.exception))

    def test_tampered_checkpoint_and_extra_seed_rejected(self):
        from experiments.calibration.run import IncompatibleOutputError, check_compatible
        from experiments.calibration.train import TrainConfig

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "ckpt").mkdir()
            (out / "ckpt" / "seed11.pt").write_bytes(b"changed")
            self._meta(out, seeds={"11": {"checkpoint_sha256": "0" * 64}})
            with self.assertRaises(IncompatibleOutputError):
                check_compatible(out, TrainConfig(epochs=10, width=8), (11, 23))
            self._meta(out, seeds={"71": {}})
            with self.assertRaises(IncompatibleOutputError):
                check_compatible(out, TrainConfig(epochs=10, width=8), (11, 23))

    def test_cli_rejects_before_touching_metadata_or_registry(self):
        from experiments.calibration.run import IncompatibleOutputError, main

        with tempfile.TemporaryDirectory() as tmp:
            out, reg = Path(tmp) / "out", Path(tmp) / "reg"
            out.mkdir()
            self._meta(out)
            before = (out / "train_meta.json").read_bytes()
            with self.assertRaises(IncompatibleOutputError):
                main(["--out", str(out), "--stage", "analyze", "--epochs", "12", "--seeds", "11", "23",
                      "--registry-root", str(reg), "--report-dir", str(Path(tmp) / "rep")])
            self.assertEqual((out / "train_meta.json").read_bytes(), before)
            self.assertFalse((reg / "experiments" / "registry.jsonl").exists())
            self.assertFalse((out / "run.log").exists())

    def test_stage_failure_is_recorded_as_failed_run(self):
        import json

        from experiments.calibration.run import main
        from lab.registry import Registry

        with tempfile.TemporaryDirectory() as tmp:
            out, reg = Path(tmp) / "out", Path(tmp) / "reg"
            out.mkdir()
            self._meta(out)  # compatible metadata but no logits: analysis must fail inside the run
            with self.assertRaises(FileNotFoundError):
                main(["--out", str(out), "--stage", "analyze", "--seeds", "11", "23",
                      "--registry-root", str(reg), "--report-dir", str(Path(tmp) / "rep")])
            entries = Registry(reg).entries()
            self.assertEqual([e["status"] for e in entries], ["failed"])
            record = json.loads((reg / entries[0]["path"]).read_text(encoding="utf-8"))
            self.assertEqual(record["failures"][0]["kind"], "exception")
            self.assertEqual(Registry(reg).verify(), [])



@unittest.skipUnless(HAS_DEPS, "torch/numpy/scipy not installed (research extras)")
class PosthocTests(unittest.TestCase):
    def test_t_interval_hand_values(self):
        from experiments.calibration.posthoc import t_interval

        r = t_interval([1.0, 2.0, 3.0])  # mean 2, sd 1, se 1/sqrt(3), t(0.975, 2) = 4.3027
        self.assertAlmostEqual(r["mean"], 2.0)
        self.assertAlmostEqual(r["sd"], 1.0)
        self.assertAlmostEqual(r["t_crit"], 4.302652729749462)
        self.assertAlmostEqual(r["lo"], 2.0 - 4.302652729749462 / 3 ** 0.5)
        self.assertTrue(r["all_same_sign"])
        self.assertFalse(t_interval([1.0, -1.0, 2.0])["all_same_sign"])

    def test_seed_level_on_registered_record(self):
        from experiments.calibration.posthoc import ROOT, load_record, seed_level

        record, _ = load_record(ROOT)
        sl = seed_level(record)
        self.assertAlmostEqual(sl["H1"]["relative_reduction_ratio_of_means"], 0.435043, places=5)
        self.assertEqual(sl["H3"]["per_seed_winners"]["gaussian_noise"]["37"], "iso")
        self.assertLess(sl["H5_part1"]["gaussian_noise"]["values"][2], 0)  # ATC-TS worse than TS, seed 37
        self.assertTrue(all(r["all_same_sign"] for r in sl["H2"].values()))


@unittest.skipUnless(HAS_DEPS, "torch/numpy/scipy not installed (research extras)")
class RecordRerunTests(unittest.TestCase):
    def test_after_the_fact_record_is_partial_and_compares_hashes(self):
        import hashlib
        import json

        from experiments.calibration.record_rerun import main
        from lab.registry import Registry

        with tempfile.TemporaryDirectory() as tmp:
            out, reg = Path(tmp) / "out", Path(tmp) / "reg"
            (out / "ckpt").mkdir(parents=True)
            (out / "logits" / "seed11").mkdir(parents=True)
            (out / "ckpt" / "seed11.pt").write_bytes(b"not the registered checkpoint")
            (out / "logits" / "seed11" / "val.npy").write_bytes(b"x")
            (out / "run.log").write_text("[00:00:00] seed 11: training", encoding="utf-8")
            (out / "train_meta.json").write_text(json.dumps({
                "seeds": {"11": {}}, "seeds_requested": [11, 23], "config": {"epochs": 10},
                "dataset_md5": "c" * 32, "dataset_sha256": hashlib.sha256(b"d").hexdigest()}), encoding="utf-8")
            main(["--out", str(out), "--reason", "stopped for budget", "--registry-root", str(reg)])
            entries = Registry(reg).entries()
            self.assertEqual([e["status"] for e in entries], ["partial"])
            rec = json.loads((reg / entries[0]["path"]).read_text(encoding="utf-8"))
            self.assertFalse(rec["result"]["checkpoint_matches_registered"]["11"])
            self.assertTrue(any("seed 23" in f["message"] for f in rec["failures"]))
            self.assertEqual(Registry(reg).verify(), [])


@unittest.skipUnless(HAS_DEPS, "torch/numpy/scipy not installed (research extras)")
class DebiasedMembershipTests(unittest.TestCase):
    def test_zero_gap_example_still_counts_in_its_bin(self):
        import numpy as np
        from experiments.calibration.posthoc import N_BINS, _debiased

        # Two examples in bin 14: conf 1.0 correct (gap exactly 0) and conf 0.95 wrong.
        # Bin: n_b = 2, mean gap 0.475, acc 0.5 -> sq = (2/2) * (0.475^2 - 0.5 * 0.5 / 1) = -0.024375.
        S = np.zeros((2, 3 + 2 * N_BINS))
        S[:, 0] = [1.0, 0.0]
        S[1, 3 + 14] = 0.95
        out: dict = {}
        keep = {(11, m, name): S for m in ("uncal", "ts", "atc_ts", "oracle_ts") for name in ["clean"]}
        bins = {k: np.array([14, 14]) for k in keep}
        import experiments.calibration.posthoc as ph
        old = ph.SEV5
        try:
            ph.SEV5 = []
            _debiased(out, keep, bins, [11], 2)
        finally:
            ph.SEV5 = old
        self.assertAlmostEqual(out["debiased_per_seed"]["11|ts|clean"]["debiased_sq"], -0.024375)


if __name__ == "__main__":
    unittest.main()
