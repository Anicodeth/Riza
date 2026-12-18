"""Hash chain over experiments/registry.jsonl (docs/registry.md, 'Hash chain')."""
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from lab.registry import CHAIN, INDEX, Registry

ROOT = Path(__file__).resolve().parents[1]


class ChainTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.reg = Registry(self.root)

    def tearDown(self):
        self.tmp.cleanup()

    def record(self, n=1):
        for i in range(n):
            with self.reg.run("EXP-900", day="2026-12-17", memory="off") as run:
                run.log_metric("x", float(i))

    def lines(self):
        return (self.root / INDEX).read_bytes().splitlines()

    def test_fresh_registry_is_chained_from_an_empty_genesis(self):
        self.record(3)
        links = self.reg.chain()
        self.assertEqual(links[0]["kind"], "genesis")
        self.assertEqual(links[0]["n"], 0)
        self.assertEqual([link["n"] for link in links[1:]], [1, 2, 3])
        self.assertEqual(self.reg.verify(), [])

    def test_edit_of_a_chained_line_is_detected(self):
        self.record(2)
        index = self.root / INDEX
        lines = self.lines()
        entry = json.loads(lines[0])
        entry["status"] = "partial"  # a plausible hand edit that keeps the index valid JSON
        lines[0] = json.dumps(entry, sort_keys=True).encode()
        index.write_bytes(b"\n".join(lines) + b"\n")
        problems = self.reg.verify()
        self.assertTrue(any("line 1 differs from its chained hash" in p for p in problems), problems)

    def test_removed_or_reordered_lines_are_detected(self):
        self.record(3)
        index = self.root / INDEX
        lines = self.lines()
        index.write_bytes(b"\n".join([lines[1], lines[0], lines[2]]) + b"\n")
        self.assertTrue(any("differs from its chained hash" in p for p in self.reg.verify()))
        index.write_bytes(b"\n".join(lines[:2]) + b"\n")
        self.assertTrue(any("missing" in p for p in self.reg.verify()))

    def test_line_appended_around_the_registry_stays_unchained(self):
        self.record(1)
        other = Registry(self.root / "elsewhere")
        with other.run("EXP-901", day="2026-12-17", memory="off"):
            pass
        # Bypass the helper the way a workflow `cat >>` would.
        with (self.root / INDEX).open("ab") as f:
            f.write((other.root / INDEX).read_bytes())
        problems, unchained = self.reg.verify_chain()
        self.assertEqual(unchained, [2])
        # A later legitimate append must not silently adopt the bypassed line.
        self.record(1)
        problems, unchained = self.reg.verify_chain()
        self.assertEqual(unchained, [2, 3])
        self.assertTrue(any("not in the hash chain" in p for p in problems))
        # After review, sync extends the chain over exactly those lines.
        self.assertEqual(self.reg.chain_sync(), 2)
        self.assertEqual(self.reg.verify_chain(), ([], []))

    def test_sync_refuses_to_repair_a_broken_chain(self):
        self.record(2)
        index = self.root / INDEX
        lines = self.lines()
        index.write_bytes(b"\n".join([lines[0], lines[0]]) + b"\n")
        with self.assertRaises(ValueError):
            self.reg.chain_sync()

    def test_genesis_anchors_existing_lines_without_rewriting_them(self):
        index = self.root / INDEX
        index.parent.mkdir(parents=True)
        legacy = b'{"id": "A"}\n{"id": "B"}\n'
        index.write_bytes(legacy)
        problems, _ = self.reg.verify_chain()
        self.assertTrue(any("missing" in p for p in problems))
        genesis = self.reg.chain_init()
        self.assertEqual(index.read_bytes(), legacy)
        self.assertEqual(genesis["n"], 2)
        # The anchor is the plain sha256 of the index file at genesis: checkable with sha256sum.
        self.assertEqual(genesis["anchor_sha256"], hashlib.sha256(legacy).hexdigest())
        self.assertEqual(self.reg.verify_chain(), ([], []))
        with self.assertRaises(FileExistsError):
            self.reg.chain_init()
        index.write_bytes(b'{"id": "X"}\n{"id": "B"}\n')
        self.assertTrue(any("genesis anchor" in p for p in self.reg.verify_chain()[0]))

    def test_tampered_chain_file_is_detected(self):
        self.record(2)
        chain = self.root / CHAIN
        links = [json.loads(line) for line in chain.read_text(encoding="utf-8").splitlines()]
        links[1]["chain"] = "0" * 64
        chain.write_text("".join(json.dumps(link) + "\n" for link in links), encoding="utf-8")
        self.assertTrue(any("chain hash is wrong" in p for p in self.reg.verify()))


class RepositoryChainTests(unittest.TestCase):
    def test_repository_chain_verifies_and_covers_every_line(self):
        reg = Registry(ROOT)
        self.assertEqual(reg.verify_chain(), ([], []))
        head = reg.chain_head()
        self.assertEqual(head["n"], len((ROOT / INDEX).read_bytes().splitlines()))

    def test_cli_chain_status(self):
        out = subprocess.run([sys.executable, "-m", "lab", "chain", "status"], cwd=ROOT,
                             capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertEqual(json.loads(out.stdout)["problems"], [])


if __name__ == "__main__":
    unittest.main()
