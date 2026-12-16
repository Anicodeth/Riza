import hashlib
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "infrastructure"))
import package_source  # noqa: E402


class PackagingTests(unittest.TestCase):
    def make_tree(self, root: Path) -> None:
        (root / "lab").mkdir()
        (root / "lab" / "a.py").write_text("x = 1\n")
        (root / ".git").mkdir()
        (root / ".git" / "HEAD").write_text("ref")
        (root / ".env").write_text("SECRET=1")
        (root / "website").mkdir()

    def test_deterministic_and_excludes_secrets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_tree(root)
            out = root / "website" / "source.zip"
            first = package_source.build(root, out)
            (root / "website" / "source.zip.sha256").write_text(first)
            second = package_source.build(root, out)
            self.assertEqual(first, second)
            self.assertEqual(first, hashlib.sha256(out.read_bytes()).hexdigest())
            names = zipfile.ZipFile(out).namelist()
            self.assertEqual(names, ["riza/lab/a.py"])


if __name__ == "__main__":
    unittest.main()
