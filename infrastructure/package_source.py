"""Write website/public/source.zip: a deterministic archive of the repository for public download.

Runs as the Vercel build step. Entries are sorted and carry a fixed timestamp, so the same
tree always yields the same bytes and the published archive can be checksum-verified.
"""
from __future__ import annotations
import hashlib
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "website" / "public" / "source.zip"
EXCLUDED_DIRS = {".git", ".vercel", ".venv", "node_modules", "__pycache__", "private-drafts",
                 ".pytest_cache", ".ruff_cache", ".next", "data-cache", "ci-output", "run-output"}
EXCLUDED_FILES = {".env", "source.zip", "source.zip.sha256"}
FIXED_TIME = (2026, 1, 1, 0, 0, 0)


def files(root: Path) -> list[Path]:
    found = []
    for path in root.rglob("*"):
        rel = path.relative_to(root)
        if any(part in EXCLUDED_DIRS for part in rel.parts) or not path.is_file():
            continue
        if path.name in EXCLUDED_FILES or path.suffix in {".pyc", ".pt", ".npz"}:
            continue
        found.append(path)
    return sorted(found, key=lambda p: p.relative_to(root).as_posix())


def build(root: Path = ROOT, out: Path = OUT) -> str:
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in files(root):
            info = zipfile.ZipInfo("riza/" + path.relative_to(root).as_posix(), FIXED_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, path.read_bytes())
    return hashlib.sha256(out.read_bytes()).hexdigest()


if __name__ == "__main__":
    digest = build()
    (OUT.parent / "source.zip.sha256").write_text(f"{digest}  source.zip\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} sha256={digest}", file=sys.stderr)
