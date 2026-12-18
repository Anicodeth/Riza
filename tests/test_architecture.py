"""Architecture fitness tests: the boundaries in docs/architecture.md and docs/CONVENTIONS.md.

Each test encodes one rule that review alone tends to miss. Known exceptions are listed by name
with the reason they exist; a listed file that stops violating the rule fails the test too, so
the exception list can only shrink.
"""
import ast
import re
import sys
import tomllib
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "lab"
WEB = ROOT / "website"

# Website files that read the repository outside the exported bundle at build time.
# docs/feature-status.md tracks the move of this data into website/public/data.json.
WEBSITE_BUNDLE_EXCEPTIONS = {
    "app/research/useful-depth/page.tsx":
        "reads mathematical-proofs/useful-depth/loop/outcomes and experiments/registry.jsonl at build time",
}

# Files under website/public that the site itself derives from data.json, so reading them
# does not bypass the bundle.
WEBSITE_DERIVED_ARTIFACTS = {
    "data.json": "the exported research bundle",
    "pdf/manifest.json": "written by website/scripts/build-pdfs.mts from public/data.json",
}


def _imports(path: Path) -> set[str]:
    """Top-level module names of absolute imports in a Python file."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return names


class KernelTests(unittest.TestCase):
    def test_lab_core_imports_only_the_standard_library(self):
        # ADR 0001: the core runs on a bare Python install.
        allowed = set(sys.stdlib_module_names) | {"__future__"}
        for path in sorted(LAB.glob("*.py")):
            third_party = _imports(path) - allowed
            self.assertEqual(third_party, set(), f"{path.name} imports {sorted(third_party)}")

    def test_core_has_no_declared_dependencies(self):
        project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
        self.assertEqual(project["dependencies"], [])

    def test_kernel_does_not_depend_on_program_code(self):
        # Programs (experiments/<topic>/, mathematical-proofs/) build on lab/, never the reverse.
        for path in sorted(LAB.glob("*.py")):
            src = path.read_text(encoding="utf-8")
            self.assertNotRegex(src, r"^\s*(from|import)\s+(experiments|mathematical_proofs)\b",
                                f"{path.name} imports program code")

    def test_only_the_registry_writes_the_index_and_chain(self):
        # The registry's invariants hold because one module appends to these files.
        writes = re.compile(r"""(open\([^)]*["'](a|w|x|ab|wb|xb)["']|write_text|write_bytes|>>)""")
        for path in sorted(ROOT.rglob("*.py")):
            rel = path.relative_to(ROOT).as_posix()
            if rel.startswith(("tests/", "website/", "lab/registry.py")) or "/node_modules/" in rel:
                continue
            for n, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if re.search(r"registry(\.chain)?\.jsonl|INDEX|CHAIN", line) and writes.search(line):
                    self.fail(f"{rel}:{n} writes the registry index outside lab/registry.py: {line.strip()}")

    def test_workflows_chain_any_line_they_append(self):
        for wf in sorted((ROOT / ".github/workflows").glob("*.yml")):
            src = wf.read_text(encoding="utf-8")
            if re.search(r">>\s*experiments/registry\.jsonl", src):
                self.assertIn("python3 -m lab chain sync", src.split(">> experiments/registry.jsonl", 1)[1],
                              f"{wf.name} appends to the index without `lab chain sync`")

    def test_ci_runs_the_integrity_suite(self):
        ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        for cmd in ("python -m lab verify", "python -m lab integrity", "python -m unittest discover"):
            self.assertIn(cmd, ci)


class WebsiteBoundaryTests(unittest.TestCase):
    FS = re.compile(r"""from\s+["'](node:)?(fs|path|child_process)(/promises)?["']|require\(["'](node:)?fs|process\.cwd\(""")
    PUBLIC = re.compile(r"""from\s+["']@/public/([^"']+)["']""")

    def violations(self) -> dict[str, list[str]]:
        found: dict[str, list[str]] = {}
        for path in sorted(list((WEB / "app").rglob("*.ts*")) + list((WEB / "components").rglob("*.ts*"))
                           + list((WEB / "lib").rglob("*.ts*"))):
            rel = path.relative_to(WEB).as_posix()
            src = path.read_text(encoding="utf-8")
            hits = [m.group(0) for m in self.FS.finditer(src)]
            hits += [m.group(0) for m in self.PUBLIC.finditer(src) if m.group(1) not in WEBSITE_DERIVED_ARTIFACTS]
            if hits:
                found[rel] = hits
        return found

    def test_site_reads_only_the_exported_bundle(self):
        found = self.violations()
        new = {k: v for k, v in found.items() if k not in WEBSITE_BUNDLE_EXCEPTIONS}
        self.assertEqual(new, {}, "website code must read data only through website/public/data.json (lib/data.ts)")

    def test_exception_list_only_shrinks(self):
        found = self.violations()
        for rel in WEBSITE_BUNDLE_EXCEPTIONS:
            self.assertIn(rel, found, f"{rel} no longer reads outside the bundle: remove it from the exception list")


class DocsTests(unittest.TestCase):
    def test_adrs_are_numbered_contiguously_and_have_a_status(self):
        adrs = sorted((ROOT / "docs/adr").glob("[0-9][0-9][0-9][0-9]-*.md"))
        self.assertEqual([int(p.name[:4]) for p in adrs], list(range(1, len(adrs) + 1)))
        for p in adrs:
            self.assertRegex(p.read_text(encoding="utf-8"), r"(?m)^Status: (proposed|accepted|superseded)", p.name)

    def test_contract_documents_exist(self):
        for rel in ("docs/CONVENTIONS.md", "docs/feature-status.md", "docs/HANDOFF.md", "docs/architecture.md"):
            self.assertTrue((ROOT / rel).is_file(), rel)

    def test_handoff_is_dated(self):
        self.assertRegex((ROOT / "docs/HANDOFF.md").read_text(encoding="utf-8"), r"\b20\d\d-\d\d-\d\d\b")

    def test_feature_status_uses_the_vocabulary(self):
        text = (ROOT / "docs/feature-status.md").read_text(encoding="utf-8")
        rows = [r for r in text.splitlines() if r.startswith("| ") and not r.startswith(("| Feature", "|---"))]
        self.assertTrue(rows)
        for row in rows:
            cells = [c.strip() for c in row.strip("|").split("|")]
            self.assertIn(cells[1], {"tested", "partial", "prototype", "planned"}, row)
            self.assertTrue(cells[2], f"no evidence: {row}")


if __name__ == "__main__":
    unittest.main()
