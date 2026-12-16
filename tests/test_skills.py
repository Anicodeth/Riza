import re
import unittest

from lab.io import ROOT

REQUIRED_SKILLS = [
    "deep-literature-review", "citation-verification", "research-opportunity-discovery",
    "hypothesis-generation", "mathematical-reasoning", "theorem-proving", "formal-proof-verification",
    "experimental-design", "statistical-analysis", "model-architecture-design", "paper-reproduction",
    "benchmark-evaluation", "ablation-studies", "failure-analysis", "adversarial-review",
    "research-engineering", "ieee-paper-writing", "research-visualization", "knowledge-graph-construction",
    "research-process-improvement",
]
SECTIONS = ["Objective", "Inputs", "Outputs", "Method", "Tools and references", "Example",
            "Evaluation criteria", "Known failure modes", "Version history"]
SEMVER = re.compile(r"^\d+\.\d+\.\d+$")


def parse(text: str) -> tuple[dict[str, str], dict[str, str]]:
    m = re.match(r"^---\n(.*?)\n---\n(.*)$", text, re.S)
    if not m:
        raise AssertionError("missing YAML frontmatter")
    front = {}
    for line in m.group(1).splitlines():
        if line.strip():
            key, _, value = line.partition(":")
            front[key.strip()] = value.strip().strip('"')
    sections, current = {}, None
    for line in m.group(2).splitlines():
        h = re.match(r"^#{1,2} (.+?)\s*$", line)
        if h and h.group(1) in SECTIONS:
            current = h.group(1)
            sections[current] = ""
        elif current:
            sections[current] += line + "\n"
    return front, sections


class SkillTests(unittest.TestCase):
    def test_required_skills_exist_and_are_complete(self):
        for name in REQUIRED_SKILLS:
            with self.subTest(skill=name):
                path = ROOT / "skills" / name / "SKILL.md"
                self.assertTrue(path.is_file(), f"{path} missing")
                front, sections = parse(path.read_text(encoding="utf-8"))
                self.assertEqual(front.get("name"), name)
                self.assertTrue(len(front.get("description", "")) >= 20)
                self.assertRegex(front.get("version", ""), SEMVER)
                for section in SECTIONS:
                    self.assertTrue(sections.get(section, "").strip(), f"{name}: empty or missing {section}")
                criteria = [l for l in sections["Evaluation criteria"].splitlines() if re.match(r"^\s*[-*\d]", l)]
                self.assertGreaterEqual(len(criteria), 3, f"{name}: needs >= 3 evaluation criteria")
                self.assertIn(front["version"], sections["Version history"])

    def test_no_stale_skill_paths(self):
        self.assertFalse((ROOT / "skills" / "literature-review").exists())
        for path in [ROOT / "AGENTS.md", ROOT / "CLAUDE.md", *sorted((ROOT / "docs").rglob("*.md")),
                     *sorted((ROOT / "skills").rglob("*.md"))]:
            self.assertNotIn("skills/literature-review", path.read_text(encoding="utf-8"), str(path))

    def test_agent_registry_matches_code_and_skills(self):
        import json
        from lab.agents import ROLES, SWARMS
        reg = json.loads((ROOT / "agents" / "registry.json").read_text(encoding="utf-8"))
        self.assertEqual(reg["roles"], ROLES)
        self.assertEqual(reg["swarms"], SWARMS)
        self.assertEqual(set(reg["role_skills"]), set(ROLES))
        for skills in reg["role_skills"].values():
            for skill in skills:
                self.assertIn(skill, REQUIRED_SKILLS)

    def test_every_skill_directory_has_skill_md(self):
        for d in (ROOT / "skills").iterdir():
            if d.is_dir():
                self.assertTrue((d / "SKILL.md").is_file(), d.name)


if __name__ == "__main__":
    unittest.main()
