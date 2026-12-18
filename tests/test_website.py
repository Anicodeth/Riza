"""Static checks on the Next.js site that guard SEO/AEO and honesty guarantees without a Node toolchain."""
import json
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "website" / "app"


class WebsiteTests(unittest.TestCase):
    def test_every_page_declares_metadata(self):
        for page in APP.rglob("page.tsx"):
            src = page.read_text(encoding="utf-8")
            self.assertRegex(src, r"export (const metadata|async function generateMetadata)", f"{page} has no metadata")
            self.assertIn("canonical", src, f"{page} sets no canonical URL")

    def test_pages_are_server_components(self):
        # A "use client" page cannot export metadata and tends to hide content from crawlers.
        for page in APP.rglob("page.tsx"):
            self.assertNotRegex(page.read_text(encoding="utf-8").lstrip(), r"^['\"]use client['\"]", str(page))

    def test_robots_does_not_block_search(self):
        src = (APP / "robots.ts").read_text(encoding="utf-8")
        self.assertNotRegex(src, r"disallow:\s*[\"']/[\"']", "robots.ts must not disallow the whole site")
        self.assertIn("sitemap", src)

    def test_canonical_host_is_the_custom_domain(self):
        # rizalabs.site is the canonical host; www and *.vercel.app 308-redirect to it at the Vercel project.
        src = (ROOT / "website" / "lib" / "site.ts").read_text(encoding="utf-8")
        self.assertIn('SITE_URL = "https://rizalabs.site"', src)
        for f in [ROOT / "README.md", *APP.rglob("*.ts*"), *(ROOT / "website" / "components").rglob("*.tsx")]:
            self.assertNotIn("vercel.app", f.read_text(encoding="utf-8"), f"{f} links the old Vercel host")

    def test_json_ld_escapes_script_end(self):
        src = (ROOT / "website" / "components" / "json-ld.tsx").read_text(encoding="utf-8")
        self.assertIn('replace(/</g, "\\\\u003c")', src)

    def test_site_never_calls_internal_review_peer_review(self):
        # "Peer-reviewed" may appear only as the name of the top evidence level, never as a label for internal review.
        for f in list(APP.rglob("*.tsx")) + list((ROOT / "website" / "components").rglob("*.tsx")):
            for line in f.read_text(encoding="utf-8").splitlines():
                if re.search(r"internal|AI agent", line, re.I) and re.search(r"peer[- ]reviewed\b", line, re.I):
                    self.assertRegex(line, r"not|never|reserved", f"{f}: {line.strip()}")

    def test_bundle_has_what_the_site_imports(self):
        data = json.loads((ROOT / "website" / "public" / "data.json").read_text(encoding="utf-8"))
        for key in ("lab", "papers", "projects", "problems", "experiments", "journal",
                    "findings", "publications", "corrections", "tensions"):
            self.assertIn(key, data)


if __name__ == "__main__":
    unittest.main()
