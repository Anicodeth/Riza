// Typesets every published paper in the research bundle as an A4 preprint PDF.
//
//   node scripts/build-pdfs.mts            (from website/, needs Google Chrome or Chromium)
//
// The manuscript goes through the same Markdown + KaTeX renderer as the web page, into a print
// stylesheet (ISO A4, 25 mm margins, running heads, page x of y), and is then printed by headless
// Chrome with a PDF outline. pdf-lib writes the document metadata afterwards. PDFs are committed under
// public/pdf/ with a manifest that records the hash of the source text they were built from, so
// tests/test_publication_pdf.py fails when a manuscript changes and its PDF is not rebuilt.
import { createHash } from "node:crypto";
import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { PDFDict, PDFDocument, PDFHexString, PDFName } from "pdf-lib";
import { renderMarkdown } from "../lib/markdown.ts";
import { pdfSourceText } from "../lib/pdf-source.ts";

const SITE_URL = "https://riza-lab.vercel.app";
const REPO_URL = "https://github.com/Anicodeth/Riza";
const WEB = resolve(import.meta.dirname, "..");
const OUT = join(WEB, "public", "pdf");

type Review = {
  reviewer: { id: string; expertise: string }; recommendation: string; confidence: number;
  concerns: { severity: string }[];
};
type Pub = {
  slug: string; title: string; abstract: string; type: string; status: string; evidence_status: string;
  authors: { name: string; role: string; kind: string; model?: string }[]; disclosure: string;
  published?: string; keywords?: string[]; artifacts: { path: string; sha256: string }[]; manuscript: string;
  rounds: { round: number; reviews: Review[] }[];
  decision: { decision: string; rationale: string; date?: string } | null;
};

const esc = (s: string) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
const sha256 = (b: string | Uint8Array) => createHash("sha256").update(b).digest("hex");

function chrome(): string {
  const candidates = [
    process.env.CHROME_PATH,
    "C:/Program Files/Google/Chrome/Application/chrome.exe",
    "C:/Program Files (x86)/Google/Chrome/Application/chrome.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser",
  ];
  const hit = candidates.find((c) => c && existsSync(c));
  if (!hit) throw new Error("Chrome not found; set CHROME_PATH");
  return hit;
}

// The manuscript opens with its own H1 and an italic byline, which the title block replaces.
// Its "## Abstract" section moves into the abstract box.
function splitManuscript(md: string): { abstract: string | null; body: string } {
  let body = md.replace(/^#\s[^\n]*\n+/, "").replace(/^\*[^\n]*\*\n+/, "");
  const m = /^## Abstract\s*\n([\s\S]*?)(?=^## )/m.exec(body);
  if (!m) return { abstract: null, body };
  body = body.slice(0, m.index) + body.slice(m.index + m[0].length);
  return { abstract: m[1].trim(), body };
}

const VERDICT: Record<string, string> = {
  accept: "Accept", "minor-revision": "Minor revision", "major-revision": "Major revision", reject: "Reject",
};

function shortTitle(t: string): string {
  const head = t.split(":")[0];
  return head.length <= 70 ? head : head.slice(0, 67).replace(/\s+\S*$/, "") + "…";
}

function bibtex(p: Pub): string {
  const year = (p.published ?? "").slice(0, 4);
  return [
    `@misc{riza-${p.slug},`,
    `  title        = {${p.title}},`,
    `  author       = {${p.authors.map((a) => `{${a.name}}`).join(" and ")}},`,
    `  year         = {${year}},`,
    `  howpublished = {Riza Open Research Lab preprint},`,
    `  url          = {${SITE_URL}/publications/${p.slug}},`,
    `  note         = {${p.evidence_status}; internal AI review, not peer reviewed}`,
    `}`,
  ].join("\n");
}

function html(p: Pub, katexCss: string): string {
  const { abstract, body } = splitManuscript(p.manuscript);
  const authors = p.authors.map((a, i) =>
    `<span class="author">${esc(a.name)}<sup>${i + 1}</sup></span>`).join(", ");
  const affils = p.authors.map((a, i) =>
    `<li><sup>${i + 1}</sup> Riza Open Research Lab · ${esc(a.role)} · ${a.kind === "human" ? "human author" : `AI agent${a.model ? ` (${esc(a.model)})` : ""}`}</li>`).join("");
  const reviewRows = p.rounds.flatMap((r) => r.reviews.map((v) => {
    const maj = v.concerns.filter((c) => c.severity === "major").length;
    return `<tr><td>${r.round}</td><td>${esc(v.reviewer.expertise)}</td><td>${esc(VERDICT[v.recommendation] ?? v.recommendation)}</td><td class="num">${v.confidence}/5</td><td class="num">${maj}</td><td class="num">${v.concerns.length - maj}</td></tr>`;
  })).join("");
  const artifacts = p.artifacts.map((a) =>
    `<tr><td class="path">${esc(a.path)}</td><td class="hash">${a.sha256}</td></tr>`).join("");
  const url = `${SITE_URL}/publications/${p.slug}`;
  const typeLabel = p.type.replace(/-/g, " ");

  return `<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>${esc(p.title)}</title>
<link rel="stylesheet" href="${katexCss}">
<style>
@page {
  size: A4; margin: 25mm 25mm 24mm 25mm;
  @top-left { content: "Riza Open Research Lab · Preprint"; font: 7.5pt/1 Helvetica, Arial, sans-serif; letter-spacing: .06em; text-transform: uppercase; color: #6b6f75; vertical-align: bottom; padding-bottom: 5mm; }
  @top-right { content: "${esc(shortTitle(p.title)).replace(/"/g, '\\"')}"; font: italic 8pt/1 KaTeX_Main, "Times New Roman", serif; color: #6b6f75; vertical-align: bottom; padding-bottom: 5mm; }
  @bottom-left { content: "${url}"; font: 7.5pt/1 Helvetica, Arial, sans-serif; color: #6b6f75; vertical-align: top; padding-top: 5mm; }
  @bottom-right { content: counter(page) " / " counter(pages); font: 8pt/1 Helvetica, Arial, sans-serif; color: #2a2d31; vertical-align: top; padding-top: 5mm; }
}
@page :first { @top-left { content: none; } @top-right { content: none; } }
* { box-sizing: border-box; }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { margin: 0; font-family: KaTeX_Main, "Latin Modern Roman", "Times New Roman", serif; font-size: 10.5pt; line-height: 1.42; color: #111; hyphens: auto; text-rendering: optimizeLegibility; font-kerning: normal; }
.sans { font-family: Helvetica, Arial, sans-serif; }
.kicker { display: flex; justify-content: space-between; font: 7.5pt/1 Helvetica, Arial, sans-serif; letter-spacing: .08em; text-transform: uppercase; color: #555; border-top: 2.2pt solid #111; padding-top: 2.5mm; }
.kicker .signal { color: #c62a14; }
h1.title { font-family: Helvetica, Arial, sans-serif; font-weight: 700; font-size: 19pt; line-height: 1.16; letter-spacing: -.01em; margin: 7mm 0 5mm; hyphens: manual; }
.authors { font-size: 11.5pt; margin: 0 0 1.5mm; }
.affils { list-style: none; padding: 0; margin: 0 0 4mm; font-size: 8.5pt; color: #444; }
.dates { font: 7.5pt/1.5 Helvetica, Arial, sans-serif; color: #555; margin-bottom: 6mm; letter-spacing: .02em; }
.abstract { border-top: .6pt solid #111; border-bottom: .6pt solid #111; padding: 3.5mm 0 1mm; margin-bottom: 4mm; font-size: 9.6pt; line-height: 1.4; }
.label { font: 700 7.5pt/1 Helvetica, Arial, sans-serif; letter-spacing: .1em; text-transform: uppercase; margin: 0 0 2.5mm; border: 0; padding: 0; }
.abstract p, .abstract ul { margin: 0 0 2.2mm; }
.abstract ul { padding-left: 4.5mm; }
.keywords { font-size: 9pt; margin: 0 0 4mm; }
.keywords b { font: 700 7.5pt Helvetica, Arial, sans-serif; letter-spacing: .1em; text-transform: uppercase; margin-right: 2mm; }
.box { background: #f3f3f5; border-left: 2pt solid #c62a14; padding: 3mm 4mm; margin: 0 0 6mm; font-size: 8.8pt; line-height: 1.38; break-inside: avoid; }
.box p { margin: 0; }
main h2 { font: 700 12.5pt/1.25 Helvetica, Arial, sans-serif; margin: 7mm 0 2.5mm; break-after: avoid; letter-spacing: -.005em; }
main h3 { font: 700 10.5pt/1.3 Helvetica, Arial, sans-serif; margin: 5mm 0 2mm; break-after: avoid; }
main h4 { font-size: 10.5pt; font-style: italic; margin: 4mm 0 1.5mm; break-after: avoid; }
main p { margin: 0 0 2.6mm; text-align: justify; orphans: 3; widows: 3; }
main ul, main ol { margin: 0 0 2.6mm; padding-left: 6mm; }
main li { margin-bottom: 1mm; }
main a, .abstract a { color: #1a3f8f; text-decoration: none; }
code { font-family: "Cascadia Mono", Consolas, "DejaVu Sans Mono", monospace; font-size: 8.4pt; background: #f1f1f3; padding: .2mm .8mm; border-radius: .6mm; word-break: break-word; }
pre { hyphens: manual; background: #f5f5f7; border: .4pt solid #ddd; padding: 2.5mm 3mm; font-size: 8pt; line-height: 1.35; white-space: pre-wrap; word-break: break-word; break-inside: avoid; margin: 0 0 3mm; }
pre code { background: none; padding: 0; font-size: inherit; }
blockquote { margin: 0 0 3mm; padding-left: 4mm; border-left: 1.4pt solid #c62a14; color: #333; }
table { width: 100%; border-collapse: collapse; margin: 3mm 0 4.5mm; font-size: 8.6pt; line-height: 1.3; font-variant-numeric: tabular-nums; break-inside: auto; }
thead { display: table-header-group; }
tr { break-inside: avoid; }
table { border-top: 1pt solid #111; border-bottom: 1pt solid #111; }
th { text-align: left; font-family: Helvetica, Arial, sans-serif; font-weight: 700; font-size: 7.8pt; border-bottom: .5pt solid #111; padding: 1.4mm 2.5mm 1.4mm 0; vertical-align: bottom; }
td { padding: 1.1mm 2.5mm 1.1mm 0; vertical-align: top; }
td.num, th.num { text-align: right; }
.katex { font-size: 1.05em; }
.katex-display { margin: 2.5mm 0 3.5mm; overflow: hidden; }
hr { border: 0; border-top: .5pt solid #999; margin: 5mm 0; }
section.appendix { break-before: page; }
section.appendix h2 { font: 700 12.5pt/1.25 Helvetica, Arial, sans-serif; margin: 0 0 3mm; }
section.appendix h3 { font: 700 10pt/1.3 Helvetica, Arial, sans-serif; margin: 5mm 0 2mm; }
section.appendix p { margin: 0 0 2.5mm; text-align: justify; }
td.path { font-family: Consolas, monospace; font-size: 7.4pt; word-break: break-all; width: 45%; }
td.hash { font-family: Consolas, monospace; font-size: 6.9pt; word-break: break-all; color: #333; }
pre.bib { font-size: 7.6pt; }
.cite { break-inside: avoid; }
.colophon { margin-top: 6mm; font: 7.5pt/1.5 Helvetica, Arial, sans-serif; color: #555; }
</style></head><body>
<header>
  <div class="kicker"><span>Riza Open Research Lab · Preprint · ${esc(typeLabel)}</span><span>Evidence status: <span class="signal">${esc(p.evidence_status)}</span></span></div>
  <h1 class="title">${esc(p.title)}</h1>
  <p class="authors">${authors}</p>
  <ul class="affils">${affils}</ul>
  <p class="dates">Published ${esc(p.published ?? "")} · ${p.rounds.length} round${p.rounds.length === 1 ? "" : "s"} of internal AI review${p.decision ? ` · Editorial decision: ${esc(p.decision.decision)}${p.decision.date ? ` (${esc(p.decision.date)})` : ""}` : ""} · Licence CC BY 4.0</p>
  <div class="abstract"><p class="label">Abstract</p>${abstract ? renderMarkdown(abstract) : `<p>${esc(p.abstract)}</p>`}</div>
  ${p.keywords?.length ? `<p class="keywords"><b>Keywords</b>${p.keywords.map(esc).join(" · ")}</p>` : ""}
  <div class="box"><p class="label">AI involvement and review status</p><p>${esc(p.disclosure)}</p></div>
</header>
<main>${renderMarkdown(body)}</main>
<section class="appendix">
  <h2>Appendix: open review record and provenance</h2>
  <p>Reviewers worked independently, each with a distinct expertise, and recorded what they actually checked. This is internal review by AI agents, not external peer review. The full reviews, the authors' responses and the editorial rationale are public at <a href="${url}#review">${url}#review</a>.</p>
  <table><thead><tr><th>Round</th><th>Reviewer expertise</th><th>Recommendation</th><th class="num">Confidence</th><th class="num">Major</th><th class="num">Minor</th></tr></thead><tbody>${reviewRows}</tbody></table>
  ${p.decision ? `<h3>Editorial decision: ${esc(p.decision.decision)}</h3><p>${esc(p.decision.rationale)}</p>` : ""}
  <h3>Registered evidence artifacts</h3>
  <p>Each artifact is a registry record in the lab's repository (<a href="${REPO_URL}">${REPO_URL}</a>); <code>python -m lab verify</code> re-hashes it.</p>
  <table><thead><tr><th>Path</th><th>SHA-256</th></tr></thead><tbody>${artifacts}</tbody></table>
  <div class="cite"><h3>How to cite</h3>
  <pre class="bib">${esc(bibtex(p))}</pre></div>
  <p class="colophon">Typeset from the reviewed manuscript (source SHA-256 ${sha256(pdfSourceText(p))}) by <code>website/scripts/build-pdfs.mts</code>. ISO 216 A4. Text and figures CC BY 4.0; code MIT.</p>
</section>
</body></html>`;
}

async function main() {
  const bundle = JSON.parse(readFileSync(join(WEB, "public", "data.json"), "utf8"));
  const pubs: Pub[] = (bundle.publications ?? []).filter((p: Pub) => p.status === "published");
  const only = process.argv.slice(2);
  mkdirSync(OUT, { recursive: true });
  const manifestPath = join(OUT, "manifest.json");
  const manifest: Record<string, unknown> = existsSync(manifestPath) ? JSON.parse(readFileSync(manifestPath, "utf8")) : {};
  const katexCss = pathToFileURL(join(WEB, "node_modules", "katex", "dist", "katex.min.css")).href;
  const work = mkdtempSync(join(tmpdir(), "riza-pdf-"));
  const bin = chrome();
  try {
    for (const p of pubs) {
      if (only.length && !only.includes(p.slug)) continue;
      const src = join(work, `${p.slug}.html`);
      const raw = join(work, `${p.slug}.pdf`);
      writeFileSync(src, html(p, katexCss));
      execFileSync(bin, [
        "--headless=new", "--disable-gpu", "--no-sandbox", "--allow-file-access-from-files",
        "--no-pdf-header-footer", "--generate-pdf-document-outline", "--virtual-time-budget=10000",
        `--user-data-dir=${join(work, "profile")}`, `--print-to-pdf=${raw}`, pathToFileURL(src).href,
      ], { stdio: "ignore" });

      const doc = await PDFDocument.load(readFileSync(raw));
      // Chrome builds the outline from laid-out lines and drops the space at the title's line break.
      const outlines = doc.catalog.lookupMaybe(PDFName.of("Outlines"), PDFDict);
      const first = outlines?.lookupMaybe(PDFName.of("First"), PDFDict);
      first?.set(PDFName.of("Title"), PDFHexString.fromText(p.title));
      const when = new Date(`${p.published ?? "1970-01-01"}T00:00:00Z`);
      doc.setTitle(p.title, { showInWindowTitleBar: true });
      doc.setAuthor(p.authors.map((a) => a.name).join("; "));
      doc.setSubject(p.abstract);
      // pdf-lib joins keywords with spaces; one "; "-joined entry keeps multi-word keywords intact.
      doc.setKeywords(p.keywords?.length ? [p.keywords.join("; ")] : []);
      doc.setCreator("Riza Open Research Lab (website/scripts/build-pdfs.mts)");
      doc.setProducer("Chrome headless + pdf-lib");
      doc.setLanguage("en");
      doc.setCreationDate(when);
      doc.setModificationDate(when);
      const bytes = await doc.save();
      const file = join(OUT, `${p.slug}.pdf`);
      writeFileSync(file, bytes);
      manifest[p.slug] = {
        file: `pdf/${p.slug}.pdf`, sha256: sha256(bytes), bytes: bytes.length, pages: doc.getPageCount(),
        source_sha256: sha256(pdfSourceText(p)), format: "ISO 216 A4",
      };
      console.log(`${p.slug}: ${doc.getPageCount()} pages, ${(bytes.length / 1024).toFixed(0)} KB`);
    }
    // A paper returned to review or discarded leaves the bundle; its PDF must stop being public too.
    const live = new Set(pubs.map((p) => p.slug));
    for (const slug of Object.keys(manifest)) {
      if (live.has(slug)) continue;
      rmSync(join(OUT, `${slug}.pdf`), { force: true });
      delete manifest[slug];
      console.log(`${slug}: no longer published, PDF removed`);
    }
    const sorted = Object.fromEntries(Object.entries(manifest).sort(([a], [b]) => a.localeCompare(b)));
    writeFileSync(manifestPath, JSON.stringify(sorted, null, 2) + "\n");
  } finally {
    rmSync(work, { recursive: true, force: true });
  }
}

await main();
