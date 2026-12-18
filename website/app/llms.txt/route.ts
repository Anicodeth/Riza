import { experiments, findings, lab, problems, publications } from "@/lib/data";
import { DESCRIPTION, REPO_URL, SITE_NAME, SITE_URL } from "@/lib/site";

// llms.txt (llmstxt.org): a plain-text map of the site for language-model tools. Optional; no search
// engine ranks on it. Every line is generated from the same research bundle the pages render.

export function GET() {
  const line = (title: string, path: string, note?: string) => `- [${title}](${SITE_URL}${path})${note ? `: ${note}` : ""}`;
  const body = [
    `# ${SITE_NAME}`,
    "",
    `> ${DESCRIPTION} Every claim carries an evidence status; internal AI review is never presented as peer review.`,
    "",
    `Research as of ${lab.as_of}. Source, run records and review history: ${REPO_URL}`,
    "",
    "## Start here",
    line("Research programs", "/research"),
    line("Method", "/method", "pre-registration, run registry, evidence ladder"),
    line("Corrections", "/corrections"),
    "",
    "## Publications",
    ...publications.map((p) => line(p.title, `/publications/${p.slug}`, `${p.evidence_status}, ${p.published ?? "draft"}`)),
    "",
    "## Findings",
    ...findings.map((f) => line(`${f.id}: ${f.title}`, `/r/${f.id}`, f.status)),
    "",
    "## Experiments",
    ...experiments.map((e) => line(`${e.id}: ${e.title}`, `/r/${e.id}`, e.status)),
    "",
    "## Open problems",
    ...problems.map((q) => line(`${q.id}: ${q.title}`, `/r/${q.id}`)),
    "",
  ].join("\n");
  return new Response(body, { headers: { "Content-Type": "text/plain; charset=utf-8" } });
}
