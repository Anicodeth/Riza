import Link from "next/link";
import type { Metadata } from "next";
import { notFound } from "next/navigation";
import { Field } from "@/components/page-intro";
import { JsonLd } from "@/components/json-ld";
import { StatusTag } from "@/components/status-tag";
import {
  allRecordIds, correctionsFor, experiments, findings, paperById, problems, projects,
  type Experiment, type Finding, type Problem, type Project,
} from "@/lib/data";
import { REPO_URL, SITE_NAME, SITE_URL } from "@/lib/site";

type Rec =
  | { kind: "Finding"; r: Finding } | { kind: "Experiment"; r: Experiment }
  | { kind: "Investigation"; r: Project } | { kind: "Open problem"; r: Problem };

function find(id: string): Rec | null {
  const f = findings.find((x) => x.id === id); if (f) return { kind: "Finding", r: f };
  const e = experiments.find((x) => x.id === id); if (e) return { kind: "Experiment", r: e };
  const p = projects.find((x) => x.id === id); if (p) return { kind: "Investigation", r: p };
  const q = problems.find((x) => x.id === id); if (q) return { kind: "Open problem", r: q };
  return null;
}

const statusOf = (rec: Rec) => (rec.kind === "Investigation" ? rec.r.evidence_status : rec.r.status);
const summaryOf = (rec: Rec) =>
  rec.kind === "Finding" ? rec.r.headline : rec.kind === "Experiment" ? rec.r.method : rec.r.question;

/** 110-160 characters: the record's own summary, then its falsification criterion as context. */
function describe(rec: Rec): string {
  const lead = `${rec.kind} ${rec.r.id} (${rec.r.domain}): ${summaryOf(rec)}`;
  const tail = "falsification" in rec.r && rec.r.falsification ? ` Falsified if: ${rec.r.falsification}` : "";
  const text = (lead + tail).replace(/\s+/g, " ").trim();
  return text.length <= 160 ? text : `${text.slice(0, 157).replace(/\s\S*$/, "")}…`;
}

export function generateStaticParams() {
  return allRecordIds().map((id) => ({ id }));
}

export async function generateMetadata({ params }: PageProps<"/r/[id]">): Promise<Metadata> {
  const rec = find((await params).id);
  if (!rec) return {};
  const url = `/r/${rec.r.id}`;
  return {
    title: rec.r.title.length > 44 ? rec.r.title : `${rec.r.id}: ${rec.r.title}`,
    description: describe(rec),
    alternates: { canonical: url },
    // A page-level openGraph object replaces the inherited one, so the share image is restated here.
    openGraph: { type: "article", url, title: rec.r.title, description: describe(rec), images: ["/opengraph-image.jpg"] },
    other: { citation_title: rec.r.title, citation_author: SITE_NAME },
  };
}

function Sources({ ids }: { ids: string[] }) {
  const list = ids.filter(Boolean);
  if (!list.length) return null;
  return (
    <ul className="space-y-3">
      {list.map((id) => {
        const p = paperById.get(id);
        return (
          <li key={id}>
            {p ? (<><a className="link-under font-medium" href={p.url}>{p.title}</a>. {p.authors} ({p.year}), {p.venue}. <span className="eyebrow text-mute">{p.status}</span></>) : `${id} (not in catalog)`}
          </li>
        );
      })}
    </ul>
  );
}

function Table({ columns, rows, caption }: { columns: string[]; rows: (string | number)[][]; caption?: string }) {
  const cell = (v: string | number) => (typeof v === "number" && !Number.isInteger(v) ? v.toPrecision(4) : String(v));
  return (
    <div className="overflow-x-auto">
      <table className="tabular w-full min-w-[480px] text-left text-[14px]">
        {caption && <caption className="eyebrow mb-3 text-left text-mute">{caption}</caption>}
        <thead><tr>{columns.map((c) => <th key={c} scope="col" className="border-b border-ink py-2 pr-4 font-medium">{c}</th>)}</tr></thead>
        <tbody>{rows.map((row, i) => <tr key={i}>{row.map((v, j) => <td key={j} className="border-b border-rule py-2 pr-4">{cell(v)}</td>)}</tr>)}</tbody>
      </table>
    </div>
  );
}

function Metrics({ m }: { m: NonNullable<Experiment["metrics"]> }) {
  const groups = Object.keys(m);
  const names = [...new Set(groups.flatMap((g) => Object.keys(m[g])))];
  const rows = groups.map((g) => [g, ...names.map((n) => (m[g][n] ? `${m[g][n].mean.toFixed(4)} ± ${m[g][n].sd.toFixed(4)}` : "–"))]);
  return <Table columns={["condition", ...names.map((n) => `${n} (mean ± sd)`)]} rows={rows} />;
}

function bibtex(id: string, title: string, status: string, year: string) {
  return `@misc{riza${id.replace("-", "").toLowerCase()},\n  title = {${title}},\n  author = {{${SITE_NAME}}},\n  year = {${year}},\n  note = {Evidence status: ${status}},\n  howpublished = {\\url{${SITE_URL}/r/${id}}}\n}`;
}

export default async function RecordPage({ params }: PageProps<"/r/[id]">) {
  const rec = find((await params).id);
  if (!rec) notFound();
  const { r } = rec;
  const status = statusOf(rec);
  const fixes = correctionsFor(r.id);
  const retracted = fixes.some((c) => c.kind === "retraction");
  const year = (rec.kind === "Finding" && rec.r.date) || (rec.kind === "Experiment" && rec.r.provenance?.run_day) || "2026";

  return (
    <article className="shell pb-10 pt-10 md:pt-16">
      <JsonLd data={{
        "@context": "https://schema.org",
        "@type": rec.kind === "Experiment" || rec.kind === "Finding" ? "Dataset" : "CreativeWork",
        name: r.title, description: summaryOf(rec), url: `${SITE_URL}/r/${r.id}`, identifier: r.id,
        creator: { "@id": `${SITE_URL}/#org` }, isAccessibleForFree: true,
        license: "https://creativecommons.org/licenses/by/4.0/",
      }} />
      <nav aria-label="Breadcrumb" className="eyebrow text-mute">
        <Link className="link-under" href="/">Riza</Link> / {rec.kind} / {r.id}
      </nav>
      {fixes.length > 0 && (
        <aside role="note" className={`mt-8 rounded-[12px] border-l-4 p-5 ${retracted ? "border-signal bg-signal/10" : "border-ink bg-paper-2"}`}>
          <p className="font-semibold">{retracted ? "This record has been retracted." : "This record has been corrected."}</p>
          <ul className="mt-2 space-y-1 text-[15px]">{fixes.map((c) => <li key={c.date + c.summary}><strong>{c.date}</strong> ({c.kind}): {c.summary}</li>)}</ul>
          <Link href="/corrections" className="eyebrow link-under mt-3 inline-block">All corrections</Link>
        </aside>
      )}
      <header className="mt-8 grid gap-6 md:grid-cols-12">
        <div className="md:col-span-9">
          <p className="eyebrow text-mute">{rec.kind} · {r.id} · {r.domain}</p>
          <h1 className="headline mt-4 text-[clamp(36px,5vw,84px)]">{r.title}</h1>
        </div>
        <div className="md:col-span-3 md:pt-8 md:text-right"><StatusTag status={status} /></div>
      </header>

      <div className="mt-12">
        {rec.kind === "Finding" && (<>
          <Field label="Question">{rec.r.question}</Field>
          <Field label="Headline">{rec.r.headline}</Field>
          <Field label="Findings"><ul className="list-disc space-y-2 pl-5">{rec.r.findings.map((f) => <li key={f}>{f}</li>)}</ul></Field>
          {rec.r.table && <Field label="Results"><Table {...rec.r.table} /></Field>}
          <Field label="Limitations">{rec.r.limitations}</Field>
          <Field label="Evidence">
            <code className="break-all text-[13px]">{rec.r.artifact.path}</code>
            <span className="eyebrow mt-2 block text-mute">sha256 {rec.r.artifact.sha256}</span>
            {rec.r.report && <a className="link-under mt-3 inline-block" href={`${REPO_URL}/blob/main/${rec.r.report}`}>Full report ↗</a>}
          </Field>
          <Field label="Primary literature"><Sources ids={rec.r.source_ids ?? []} /></Field>
        </>)}
        {rec.kind === "Experiment" && (<>
          <Field label="Method">{rec.r.method}</Field>
          <Field label="Falsification criterion">{rec.r.falsification}</Field>
          <Field label="Limitations">{rec.r.limitations}</Field>
          {rec.r.metrics && <Field label="Aggregate metrics"><Metrics m={rec.r.metrics} /></Field>}
          {rec.r.series && rec.r.series.length > 0 && (
            <Field label="Results"><Table columns={Object.keys(rec.r.series[0])} rows={rec.r.series.map((s) => Object.values(s))} /></Field>
          )}
          <Field label="Seeds">{rec.r.seeds.join(", ")}</Field>
          <Field label="Reproduce">
            <pre className="overflow-x-auto rounded-[10px] bg-paper-2 p-4 text-[13px]">{`git clone ${REPO_URL}.git && cd Riza\npython -m lab run --output ./repro\npython -m lab verify --root ./repro`}</pre>
            <a className="link-under mt-3 inline-block" href={`/${r.id}.json`} download>Raw per-seed data ↓</a>
          </Field>
          <Field label="Primary literature"><Sources ids={rec.r.source_ids} /></Field>
        </>)}
        {rec.kind === "Investigation" && (<>
          <Field label="Research question">{rec.r.question}</Field>
          <Field label="Method">{rec.r.method}</Field>
          <Field label="Falsification criterion">{rec.r.falsification}</Field>
          <Field label="Stage">{rec.r.stage}</Field>
          <Field label="Next step">{rec.r.next_step}</Field>
          {rec.r.experiment_id && <Field label="Experiment"><Link className="link-under" href={`/r/${rec.r.experiment_id}`}>{rec.r.experiment_id}</Link></Field>}
          <Field label="Primary literature"><Sources ids={[rec.r.source_id]} /></Field>
        </>)}
        {rec.kind === "Open problem" && (<>
          <Field label="Question">{rec.r.question}</Field>
          <Field label="Required investigation">{rec.r.method}</Field>
          <Field label="Falsification criterion">{rec.r.falsification}</Field>
          <Field label="Priority">{rec.r.priority}</Field>
          <Field label="Compute">{rec.r.estimate}</Field>
          <Field label="Primary literature"><Sources ids={[rec.r.source_id]} /></Field>
          <Field label="Contribute">
            Discuss or claim it on the <a className="link-under" href={`${REPO_URL}/issues?q=is%3Aissue+%22%5B${r.id}%5D%22`}>GitHub issue</a>, and read the{" "}
            <a className="link-under" href={`${REPO_URL}/blob/main/research/open-problems/${r.id}.md`}>full problem statement</a>.
          </Field>
        </>)}
        <Field label="Cite"><pre className="overflow-x-auto rounded-[10px] bg-paper-2 p-4 text-[13px]">{bibtex(r.id, r.title, status, String(year).slice(0, 4))}</pre></Field>
      </div>
    </article>
  );
}
