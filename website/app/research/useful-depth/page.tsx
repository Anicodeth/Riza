import { readFileSync, readdirSync, existsSync } from "node:fs";
import { createHash } from "node:crypto";
import { join } from "node:path";
import Link from "next/link";
import type { Metadata } from "next";
import "katex/dist/katex.min.css";
import { PageIntro } from "@/components/page-intro";
import { StatusTag } from "@/components/status-tag";
import { findings } from "@/lib/data";
import { REPO_URL } from "@/lib/site";

export const metadata: Metadata = {
  title: "Useful depth: theory, Q-005 and the discovery loop",
  description: "Riza's theory of how much depth a message-passing network can use: an exact spectral formula, the Q-005 study of the spectral gap, and a registry-backed discovery loop that proposes and runs its own experiments.",
  alternates: { canonical: "/research/useful-depth" },
};

// Loop outcomes are read at build time, and every record they cite must be indexed in the registry
// with a matching sha256, or the build fails. Q-005 comes from the validated summary bundle.
const ROOT = join(process.cwd(), "..");
const BASE = join(ROOT, "mathematical-proofs", "useful-depth");

function verifiedRecord(rec: { path: string; sha256: string }) {
  const index = readFileSync(join(ROOT, "experiments", "registry.jsonl"), "utf-8").split(/\r?\n/).filter(Boolean)
    .map((l) => JSON.parse(l) as { path: string; sha256: string });
  if (!index.some((e) => e.path === rec.path && e.sha256 === rec.sha256)) throw new Error(`loop record not in registry: ${rec.path}`);
  const actual = createHash("sha256").update(readFileSync(join(ROOT, rec.path))).digest("hex");
  if (actual !== rec.sha256) throw new Error(`loop record hash mismatch: ${rec.path}`);
  return rec;
}

type Outcome = {
  verdict?: string; strategy?: string; record?: { path: string; sha256: string };
  auto_hypothesis?: { statement?: string } | string; H2_out_of_sample?: Record<string, unknown>;
  yield?: { yield?: number; cells?: number; theory_failures?: number };
};

function loopRows() {
  const dir = join(BASE, "loop", "outcomes");
  if (!existsSync(dir)) return [];
  return readdirSync(dir).filter((f) => f.endsWith(".json")).sort().map((f) => {
    const o = JSON.parse(readFileSync(join(dir, f), "utf-8")) as Outcome;
    const hyp = typeof o.auto_hypothesis === "string" ? o.auto_hypothesis : o.auto_hypothesis?.statement;
    return { iter: f.replace(/\D/g, ""), strategy: o.strategy ?? "sweep", verdict: o.verdict ?? "—", hyp, record: o.record ? verifiedRecord(o.record) : undefined, y: o.yield };
  });
}

export default function UsefulDepth() {
  const rows = loopRows();
  const q005 = findings.find((f) => f.id === "EXP-006-Q005");
  return (
    <>
      <PageIntro eyebrow="Research program · Graph learning" title="How deep can a graph network usefully go?">
        An exact spectral formula for linear message passing, a study of whether the spectral gap predicts the
        loss of feature variance (Q-005), and a discovery loop that proposes, pre-registers and runs its own
        experiments. Everything here is <strong>Preliminary</strong> and reviewed only internally; the manuscript
        is in review.
      </PageIntro>

      <section aria-labelledby="film" className="shell">
        <h2 id="film" className="eyebrow border-t border-rule pt-4 text-mute">Short film · 60 s</h2>
        <video className="mt-6 w-full rounded-[14px] bg-night" controls preload="none" playsInline
          poster="/video/poster.jpg" aria-label="Honest machine science, a one-minute film about how Riza works">
          <source src="/video/riza-honest-machine-science.mp4" type="video/mp4" />
        </video>
        <p className="mt-3 text-[14px] text-mute">Made from the lab&apos;s real artifacts: actual review quotes, real numbers, superseded records kept. Narration generated with ElevenLabs; music composed in code.</p>
      </section>

      <section aria-labelledby="loop" className="shell mt-24">
        <p className="eyebrow text-mute">Discovery loop</p>
        <h2 id="loop" className="headline mt-4 text-[clamp(32px,4vw,64px)]">The lab proposing its own experiments.</h2>
        <p className="mt-6 max-w-[64ch] text-[17px] leading-relaxed text-ink-2">
          Each iteration reads the registry, finds where the theory fails, writes a pre-registered proposal before
          any data exist, runs it inside the registry, judges the outcome and recurses. It may only propose status
          changes, never apply them. Auto-generated hypotheses are exploratory and not corrected for multiple comparisons.
        </p>
        <div className="mt-10 overflow-x-auto">
          <table className="tabular w-full min-w-[640px] text-left text-[15px]">
            <thead><tr>{["Iteration", "Strategy", "Hypothesis tested", "Verdict", "Registered record"].map((c) => <th key={c} scope="col" className="border-b border-ink py-2 pr-4 font-medium">{c}</th>)}</tr></thead>
            <tbody>
              <tr><td className="border-b border-rule py-3 pr-4">1</td><td className="border-b border-rule pr-4">sweep</td><td className="border-b border-rule pr-4 text-ink-2">Crashed on a seed-type bug before producing results.</td><td className="border-b border-rule pr-4">failed (recorded)</td><td className="border-b border-rule pr-4 text-mute">kept in the registry</td></tr>
              {rows.map((r) => (
                <tr key={r.iter}>
                  <td className="border-b border-rule py-3 pr-4">{r.iter}</td>
                  <td className="border-b border-rule pr-4">{r.strategy}{r.y?.yield ? ` · yield ${r.y.yield.toFixed(2)}` : ""}</td>
                  <td className="border-b border-rule pr-4 text-ink-2">{r.hyp ?? "—"}</td>
                  <td className="border-b border-rule pr-4">{r.verdict}</td>
                  <td className="border-b border-rule pr-4">{r.record ? <a className="link-under break-all" href={`${REPO_URL}/blob/main/${r.record.path}`}>{r.record.path.split("/").pop()}</a> : "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mt-4 text-[15px] text-ink-2">
          Iteration 4 chose screening by itself and found where the theory fails: on sparse, strongly homophilous
          graphs the node-exact predictor overestimates the best depth. Out of sample it now hits 14 of 18 cells,
          just under the pre-registered 80% bar, which sets the next derivation target.
        </p>
      </section>

      <section aria-labelledby="q005" className="shell mt-24">
        <div className="flex flex-wrap items-baseline justify-between gap-4 border-t border-rule pt-6">
          <h2 id="q005" className="headline text-[clamp(32px,4vw,64px)]">Q-005: does the spectral gap predict collapse?</h2>
          <StatusTag status="Preliminary" className="text-mute" />
        </div>
        {q005 && (
          <div className="mt-8 max-w-[72ch] text-[17px] leading-relaxed">
            <p className="text-[19px]">{q005.headline}</p>
            <ul className="mt-6 list-disc space-y-2 pl-5 text-ink-2">{q005.findings.map((f) => <li key={f}>{f}</li>)}</ul>
            <p className="mt-6 text-[15px] text-mute"><span className="eyebrow text-signal">Limits </span>{q005.limitations}</p>
            <Link href={`/r/${q005.id}`} className="eyebrow link-under mt-6 inline-block">Full record, results table and artifact →</Link>
          </div>
        )}
      </section>

      <section className="shell mt-16 flex flex-wrap gap-3">
        <Link href="/r/EXP-006" className="rounded-full bg-ink px-6 py-3 text-[15px] font-medium text-paper hover:bg-signal hover:text-white">EXP-006 finding</Link>
        <a href={`${REPO_URL}/blob/main/mathematical-proofs/useful-depth/THEORY.md`} className="rounded-full border border-ink px-6 py-3 text-[15px] font-medium hover:bg-ink hover:text-paper">Full theory</a>
        <a href={`${REPO_URL}/blob/main/mathematical-proofs/useful-depth/ADVERSARIAL_REVIEW.md`} className="rounded-full border border-ink px-6 py-3 text-[15px] font-medium hover:bg-ink hover:text-paper">Adversarial self-review</a>
      </section>
    </>
  );
}
