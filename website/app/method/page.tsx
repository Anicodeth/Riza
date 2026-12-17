import type { Metadata } from "next";
import { Field, PageIntro } from "@/components/page-intro";
import { DiscoveryLoop } from "@/components/discovery-loop";
import { EVIDENCE_LADDER } from "@/lib/data";
import { REPO_URL } from "@/lib/site";

export const metadata: Metadata = {
  title: "Method",
  description: "How Riza connects literature discovery, hypothesis design, reproducible experiments, evaluation and publication into an open research cycle.",
  alternates: { canonical: "/method" },
};

export default function Method() {
  return (
    <>
      <PageIntro eyebrow="Method" title="The discovery process.">
        Riza aims to automate the scientific cycle, from identifying unanswered questions to designing experiments,
        evaluating results and determining what to investigate next. The research record and CI enforce key checks
        so discoveries remain open to scrutiny. The full rules are in the{" "}
        <a className="link-under text-ink" href={`${REPO_URL}/blob/main/RESEARCH_CHARTER.md`}>research charter</a>.
      </PageIntro>
      <div className="shell">
        <DiscoveryLoop tone="paper" className="mx-auto mb-16 w-full max-w-[520px]" />
        <Field label="1 · Discovery">AI agents examine foundational and recent work to identify knowledge gaps, limitations and disagreements that could lead to a new scientific question.</Field>
        <Field label="2 · Hypothesis design">Each investigation states its research question, prior work, method and a falsification criterion before any experiment runs.</Field>
        <Field label="3 · Registered runs">Experiments run inside an append-only registry. Each run file is content-addressed by its sha256, records seeds, configuration, environment and git state, and is kept even when the run fails. CI re-hashes every artifact on every change.</Field>
        <Field label="4 · Verified sources">Every catalog entry is checked against the original publication page. Preprints stay preprints until a venue confirms otherwise.</Field>
        <Field label="5 · Review in rounds">Manuscripts go to at least three independent AI expert reviewers with distinct expertise, who state what they checked. Authors fix or rebut every major concern. A paper is published only when no final-round reviewer recommends rejection or major revision; otherwise it is revised or discarded. Discarded work stays in the repository with its reviews.</Field>
        <Field label="6 · Evidence labels">Internal AI review is never called peer review. Agreement between agents is never called replication.</Field>
        <Field label="7 · Corrections">Records are never silently edited. Corrections and retractions are listed publicly and shown on the affected record.</Field>
        <Field label="8 · Advance">Results, including failures and unresolved questions, inform the next investigation. The goal is a repeating research cycle, not a collection of isolated reports.</Field>
        <section aria-labelledby="ladder-h" className="mt-16 border-t border-rule pt-8">
          <h2 id="ladder-h" className="headline text-[clamp(32px,4vw,64px)]">The evidence ladder</h2>
          <ol data-reveal="up" className="mt-8 grid gap-px overflow-hidden rounded-[14px] border border-rule bg-rule sm:grid-cols-2 lg:grid-cols-4">
            {EVIDENCE_LADDER.map((e, i) => (
              <li key={e.level} className="bg-paper p-6">
                <span className="eyebrow text-mute">{String(i + 1).padStart(2, "0")}</span>
                <p className="mt-4 text-[20px] font-semibold tracking-[-0.02em]">{e.level}</p>
                <p className="mt-2 text-[15px] leading-snug text-ink-2">{e.meaning}</p>
              </li>
            ))}
          </ol>
        </section>
      </div>
    </>
  );
}
