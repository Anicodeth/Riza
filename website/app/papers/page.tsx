import type { Metadata } from "next";
import { PageIntro } from "@/components/page-intro";
import { PaperTable } from "@/components/paper-table";
import { paperById, papers, tensions } from "@/lib/data";

export const metadata: Metadata = {
  title: "Literature",
  description: `A verified catalog of ${papers.length} foundational AI papers, each with its contribution, a concrete limitation and links to the original, plus the contradictions between them.`,
  alternates: { canonical: "/papers" },
};

export default function Papers() {
  const statuses = [...new Set(papers.map((p) => p.status))];
  return (
    <>
      <PageIntro eyebrow="Literature" title="What we build on.">
        New work starts from what is already known, so we check that first. These {papers.length} papers each have their
        title, authors, venue and status checked against the original. Each entry says what the paper contributed and
        names one limitation worth testing.
        <span className="eyebrow mt-4 block text-mute">{statuses.map((s) => `${papers.filter((p) => p.status === s).length} ${s}`).join(" · ")}</span>
      </PageIntro>
      <div className="shell">
        <PaperTable papers={papers} />
        {tensions.length > 0 && (
          <section id="tensions" aria-labelledby="tensions-h" className="mt-28 scroll-mt-24 border-t border-rule pt-8">
            <h2 id="tensions-h" className="headline text-[clamp(36px,4.5vw,72px)]">Where papers disagree</h2>
            <p className="mt-4 max-w-[60ch] text-[17px] text-ink-2">Tensions recorded in the lab&apos;s knowledge graph. Each is a candidate investigation, not a verdict.</p>
            <ul className="mt-10 grid gap-px overflow-hidden rounded-[14px] border border-rule bg-rule md:grid-cols-2">
              {tensions.map((t) => {
                const a = paperById.get(t.source), b = paperById.get(t.target);
                return (
                  <li key={t.source + t.target} className="bg-paper p-6">
                    <p className="eyebrow text-mute">
                      {a ? <a className="link-under" href={a.url}>{a.authors.split(",")[0]} {a.year}</a> : t.source}
                      <span className="mx-2 text-signal">×</span>
                      {b ? <a className="link-under" href={b.url}>{b.authors.split(",")[0]} {b.year}</a> : t.target}
                    </p>
                    <p className="mt-4 text-[15px] leading-relaxed text-ink-2">{t.note.replace(/^TENSION:\s*/, "")}</p>
                  </li>
                );
              })}
            </ul>
          </section>
        )}
      </div>
    </>
  );
}
