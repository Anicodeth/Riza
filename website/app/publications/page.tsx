import Link from "next/link";
import type { Metadata } from "next";
import { PageIntro } from "@/components/page-intro";
import { StatusTag } from "@/components/status-tag";
import { publications } from "@/lib/data";

export const metadata: Metadata = {
  title: "Publications",
  description: "Riza manuscripts that passed internal multi-agent review in rounds, published with every review, response and editorial decision.",
  alternates: { canonical: "/publications" },
};

export default function Publications() {
  return (
    <>
      <PageIntro eyebrow="Publications" title="What survived review.">
        Everything here was attacked before it was published. At least three independent reviewers, working
        separately, tried to break each manuscript, and the authors fixed or answered every major concern. Each paper
        keeps its failed predictions and its full review record. The reviewers are AI agents; this is not external
        academic peer review.
      </PageIntro>
      <div className="shell">
        {publications.length === 0 ? (
          <div className="rounded-[14px] border border-dashed border-rule p-10 md:p-16">
            <p className="headline max-w-[28ch] text-[clamp(26px,2.6vw,40px)]">The first manuscripts are in review.</p>
            <p className="mt-4 max-w-[60ch] text-[16px] leading-relaxed text-ink-2">
              Work that does not survive review is discarded from this page and kept, with its reviews, in the repository.
            </p>
          </div>
        ) : (
          <ul className="border-t border-rule">
            {publications.map((p) => (
              <li key={p.slug} className="border-b border-rule">
                <Link href={`/publications/${p.slug}`} className="group grid gap-4 py-10 md:grid-cols-12 md:gap-8">
                  <span className="eyebrow text-mute md:col-span-2">{p.type.replace("-", " ")}<span className="mt-2 block">{p.published}</span></span>
                  <span className="md:col-span-7">
                    <span className="headline block text-[clamp(26px,2.6vw,44px)] group-hover:text-signal">{p.title}</span>
                    <span className="mt-4 block max-w-[72ch] text-[16px] leading-relaxed text-ink-2">{p.abstract}</span>
                  </span>
                  <span className="space-y-2 md:col-span-3 md:text-right">
                    <StatusTag status={p.evidence_status} className="text-mute" />
                    <span className="eyebrow block text-mute">{p.rounds.length} review round{p.rounds.length === 1 ? "" : "s"} · {p.rounds.at(-1)?.reviews.length ?? 0} reviewers</span>
                  </span>
                </Link>
              </li>
            ))}
          </ul>
        )}
      </div>
    </>
  );
}
