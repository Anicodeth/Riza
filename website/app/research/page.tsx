import Image from "next/image";
import Link from "next/link";
import type { Metadata } from "next";
import { PageIntro } from "@/components/page-intro";
import { StatusTag } from "@/components/status-tag";
import { PROGRAMS, problems, projects } from "@/lib/data";

export const metadata: Metadata = {
  title: "Research programs",
  description: "Riza's six research programs: recursive self-improvement, AI reliability, graph learning, reasoning, AI architectures and synthetic data, with their active investigations and open problems.",
  alternates: { canonical: "/research" },
};

export default function Research() {
  return (
    <>
      <PageIntro eyebrow="Research" title="Exploring the AI frontier.">
        Six research programs investigate fundamental questions about intelligence, learning and computation.
        Our focus is on the principles that make intelligent systems more reliable, capable and efficient.
      </PageIntro>
      <div className="shell space-y-24">
        {PROGRAMS.map((p) => {
          const active = projects.filter((x) => x.domain === p.domain);
          const open = problems.filter((x) => x.domain === p.domain);
          return (
            <section key={p.slug} id={p.slug} aria-labelledby={`${p.slug}-h`} className="scroll-mt-24 grid gap-8 border-t border-rule pt-8 md:grid-cols-12">
              <div className="md:col-span-4">
                <div data-reveal="up" className="grain relative aspect-[4/5] overflow-hidden rounded-[12px]">
                  <Image src={p.image} alt="" fill sizes="(min-width:768px) 33vw, 100vw" className="object-cover" />
                </div>
              </div>
              <div className="md:col-span-8">
                <h2 id={`${p.slug}-h`} className="headline mt-3 text-[clamp(36px,4.5vw,72px)]">{p.domain}</h2>
                <p className="mt-4 max-w-[56ch] text-[19px] leading-snug text-ink-2">{p.line}</p>
                {p.slug === "graphs" && (
                  <Link href="/research/useful-depth" className="lift group mt-6 inline-flex items-center gap-3 rounded-full bg-ink px-5 py-2.5 text-[14px] font-medium text-paper hover:bg-signal hover:text-white">
                    Useful depth in graph learning <span aria-hidden className="nudge">→</span>
                  </Link>
                )}
                <h3 className="eyebrow mt-10 text-mute">Investigations</h3>
                {active.length === 0 && (
                  <p className="mt-3 border-t border-rule pt-5 text-[15px] text-ink-2">No registered experiments yet. The open problems below are the starting protocols.</p>
                )}
                <ul data-reveal="stagger" className={active.length ? "mt-3 border-t border-rule" : "hidden"}>
                  {active.map((x) => (
                    <li key={x.id} className="border-b border-rule">
                      <Link href={`/r/${x.id}`} className="group block py-5">
                        <span className="flex flex-wrap items-baseline justify-between gap-3">
                          <span className="slide-x text-[21px] font-medium tracking-[-0.02em] group-hover:text-signal">{x.title}</span>
                          <StatusTag status={x.evidence_status} className="text-mute" />
                        </span>
                        <span className="mt-2 block max-w-[70ch] text-[15px] leading-snug text-ink-2">{x.question}</span>
                      </Link>
                    </li>
                  ))}
                </ul>
                <h3 className="eyebrow mt-10 text-mute">Open problems</h3>
                <ul className="mt-3 grid gap-x-6 sm:grid-cols-2">
                  {open.map((q) => (
                    <li key={q.id} className="border-b border-rule">
                      <Link href={`/r/${q.id}`} className="flex gap-4 py-3 text-[15px] hover:text-signal">
                        <span className="eyebrow w-12 shrink-0 pt-[3px] text-mute">{q.id}</span>{q.title}
                      </Link>
                    </li>
                  ))}
                </ul>
              </div>
            </section>
          );
        })}
      </div>
    </>
  );
}
