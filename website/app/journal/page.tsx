import type { Metadata } from "next";
import { PageIntro } from "@/components/page-intro";
import { journal } from "@/lib/data";

export const metadata: Metadata = {
  title: "Research journal",
  description: "Riza's dated research journal: what each research cycle ran, what it found, its limits and the next steps.",
  alternates: { canonical: "/journal" },
};

export default function Journal() {
  return (
    <>
      <PageIntro eyebrow="Research journal" title="The discovery loop in motion.">
        Follow the research as it develops: what each cycle investigated, what the experiments revealed, what remains
        uncertain and which question comes next.
      </PageIntro>
      <ol className="shell border-t border-rule">
        {journal.map((j) => (
          <li key={j.date} className="grid gap-4 border-b border-rule py-10 md:grid-cols-12 md:gap-8">
            <time dateTime={j.date} className="eyebrow text-mute md:col-span-2">{j.date}</time>
            <div className="md:col-span-7">
              <h2 className="text-[clamp(22px,2vw,32px)] font-medium tracking-[-0.025em]">{j.title}</h2>
              <p className="mt-3 text-[16px] leading-relaxed">{j.summary}</p>
              <p className="mt-3 text-[15px] leading-relaxed text-ink-2"><span className="eyebrow text-signal">Limits </span>{j.limitations}</p>
            </div>
            <div className="md:col-span-3">
              <p className="eyebrow text-mute">Next</p>
              <ul className="mt-2 list-disc space-y-1 pl-4 text-[14px] text-ink-2">{j.next_steps.map((s) => <li key={s}>{s}</li>)}</ul>
            </div>
          </li>
        ))}
      </ol>
    </>
  );
}
