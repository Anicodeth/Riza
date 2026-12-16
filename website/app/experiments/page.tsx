import Link from "next/link";
import type { Metadata } from "next";
import { PageIntro } from "@/components/page-intro";
import { StatusTag } from "@/components/status-tag";
import { experiments, findings } from "@/lib/data";

export const metadata: Metadata = {
  title: "Experiments",
  description: "Every registered Riza experiment: content-addressed artifacts, seeds, uncertainty, limitations and the criterion that would falsify it.",
  alternates: { canonical: "/experiments" },
};

export default function Experiments() {
  const rows = [
    ...findings.map((f) => ({ id: f.id, title: f.title, status: f.status, domain: f.domain, line: f.headline })),
    ...experiments.map((e) => ({ id: e.id, title: e.title, status: e.status, domain: e.domain, line: e.limitations })),
  ].sort((a, b) => b.id.localeCompare(a.id));
  return (
    <>
      <PageIntro eyebrow="Experiments" title="Discovery through experimentation.">
        Explore the tests that turn scientific hypotheses into evidence. Every registered run, including failures,
        records its methods, artifacts and limitations so the work can be checked and reproduced. Status indicates
        the evidence level, not a publication claim.
      </PageIntro>
      <ul className="shell border-t border-rule">
        {rows.map((r) => (
          <li key={r.id} className="border-b border-rule">
            <Link href={`/r/${r.id}`} className="group grid gap-3 py-8 md:grid-cols-12 md:gap-8">
              <span className="eyebrow text-mute md:col-span-2">{r.id}<span className="mt-2 block">{r.domain}</span></span>
              <span className="md:col-span-7">
                <span className="block text-[clamp(22px,2vw,32px)] font-medium leading-tight tracking-[-0.025em] group-hover:text-signal">{r.title}</span>
                <span className="mt-3 block max-w-[72ch] text-[15px] leading-relaxed text-ink-2">{r.line}</span>
              </span>
              <span className="md:col-span-3 md:text-right"><StatusTag status={r.status} className="text-mute" /></span>
            </Link>
          </li>
        ))}
      </ul>
    </>
  );
}
