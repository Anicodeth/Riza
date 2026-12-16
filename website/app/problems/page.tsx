import Link from "next/link";
import type { Metadata } from "next";
import { PageIntro } from "@/components/page-intro";
import { PROGRAMS, problems } from "@/lib/data";
import { REPO_URL } from "@/lib/site";

export const metadata: Metadata = {
  title: "Open problems",
  description: `${problems.length} open AI research problems, each with prior work, a required investigation, a falsification criterion and a compute estimate. Every one is a public GitHub issue.`,
  alternates: { canonical: "/problems" },
};

export default function Problems() {
  return (
    <>
      <PageIntro eyebrow="Open problems" title="The next discoveries start here.">
        Explore unresolved scientific questions that could become new research investigations. Each one is a public{" "}
        <a className="link-under text-ink" href={`${REPO_URL}/issues`}>GitHub issue</a>. Claim a problem, propose a hypothesis
        and contribute evidence that moves the investigation forward.
      </PageIntro>
      <div className="shell space-y-16">
        {PROGRAMS.map((p) => (
          <section key={p.slug} aria-labelledby={`p-${p.slug}`}>
            <h2 id={`p-${p.slug}`} className="eyebrow border-t border-rule pt-4 text-mute">{p.domain}</h2>
            <ul className="mt-2 grid gap-px md:grid-cols-2">
              {problems.filter((q) => q.domain === p.domain).map((q) => (
                <li key={q.id}>
                  <Link href={`/r/${q.id}`} className="group block border-b border-rule py-6 md:pr-8">
                    <span className="eyebrow text-mute">{q.id} · {q.priority} priority</span>
                    <span className="mt-2 block text-[22px] font-medium leading-tight tracking-[-0.02em] group-hover:text-signal">{q.title}</span>
                    <span className="mt-2 block text-[15px] leading-snug text-ink-2">{q.question}</span>
                  </Link>
                </li>
              ))}
            </ul>
          </section>
        ))}
      </div>
    </>
  );
}
