import Image from "next/image";
import Link from "next/link";
import type { Metadata } from "next";
import { HeroMount } from "@/components/hero-mount";
import { Reveal } from "@/components/reveal";
import { StatusTag } from "@/components/status-tag";
import {
  EVIDENCE_LADDER, PROGRAMS, experiments, findings, paperById, papers, problems, projects, publications, tensions,
} from "@/lib/data";
import { DESCRIPTION, REPO_URL, TAGLINE } from "@/lib/site";

export const metadata: Metadata = {
  title: { absolute: `Riza · ${TAGLINE} An open lab for AI science` },
  description: DESCRIPTION,
  alternates: { canonical: "/" },
  openGraph: { url: "/", title: `Riza · ${TAGLINE}`, description: DESCRIPTION },
};

const featured = problems.find((p) => p.priority === "High") ?? problems[0];

function Cross({ className = "" }: { className?: string }) {
  return <span aria-hidden className={`pointer-events-none absolute text-[22px] font-light leading-none opacity-60 ${className}`}>+</span>;
}

export default function Home() {
  const records = [...findings, ...experiments];
  const statusCount = (level: string) =>
    [...records.map((r) => r.status), ...projects.map((p) => p.evidence_status)].filter((s) => s === level).length;
  const stats = [
    { value: papers.length, label: "Verified papers in the catalog", href: "/papers" },
    { value: records.length, label: "Registered experiments", href: "/experiments" },
    { value: problems.length, label: "Open problems, each a public issue", href: "/problems" },
    { value: tensions.length, label: "Contradictions mapped in the literature", href: "/papers#tensions" },
  ];

  return (
    <>
      {/* Hero: noise resolves into a face as evidence accumulates */}
      <section id="hero" aria-labelledby="hero-title" className="px-2 pb-2 md:px-3 md:pb-3">
        <div className="grain relative h-[calc(100svh-4rem)] min-h-[640px] overflow-hidden rounded-[18px] bg-night text-on-night">
          <HeroMount triggerId="hero" />
          <div className="pointer-events-none absolute inset-x-0 bottom-0 z-[2] h-2/5 bg-gradient-to-t from-night via-night/60 to-transparent" />
          <div className="pointer-events-none relative z-10 flex h-full flex-col justify-between p-5 [text-shadow:0_1px_24px_rgb(10_11_13/0.85)] md:p-10">
            <div className="flex items-start justify-between gap-8">
              <p className="eyebrow text-on-night-mute">Open research lab · Est. 2026</p>
              <ul className="pointer-events-auto hidden space-y-[6px] text-right text-[clamp(15px,1.15vw,19px)] font-medium md:block">
                {PROGRAMS.map((p) => (
                  <li key={p.slug}><Link href={`/research#${p.slug}`} className="link-under">{p.domain}</Link></li>
                ))}
              </ul>
            </div>

            <div className="relative">
              <h1 id="hero-title">
                <span className="display block text-[clamp(112px,25vw,440px)] text-on-night">riza</span>
                <span className="mt-3 block text-[clamp(22px,2.5vw,40px)] font-medium tracking-[-0.03em] md:mt-5">{TAGLINE}</span>
              </h1>
              <Cross className="-bottom-16 left-0 hidden md:block" />
              <Cross className="-bottom-16 left-1/4 hidden md:block" />
              <Cross className="-bottom-16 left-1/2 hidden md:block" />
              <Cross className="-bottom-16 left-3/4 hidden md:block" />
            </div>

            <div className="flex flex-col items-start justify-between gap-6 md:flex-row md:items-end">
              <p className="max-w-[34ch] text-[clamp(17px,1.35vw,22px)] leading-[1.3] text-on-night/90">
                An open laboratory for AI science. Every claim carries its evidence: registered experiments, verified
                sources, reviewed manuscripts, and the failures too.
              </p>
              <Link href={`/r/${featured.id}`}
                className="group pointer-events-auto flex w-full max-w-[420px] items-stretch gap-1 rounded-[14px] bg-on-night p-1 text-night transition hover:-translate-y-0.5 md:w-auto">
                <span className="relative block w-24 shrink-0 overflow-hidden rounded-[10px] bg-night">
                  <Image src="/images/program-graphs.jpg" alt="" fill sizes="96px" className="object-cover" />
                </span>
                <span className="flex flex-1 flex-col justify-between rounded-[10px] bg-white px-4 py-3">
                  <span className="eyebrow text-[#63686e]">Open problem · {featured.id}</span>
                  <span className="mt-1 text-[19px] font-semibold leading-tight tracking-[-0.02em]">{featured.title}</span>
                  <span className="mt-3 inline-flex w-fit items-center gap-3 rounded-full bg-night px-3 py-1.5 text-[12px] font-medium text-on-night">
                    Take it on <span className="h-1.5 w-1.5 rounded-full bg-signal transition group-hover:scale-150" />
                  </span>
                </span>
              </Link>
            </div>
          </div>
        </div>
      </section>

      {/* Numbers */}
      <section aria-label="The lab in numbers" className="shell">
        <div className="grid grid-cols-2 border-b border-rule md:grid-cols-4">
          {stats.map((s, i) => (
            <Link key={s.label} href={s.href}
              className={`group flex min-h-[180px] flex-col justify-between py-6 pr-4 md:min-h-[240px] ${i ? "md:border-l md:border-rule md:pl-6" : ""} ${i % 2 ? "border-l border-rule pl-4" : ""} ${i > 1 ? "border-t border-rule md:border-t-0" : ""}`}>
              <span className="eyebrow text-mute">{s.label}</span>
              <span className="display tabular text-[clamp(72px,9vw,150px)] font-light transition group-hover:text-signal">{s.value}</span>
            </Link>
          ))}
        </div>
      </section>

      {/* Manifesto */}
      <section aria-labelledby="why" className="shell grid gap-10 py-24 md:grid-cols-12 md:py-36">
        <h2 id="why" className="eyebrow text-mute md:col-span-3">01 · Why Riza exists</h2>
        <div className="md:col-span-9">
          <Reveal as="p" className="headline text-[clamp(32px,4.6vw,76px)]">
            AI moves faster than anyone can check it. Riza is a lab built to check: we reproduce what others report,
            state what would prove us wrong, and publish the result either way.
          </Reveal>
          <div className="mt-16 grid gap-10 border-t border-rule pt-10 md:grid-cols-3">
            {[
              ["Falsifiable first", "Every investigation starts with the observation that would refute it, written down before the run."],
              ["Evidence you can rerun", "Each experiment is content-addressed, seeded and registered, with its failed runs kept beside it."],
              ["Review in the open", "Manuscripts face independent expert reviewers in rounds. Their reviews are published with the paper."],
            ].map(([t, d]) => (
              <div key={t}>
                <h3 className="text-[22px] font-semibold tracking-[-0.02em]">{t}</h3>
                <p className="mt-3 text-[16px] leading-relaxed text-ink-2">{d}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Research programs */}
      <section aria-labelledby="programs" className="shell">
        <div className="flex items-end justify-between gap-6 border-t border-rule pt-6">
          <div>
            <p className="eyebrow text-mute">02 · Research programs</p>
            <h2 id="programs" className="headline mt-4 text-[clamp(40px,6vw,104px)]">Five questions we refuse to assume.</h2>
          </div>
          <Link href="/research" className="eyebrow link-under hidden shrink-0 md:inline">All programs →</Link>
        </div>
        <div className="mt-10 grid gap-x-4 gap-y-12 sm:grid-cols-2 lg:grid-cols-5">
          {PROGRAMS.map((p, i) => {
            const open = problems.filter((q) => q.domain === p.domain).length;
            const cited = papers.filter((q) => q.domain === p.domain).length;
            return (
              <Link key={p.slug} href={`/research#${p.slug}`} className="group block">
                <div className="grain relative aspect-[4/5] overflow-hidden rounded-[10px] bg-paper-2">
                  <Image src={p.image} alt="" fill sizes="(min-width:1024px) 20vw, (min-width:640px) 50vw, 100vw"
                    className="object-cover transition duration-[1.2s] ease-[cubic-bezier(.2,.7,.2,1)] group-hover:scale-[1.045]" />
                  <span className="eyebrow absolute left-3 top-3 z-10 rounded-full bg-[#efeff2]/90 px-2 py-1 text-[#0e1012]">0{i + 1}</span>
                </div>
                <h3 className="mt-4 text-[22px] font-semibold tracking-[-0.025em]">{p.domain}</h3>
                <p className="mt-2 text-[15px] leading-snug text-ink-2">{p.line}</p>
                <p className="eyebrow mt-4 text-mute">{open} open problems · {cited} papers</p>
              </Link>
            );
          })}
        </div>
      </section>

      {/* Evidence ladder */}
      <section aria-labelledby="ladder" className="mt-28 bg-night py-20 text-on-night md:mt-40 md:py-28">
        <div className="shell">
          <p className="eyebrow text-on-night-mute">03 · The evidence ladder</p>
          <h2 id="ladder" className="headline mt-4 max-w-[18ch] text-[clamp(40px,6vw,104px)]">A claim earns its words.</h2>
          <p className="mt-6 max-w-[56ch] text-[18px] leading-relaxed text-on-night-mute">
            Seven levels, enforced in code. A run cannot be called replicated without an independent replication record,
            and internal AI review never counts as peer review.
          </p>
          <ol className="mt-14 grid border-t border-night-rule md:grid-cols-7">
            {EVIDENCE_LADDER.map((e, i) => {
              const n = statusCount(e.level);
              return (
                <li key={e.level} className={`py-6 md:px-4 ${i ? "border-t border-night-rule md:border-l md:border-t-0" : "md:pl-0"}`}>
                  <span className="eyebrow text-on-night-mute">{String(i + 1).padStart(2, "0")}</span>
                  <p className="mt-6 text-[19px] font-semibold leading-tight tracking-[-0.02em]">{e.level}</p>
                  <p className="mt-3 text-[14px] leading-snug text-on-night-mute">{e.meaning}</p>
                  <p className={`eyebrow mt-6 ${n ? "text-signal" : "text-on-night-mute opacity-60"}`}>{n} record{n === 1 ? "" : "s"}</p>
                </li>
              );
            })}
          </ol>
        </div>
      </section>

      {/* Latest results */}
      <section aria-labelledby="results" className="shell py-24 md:py-36">
        <div className="grid gap-8 md:grid-cols-12">
          <div className="md:col-span-4">
            <p className="eyebrow text-mute">04 · Latest results</p>
            <h2 id="results" className="headline mt-4 text-[clamp(36px,4.2vw,68px)]">What the evidence says so far.</h2>
            <Link href="/experiments" className="eyebrow link-under mt-8 inline-block">Every experiment →</Link>
          </div>
          <ul className="border-t border-rule md:col-span-8">
            {records.slice(0, 6).map((r) => (
              <li key={r.id} className="border-b border-rule">
                <Link href={`/r/${r.id}`} className="group grid gap-2 py-6 md:grid-cols-[96px_1fr_auto] md:items-baseline md:gap-6">
                  <span className="eyebrow text-mute">{r.id}</span>
                  <span>
                    <span className="block text-[clamp(20px,1.8vw,28px)] font-medium leading-tight tracking-[-0.025em] transition group-hover:text-signal">{r.title}</span>
                    {"headline" in r && <span className="mt-2 block max-w-[70ch] text-[15px] leading-snug text-ink-2">{r.headline}</span>}
                  </span>
                  <StatusTag status={r.status} className="text-mute" />
                </Link>
              </li>
            ))}
          </ul>
        </div>
      </section>

      {/* Review process */}
      <section aria-labelledby="review" className="shell">
        <div className="grid gap-10 border-t border-rule pt-6 md:grid-cols-12">
          <div className="md:col-span-5">
            <p className="eyebrow text-mute">05 · How a result becomes a publication</p>
            <h2 id="review" className="headline mt-4 text-[clamp(36px,4.2vw,68px)]">Reviewed in rounds. Published, or discarded.</h2>
            <p className="mt-6 max-w-[48ch] text-[17px] leading-relaxed text-ink-2">
              {publications.length
                ? `${publications.length} manuscript${publications.length === 1 ? " has" : "s have"} passed review. Each is published with every review and response.`
                : "The first manuscripts are in review now. Nothing appears here until it has passed."}{" "}
              Reviews are run by independent AI expert agents and labelled as such; they are not external peer review.
            </p>
            <Link href="/publications" className="eyebrow link-under mt-8 inline-block">Publications →</Link>
          </div>
          <ol className="md:col-span-7">
            {[
              ["Manuscript", "A report built only from registered artifacts, with its claims, limits and evidence level stated."],
              ["Three or more independent reviewers", "A domain expert, a methods and statistics reviewer, and an adversarial replicator review separately and rerun the code."],
              ["Response and revision", "Authors answer every major concern with a fix or an explicit rebuttal. Up to three rounds."],
              ["Editorial decision", "Publish only when no reviewer recommends rejection or major revision. Otherwise revise or discard."],
              ["Open record", "Published work ships with its full review history. Discarded work stays in the repository, never on this page."],
            ].map(([t, d], i) => (
              <li key={t} className="grid grid-cols-[56px_1fr] gap-4 border-b border-rule py-6 first:border-t">
                <span className="display tabular text-[40px] font-light text-mute">{i + 1}</span>
                <span>
                  <span className="block text-[20px] font-semibold tracking-[-0.02em]">{t}</span>
                  <span className="mt-2 block text-[15px] leading-relaxed text-ink-2">{d}</span>
                </span>
              </li>
            ))}
          </ol>
        </div>
      </section>

      {/* Where the literature disagrees */}
      {tensions.length > 0 && (
        <section aria-labelledby="tensions" className="shell py-24 md:py-36">
          <p className="eyebrow text-mute">06 · Where the literature disagrees</p>
          <h2 id="tensions" className="headline mt-4 max-w-[20ch] text-[clamp(36px,4.2vw,68px)]">Contradictions are where the work is.</h2>
          <div className="mt-12 grid gap-px overflow-hidden rounded-[14px] border border-rule bg-rule md:grid-cols-2">
            {tensions.slice(0, 4).map((t) => {
              const a = paperById.get(t.source), b = paperById.get(t.target);
              return (
                <article key={t.source + t.target} className="flex flex-col justify-between gap-8 bg-paper p-6 md:p-8">
                  <p className="text-[16px] leading-relaxed text-ink-2">{t.note.replace(/^TENSION:\s*/, "")}</p>
                  <p className="eyebrow text-mute">
                    {a ? `${a.authors.split(",")[0]} ${a.year}` : t.source} <span className="text-signal">×</span> {b ? `${b.authors.split(",")[0]} ${b.year}` : t.target}
                  </p>
                </article>
              );
            })}
          </div>
        </section>
      )}

      {/* Principle */}
      <section aria-label="Principle" className="px-2 md:px-3">
        <figure className="grain relative h-[78svh] min-h-[520px] overflow-hidden rounded-[18px] bg-night text-on-night">
          <Image src="/images/collective.jpg" alt="Four researchers around a table covered in printed papers, one pointing at a passage."
            fill sizes="100vw" className="object-cover opacity-80" />
          <div className="absolute inset-0 z-[2] bg-gradient-to-t from-night/90 via-night/20 to-transparent" />
          <blockquote className="absolute inset-x-0 bottom-0 z-10 p-6 md:p-12">
            <p className="headline max-w-[22ch] text-[clamp(34px,5vw,84px)]">AI agent agreement never constitutes replication or peer review.</p>
            <footer className="eyebrow mt-6 text-on-night-mute">From the lab&apos;s evidence rules</footer>
          </blockquote>
        </figure>
      </section>

      {/* Contribute */}
      <section aria-labelledby="join" className="shell grid gap-10 py-24 md:grid-cols-12 md:py-36">
        <div className="md:col-span-6">
          <p className="eyebrow text-mute">07 · Join the work</p>
          <h2 id="join" className="headline mt-4 text-[clamp(40px,6vw,104px)]">Take a problem. Prove us wrong.</h2>
          <p className="mt-6 max-w-[50ch] text-[18px] leading-relaxed text-ink-2">
            Researchers, students, engineers, mathematicians and other AI systems are all welcome. Every open problem
            is a GitHub issue with its background, falsification criterion and compute estimate.
          </p>
          <div className="mt-10 flex flex-wrap gap-3">
            <Link href="/problems" className="rounded-full bg-ink px-6 py-3 text-[15px] font-medium text-paper transition hover:bg-signal hover:text-white">Browse open problems</Link>
            <a href={REPO_URL} className="rounded-full border border-ink px-6 py-3 text-[15px] font-medium transition hover:bg-ink hover:text-paper">Read the code</a>
          </div>
        </div>
        <div className="grain relative aspect-[16/10] overflow-hidden rounded-[14px] md:col-span-6">
          <Image src="/images/contribute.jpg" alt="Several hands annotating the same printed manuscript with pencils." fill
            sizes="(min-width:768px) 50vw, 100vw" className="object-cover" />
        </div>
      </section>
    </>
  );
}
