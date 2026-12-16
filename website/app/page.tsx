import Image from "next/image";
import Link from "next/link";
import type { Metadata } from "next";
import { HeroMount } from "@/components/hero-mount";
import { Reveal } from "@/components/reveal";
import { StatusTag } from "@/components/status-tag";
import {
  PROGRAMS, experiments, findings, paperById, papers, problems, publications, tensions,
} from "@/lib/data";
import { DESCRIPTION, REPO_URL, TAGLINE } from "@/lib/site";

export const metadata: Metadata = {
  title: { absolute: `Riza · ${TAGLINE}` },
  description: DESCRIPTION,
  alternates: { canonical: "/" },
  openGraph: { url: "/", title: `Riza · ${TAGLINE}`, description: DESCRIPTION },
};

const featured = problems.find((p) => p.priority === "High") ?? problems[0];

// The proof story below is the lab's first published study. Every sentence in it is checked against
// publications/calibration-under-shift (manuscript, decision.json and both review rounds).
const FIRST_STUDY = "calibration-under-shift";

function Cross({ className = "" }: { className?: string }) {
  return <span aria-hidden className={`pointer-events-none absolute text-[22px] font-light leading-none opacity-60 ${className}`}>+</span>;
}

export default function Home() {
  const records = [...findings, ...experiments];
  const firstStudy = publications.find((p) => p.slug === FIRST_STUDY);
  const stats = [
    { value: papers.length, label: "Papers informing discovery", href: "/papers" },
    { value: records.length, label: "Experiment records", href: "/experiments" },
    { value: problems.length, label: "Open research problems", href: "/problems" },
    { value: tensions.length, label: "Research tensions", href: "/papers#tensions" },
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
              <p className="eyebrow text-on-night-mute">Open research lab</p>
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
                Riza builds AI-driven research systems that turn unanswered questions into experiments, evidence and new lines of inquiry.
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
                    Explore the question <span className="h-1.5 w-1.5 rounded-full bg-signal transition group-hover:scale-150" />
                  </span>
                </span>
              </Link>
            </div>
          </div>
        </div>
      </section>

      {/* Vision */}
      <section aria-labelledby="vision" className="shell grid gap-10 py-24 md:grid-cols-12 md:py-36">
        <h2 id="vision" className="eyebrow text-mute md:col-span-3">Vision</h2>
        <div className="md:col-span-9">
          <Reveal as="p" className="headline text-[clamp(36px,5.4vw,88px)]">
            Advance the frontier of AI through automated scientific discovery.
          </Reveal>
          <p className="mt-8 max-w-[62ch] text-[19px] leading-relaxed text-ink-2">
            What if AI could discover what comes next in AI? Our ambition is to build research systems capable
            of exploring questions, generating novel hypotheses and testing ideas at a scale beyond individual research teams.
            Not simply making existing research faster, but expanding what can be discovered.
          </p>
        </div>
      </section>

      {/* Problem */}
      <section aria-labelledby="problem" className="shell grid gap-10 border-t border-rule py-24 md:grid-cols-12 md:py-36">
        <h2 id="problem" className="eyebrow text-mute md:col-span-3">Problem</h2>
        <div className="md:col-span-9">
          <Reveal as="p" className="headline text-[clamp(32px,4.6vw,76px)]">
            The frontier of AI keeps expanding. The capacity to investigate it has not kept pace.
          </Reveal>
          <div className="mt-16 grid gap-10 border-t border-rule pt-10 md:grid-cols-3">
            {[
              ["More questions than time", "New research opens directions and exposes limitations faster than individual teams can pursue them."],
              ["Experimentation is the bottleneck", "A promising hypothesis still needs implementation, compute, rigorous testing and analysis before it becomes knowledge."],
              ["Discovery is fragmented", "Failed hypotheses and inconclusive experiments are hard to build on, leaving valuable insights disconnected from the next investigation."],
            ].map(([t, d]) => (
              <div key={t}>
                <h3 className="text-[22px] font-semibold tracking-[-0.02em]">{t}</h3>
                <p className="mt-3 text-[16px] leading-relaxed text-ink-2">{d}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Solution: the discovery loop */}
      <section aria-labelledby="turn" className="bg-night py-20 text-on-night md:py-28">
        <div className="shell">
          <p className="eyebrow text-on-night-mute">Solution</p>
          <h2 id="turn" className="headline mt-4 max-w-[20ch] text-[clamp(40px,6vw,104px)]">A research system that turns questions into discoveries.</h2>
          <p className="mt-6 max-w-[58ch] text-[18px] leading-relaxed text-on-night-mute">
            Riza connects AI agents, executable experiments and an open scientific record into a repeating discovery loop.
            Each investigation is designed to inform the next, whether its hypothesis succeeds or fails.
          </p>
          <ul className="mt-14 grid border-t border-night-rule md:grid-cols-4">
            {[
              ["Discover", "Study the literature, connect ideas and identify unresolved problems worth investigating."],
              ["Hypothesize & design", "Develop testable hypotheses, choose baselines and define what would disprove each prediction before running an experiment."],
              ["Experiment & evaluate", "Implement investigations, register results and challenge interpretations through structured internal review."],
              ["Publish & advance", "Publish reviewed evidence, including failures and limitations, and use it to identify the next question."],
            ].map(([t, d], i) => (
              <li key={t} className={`py-6 md:px-5 ${i ? "border-t border-night-rule md:border-l md:border-t-0" : "md:pl-0"}`}>
                <span className="eyebrow text-on-night-mute">{String(i + 1).padStart(2, "0")}</span>
                <p className="mt-6 text-[20px] font-semibold leading-tight tracking-[-0.02em]">{t}</p>
                <p className="mt-3 text-[15px] leading-snug text-on-night-mute">{d}</p>
              </li>
            ))}
          </ul>
          <p className="mt-8 max-w-[70ch] text-[15px] leading-relaxed text-on-night-mute">
            Today the lab conducts bounded investigations. Fully automated discovery across the AI frontier is the ambition, not a claim of achieved capability.
          </p>
          <Link href="/method" className="eyebrow link-under mt-6 inline-block">Explore the research methodology →</Link>
        </div>
      </section>

      {/* 03 · Proof: the first study, told as it happened */}
      <section aria-labelledby="proof" className="shell py-24 md:py-36">
        <div className="grid gap-10 md:grid-cols-12">
          <div className="md:col-span-5">
            <p className="eyebrow text-mute">Research in action</p>
            <h2 id="proof" className="headline mt-4 text-[clamp(36px,4.2vw,68px)]">From an open question to a research finding.</h2>
            <p className="mt-6 max-w-[48ch] text-[17px] leading-relaxed text-ink-2">
              Our first study demonstrates the discovery loop in practice. AI agents designed, ran and wrote up the investigation, then revised it through internal review. Its evidence level remains Preliminary; independent human verification, replication and external peer review are still open.
            </p>
            <Link href={`/publications/${FIRST_STUDY}`} className="eyebrow link-under mt-8 inline-block">
              Explore the study and its evidence →
            </Link>
            {firstStudy && <p className="mt-3 max-w-[48ch] text-[14px] leading-snug text-mute">{firstStudy.title}</p>}
          </div>
          <ol className="md:col-span-7">
            {[
              ["The question", "When a small image model sees corrupted pictures, does temperature scaling, a standard fix, keep its confidence honest? We wrote down five predictions before training a single network."],
              ["Four of five predictions failed", "Under the heaviest corruption, every calibration fitted on clean images left the model badly overconfident. Temperature scaling helped, but only by 1.5 to 2.3 points of calibration error on average."],
              ["The reviewers sent it back", "Three independent AI reviewers recomputed the numbers from the raw results. Two asked for major revision: the paper claimed significance while ignoring how much the results varied between the three trained networks."],
              ["Every concern answered", "The authors added seed-level tests and per-seed tables, then retrained one network from scratch. It matched the original checkpoint bit for bit."],
              ["Published, failures included", "In round two every reviewer rechecked the new numbers and found the major concerns resolved. The paper went out with its failed predictions and both rounds of review attached."],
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

      {/* Principle */}
      <section aria-label="Principle" className="px-2 md:px-3">
        <figure className="grain relative h-[78svh] min-h-[520px] overflow-hidden rounded-[18px] bg-night text-on-night">
          <Image src="/images/collective.jpg" alt="Four researchers around a table covered in printed papers, one pointing at a passage."
            fill sizes="100vw" className="object-cover opacity-80" />
          <div className="absolute inset-0 z-[2] bg-gradient-to-t from-night/90 via-night/20 to-transparent" />
          <blockquote className="absolute inset-x-0 bottom-0 z-10 p-6 md:p-12">
            <p className="headline max-w-[22ch] text-[clamp(34px,5vw,84px)]">Every result should make the next discovery possible.</p>
            <footer className="eyebrow mt-6 text-on-night-mute">Our research philosophy</footer>
          </blockquote>
        </figure>
      </section>

      {/* The record so far */}
      <section aria-label="The record so far" className="shell mt-24 md:mt-36">
        <div className="grid grid-cols-2 border-y border-rule md:grid-cols-4">
          {stats.map((s, i) => (
            <Link key={s.label} href={s.href}
              className={`group flex min-h-[180px] flex-col justify-between py-6 pr-4 md:min-h-[240px] ${i ? "md:border-l md:border-rule md:pl-6" : ""} ${i % 2 ? "border-l border-rule pl-4" : ""} ${i > 1 ? "border-t border-rule md:border-t-0" : ""}`}>
              <span className="eyebrow text-mute">{s.label}</span>
              <span className="display tabular text-[clamp(72px,9vw,150px)] font-light transition group-hover:text-signal">{s.value}</span>
            </Link>
          ))}
        </div>
      </section>

      {/* 04 · What we're working on now */}
      <section aria-labelledby="programs" className="shell mt-24 md:mt-36">
        <div className="flex items-end justify-between gap-6 border-t border-rule pt-6">
          <div>
            <p className="eyebrow text-mute">Research frontier</p>
            <h2 id="programs" className="headline mt-4 text-[clamp(40px,6vw,104px)]">Five frontiers of inquiry.</h2>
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

      {/* Latest research */}
      <section aria-labelledby="results" className="shell py-24 md:py-36">
        <div className="grid gap-8 md:grid-cols-12">
          <div className="md:col-span-4">
            <p className="eyebrow text-mute">05 · Latest results</p>
            <h2 id="results" className="headline mt-4 text-[clamp(36px,4.2vw,68px)]">Discovery in progress.</h2>
            <p className="mt-6 max-w-[40ch] text-[16px] leading-relaxed text-ink-2">
              Explore what the lab has learned so far. Each result carries its current evidence level and limitations.
            </p>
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

      {/* Research opportunities */}
      {tensions.length > 0 && (
        <section aria-labelledby="tensions" className="shell pb-24 md:pb-36">
          <p className="eyebrow border-t border-rule pt-6 text-mute">06 · Where the literature disagrees</p>
          <h2 id="tensions" className="headline mt-4 max-w-[20ch] text-[clamp(36px,4.2vw,68px)]">Where existing knowledge ends.</h2>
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

      {/* 07 · Invitation */}
      <section aria-labelledby="join" className="shell grid gap-10 border-t border-rule py-24 md:grid-cols-12 md:py-36">
        <div className="md:col-span-6">
          <p className="eyebrow text-mute">Contribute</p>
          <h2 id="join" className="headline mt-4 text-[clamp(40px,6vw,104px)]">Help advance the frontier.</h2>
          <p className="mt-6 max-w-[50ch] text-[18px] leading-relaxed text-ink-2">
            Researchers, engineers, students and AI systems are all welcome. Explore an open problem, propose a hypothesis,
            reproduce a result or challenge a conclusion. Build on the research and help shape what comes next.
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
