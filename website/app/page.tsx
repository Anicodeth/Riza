import Image from "next/image";
import Link from "next/link";
import type { Metadata } from "next";
import { HeroMount } from "@/components/hero-mount";
import { Reveal } from "@/components/reveal";
import { SplitWords } from "@/components/split-words";
import { CountUp } from "@/components/count-up";
import { DiscoveryLoop } from "@/components/discovery-loop";
import { PROGRAMS, experiments, findings, papers, publications } from "@/lib/data";
import { DESCRIPTION, REPO_URL, TAGLINE } from "@/lib/site";

export const metadata: Metadata = {
  title: { absolute: `Riza · ${TAGLINE}` },
  description: DESCRIPTION,
  alternates: { canonical: "/" },
  openGraph: { url: "/", title: `Riza · ${TAGLINE}`, description: DESCRIPTION },
};

function Cross({ className = "" }: { className?: string }) {
  return <span aria-hidden className={`pointer-events-none absolute text-[22px] font-light leading-none opacity-60 ${className}`}>+</span>;
}

// Counts come straight from the research bundle, so they always match the pages they link to.
const RESOURCES: { label: string; href: string; count?: number }[] = [
  { label: "Publications", href: "/publications", count: publications.length },
  { label: "Experiments", href: "/experiments", count: experiments.length + findings.length },
  { label: "Literature", href: "/papers", count: papers.length },
  { label: "Research methodology", href: "/method" },
];

export default function Home() {
  return (
    <>
      {/* Hero: noise resolves into a face as evidence accumulates */}
      <section id="hero" aria-labelledby="hero-title" className="px-2 pb-2 md:px-3 md:pb-3">
        <div className="grain relative flex min-h-[max(640px,calc(100svh-4rem))] flex-col overflow-hidden rounded-[18px] bg-night text-on-night">
          <HeroMount triggerId="hero" />
          <div className="pointer-events-none absolute inset-x-0 bottom-0 z-[2] h-2/5 bg-gradient-to-t from-night via-night/60 to-transparent" />
          <div className="pointer-events-none relative z-10 flex flex-1 flex-col justify-between gap-8 p-5 md:gap-12 [text-shadow:0_1px_24px_rgb(10_11_13/0.85)] md:p-10">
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
                <SplitWords text="riza" className="display block text-[clamp(104px,min(25vw,30svh),440px)] text-on-night" />
                <SplitWords text={TAGLINE} delay={180} className="mt-3 block text-[clamp(22px,2.5vw,40px)] font-medium tracking-[-0.03em] md:mt-5" />
              </h1>
              <Cross className="-bottom-8 left-0 hidden md:block" />
              <Cross className="-bottom-8 left-1/4 hidden md:block" />
              <Cross className="-bottom-8 left-1/2 hidden md:block" />
              <Cross className="-bottom-8 left-3/4 hidden md:block" />
            </div>

            <div className="flex flex-col items-start justify-between gap-6 md:flex-row md:items-end">
              <p className="max-w-[34ch] text-[clamp(17px,1.35vw,22px)] md:max-w-[46ch] leading-[1.3] text-on-night/90">
                An open research lab building autonomous systems for scientific discovery in artificial intelligence.
              </p>
              <Link href="/research"
                className="lift group pointer-events-auto inline-flex items-center gap-6 rounded-full bg-on-night px-6 py-4 text-[15px] font-medium text-night">
                Explore our research <span aria-hidden className="nudge">→</span>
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
            Make scientific discovery itself a capability of artificial intelligence.
          </Reveal>
          <p data-reveal="up" className="mt-8 max-w-[62ch] text-[19px] leading-relaxed text-ink-2">
            AI is changing how we solve problems. Its next frontier is learning how to ask new questions,
            develop original ideas and discover better ways to build intelligent systems.
            Riza exists to explore that possibility.
          </p>
        </div>
      </section>

      {/* Problem */}
      <section aria-labelledby="problem" className="shell grid gap-10 border-t border-rule py-24 md:grid-cols-12 md:py-36">
        <h2 id="problem" className="eyebrow text-mute md:col-span-3">Problem</h2>
        <div className="md:col-span-9">
          <Reveal as="p" className="headline text-[clamp(32px,4.6vw,76px)]">
            The questions we can ask are expanding faster than our capacity to investigate them.
          </Reveal>
          <p data-reveal="up" className="mt-8 max-w-[62ch] text-[19px] leading-relaxed text-ink-2">
            Every advance in AI opens new directions across reasoning, learning and computation.
            Pursuing those directions requires sustained inquiry, mathematical insight and experimentation.
            Increasing the capacity for research could expand the frontier of knowledge itself.
          </p>
        </div>
      </section>

      {/* Solution */}
      <section aria-labelledby="solution" className="bg-night py-20 text-on-night md:py-28">
        <div className="shell grid items-center gap-12 lg:grid-cols-12">
          <div className="lg:col-span-7">
            <p className="eyebrow text-on-night-mute">Solution</p>
            <Reveal as="h2" id="solution" className="headline mt-4 max-w-[20ch] text-[clamp(40px,6vw,104px)]">Autonomous systems for scientific discovery.</Reveal>
            <p className="mt-6 max-w-[64ch] text-[18px] leading-relaxed text-on-night-mute">
              We are building research systems intended to identify fundamental questions, formulate original
              hypotheses, design experiments and refine their understanding in light of new evidence.
            </p>
            <p className="mt-4 max-w-[64ch] text-[18px] leading-relaxed text-on-night-mute">
              The long-term ambition is to accelerate the discovery of new learning methods, architectures and
              principles of intelligence through sustained scientific inquiry.
            </p>
            <Link href="/research" className="eyebrow link-under mt-8 inline-block">Explore the research →</Link>
          </div>
          <DiscoveryLoop tone="night" className="mx-auto w-full max-w-[560px] lg:col-span-5" />
        </div>
      </section>

      {/* Research programs */}
      <section aria-labelledby="programs" className="shell py-24 md:py-36">
        <div className="flex items-end justify-between gap-6 border-t border-rule pt-6">
          <div>
            <p className="eyebrow text-mute">Research</p>
            <Reveal as="h2" id="programs" className="headline mt-4 text-[clamp(40px,6vw,104px)]">Fundamental questions in AI.</Reveal>
          </div>
          <Link href="/research" className="eyebrow link-under hidden shrink-0 md:inline">All programs →</Link>
        </div>
        <div data-reveal="stagger" className="mt-10 grid gap-x-5 gap-y-10 sm:grid-cols-2 lg:grid-cols-3">
          {PROGRAMS.map((p) => (
            <Link key={p.slug} href={`/research#${p.slug}`} className="group block">
              <div className="grain relative aspect-[4/5] overflow-hidden rounded-[10px] bg-paper-2 lg:aspect-[16/10]">
                <Image src={p.image} alt="" fill sizes="(min-width:1024px) 33vw, (min-width:640px) 50vw, 100vw"
                  className="object-cover transition duration-[1.2s] ease-[cubic-bezier(.2,.7,.2,1)] group-hover:scale-[1.045]" />
              </div>
              <h3 className="mt-4 flex items-baseline justify-between gap-3 text-[22px] font-semibold tracking-[-0.025em]">
                {p.domain}<span aria-hidden className="nudge text-[18px] font-normal text-mute opacity-0 transition-opacity duration-300 group-hover:opacity-100">→</span>
              </h3>
              <p className="mt-2 max-w-[46ch] text-[15px] leading-snug text-ink-2">{p.line}</p>
            </Link>
          ))}
        </div>
      </section>

      {/* Open lab */}
      <section aria-labelledby="join" className="shell grid gap-10 border-t border-rule py-24 md:grid-cols-12 md:py-36">
        <div className="md:col-span-7">
          <p className="eyebrow text-mute">Open research</p>
          <Reveal as="h2" id="join" className="headline mt-4 max-w-[18ch] text-[clamp(40px,6vw,104px)]">The next frontier is open.</Reveal>
          <p className="mt-6 max-w-[50ch] text-[18px] leading-relaxed text-ink-2">
            Explore the questions shaping Riza, pursue new ideas and contribute to an open scientific effort
            to advance artificial intelligence.
          </p>
          <div className="mt-10 flex flex-wrap gap-3">
            <Link href="/problems" className="lift rounded-full bg-ink px-6 py-3 text-[15px] font-medium text-paper hover:bg-signal hover:text-white">Browse open problems</Link>
            <a href={REPO_URL} className="lift rounded-full border border-ink px-6 py-3 text-[15px] font-medium hover:bg-ink hover:text-paper">GitHub</a>
          </div>
        </div>
        <nav aria-label="Research resources" data-reveal="stagger" className="md:col-span-5 md:self-end">
          {RESOURCES.map(({ label, href, count }) => (
            <Link key={href} href={href} className="group flex items-center justify-between border-b border-rule py-5 text-[20px] font-medium tracking-[-0.02em] first:border-t hover:text-signal">
              <span className="slide-x">{label}</span>
              <span className="flex items-center gap-5">
                {count !== undefined && <CountUp value={count} className="font-mono text-[15px] text-mute" />}
                <span aria-hidden className="nudge text-mute">→</span>
              </span>
            </Link>
          ))}
        </nav>
      </section>
    </>
  );
}
