import Link from "next/link";
import { REPO_URL } from "@/lib/site";

export const NAV = [
  { href: "/research", label: "Research" },
  { href: "/publications", label: "Publications" },
  { href: "/experiments", label: "Experiments" },
  { href: "/papers", label: "Literature" },
  { href: "/problems", label: "Open problems" },
  { href: "/method", label: "Method" },
] as const;

export function SiteHeader() {
  return (
    <header className="shell relative z-30 flex h-14 items-center justify-between gap-6 md:h-16">
      <Link href="/" className="text-[19px] font-semibold tracking-[-0.04em]" aria-label="Riza, home">
        riza<span className="text-signal">.</span>
      </Link>
      <nav aria-label="Primary" className="hidden flex-1 justify-center gap-[clamp(16px,3.2vw,56px)] text-[14px] lg:flex">
        {NAV.map((n) => (
          <Link key={n.href} href={n.href} className="link-under">
            {n.label}
          </Link>
        ))}
      </nav>
      <div className="flex items-center gap-4">
        <a href={REPO_URL} className="eyebrow link-under hidden sm:inline">GitHub ↗</a>
        <details className="group relative lg:hidden">
          <summary className="flex h-9 w-12 cursor-pointer list-none flex-col items-end justify-center gap-[6px] [&::-webkit-details-marker]:hidden" aria-label="Menu">
            <span className="block h-px w-9 bg-ink transition group-open:translate-y-[3.5px] group-open:rotate-45" />
            <span className="block h-px w-9 bg-ink transition group-open:-translate-y-[3.5px] group-open:-rotate-45" />
          </summary>
          <nav aria-label="Mobile" className="absolute right-0 top-11 w-[min(86vw,320px)] rounded-xl bg-ink p-2 text-paper shadow-2xl">
            {NAV.map((n) => (
              <Link key={n.href} href={n.href} className="block rounded-lg px-4 py-3 text-[17px] hover:bg-white/10">
                {n.label}
              </Link>
            ))}
            <a href={REPO_URL} className="block rounded-lg px-4 py-3 text-[17px] hover:bg-white/10">GitHub ↗</a>
          </nav>
        </details>
        <span aria-hidden className="hidden h-px w-14 bg-ink lg:block" />
      </div>
    </header>
  );
}
