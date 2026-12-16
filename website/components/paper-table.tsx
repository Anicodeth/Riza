"use client";

// Search and filter run in the browser, but every paper is rendered on the server first:
// filtering only toggles `hidden`, so crawlers and no-JS readers see the full catalog.
import { useMemo, useState } from "react";
import type { Paper } from "@/lib/data";

export function PaperTable({ papers }: { papers: Paper[] }) {
  const [q, setQ] = useState("");
  const [domain, setDomain] = useState("All");
  const domains = useMemo(() => ["All", ...new Set(papers.map((p) => p.domain))], [papers]);
  const needle = q.trim().toLowerCase();
  const visible = (p: Paper) =>
    (domain === "All" || p.domain === domain) &&
    (!needle || `${p.title} ${p.authors} ${p.venue} ${p.contribution} ${p.limitation}`.toLowerCase().includes(needle));
  const count = papers.filter(visible).length;

  return (
    <div>
      <div className="sticky top-0 z-20 -mx-4 flex flex-wrap items-center gap-3 border-b border-rule bg-paper/90 px-4 py-4 backdrop-blur md:-mx-7 md:px-7">
        <label className="sr-only" htmlFor="paper-search">Search papers</label>
        <input id="paper-search" type="search" value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search title, author, limitation…"
          className="h-11 min-w-0 flex-1 rounded-full border border-rule bg-transparent px-5 text-[15px] outline-none focus:border-ink" />
        <div role="group" aria-label="Filter by domain" className="flex flex-wrap gap-2">
          {domains.map((d) => (
            <button key={d} type="button" onClick={() => setDomain(d)} aria-pressed={domain === d}
              className={`rounded-full border px-4 py-2 text-[13px] transition ${domain === d ? "border-ink bg-ink text-paper" : "border-rule hover:border-ink"}`}>
              {d}
            </button>
          ))}
        </div>
        <span className="eyebrow text-mute" aria-live="polite">{count} shown</span>
      </div>
      <ul>
        {papers.map((p) => (
          <li key={p.id} hidden={!visible(p)} className="grid gap-3 border-b border-rule py-7 md:grid-cols-12 md:gap-8">
            <div className="md:col-span-5">
              <p className="eyebrow text-mute">{p.venue} · {p.year} · {p.status}</p>
              <h2 className="mt-2 text-[21px] font-medium leading-tight tracking-[-0.02em]">
                <a href={p.url} className="link-under">{p.title}</a>
              </h2>
              <p className="mt-2 text-[14px] text-mute">{p.authors}</p>
            </div>
            <div className="text-[15px] leading-relaxed md:col-span-4">
              <p className="eyebrow mb-1 text-mute">Contribution</p>{p.contribution}
            </div>
            <div className="text-[15px] leading-relaxed md:col-span-3">
              <p className="eyebrow mb-1 text-signal">Limitation</p>{p.limitation}
            </div>
          </li>
        ))}
      </ul>
    </div>
  );
}
