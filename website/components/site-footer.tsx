import Link from "next/link";
import { NAV } from "@/components/site-header";
import { lab } from "@/lib/data";
import { REPO_URL } from "@/lib/site";

export function SiteFooter() {
  return (
    <footer className="mt-24 bg-ink text-paper">
      <div className="shell grid gap-12 py-16 md:grid-cols-12 md:py-24">
        <div className="md:col-span-6">
          <p className="display text-[clamp(72px,16vw,240px)]">riza<span className="text-signal">.</span></p>
          <p className="mt-6 max-w-md text-[17px] leading-snug opacity-75">
            An open lab for AI science anyone can verify. The code, data, failed runs and reviews behind every claim are
            public. Evidence status is never a publication claim.
          </p>
        </div>
        <nav aria-label="Footer" className="grid grid-cols-2 gap-8 md:col-span-6 md:grid-cols-3">
          <div>
            <p className="eyebrow mb-4 opacity-60">Laboratory</p>
            <ul className="space-y-2 text-[15px]">
              {NAV.map((n) => (
                <li key={n.href}><Link className="link-under" href={n.href}>{n.label}</Link></li>
              ))}
            </ul>
          </div>
          <div>
            <p className="eyebrow mb-4 opacity-60">Open science</p>
            <ul className="space-y-2 text-[15px]">
              <li><a className="link-under" href={REPO_URL}>Repository</a></li>
              <li><a className="link-under" href={`${REPO_URL}/issues`}>Issues</a></li>
              <li><Link className="link-under" href="/journal">Research journal</Link></li>
              <li><Link className="link-under" href="/corrections">Corrections</Link></li>
              <li><a className="link-under" href="/feed.xml">RSS</a></li>
              <li><a className="link-under" href="/source.zip">Source archive</a></li>
            </ul>
          </div>
          <div>
            <p className="eyebrow mb-4 opacity-60">Contribute</p>
            <ul className="space-y-2 text-[15px]">
              <li><a className="link-under" href={`${REPO_URL}/blob/main/CONTRIBUTING.md`}>Contributing guide</a></li>
              <li><a className="link-under" href={`${REPO_URL}/issues/new/choose`}>Propose an investigation</a></li>
              <li><a className="link-under" href={`${REPO_URL}/blob/main/CITATION.cff`}>Cite the lab</a></li>
            </ul>
          </div>
        </nav>
      </div>
      <div className="shell flex flex-wrap justify-between gap-4 border-t border-white/15 py-6 eyebrow opacity-60">
        <span>Riza Open Research Lab · v{lab.version}</span>
        <span>Data as of {lab.as_of}</span>
        <span>Code MIT · Text and data CC BY 4.0</span>
      </div>
    </footer>
  );
}
