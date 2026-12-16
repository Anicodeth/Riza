import Link from "next/link";
import type { Metadata } from "next";
import { PageIntro } from "@/components/page-intro";
import { corrections } from "@/lib/data";
import { REPO_URL } from "@/lib/site";

export const metadata: Metadata = {
  title: "Corrections and retractions",
  description: "Every correction and retraction issued by Riza Open Research Lab. Records are never silently edited.",
  alternates: { canonical: "/corrections" },
};

export default function Corrections() {
  return (
    <>
      <PageIntro eyebrow="Institution" title="Corrections and retractions">
        When a published record is wrong, the lab corrects or retracts it here and on the record itself. The original
        artifact stays in the repository. Source of truth:{" "}
        <a className="link-under text-ink" href={`${REPO_URL}/blob/main/research/corrections.json`}>research/corrections.json</a>.
      </PageIntro>
      <div className="shell">
        {corrections.length === 0 ? (
          <p className="border-t border-rule pt-8 text-[18px]">No corrections or retractions have been issued.</p>
        ) : (
          <ul className="border-t border-rule">
            {corrections.map((c) => (
              <li key={c.date + c.record} className="grid gap-2 border-b border-rule py-6 md:grid-cols-12">
                <span className="eyebrow text-mute md:col-span-2">{c.date}</span>
                <span className="eyebrow md:col-span-2"><Link className="link-under" href={`/r/${c.record}`}>{c.record}</Link> · {c.kind}</span>
                <span className="text-[16px] md:col-span-8">{c.summary}</span>
              </li>
            ))}
          </ul>
        )}
      </div>
    </>
  );
}
