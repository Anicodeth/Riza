import Link from "next/link";
import type { Metadata } from "next";
import { notFound } from "next/navigation";
import "katex/dist/katex.min.css";
import { JsonLd } from "@/components/json-ld";
import { StatusTag } from "@/components/status-tag";
import { publications, type Review } from "@/lib/data";
import { renderMarkdown } from "@/lib/markdown";
import { publicationPdf } from "@/lib/pdf";
import { REPO_URL, SITE_URL } from "@/lib/site";

const VERDICT: Record<Review["recommendation"], string> = {
  accept: "Accept", "minor-revision": "Minor revision", "major-revision": "Major revision", reject: "Reject",
};

export function generateStaticParams() {
  // Cache Components rejects an empty list. Until the first paper passes review, a placeholder
  // slug lets the build validate the route; it resolves to notFound() like any unknown slug.
  return publications.length ? publications.map((p) => ({ slug: p.slug })) : [{ slug: "__none__" }];
}

export async function generateMetadata({ params }: PageProps<"/publications/[slug]">): Promise<Metadata> {
  const { slug } = await params;
  const p = publications.find((x) => x.slug === slug);
  if (!p) return {};
  const pdf = publicationPdf(p.slug);
  return {
    title: p.title,
    description: p.abstract.slice(0, 160),
    alternates: { canonical: `/publications/${p.slug}` },
    openGraph: { type: "article", title: p.title, description: p.abstract.slice(0, 200), url: `/publications/${p.slug}`, images: ["/opengraph-image.jpg"] },
    // Highwire Press tags: what Google Scholar reads to index a paper and its full-text PDF.
    other: {
      citation_title: p.title, citation_publication_date: (p.published ?? "").replace(/-/g, "/"),
      citation_author: p.authors.map((a) => a.name), citation_publisher: "Riza Open Research Lab",
      citation_technical_report_institution: "Riza Open Research Lab", citation_language: "en",
      citation_abstract_html_url: `${SITE_URL}/publications/${p.slug}`,
      ...(p.keywords?.length ? { citation_keywords: p.keywords.join("; ") } : {}),
      ...(pdf ? { citation_pdf_url: `${SITE_URL}/${pdf.file}` } : {}),
    },
  };
}

export default async function PublicationPage({ params }: PageProps<"/publications/[slug]">) {
  const { slug } = await params;
  const p = publications.find((x) => x.slug === slug);
  if (!p) notFound();
  const pdf = publicationPdf(p.slug);
  return (
    <article className="pb-10 pt-10 md:pt-16">
      <JsonLd data={{
        "@context": "https://schema.org", "@type": "ScholarlyArticle", headline: p.title, abstract: p.abstract,
        datePublished: p.published, url: `${SITE_URL}/publications/${p.slug}`, publisher: { "@id": `${SITE_URL}/#org` },
        author: p.authors.map((a) => ({ "@type": a.kind === "human" ? "Person" : "Organization", name: a.name })),
        keywords: p.keywords, isAccessibleForFree: true, license: "https://creativecommons.org/licenses/by/4.0/",
        ...(pdf ? { encoding: { "@type": "MediaObject", encodingFormat: "application/pdf", contentUrl: `${SITE_URL}/${pdf.file}`, sha256: pdf.sha256 } } : {}),
      }} />
      <header className="shell grid gap-6 md:grid-cols-12">
        <div className="md:col-span-9">
          <nav aria-label="Breadcrumb" className="eyebrow text-mute"><Link className="link-under" href="/publications">Publications</Link> / {p.type.replace("-", " ")}</nav>
          <h1 className="headline mt-6 text-[clamp(36px,5vw,84px)]">{p.title}</h1>
          <p className="mt-6 text-[15px] text-ink-2">{p.authors.map((a) => `${a.name} (${a.role})`).join(" · ")}</p>
        </div>
        <div className="space-y-2 md:col-span-3 md:pt-10 md:text-right">
          <StatusTag status={p.evidence_status} />
          <p className="eyebrow text-mute">Published {p.published}</p>
          <p className="eyebrow text-mute">Internal multi-agent review · {p.rounds.length} round{p.rounds.length === 1 ? "" : "s"}</p>
          {pdf && (
            <a href={`/${pdf.file}`} download={`riza-${p.slug}.pdf`} className="pdf-btn group mt-4 inline-flex items-center gap-3 rounded-full bg-ink px-5 py-3 text-[14px] font-medium text-paper">
              <svg aria-hidden="true" width="16" height="16" viewBox="0 0 16 16" className="pdf-btn-icon"><path d="M8 1.5v9m0 0L4.5 7M8 10.5 11.5 7M2.5 13.5h11" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" /></svg>
              Download PDF
              <span className="text-[12px] opacity-60">A4 · {pdf.pages} pp · {Math.round(pdf.bytes / 1024)} KB</span>
            </a>
          )}
        </div>
      </header>

      <div className="shell mt-14 grid gap-12 md:grid-cols-12">
        <aside className="md:col-span-3">
          <div className="md:sticky md:top-8 space-y-6 text-[14px]">
            <div><p className="eyebrow text-mute">Abstract</p><p className="mt-2 leading-relaxed">{p.abstract}</p></div>
            <div><p className="eyebrow text-mute">AI involvement</p><p className="mt-2 leading-relaxed text-ink-2">{p.disclosure}</p></div>
            <div><p className="eyebrow text-mute">Evidence</p>
              <ul className="mt-2 space-y-2">{p.artifacts.map((a) => <li key={a.path}><a className="link-under break-all" href={`${REPO_URL}/blob/main/${a.path}`}>{a.path.split("/").pop()}</a></li>)}</ul>
            </div>
            <a href="#review" className="eyebrow link-under inline-block">Jump to the review record ↓</a>
          </div>
        </aside>
        <div className="manuscript md:col-span-8 md:col-start-5" dangerouslySetInnerHTML={{ __html: renderMarkdown(p.manuscript) }} />
      </div>

      <section id="review" aria-labelledby="review-h" className="mt-24 scroll-mt-8 bg-night py-20 text-on-night">
        <div className="shell">
          <p className="eyebrow text-on-night-mute">Open review record</p>
          <h2 id="review-h" className="headline mt-4 text-[clamp(36px,4.5vw,72px)]">How this paper was tested.</h2>
          <p className="mt-4 max-w-[64ch] text-[16px] leading-relaxed text-on-night-mute">
            Reviewers worked independently, each with a distinct expertise, and stated what they actually checked.
            This is internal review by AI agents, not external academic peer review.
          </p>
          {p.rounds.map((rnd) => (
            <div key={rnd.round} className="mt-16">
              <h3 className="eyebrow border-b border-night-rule pb-3 text-on-night-mute">Round {rnd.round}</h3>
              <div className="mt-6 grid gap-4 lg:grid-cols-3">
                {rnd.reviews.map((r) => (
                  <details key={r.reviewer.id} className="group rounded-[14px] bg-night-2 p-6" open={rnd.round === p.rounds.length}>
                    <summary className="cursor-pointer list-none [&::-webkit-details-marker]:hidden">
                      <span className="eyebrow text-on-night-mute">{r.reviewer.expertise}</span>
                      <span className={`mt-3 block text-[22px] font-semibold ${r.recommendation === "accept" ? "" : r.recommendation === "reject" ? "text-signal" : "text-on-night/80"}`}>{VERDICT[r.recommendation]}</span>
                      <span className="eyebrow mt-1 block text-on-night-mute">Confidence {r.confidence}/5 · {r.reviewer.id}</span>
                    </summary>
                    <div className="mt-5 space-y-4 text-[14px] leading-relaxed">
                      <p>{r.summary}</p>
                      {r.concerns.length > 0 && (
                        <div><p className="eyebrow text-on-night-mute">Concerns</p>
                          <ol className="mt-2 list-decimal space-y-2 pl-5">{r.concerns.map((c, i) => <li key={i}><span className={c.severity === "major" ? "text-signal" : "text-on-night-mute"}>{c.severity}</span> · {c.text}</li>)}</ol>
                        </div>
                      )}
                      <div><p className="eyebrow text-on-night-mute">Checked</p><ul className="mt-2 list-disc space-y-1 pl-5 text-on-night-mute">{r.checks_performed.map((c) => <li key={c}>{c}</li>)}</ul></div>
                    </div>
                  </details>
                ))}
              </div>
              {rnd.response && rnd.response.answers.length > 0 && (
                <div className="mt-6 rounded-[14px] border border-night-rule p-6">
                  <p className="eyebrow text-on-night-mute">Authors&apos; response</p>
                  <ul className="mt-3 space-y-3 text-[14px] leading-relaxed">
                    {rnd.response.answers.map((a) => <li key={a.reviewer + a.concern}><span className="eyebrow text-on-night-mute">{a.reviewer} #{a.concern + 1} · {a.action}</span><span className="mt-1 block">{a.text}</span></li>)}
                  </ul>
                </div>
              )}
            </div>
          ))}
          {p.decision && (
            <div className="mt-16 border-t border-night-rule pt-8">
              <p className="eyebrow text-on-night-mute">Editorial decision · {p.decision.date}</p>
              <p className="mt-3 text-[26px] font-semibold capitalize">{p.decision.decision}</p>
              <p className="mt-3 max-w-[70ch] text-[16px] leading-relaxed text-on-night-mute">{p.decision.rationale}</p>
            </div>
          )}
        </div>
      </section>
    </article>
  );
}
