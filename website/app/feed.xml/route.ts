import { experiments, findings, journal, lab, publications } from "@/lib/data";
import { SITE_NAME, SITE_URL } from "@/lib/site";

const esc = (s: string) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
const rfc822 = (d: string) => new Date(`${d.slice(0, 10)}T00:00:00Z`).toUTCString();

export function GET() {
  const items = [
    ...publications.map((p) => ({ date: p.published ?? lab.as_of, title: `Publication: ${p.title}`, link: `${SITE_URL}/publications/${p.slug}`, guid: `pub-${p.slug}`, text: p.abstract })),
    ...findings.map((f) => ({ date: f.date ?? lab.as_of, title: `${f.id}: ${f.title} (${f.status})`, link: `${SITE_URL}/r/${f.id}`, guid: f.id, text: f.headline })),
    ...experiments.map((e) => ({ date: e.provenance?.run_day ?? lab.as_of, title: `${e.id}: ${e.title} (${e.status})`, link: `${SITE_URL}/r/${e.id}`, guid: e.id, text: e.limitations })),
    ...journal.map((j) => ({ date: j.date, title: `Journal ${j.date}: ${j.title}`, link: `${SITE_URL}/journal`, guid: `journal-${j.date}`, text: j.summary })),
  ].sort((a, b) => b.date.localeCompare(a.date));
  const body = items.map((i) =>
    `<item><title>${esc(i.title)}</title><link>${i.link}</link><guid isPermaLink="false">${esc(i.guid)}</guid><pubDate>${rfc822(i.date)}</pubDate><description>${esc(i.text)}</description></item>`).join("");
  const xml = `<?xml version="1.0" encoding="UTF-8"?>\n<rss version="2.0"><channel><title>${SITE_NAME}</title><link>${SITE_URL}/</link><description>Follow Riza’s research cycle through publications, experiments, findings, negative results and corrections.</description><lastBuildDate>${rfc822(lab.as_of)}</lastBuildDate>${body}</channel></rss>\n`;
  return new Response(xml, { headers: { "content-type": "application/rss+xml; charset=utf-8" } });
}
