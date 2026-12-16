"""Generate crawlable permanent pages, RSS, sitemap and corrections from website/data.json.

The dashboard uses hash routes, which search engines and citation managers cannot address.
This build step gives every experiment (EXP-*), investigation (R-*) and open problem (Q-*)
a stable URL at /r/<ID>/ with server-rendered content, a BibTeX block and a reproduction command.
Output is generated at deploy time and is not committed.
"""
from __future__ import annotations
import html
import json
import os
import shutil
import sys
from email.utils import format_datetime
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = os.environ.get("RIZA_SITE_URL", "https://frontier-open-research-lab.vercel.app").rstrip("/")
REPO = "https://github.com/Anicodeth/Riza"
LAB = "Riza Open Research Lab"

esc = html.escape


def page(title: str, description: str, body: str, path: str, jsonld: dict | None = None) -> str:
    ld = ""
    if jsonld:
        ld = '<script type="application/ld+json">' + json.dumps(jsonld).replace("<", "\\u003c") + "</script>"
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{esc(title)} · Riza</title>
<meta name="description" content="{esc(description[:300])}">
<link rel="canonical" href="{SITE}{path}">
<link rel="alternate" type="application/rss+xml" title="{LAB}" href="{SITE}/feed.xml">
<meta property="og:title" content="{esc(title)}">
<meta property="og:description" content="{esc(description[:300])}">
<meta property="og:type" content="article">
<meta name="citation_title" content="{esc(title)}">
<meta name="citation_author" content="{LAB}">
<link rel="stylesheet" href="/page.css">
{ld}
</head>
<body>
<header class="bar"><a class="brand" href="/">RIZA <span>OPEN RESEARCH LAB</span></a>
<nav><a href="/#experiments">Experiments</a><a href="/#problems">Open problems</a><a href="/corrections/">Corrections</a><a href="{REPO}">GitHub</a></nav></header>
<main>{body}</main>
<footer>Evidence status is not a publication claim. Internal AI review is not peer review. <a href="/feed.xml">RSS</a></footer>
</body>
</html>
"""


def field(label: str, value) -> str:
    if value in (None, "", [], {}):
        return ""
    if isinstance(value, (list, tuple)):
        value = "<ul>" + "".join(f"<li>{esc(str(v))}</li>" for v in value) + "</ul>"
    else:
        value = f"<p>{esc(str(value))}</p>"
    return f"<section><h2>{esc(label)}</h2>{value}</section>"


def flatten(prefix: str, value, out: list[tuple[str, str]]) -> None:
    if isinstance(value, dict):
        for key, inner in value.items():
            flatten(f"{prefix}.{key}" if prefix else str(key), inner, out)
    elif isinstance(value, float):
        out.append((prefix, f"{value:.4g}"))
    elif not isinstance(value, list):
        out.append((prefix, str(value)))


def metrics_table(metrics: dict) -> str:
    rows: list[tuple[str, str]] = []
    flatten("", metrics, rows)
    if not rows:
        return ""
    cells = "".join(f"<tr><th scope='row'>{esc(k)}</th><td>{esc(v)}</td></tr>" for k, v in rows[:200])
    return f"<section><h2>Aggregate metrics</h2><table>{cells}</table></section>"


def sources(ids, papers: dict) -> str:
    items = []
    for pid in ids or []:
        p = papers.get(pid)
        if p:
            items.append(f'<li><a href="{esc(p["url"])}">{esc(p["title"])}</a>. {esc(p["authors"])} ({p["year"]}), '
                         f'{esc(p["venue"])}. <span class="tag">{esc(p["status"])}</span></li>')
        else:
            items.append(f"<li>{esc(pid)} (not in catalog)</li>")
    return f"<section><h2>Primary literature</h2><ul>{''.join(items)}</ul></section>" if items else ""


def bibtex(rec: dict, year: str) -> str:
    key = "riza" + rec["id"].replace("-", "").lower()
    return (f"@misc{{{key},\n  title = {{{rec['title']}}},\n  author = {{{{{LAB}}}}},\n  year = {{{year}}},\n"
            f"  note = {{Evidence status: {rec.get('status') or rec.get('evidence_status', 'unstated')}}},\n"
            f"  howpublished = {{\\url{{{SITE}/r/{rec['id']}/}}}}\n}}")


def header(rec: dict, kind: str, status: str) -> str:
    return (f'<p class="eyebrow">{esc(kind)} · {esc(rec["id"])} · {esc(rec.get("domain", ""))}</p>'
            f'<h1>{esc(rec["title"])}</h1><p class="status">Evidence status: <strong>{esc(status)}</strong></p>')


def experiment_page(e: dict, papers: dict, year: str) -> str:
    prov = e.get("provenance", {})
    body = header(e, "Experiment", e.get("status", "")) + field("Method", e.get("method")) \
        + field("Falsification criterion", e.get("falsification")) + field("Limitations", e.get("limitations")) \
        + metrics_table(e.get("metrics", {})) + field("Seeds", ", ".join(map(str, e.get("seeds", [])))) \
        + sources(e.get("source_ids"), papers) \
        + f"""<section><h2>Reproduce</h2><pre>git clone {REPO}.git && cd Riza
python -m lab run --output ./repro   # writes experiments/runs/&lt;day&gt;/{esc(e['id'])}-&lt;sha&gt;.json</pre>
<p>Code commit at run time: <code>{esc(str(prov.get('commit', 'unknown')))}</code>; experiment code sha256 <code>{esc(str(prov.get('experiment_code_sha256', 'n/a'))[:16])}…</code>.
Raw per-seed data: <a href="/{esc(e['id'])}.json">{esc(e['id'])}.json</a>.</p></section>
<section><h2>Cite</h2><pre>{esc(bibtex(e, year))}</pre></section>"""
    ld = {"@context": "https://schema.org", "@type": "Dataset", "name": e["title"], "description": e.get("method", ""),
          "url": f"{SITE}/r/{e['id']}/", "creator": {"@type": "ResearchOrganization", "name": LAB},
          "isAccessibleForFree": True, "license": "https://creativecommons.org/licenses/by/4.0/"}
    return page(e["title"], e.get("method", ""), body, f"/r/{e['id']}/", ld)


def project_page(p: dict, papers: dict, year: str) -> str:
    body = header(p, "Investigation", p.get("evidence_status", "")) + field("Research question", p.get("question")) \
        + field("Method", p.get("method")) + field("Falsification criterion", p.get("falsification")) \
        + field("Stage", p.get("stage")) + field("Next step", p.get("next_step")) \
        + (f'<section><h2>Experiment</h2><p><a href="/r/{esc(p["experiment_id"])}/">{esc(p["experiment_id"])}</a></p></section>'
           if p.get("experiment_id") else "") \
        + sources([p.get("source_id")], papers) + f"<section><h2>Cite</h2><pre>{esc(bibtex(p, year))}</pre></section>"
    return page(p["title"], p.get("question", ""), body, f"/r/{p['id']}/")


def problem_page(q: dict, papers: dict, year: str) -> str:
    issues = f"{REPO}/issues?q=is%3Aissue+%22%5B{q['id']}%5D%22"
    body = header(q, "Open problem", q.get("status", "Open")) + field("Question", q.get("question")) \
        + field("Proposed investigation", q.get("method")) + field("Falsification criterion", q.get("falsification")) \
        + field("Priority", q.get("priority")) + field("Compute estimate", q.get("estimate")) \
        + sources([q.get("source_id")], papers) \
        + f'<section><h2>Contribute</h2><p>Discuss, claim or submit evidence on the <a href="{issues}">GitHub issue for {esc(q["id"])}</a>. ' \
          f'Read <a href="{REPO}/blob/main/research/open-problems/{esc(q["id"])}.md">the full problem statement</a> and ' \
          f'<a href="{REPO}/blob/main/CONTRIBUTING.md">CONTRIBUTING.md</a> first.</p></section>'
    return page(q["title"], q.get("question", ""), body, f"/r/{q['id']}/")


def corrections_page(corrections: list[dict]) -> str:
    if corrections:
        items = "".join(f"<li><strong>{esc(c['date'])} · {esc(c['record'])}</strong> ({esc(c['kind'])}): "
                        f"{esc(c['summary'])}</li>" for c in corrections)
        listing = f"<ul>{items}</ul>"
    else:
        listing = "<p>No corrections or retractions have been issued.</p>"
    body = ("<p class='eyebrow'>Institution</p><h1>Corrections and retractions</h1>"
            "<p>When a published record is wrong, the lab corrects or retracts it here and on the record itself. "
            "Records are never silently edited: the original artifact stays in the repository, and the correction "
            f"links to it. Source of truth: <a href='{REPO}/blob/main/research/corrections.json'>research/corrections.json</a>.</p>"
            + listing)
    return page("Corrections and retractions", "Corrections and retractions issued by Riza Open Research Lab.",
                body, "/corrections/")


def rss(data: dict) -> str:
    items = []
    for j in data.get("journal", []):
        when = datetime.fromisoformat(j["date"]).replace(tzinfo=timezone.utc)
        items.append((when, f"Journal {j['date']}: {j['title']}", j.get("summary", ""), f"{SITE}/#journal", f"journal-{j['date']}"))
    as_of = datetime.fromisoformat(data["lab"]["as_of"]).replace(tzinfo=timezone.utc)
    for e in data.get("experiments", []):
        run_day = e.get("provenance", {}).get("run_day")
        when = datetime.fromisoformat(run_day).replace(tzinfo=timezone.utc) if run_day else as_of
        items.append((when, f"{e['id']}: {e['title']} ({e.get('status', '')})", e.get("limitations", ""),
                      f"{SITE}/r/{e['id']}/", e["id"]))
    items.sort(key=lambda i: i[0], reverse=True)
    body = "".join(f"<item><title>{esc(t)}</title><link>{esc(link)}</link><guid isPermaLink=\"false\">{esc(guid)}</guid>"
                   f"<pubDate>{format_datetime(when)}</pubDate><description>{esc(d)}</description></item>"
                   for when, t, d, link, guid in items)
    return (f'<?xml version="1.0" encoding="UTF-8"?>\n<rss version="2.0"><channel><title>{LAB}</title>'
            f"<link>{SITE}/</link><description>Experiments, findings, negative results and corrections.</description>"
            f"<lastBuildDate>{format_datetime(as_of)}</lastBuildDate>{body}</channel></rss>\n")


def sitemap(paths: list[str], as_of: str) -> str:
    urls = "".join(f"<url><loc>{SITE}{p}</loc><lastmod>{as_of}</lastmod></url>" for p in paths)
    return f'<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{urls}</urlset>\n'


def build(root: Path = ROOT) -> list[str]:
    web = root / "website"
    data = json.loads((web / "data.json").read_text(encoding="utf-8"))
    corrections_file = root / "research" / "corrections.json"
    corrections = json.loads(corrections_file.read_text(encoding="utf-8")) if corrections_file.exists() else []
    papers = {p["id"]: p for p in data.get("papers", [])}
    year = data["lab"]["as_of"][:4]
    out = web / "r"
    if out.exists():
        shutil.rmtree(out)
    written = ["/", "/corrections/"]
    groups = [("experiments", experiment_page), ("projects", project_page), ("problems", problem_page)]
    for key, render in groups:
        for rec in data.get(key, []):
            target = out / rec["id"] / "index.html"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(render(rec, papers, year), encoding="utf-8")
            written.append(f"/r/{rec['id']}/")
    (web / "corrections").mkdir(exist_ok=True)
    (web / "corrections" / "index.html").write_text(corrections_page(corrections), encoding="utf-8")
    (web / "feed.xml").write_text(rss(data), encoding="utf-8")
    (web / "sitemap.xml").write_text(sitemap(written, data["lab"]["as_of"]), encoding="utf-8")
    return written


if __name__ == "__main__":
    pages = build()
    print(f"wrote {len(pages)} pages, feed.xml, sitemap.xml", file=sys.stderr)
