"""Metadata discovery. arXiv records are candidates, never automatically peer reviewed."""
from __future__ import annotations
import hashlib
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import date
from .models import Paper

NS = {"a":"http://www.w3.org/2005/Atom"}
MAX_BYTES = 4_000_000

def parse_arxiv(xml: bytes, *, today: str) -> list[Paper]:
    if len(xml) > MAX_BYTES or b"<!DOCTYPE" in xml.upper() or b"<!ENTITY" in xml.upper():
        raise ValueError("untrusted or oversized XML")
    root = ET.fromstring(xml)
    found = []
    for e in root.findall("a:entry", NS):
        def value(path: str) -> str:
            return " ".join((e.findtext(path, default="", namespaces=NS)).split())
        raw = value("a:id")
        path = urllib.parse.urlparse(raw).path
        if not path.startswith("/abs/"):
            continue
        identifier = path.removeprefix("/abs/")
        if not identifier or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.-/" for c in identifier):
            continue
        category = e.find("a:category", NS)
        authors = ", ".join(value_ for author in e.findall("a:author",NS) if (value_ := author.findtext("a:name",default="",namespaces=NS)))
        paper = Paper("arxiv-"+identifier.replace("/","-"), value("a:title"), authors,
                      int(value("a:published")[:4]), "arXiv", "Preprint",
                      "https://arxiv.org/abs/"+identifier,
                      category.get("term","AI") if category is not None else "AI",
                      "Metadata and abstract acquired from original preprint record; full-text assessment pending.",
                      "Unreviewed candidate; publication status and full methods require independent verification.", today)
        paper.validate()
        found.append(paper)
    return found

def discover(limit: int = 20) -> tuple[list[Paper], str]:
    if not 1 <= limit <= 50:
        raise ValueError("limit must be 1..50")
    params = urllib.parse.urlencode({"search_query":"cat:cs.AI OR cat:cs.LG OR cat:cs.CL OR cat:cs.NE",
        "start":0,"max_results":limit,"sortBy":"submittedDate","sortOrder":"descending"})
    req = urllib.request.Request("https://export.arxiv.org/api/query?"+params,
        headers={"User-Agent":"RizaOpenResearchLab/0.1 (research metadata; one bounded request per cycle)"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        if urllib.parse.urlparse(resp.geturl()).hostname != "export.arxiv.org":
            raise ValueError("unexpected source redirect")
        content = resp.read(MAX_BYTES+1)
    return parse_arxiv(content, today=date.today().isoformat()), hashlib.sha256(content).hexdigest()
