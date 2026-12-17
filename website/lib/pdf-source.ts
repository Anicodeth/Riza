// The text a publication PDF is typeset from: the whole publication record as canonical JSON
// (keys sorted, no whitespace). Every rendered field (authors, disclosure, evidence status,
// review record, artifacts, manuscript) is covered, so a correction to any of them changes the hash.
// Its SHA-256 is stored in public/pdf/manifest.json and recomputed by tests/test_publication_pdf.py
// (json.dumps(sort_keys=True, separators=(",", ":"), ensure_ascii=False)), so a stale PDF fails CI.
// Kept import-free: scripts/build-pdfs.mts runs it in plain Node.
function canonical(v: unknown): unknown {
  if (Array.isArray(v)) return v.map(canonical);
  if (v && typeof v === "object") {
    return Object.fromEntries(Object.keys(v).sort().map((k) => [k, canonical((v as Record<string, unknown>)[k])]));
  }
  return v;
}

export function pdfSourceText(p: object): string {
  return JSON.stringify(canonical(p));
}
