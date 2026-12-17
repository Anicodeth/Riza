// The text a publication PDF is typeset from. Its SHA-256 is stored in public/pdf/manifest.json,
// and tests/test_publication_pdf.py recomputes it (title, abstract and manuscript joined by "\n"),
// so an edited manuscript with a stale PDF fails CI. Kept import-free: scripts/build-pdfs.mts runs it in plain Node.
export function pdfSourceText(p: { title: string; abstract: string; manuscript: string }): string {
  return [p.title, p.abstract, p.manuscript].join("\n");
}
