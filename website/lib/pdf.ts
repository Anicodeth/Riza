import manifest from "@/public/pdf/manifest.json";

export type PdfEntry = { file: string; sha256: string; bytes: number; pages: number; source_sha256: string; format: string };

export function publicationPdf(slug: string): PdfEntry | undefined {
  return (manifest as Record<string, PdfEntry>)[slug];
}
