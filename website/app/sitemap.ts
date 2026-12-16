import type { MetadataRoute } from "next";
import { allRecordIds, findings, lab, publications } from "@/lib/data";
import { SITE_URL } from "@/lib/site";

// lastModified is the research bundle's as-of date, a real content date, not the build time.
export default function sitemap(): MetadataRoute.Sitemap {
  const updated = new Date(`${lab.as_of}T00:00:00Z`);
  const pages = ["", "/research", "/research/useful-depth", "/publications", "/experiments", "/papers", "/problems", "/method", "/journal", "/corrections"];
  const findingDate = new Map(findings.map((f) => [f.id, f.date]));
  return [
    ...pages.map((p) => ({ url: `${SITE_URL}${p}`, lastModified: updated })),
    ...publications.map((p) => ({ url: `${SITE_URL}/publications/${p.slug}`, lastModified: new Date(`${p.published ?? lab.as_of}T00:00:00Z`) })),
    ...allRecordIds().map((id) => ({ url: `${SITE_URL}/r/${id}`, lastModified: new Date(`${findingDate.get(id) ?? lab.as_of}T00:00:00Z`) })),
  ];
}
