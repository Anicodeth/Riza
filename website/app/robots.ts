import type { MetadataRoute } from "next";
import { SITE_URL } from "@/lib/site";

// Open science: search crawlers AND AI training crawlers are allowed. To opt out of training only,
// add a rule for GPTBot, ClaudeBot, Google-Extended, Applebot-Extended and CCBot; search tokens
// (OAI-SearchBot, Claude-SearchBot, PerplexityBot, Googlebot, bingbot) must stay allowed.
export default function robots(): MetadataRoute.Robots {
  return {
    rules: [{ userAgent: "*", allow: "/" }],
    sitemap: `${SITE_URL}/sitemap.xml`,
    host: SITE_URL,
  };
}
