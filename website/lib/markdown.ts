import { Marked } from "marked";
import katex from "katex";

// Manuscripts are lab-authored Markdown with $inline$ and $$display$$ math, rendered at build time.
// Raw HTML in a manuscript is escaped rather than passed through.
const marked = new Marked({ gfm: true });
marked.use({
  renderer: { html: ({ text }) => text.replace(/</g, "&lt;") },
  // The page already has the title as its only <h1>, so manuscript headings start at <h2>.
  walkTokens: (t) => { if (t.type === "heading") t.depth = Math.min(t.depth + 1, 6); },
  extensions: [
    {
      name: "mathBlock", level: "block",
      start: (src) => src.indexOf("$$"),
      tokenizer(src) {
        const m = /^\$\$([\s\S]+?)\$\$(?:\n|$)/.exec(src);
        if (m) return { type: "mathBlock", raw: m[0], text: m[1].trim() };
      },
      renderer: (t) => katex.renderToString(t.text, { displayMode: true, throwOnError: false, output: "htmlAndMathml" }),
    },
    {
      name: "mathInline", level: "inline",
      start: (src) => src.indexOf("$"),
      tokenizer(src) {
        const m = /^\$([^$\n]+?)\$/.exec(src);
        if (m) return { type: "mathInline", raw: m[0], text: m[1] };
      },
      renderer: (t) => katex.renderToString(t.text, { throwOnError: false, output: "htmlAndMathml" }),
    },
  ],
});

export function renderMarkdown(md: string): string {
  return marked.parse(md, { async: false }) as string;
}
