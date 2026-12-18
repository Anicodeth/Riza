import type { ReactNode } from "react";
import { SplitWords } from "./split-words";

export function PageIntro({ eyebrow, title, children }: { eyebrow: string; title: string; children?: ReactNode }) {
  return (
    <header className="shell pb-12 pt-10 md:pb-20 md:pt-16">
      <p className="eyebrow text-mute">{eyebrow}</p>
      <SplitWords as="h1" text={title} className="display mt-6 max-w-[16ch] text-[clamp(56px,9vw,168px)]" />
      {children && <div className="mt-8 max-w-[60ch] text-[clamp(17px,1.3vw,20px)] leading-relaxed text-ink-2">{children}</div>}
    </header>
  );
}

export function Field({ label, children }: { label: string; children: ReactNode }) {
  if (!children) return null;
  return (
    <section data-reveal="up" className="grid gap-3 border-t border-rule py-6 md:grid-cols-[220px_1fr] md:gap-8">
      <h2 className="eyebrow text-mute">{label}</h2>
      <div className="max-w-[72ch] text-[17px] leading-relaxed">{children}</div>
    </section>
  );
}
