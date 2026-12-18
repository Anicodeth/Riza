import { Fragment, type CSSProperties, type ElementType } from "react";

/**
 * Server-rendered split text. Each word sits in its own mask so it can rise into place with CSS alone:
 * no JavaScript, no layout shift (only transform moves), and the full sentence stays in the HTML for crawlers
 * and screen readers. `mode="load"` plays on first paint (above-the-fold headlines); `mode="scroll"` waits
 * for the motion observer to mark it in view.
 */
export function SplitWords({ text, as: Tag = "span", id, className, mode = "load", delay = 0 }:
  { text: string; as?: ElementType; id?: string; className?: string; mode?: "load" | "scroll"; delay?: number }) {
  const words = text.split(/\s+/).filter(Boolean);
  return (
    <Tag id={id} className={className} data-split={mode} data-reveal={mode === "scroll" ? "words" : undefined}
      style={delay ? ({ "--sw-delay": `${delay}ms` } as CSSProperties) : undefined}>
      {words.map((w, i) => (
        <Fragment key={i}>
          <span className="sw" style={{ "--i": i } as CSSProperties}><span className="sw-i">{w}</span></span>
          {i < words.length - 1 ? " " : null}
        </Fragment>
      ))}
    </Tag>
  );
}
