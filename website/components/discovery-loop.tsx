/**
 * The discovery cycle as a quiet, looping diagram: a signal travels the ring and each stage lights as it
 * passes. Pure SVG + CSS (rotation and opacity only), server-rendered, paused off screen by the motion
 * observer, and static under reduced motion. The stage names are also an ordered list for assistive tech.
 */
import type { CSSProperties } from "react";

const STAGES = ["Question", "Hypothesis", "Experiment", "Review", "Publication", "New questions"] as const;

const C = 300;   // centre of the ring; the viewBox pads it for labels
const R = 178;   // ring radius
const LR = 236;  // label radius

function polar(i: number, r: number) {
  const a = (i / STAGES.length) * Math.PI * 2 - Math.PI / 2;
  return { x: C + r * Math.cos(a), y: C + r * Math.sin(a) };
}

export function DiscoveryLoop({ tone = "night", className = "" }: { tone?: "night" | "paper"; className?: string }) {
  return (
    <figure className={`loop loop-${tone} ${className}`} data-inview="true" data-reveal="up">
      <svg viewBox="-110 -10 820 620" className="h-auto w-full overflow-visible" aria-hidden focusable="false">
        <defs>
          <marker id={`loop-arrow-${tone}`} viewBox="0 0 10 10" refX="7" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0 0 L10 5 L0 10 z" className="loop-arrow" />
          </marker>
        </defs>
        <circle cx={C} cy={C} r={R} className="loop-ring" />
        {STAGES.map((_, i) => {
          // Short arcs between stages, with an arrowhead showing the direction of the cycle.
          const a0 = ((i + 0.2) / STAGES.length) * Math.PI * 2 - Math.PI / 2;
          const a1 = ((i + 0.8) / STAGES.length) * Math.PI * 2 - Math.PI / 2;
          const p0 = { x: C + R * Math.cos(a0), y: C + R * Math.sin(a0) };
          const p1 = { x: C + R * Math.cos(a1), y: C + R * Math.sin(a1) };
          return (
            <path key={`arc-${i}`} d={`M${p0.x.toFixed(1)} ${p0.y.toFixed(1)} A${R} ${R} 0 0 1 ${p1.x.toFixed(1)} ${p1.y.toFixed(1)}`}
              className="loop-arc" markerEnd={`url(#loop-arrow-${tone})`} />
          );
        })}
        <g className="loop-tracer">
          <circle cx={C} cy={C - R} r="22" className="loop-tracer-halo" />
          <circle cx={C} cy={C - R} r="7" className="loop-tracer-dot" />
        </g>
        {STAGES.map((s, i) => {
          const p = polar(i, R);
          const l = polar(i, LR);
          const anchor = Math.abs(l.x - C) < 4 ? "middle" : l.x > C ? "start" : "end";
          return (
            <g key={s} style={{ "--i": i } as CSSProperties}>
              <circle cx={p.x} cy={p.y} r="11" className="loop-node" />
              <circle cx={p.x} cy={p.y} r="11" className="loop-node-lit" />
              <text x={l.x} y={l.y} dy="0.35em" textAnchor={anchor} className="loop-label">{s}</text>
            </g>
          );
        })}
        <text x={C} y={C} dy="0.35em" textAnchor="middle" className="loop-core">research cycle</text>
      </svg>
      <figcaption className="sr-only">
        The discovery cycle:
        <ol>{STAGES.map((s) => <li key={s}>{s}</li>)}</ol>
      </figcaption>
    </figure>
  );
}
