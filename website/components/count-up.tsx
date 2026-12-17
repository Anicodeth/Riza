"use client";

/**
 * A real count from the research bundle that ticks up when it scrolls into view. The final value is in the
 * server HTML; the animation only runs for numbers below the fold, so nobody ever sees a wrong number at
 * rest. Width is reserved in `ch` with tabular figures, so counting never shifts layout.
 */
import { useEffect, useRef } from "react";

export function CountUp({ value, className = "" }: { value: number; className?: string }) {
  const ref = useRef<HTMLSpanElement>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el || value <= 1 || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    if (el.getBoundingClientRect().top < window.innerHeight) return;
    el.textContent = "0";
    let raf = 0;
    const io = new IntersectionObserver(([e]) => {
      if (!e?.isIntersecting) return;
      io.disconnect();
      const start = performance.now();
      const duration = Math.min(1600, 700 + value * 12);
      const step = (now: number) => {
        const t = Math.min(1, (now - start) / duration);
        const eased = 1 - Math.pow(2, -10 * t); // expo out: fast start, gentle landing
        el.textContent = String(t >= 1 ? value : Math.round(value * eased));
        if (t < 1) raf = requestAnimationFrame(step);
      };
      raf = requestAnimationFrame(step);
    }, { rootMargin: "0px 0px -10% 0px" });
    io.observe(el);
    return () => { io.disconnect(); cancelAnimationFrame(raf); el.textContent = String(value); };
  }, [value]);

  return (
    <span ref={ref} className={`tabular inline-block text-right ${className}`} style={{ minWidth: `${String(value).length}ch` }}>
      {value}
    </span>
  );
}
