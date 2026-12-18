"use client";

// Lenis and GSAP ScrollTrigger share one clock: ScrollTrigger updates on every Lenis scroll,
// and Lenis's raf is driven by GSAP's ticker. Unlinked, scrubbed animations drift and stutter.
// Both load only after the page is idle, so they stay out of the first-load bundle and never compete
// with hydration; native scrolling works until then. Touch devices keep native scrolling, which Lenis
// would not smooth anyway.
import { useEffect } from "react";
import { whenIdle } from "@/lib/idle";

export function SmoothScroll() {
  useEffect(() => {
    if (window.matchMedia("(prefers-reduced-motion: reduce), (pointer: coarse)").matches) return;
    let alive = true;
    let cleanup: (() => void) | undefined;
    const cancel = whenIdle(async () => {
      const [{ default: Lenis }, { default: gsap }, { ScrollTrigger }] = await Promise.all([
        import("lenis"), import("gsap"), import("gsap/ScrollTrigger"),
      ]);
      if (!alive) return;
      gsap.registerPlugin(ScrollTrigger);
      const lenis = new Lenis({ duration: 1.1, easing: (t) => Math.min(1, 1.001 - Math.pow(2, -10 * t)) });
      lenis.on("scroll", ScrollTrigger.update);
      const tick = (time: number) => lenis.raf(time * 1000);
      gsap.ticker.add(tick);
      gsap.ticker.lagSmoothing(0);
      cleanup = () => {
        lenis.off("scroll", ScrollTrigger.update);
        gsap.ticker.remove(tick);
        lenis.destroy();
      };
    }, 2500);
    return () => { alive = false; cancel(); cleanup?.(); };
  }, []);
  return null;
}
