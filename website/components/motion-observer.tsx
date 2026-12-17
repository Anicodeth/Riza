"use client";

/**
 * One IntersectionObserver drives every scroll reveal on the page. Server components opt in with
 * `data-reveal` ("up", "stagger" or "words"); CSS in globals.css does the animating with transform and
 * opacity only. Content above the fold on arrival is never hidden (no flash, no LCP delay), and nothing is
 * hidden at all without JS or with reduced motion. `data-inview` elements additionally pause their CSS
 * loops while off screen.
 */
import { usePathname } from "next/navigation";
import { useEffect } from "react";

export function MotionObserver() {
  const pathname = usePathname();

  useEffect(() => {
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const timers = new Set<number>();

    const reveal = new IntersectionObserver((entries) => {
      for (const e of entries) {
        if (!e.isIntersecting) continue;
        const el = e.target as HTMLElement;
        reveal.unobserve(el);
        el.dataset.rv = "shown";
        // Drop the reveal transition once it has played so hover transitions are not delayed by stagger.
        const t = window.setTimeout(() => { el.dataset.rv = "done"; timers.delete(t); }, 2200);
        timers.add(t);
      }
    }, { rootMargin: "0px 0px -12% 0px" });

    if (!reduce) {
      const fold = window.innerHeight;
      document.querySelectorAll<HTMLElement>("[data-reveal]:not([data-rv])").forEach((el) => {
        if (el.getBoundingClientRect().top < fold * 0.92) return; // already visible: leave it alone
        el.dataset.rv = "hidden";
        reveal.observe(el);
      });
    }

    const loops = new IntersectionObserver((entries) => {
      for (const e of entries) (e.target as HTMLElement).dataset.inview = String(e.isIntersecting);
    });
    document.querySelectorAll<HTMLElement>("[data-inview]").forEach((el) => loops.observe(el));

    return () => {
      reveal.disconnect();
      loops.disconnect();
      timers.forEach((t) => window.clearTimeout(t));
    };
  }, [pathname]);

  return null;
}
