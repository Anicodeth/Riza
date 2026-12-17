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
import { whenIdle } from "@/lib/idle";

export function MotionObserver() {
  const pathname = usePathname();

  useEffect(() => {
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const timers = new Set<number>();
    const touched = new Set<HTMLElement>();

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

    // Scan only once the page is loaded and idle: by then hydration has finished, so marking elements never
    // races React (attributes set before a segment hydrates are a hydration mismatch). Anything the reader
    // reaches before that simply stays visible.
    const loops = new IntersectionObserver((entries) => {
      for (const e of entries) (e.target as HTMLElement).dataset.inview = String(e.isIntersecting);
    });
    const scan = () => {
      document.querySelectorAll<HTMLElement>("[data-inview]").forEach((el) => loops.observe(el));
      if (reduce) return;
      const fold = window.innerHeight;
      // Elements left "hidden" by an earlier run (Strict Mode replays effects) are picked up again too.
      document.querySelectorAll<HTMLElement>('[data-reveal]:not([data-rv]), [data-reveal][data-rv="hidden"]').forEach((el) => {
        if (el.getBoundingClientRect().top < fold * 0.92) { delete el.dataset.rv; return; } // visible: leave it alone
        el.dataset.rv = "hidden";
        touched.add(el);
        reveal.observe(el);
      });
    };
    const cancelScan = whenIdle(scan, 1200);

    return () => {
      cancelScan();
      reveal.disconnect();
      loops.disconnect();
      timers.forEach((t) => window.clearTimeout(t));
      // Never strand content: anything this run hid but did not reveal becomes visible again, and anything
      // mid-reveal settles, so a replayed or later run starts from a clean state.
      touched.forEach((el) => {
        if (el.dataset.rv === "hidden") delete el.dataset.rv;
        else if (el.dataset.rv === "shown") el.dataset.rv = "done";
      });
    };
  }, [pathname]);

  return null;
}
