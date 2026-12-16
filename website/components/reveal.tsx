"use client";

// Masked line reveal. The text is server-rendered and readable without JS; this only animates it.
// Splits after fonts settle, re-splits on resize, reverts on cleanup, and respects reduced motion.
import { useRef, type ElementType, type ReactNode } from "react";
import gsap from "gsap";
import { useGSAP } from "@gsap/react";
import { SplitText } from "gsap/SplitText";
import { ScrollTrigger } from "gsap/ScrollTrigger";

gsap.registerPlugin(useGSAP, SplitText, ScrollTrigger);

export function Reveal({ children, as: Tag = "div", className, delay = 0 }:
  { children: ReactNode; as?: ElementType; className?: string; delay?: number }) {
  const ref = useRef<HTMLElement>(null);
  useGSAP(() => {
    const el = ref.current;
    if (!el || window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    let split: SplitText | null = null;
    let ready = false;
    const run = () => {
      split?.revert();
      split = new SplitText(el, { type: "lines", mask: "lines" });
      gsap.from(split.lines, {
        yPercent: 115, duration: 1.05, ease: "power4.out", stagger: 0.08, delay,
        scrollTrigger: { trigger: el, start: "top 88%", once: true },
      });
    };
    document.fonts.ready.then(() => { ready = true; run(); });
    const onResize = () => ready && run();
    window.addEventListener("resize", onResize);
    return () => { window.removeEventListener("resize", onResize); split?.revert(); };
  }, { scope: ref });
  return <Tag ref={ref} className={className}>{children}</Tag>;
}
