"use client";

// The WebGL field is decoration over server-rendered text. It loads client-only, after the page is idle
// and only while the hero is on screen, so three.js never sits on the critical path. Reduced motion,
// data saver and low-memory or low-core devices get a static poster instead of the live field.
import dynamic from "next/dynamic";
import { useEffect, useState } from "react";
import { prefersLite, whenIdle } from "@/lib/idle";
import { HeroPoster } from "./hero-poster";

const HeroField = dynamic(() => import("./hero-field"), { ssr: false, loading: () => null });

export function HeroMount({ triggerId }: { triggerId: string }) {
  const [mode, setMode] = useState<"wait" | "live" | "poster">("wait");

  useEffect(() => {
    const hero = document.getElementById(triggerId);
    let cancelIdle: (() => void) | undefined;
    const io = new IntersectionObserver(([entry]) => {
      if (!entry?.isIntersecting) return;
      io.disconnect();
      if (prefersLite()) setMode("poster");
      else cancelIdle = whenIdle(() => setMode("live"), 1500);
    });
    if (hero) io.observe(hero);
    return () => { io.disconnect(); cancelIdle?.(); };
  }, [triggerId]);

  if (mode === "poster") return <HeroPoster />;
  if (mode === "live") return <HeroField triggerId={triggerId} />;
  return null;
}
