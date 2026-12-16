"use client";

// The WebGL field is decoration over server-rendered text, so it loads client-only and lazily.
import dynamic from "next/dynamic";

const HeroField = dynamic(() => import("./hero-field"), { ssr: false, loading: () => null });

export function HeroMount({ triggerId }: { triggerId: string }) {
  return <HeroField triggerId={triggerId} />;
}
