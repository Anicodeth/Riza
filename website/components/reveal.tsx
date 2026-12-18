// Masked word reveal on scroll. Server-rendered and readable without JS; the motion observer only toggles
// a data attribute and CSS does the rest, so this ships no animation library to the client.
import type { ElementType } from "react";
import { SplitWords } from "./split-words";

export function Reveal({ children, as = "div", id, className, delay = 0 }:
  { children: string; as?: ElementType; id?: string; className?: string; delay?: number }) {
  return <SplitWords text={children} as={as} id={id} className={className} mode="scroll" delay={delay} />;
}
