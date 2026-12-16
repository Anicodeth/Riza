import { EVIDENCE_LADDER } from "@/lib/data";

/** Evidence level as a 7-step gauge: the lab's core vocabulary, shown the same way everywhere. */
export function StatusTag({ status, className = "" }: { status: string; className?: string }) {
  const index = EVIDENCE_LADDER.findIndex((e) => e.level === status);
  return (
    <span className={`inline-flex items-center gap-2 eyebrow ${className}`} title={index >= 0 ? EVIDENCE_LADDER[index].meaning : undefined}>
      {index >= 0 && (
        <span aria-hidden className="flex gap-[2px]">
          {EVIDENCE_LADDER.map((e, i) => (
            <span key={e.level} className={`block h-[9px] w-[3px] ${i <= index ? "bg-signal" : "bg-current opacity-20"}`} />
          ))}
        </span>
      )}
      {status}
    </span>
  );
}
