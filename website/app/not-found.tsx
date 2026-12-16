import Link from "next/link";

export default function NotFound() {
  return (
    <section className="shell py-28">
      <p className="eyebrow text-mute">404</p>
      <h1 className="display mt-6 text-[clamp(64px,10vw,180px)]">No evidence here.</h1>
      <p className="mt-6 max-w-[50ch] text-[18px] text-ink-2">This record does not exist, or it was never published.</p>
      <Link href="/" className="mt-10 inline-block rounded-full bg-ink px-6 py-3 text-paper">Back to the lab</Link>
    </section>
  );
}
