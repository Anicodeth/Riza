// Runs `fn` once the page has loaded and the main thread is idle, so optional enhancements
// (smooth scroll, WebGL) never compete with first paint, hydration or the first interaction.
// Returns a cancel function.
export function whenIdle(fn: () => void, timeout = 2000): () => void {
  let handle: number | undefined;
  let usedIdle = false;
  const schedule = () => {
    if (typeof window.requestIdleCallback === "function") {
      usedIdle = true;
      handle = window.requestIdleCallback(fn, { timeout });
    } else {
      handle = window.setTimeout(fn, 200);
    }
  };
  const onLoad = () => schedule();
  if (document.readyState === "complete") schedule();
  else window.addEventListener("load", onLoad, { once: true });
  return () => {
    window.removeEventListener("load", onLoad);
    if (handle === undefined) return;
    if (usedIdle) window.cancelIdleCallback(handle);
    else window.clearTimeout(handle);
  };
}

/** True when the device or the user asks for a lighter page: reduced motion, data saver, or little memory/CPU. */
export function prefersLite(): boolean {
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return true;
  const nav = navigator as Navigator & { connection?: { saveData?: boolean }; deviceMemory?: number };
  if (nav.connection?.saveData) return true;
  if (nav.deviceMemory !== undefined && nav.deviceMemory < 4) return true;
  if (nav.hardwareConcurrency !== undefined && nav.hardwareConcurrency < 4) return true;
  return false;
}
