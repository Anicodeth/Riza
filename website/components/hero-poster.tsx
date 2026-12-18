import Image from "next/image";

/** Static stand-in for the WebGL field: reduced motion, low-end devices, or no WebGL. */
export function HeroPoster() {
  return (
    <div aria-hidden className="absolute inset-y-0 right-0 w-full opacity-45 mix-blend-screen md:w-3/5">
      <Image src="/images/particle-face.jpg" alt="" fill sizes="(min-width:768px) 60vw, 100vw"
        className="object-cover object-center" />
    </div>
  );
}
