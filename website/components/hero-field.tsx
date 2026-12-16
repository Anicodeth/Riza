"use client";

/**
 * "Noise to evidence": a halftone dot field of a human portrait.
 * Every point has a scattered position (an unverified hypothesis) and a target in the portrait
 * (evidence). uProgress blends between them: an intro settles the field partway, scrolling the hero
 * resolves it, and the cursor pushes points out of place (falsification). One draw call, all GPU.
 */
import { useEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { AdaptiveDpr } from "@react-three/drei";
import * as THREE from "three";
import gsap from "gsap";
import { ScrollTrigger } from "gsap/ScrollTrigger";

gsap.registerPlugin(ScrollTrigger);

const SAMPLE = "/images/particle-face-192.png";

type Field = { target: Float32Array; scatter: Float32Array; lum: Float32Array; seed: Float32Array; red: Float32Array; count: number; sparse: boolean };

function mulberry32(a: number) {
  return () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

async function sampleField(dense: boolean): Promise<Field> {
  const img = new Image();
  img.src = SAMPLE;
  await img.decode();
  const size = img.width;
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = size;
  const ctx = canvas.getContext("2d", { willReadFrequently: true })!;
  ctx.drawImage(img, 0, 0);
  const px = ctx.getImageData(0, 0, size, size).data;
  const rand = mulberry32(20261216);
  const pts: number[][] = [];
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      if (!dense && (x + y) % 2) continue; // checkerboard halves the count on small screens
      const l = px[(y * size + x) * 4] / 255;
      if (l < 0.07) continue; // the pure-black background carries no evidence
      pts.push([x, y, l]);
    }
  }
  const n = pts.length;
  const f: Field = {
    target: new Float32Array(n * 3), scatter: new Float32Array(n * 3), lum: new Float32Array(n),
    seed: new Float32Array(n), red: new Float32Array(n), count: n, sparse: !dense,
  };
  // Stretch luminance to the 2nd..98th percentile so mid-dark skin tones still read as a halftone.
  const sorted = pts.map((q) => q[2]).sort((a, b) => a - b);
  const lo = sorted[Math.floor(n * 0.02)] ?? 0, hi = sorted[Math.floor(n * 0.98)] ?? 1;
  const norm = (l: number) => Math.pow(Math.min(1, Math.max(0, (l - lo) / Math.max(1e-3, hi - lo))), 0.9);
  const half = size / 2, scale = 3.3 / size;
  pts.forEach(([x, y, l], i) => {
    f.target.set([(x - half) * scale, (half - y) * scale, (l - 0.5) * 0.35], i * 3);
    const r = 2.2 + rand() * 3.2, th = rand() * Math.PI * 2, ph = Math.acos(2 * rand() - 1);
    f.scatter.set([r * Math.sin(ph) * Math.cos(th) * 1.5, r * Math.sin(ph) * Math.sin(th), r * Math.cos(ph) * 0.8], i * 3);
    f.lum[i] = norm(l);
    f.seed[i] = rand();
    f.red[i] = rand() < 0.005 ? 1 : 0;
  });
  return f;
}

const vertex = /* glsl */ `
  uniform float uTime, uProgress, uPush, uSize, uPixelRatio;
  uniform vec2 uMouse;
  attribute vec3 aTarget, aScatter;
  attribute float aLum, aSeed, aRed;
  varying float vLum, vRed, vP;
  void main() {
    float p = smoothstep(0.0, 1.0, clamp(uProgress * 1.35 - aSeed * 0.35, 0.0, 1.0));
    vec3 pos = mix(aScatter, aTarget, p);
    float amp = 0.004 + 0.34 * pow(1.0 - p, 3.0);
    pos += amp * vec3(sin(uTime * 0.55 + aSeed * 40.0), cos(uTime * 0.47 + aSeed * 31.0), sin(uTime * 0.39 + aSeed * 17.0));
    vec2 d = pos.xy - uMouse;
    float push = uPush * smoothstep(0.7, 0.0, length(d));
    pos.xy += normalize(d + 1e-4) * push * 0.45;
    pos.z += push * 0.6;
    vec4 mv = modelViewMatrix * vec4(pos, 1.0);
    gl_Position = projectionMatrix * mv;
    gl_PointSize = uSize * mix(0.18, 1.45, aLum * aLum) * mix(1.5, 1.0, p) * uPixelRatio / -mv.z;
    vLum = aLum; vRed = aRed; vP = p;
  }
`;

const fragment = /* glsl */ `
  uniform vec3 uColor, uSignal;
  uniform float uDim;
  varying float vLum, vRed, vP;
  void main() {
    float r = length(gl_PointCoord - 0.5);
    if (r > 0.5) discard;
    float a = smoothstep(0.5, 0.36, r) * mix(0.45, 1.0, vP) * mix(0.35, 1.0, vLum);
    vec3 c = mix(uColor * (0.35 + 0.65 * vLum), uSignal, vRed);
    gl_FragColor = vec4(c, a * uDim);
  }
`;

function Points({ field, progress }: { field: Field; progress: React.RefObject<number> }) {
  const mat = useRef<THREE.ShaderMaterial>(null);
  const group = useRef<THREE.Group>(null);
  const { viewport, gl, size } = useThree();
  const last = useRef(new THREE.Vector2(9, 9));
  const geometry = useMemo(() => {
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(field.target, 3));
    g.setAttribute("aTarget", new THREE.BufferAttribute(field.target, 3));
    g.setAttribute("aScatter", new THREE.BufferAttribute(field.scatter, 3));
    g.setAttribute("aLum", new THREE.BufferAttribute(field.lum, 1));
    g.setAttribute("aSeed", new THREE.BufferAttribute(field.seed, 1));
    g.setAttribute("aRed", new THREE.BufferAttribute(field.red, 1));
    g.boundingSphere = new THREE.Sphere(new THREE.Vector3(), 8);
    return g;
  }, [field]);
  useEffect(() => () => geometry.dispose(), [geometry]);
  const uniforms = useMemo(() => ({
    uTime: { value: 0 }, uProgress: { value: 0 }, uPush: { value: 0 }, uMouse: { value: new THREE.Vector2(9, 9) },
    uSize: { value: 20 }, uPixelRatio: { value: 1 }, uDim: { value: 1 },
    uColor: { value: new THREE.Color("#f2f2f4") }, uSignal: { value: new THREE.Color("#ff4a2b") },
  }), []);

  useFrame((state, delta) => {
    const m = mat.current;
    if (!m) return;
    const u = m.uniforms;
    u.uTime.value += delta;
    u.uPixelRatio.value = gl.getPixelRatio();
    // Dot diameter = one grid step on screen at the camera distance (6), so resolved dots just touch.
    // The visible world height at z=6 with fov 35 is 2*6*tan(17.5deg) = 3.78.
    const spacing = (3.3 / 192) * (field.sparse ? Math.SQRT2 : 1);
    u.uSize.value = (6 * spacing * size.height) / 3.78;
    u.uProgress.value = THREE.MathUtils.damp(u.uProgress.value, progress.current ?? 0, 2.4, delta);
    const offsetX = group.current?.position.x ?? 0;
    const mx = (state.pointer.x * viewport.width) / 2 - offsetX;
    const my = (state.pointer.y * viewport.height) / 2;
    const moved = Math.hypot(mx - last.current.x, my - last.current.y);
    last.current.set(mx, my);
    u.uMouse.value.set(THREE.MathUtils.damp(u.uMouse.value.x, mx, 10, delta), THREE.MathUtils.damp(u.uMouse.value.y, my, 10, delta));
    u.uPush.value = THREE.MathUtils.damp(u.uPush.value, Math.min(1, moved * 12) > 0.02 ? 1 : 0.25, 3, delta);
    if (group.current) {
      const wide = viewport.aspect > 1.05;
      group.current.position.x = THREE.MathUtils.damp(group.current.position.x, wide ? viewport.width * 0.2 : 0, 4, delta);
      // On portrait screens the face moves up, shrinks and dims so the headline stays readable over it.
      group.current.position.y = wide ? -0.05 : viewport.height * 0.12;
      group.current.scale.setScalar(wide ? 1 : 0.78);
      u.uDim.value = wide ? 1 : 0.55;
      group.current.rotation.y = THREE.MathUtils.damp(group.current.rotation.y, state.pointer.x * 0.12, 3, delta);
      group.current.rotation.x = THREE.MathUtils.damp(group.current.rotation.x, -state.pointer.y * 0.06, 3, delta);
    }
  });

  return (
    <group ref={group}>
      <points geometry={geometry}>
        <shaderMaterial ref={mat} vertexShader={vertex} fragmentShader={fragment} uniforms={uniforms}
          transparent depthWrite={false} />
      </points>
    </group>
  );
}

function canRender() {
  if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return false;
  try {
    const c = document.createElement("canvas");
    return !!(c.getContext("webgl2") || c.getContext("webgl"));
  } catch {
    return false;
  }
}

export default function HeroField({ triggerId }: { triggerId: string }) {
  const [field, setField] = useState<Field | null>(null);
  const [fallback, setFallback] = useState(false);
  const progress = useRef(0);

  useEffect(() => {
    if (!canRender()) { setFallback(true); return; }
    let alive = true;
    sampleField(window.innerWidth >= 700).then((f) => alive && setField(f)).catch(() => setFallback(true));
    const intro = { v: 0 };
    let scroll = 0;
    const tween = gsap.to(intro, { v: 0.85, duration: 3.2, ease: "power2.inOut", delay: 0.15,
      onUpdate: () => { progress.current = intro.v + scroll; } });
    const st = ScrollTrigger.create({
      trigger: `#${triggerId}`, start: "top top", end: "center top", scrub: true,
      onUpdate: (self) => { scroll = self.progress * 0.15; progress.current = intro.v + scroll; },
    });
    return () => { alive = false; tween.kill(); st.kill(); };
  }, [triggerId]);

  if (fallback) {
    return (
      // eslint-disable-next-line @next/next/no-img-element
      <img src="/images/particle-face.jpg" alt="" aria-hidden
        className="absolute inset-y-0 right-0 h-full w-full object-cover object-center opacity-45 mix-blend-screen md:w-3/5" />
    );
  }
  if (!field) return null;
  return (
    <Canvas className="!absolute inset-0" dpr={[1, 1.75]} camera={{ position: [0, 0, 6], fov: 35 }}
      gl={{ antialias: false, alpha: true, powerPreference: "high-performance" }} aria-hidden>
      <Points field={field} progress={progress} />
      <AdaptiveDpr pixelated />
    </Canvas>
  );
}
