"use client";

/**
 * "Noise to evidence": a halftone dot field of a human portrait.
 * Every point has a scattered position (an unverified hypothesis) and a target in the portrait
 * (evidence). uProgress blends between them: an intro settles the field partway, scrolling the hero
 * resolves it, and the cursor pushes points out of place (falsification). One draw call, all GPU.
 *
 * Raw WebGL rather than three.js: the scene is one point cloud and one shader, so the engine was
 * ~900 KB of JavaScript for a handful of matrices. The frame loop stops while the hero is off screen or
 * the tab is hidden, and the pixel ratio is capped (lower on phones).
 */
import { useEffect, useRef, useState } from "react";
import { HeroPoster } from "./hero-poster";

const SAMPLE = "/images/particle-face-192.png";
const FOV = 35; // degrees, vertical
const CAMERA_Z = 6;
const VIEW_H = 2 * CAMERA_Z * Math.tan(((FOV / 2) * Math.PI) / 180); // visible world height at z = 0 (3.78)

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
  precision highp float;
  uniform mat4 modelViewMatrix, projectionMatrix;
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
  precision mediump float;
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

/** sRGB hex to linear RGB, matching how the original three.js Color uniforms reached the shader. */
function linear(hex: string): [number, number, number] {
  const n = parseInt(hex.slice(1), 16);
  const f = (c: number) => { c /= 255; return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4); };
  return [f((n >> 16) & 255), f((n >> 8) & 255), f(n & 255)];
}

const damp = (a: number, b: number, lambda: number, dt: number) => a + (b - a) * (1 - Math.exp(-lambda * dt));
const easeInOutQuad = (t: number) => (t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2);

function perspective(fovDeg: number, aspect: number, near: number, far: number) {
  const f = 1 / Math.tan(((fovDeg / 2) * Math.PI) / 180);
  const nf = 1 / (near - far);
  return new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, 2 * far * near * nf, 0]);
}

/** View (camera at z = CAMERA_Z) x translate(px, py) x rotateX(rx) x rotateY(ry) x scale(s), column-major. */
function modelView(px: number, py: number, rx: number, ry: number, s: number) {
  const cx = Math.cos(rx), sx = Math.sin(rx), cy = Math.cos(ry), sy = Math.sin(ry);
  // Rx * Ry, as three.js Euler order XYZ with z = 0
  return new Float32Array([
    cy * s, sx * sy * s, -cx * sy * s, 0,
    0, cx * s, sx * s, 0,
    sy * s, -sx * cy * s, cx * cy * s, 0,
    px, py, -CAMERA_Z, 1,
  ]);
}

function compile(gl: WebGLRenderingContext, type: number, src: string) {
  const sh = gl.createShader(type)!;
  gl.shaderSource(sh, src);
  gl.compileShader(sh);
  if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(sh) ?? "shader");
  return sh;
}

/** Sets up the program and buffers, then runs the frame loop. Returns a disposer. */
function run(canvas: HTMLCanvasElement, field: Field, opts: { maxDpr: number; triggerId: string }) {
  const gl = canvas.getContext("webgl", {
    alpha: true, antialias: false, depth: false, powerPreference: opts.maxDpr > 1.25 ? "high-performance" : "default",
  });
  if (!gl) throw new Error("webgl");
  const prog = gl.createProgram()!;
  gl.attachShader(prog, compile(gl, gl.VERTEX_SHADER, vertex));
  gl.attachShader(prog, compile(gl, gl.FRAGMENT_SHADER, fragment));
  gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog) ?? "link");
  gl.useProgram(prog);

  const buffers: WebGLBuffer[] = [];
  const attr = (name: string, data: Float32Array, size: number) => {
    const loc = gl.getAttribLocation(prog, name);
    if (loc < 0) return;
    const b = gl.createBuffer()!;
    buffers.push(b);
    gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 0, 0);
  };
  attr("aTarget", field.target, 3);
  attr("aScatter", field.scatter, 3);
  attr("aLum", field.lum, 1);
  attr("aSeed", field.seed, 1);
  attr("aRed", field.red, 1);

  const u = (n: string) => gl.getUniformLocation(prog, n);
  const U = {
    time: u("uTime"), progress: u("uProgress"), push: u("uPush"), size: u("uSize"), pixelRatio: u("uPixelRatio"),
    mouse: u("uMouse"), dim: u("uDim"), color: u("uColor"), signal: u("uSignal"),
    mv: u("modelViewMatrix"), proj: u("projectionMatrix"),
  };
  gl.uniform3fv(U.color, linear("#f2f2f4"));
  gl.uniform3fv(U.signal, linear("#ff4a2b"));
  gl.disable(gl.DEPTH_TEST);
  gl.enable(gl.BLEND);
  gl.blendEquation(gl.FUNC_ADD);
  gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
  gl.clearColor(0, 0, 0, 0);

  // CSS size from layout; backing store at a capped device pixel ratio.
  let w = 1, h = 1, dpr = 1;
  const resize = () => {
    const r = canvas.getBoundingClientRect();
    w = Math.max(1, r.width); h = Math.max(1, r.height);
    dpr = Math.min(Math.max(window.devicePixelRatio || 1, 1), opts.maxDpr);
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.uniformMatrix4fv(U.proj, false, perspective(FOV, w / h, 0.1, 2000));
  };
  resize();
  const ro = new ResizeObserver(resize);
  ro.observe(canvas);

  // Pointer in normalised device coordinates over the canvas (centre until it first moves, as in R3F).
  const pointer = { x: 0, y: 0 };
  const onPointer = (e: PointerEvent) => {
    const r = canvas.getBoundingClientRect();
    pointer.x = ((e.clientX - r.left) / r.width) * 2 - 1;
    pointer.y = -((e.clientY - r.top) / r.height) * 2 + 1;
  };
  window.addEventListener("pointermove", onPointer, { passive: true });

  // Scroll progress over the hero: 0 when its top meets the viewport top, 1 when its centre does.
  const hero = document.getElementById(opts.triggerId);
  const scrollProgress = () => {
    if (!hero) return 0;
    const r = hero.getBoundingClientRect();
    return Math.min(1, Math.max(0, -r.top / (r.height / 2)));
  };

  const s = { progress: 0, push: 0, mx: 9, my: 9, lastX: 9, lastY: 9, gx: 0, rx: 0, ry: 0, time: 0 };
  const born = performance.now();
  const spacing = (3.3 / 192) * (field.sparse ? Math.SQRT2 : 1);
  let raf = 0, last = 0, visible = true;

  const frame = (now: number) => {
    raf = 0;
    const dt = Math.min(0.1, last ? (now - last) / 1000 : 1 / 60);
    last = now;
    s.time += dt;

    // The intro settles the field to 0.85 over 3.2 s (after 0.15 s); scrolling the hero adds the last 0.15.
    const t = Math.min(1, Math.max(0, ((now - born) / 1000 - 0.15) / 3.2));
    s.progress = damp(s.progress, 0.85 * easeInOutQuad(t) + scrollProgress() * 0.15, 2.4, dt);

    const aspect = w / h;
    const vw = VIEW_H * aspect;
    const wide = aspect > 1.05;
    s.gx = damp(s.gx, wide ? vw * 0.2 : 0, 4, dt);
    // On portrait screens the face moves up, shrinks and dims so the headline stays readable over it.
    const gy = wide ? -0.05 : VIEW_H * 0.12;

    const mx = (pointer.x * vw) / 2 - s.gx;
    const my = (pointer.y * VIEW_H) / 2;
    const moved = Math.hypot(mx - s.lastX, my - s.lastY);
    s.lastX = mx; s.lastY = my;
    s.mx = damp(s.mx, mx, 10, dt);
    s.my = damp(s.my, my, 10, dt);
    s.push = damp(s.push, Math.min(1, moved * 12) > 0.02 ? 1 : 0.25, 3, dt);
    s.ry = damp(s.ry, pointer.x * 0.12, 3, dt);
    s.rx = damp(s.rx, -pointer.y * 0.06, 3, dt);

    gl.uniform1f(U.time, s.time);
    gl.uniform1f(U.progress, s.progress);
    gl.uniform1f(U.push, s.push);
    // Dot diameter = one grid step on screen at the camera distance, so resolved dots just touch.
    gl.uniform1f(U.size, (CAMERA_Z * spacing * h) / VIEW_H);
    gl.uniform1f(U.pixelRatio, dpr);
    gl.uniform1f(U.dim, wide ? 1 : 0.55);
    gl.uniform2f(U.mouse, s.mx, s.my);
    gl.uniformMatrix4fv(U.mv, false, modelView(s.gx, gy, s.rx, s.ry, wide ? 1 : 0.78));

    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.drawArrays(gl.POINTS, 0, field.count);
    if (visible && !document.hidden) raf = requestAnimationFrame(frame);
  };
  const start = () => { if (!raf && visible && !document.hidden) { last = 0; raf = requestAnimationFrame(frame); } };
  const stop = () => { if (raf) cancelAnimationFrame(raf); raf = 0; };

  // Draw only while the hero is on screen and the tab is visible; otherwise the GPU stays idle.
  const io = new IntersectionObserver(([e]) => { visible = !!e?.isIntersecting; if (visible) start(); else stop(); });
  io.observe(canvas);
  const onVisibility = () => (document.hidden ? stop() : start());
  document.addEventListener("visibilitychange", onVisibility);
  start();

  return () => {
    stop();
    io.disconnect();
    ro.disconnect();
    window.removeEventListener("pointermove", onPointer);
    document.removeEventListener("visibilitychange", onVisibility);
    buffers.forEach((b) => gl.deleteBuffer(b));
    gl.deleteProgram(prog);
    gl.getExtension("WEBGL_lose_context")?.loseContext();
  };
}

function canRender() {
  try {
    return !!document.createElement("canvas").getContext("webgl");
  } catch {
    return false;
  }
}

export default function HeroField({ triggerId }: { triggerId: string }) {
  // Client-only component (ssr: false), so the WebGL probe can run during the first render.
  const [fallback, setFallback] = useState(() => !canRender());
  const [ready, setReady] = useState(false);
  const canvas = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const el = canvas.current;
    if (fallback || !el) return;
    let alive = true;
    let dispose: (() => void) | undefined;
    const small = window.innerWidth < 700;
    const lowDpr = small || window.matchMedia("(pointer: coarse)").matches;
    sampleField(!small)
      .then((f) => {
        if (!alive) return;
        // Halftone dots are soft discs, so a capped pixel ratio costs little sharpness and a lot of fill rate.
        dispose = run(el, f, { maxDpr: lowDpr ? 1.25 : 1.5, triggerId });
        setReady(true);
      })
      .catch(() => { if (alive) setFallback(true); });
    return () => { alive = false; dispose?.(); };
  }, [triggerId, fallback]);

  if (fallback) return <HeroPoster />;
  return <canvas ref={canvas} aria-hidden className={`absolute inset-0 h-full w-full ${ready ? "hero-canvas" : "opacity-0"}`} />;
}
