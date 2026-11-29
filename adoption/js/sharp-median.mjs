// PoC: sharp's .median(size) (libvips' rank filter) against the rankwise window-offset
// median used for image-js, on the same 8-bit image.
import sharp from "sharp";
import { best, loadRankwise } from "./common.mjs";

const rw = await loadRankwise();
sharp.concurrency(1);
const w = 4000, h = 3000;
const raw = new Uint8Array(w * h);
let s = 1;
for (let i = 0; i < raw.length; i++) { s = (s * 1103515245 + 12345) >>> 0; raw[i] = (i % 251) ^ (s >>> 24) & 0x3f; }

function rwMedian(src, size) {
  const r = (size - 1) / 2, pw = w + 2 * r, ph = h + 2 * r;
  const pad = new Uint16Array(pw * ph);
  const clamp = (v, n) => (v < 0 ? 0 : v >= n ? n - 1 : v);    // libvips extends with copies of the edge
  for (let y = 0; y < ph; y++) for (let x = 0; x < pw; x++) pad[y * pw + x] = src[clamp(y - r, h) * w + clamp(x - r, w)];
  const len = (h - 1) * pw + w, frames = [];
  for (let dy = 0; dy < size; dy++) for (let dx = 0; dx < size; dx++) frames.push(pad.subarray(dy * pw + dx, dy * pw + dx + len));
  const [med] = rw.selectRanks(frames, [(size * size - 1) / 2]);
  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) out[y * w + x] = med[y * pw + x];
  return out;
}

for (const size of [3, 5, 7]) {
  let ta = Infinity, a;
  for (let i = 0; i < 3; i++) {
    const t0 = performance.now();
    a = await sharp(raw, { raw: { width: w, height: h, channels: 1 } }).median(size).toColourspace("b-w").raw().toBuffer();
    ta = Math.min(ta, performance.now() - t0);
  }
  const [tb, b] = best(3, () => rwMedian(raw, size));
  let diff = 0;
  for (let i = 0; i < b.length; i++) if (a[i] !== b[i]) diff++;
  console.log(`sharp .median(${size}) on ${w}x${h} u8, one thread: sharp ${(ta / 1000).toFixed(3)} s, rankwise ${tb.toFixed(3)} s ` +
    `(${(ta / 1000 / tb).toFixed(1)}x), differing pixels: ${diff}`);
}
