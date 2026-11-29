// PoC: image-js medianFilter (per-pixel gather through a border callback, then quickselect)
// against rankwise. The cellSize^2 window offsets become frames: views into one padded
// copy of the channel (reflect101 border, image-js's default), on a grid as wide as the
// padded row; the extra 2r columns per row are computed and dropped.
import { Image } from "image-js";
import { best, loadRankwise } from "./common.mjs";

const rw = await loadRankwise();
const THREADS = Number(process.env.RW_THREADS || 1);   // rankwise threads; image-js itself is single-threaded

function reflect101(i, n) {
  if (n === 1) return 0;
  while (i < 0 || i >= n) i = i < 0 ? -i : 2 * n - 2 - i;
  return i;
}

function rwMedianFilter(image, cellSize = 3) {
  const { width: w, height: h, channels } = image;
  const r = (cellSize - 1) / 2, pw = w + 2 * r, ph = h + 2 * r;
  const src = image.getRawImage().data;
  const out = Image.createFrom(image);
  const dst = out.getRawImage().data;
  const pad = new Uint16Array(pw * ph);
  for (let c = 0; c < channels; c++) {
    for (let y = 0; y < ph; y++) {
      const sy = reflect101(y - r, h) * w;
      for (let x = 0; x < pw; x++) pad[y * pw + x] = src[(sy + reflect101(x - r, w)) * channels + c];
    }
    const frames = [];
    const len = (h - 1) * pw + w;            // the last output row ends w pixels in
    for (let dy = 0; dy < cellSize; dy++)
      for (let dx = 0; dx < cellSize; dx++) frames.push(pad.subarray(dy * pw + dx, dy * pw + dx + len));
    const [med] = rw.selectRanks(frames, [(cellSize * cellSize - 1) / 2], { threads: THREADS });
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) dst[(y * w + x) * channels + c] = med[y * pw + x];
  }
  return out;
}

const w = 4000, h = 3000;
console.log(`image-js ${JSON.parse(await (await import("node:fs/promises")).readFile(new URL("./node_modules/image-js/package.json", import.meta.url))).version}, rankwise ${rw.backend}/${rw.isa}, ${w}x${h}, rankwise threads=${THREADS}`);
for (const colorModel of ["GREY", "RGB"]) {
  const img = new Image(w, h, { colorModel });
  const d = img.getRawImage().data;
  let s = 1;
  for (let i = 0; i < d.length; i++) { s = (s * 1103515245 + 12345) >>> 0; d[i] = (i % 251) ^ (s >>> 24) & 0x3f; }
  for (const cellSize of [3, 5, 7]) {
    const reps = cellSize === 3 ? 2 : 1;
    const [ta, a] = best(reps, () => img.medianFilter({ cellSize }));
    const [tb, b] = best(3, () => rwMedianFilter(img, cellSize));
    const ra = a.getRawImage().data, rb = b.getRawImage().data;
    let same = ra.length === rb.length;
    for (let i = 0; same && i < ra.length; i++) same = ra[i] === rb[i];
    console.log(`${colorModel.padEnd(4)} cellSize ${cellSize}: image-js ${ta.toFixed(2)} s, rankwise ${tb.toFixed(3)} s (${(ta / tb).toFixed(0)}x), identical: ${same}`);
  }
}
