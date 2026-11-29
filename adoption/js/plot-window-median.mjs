// PoC: Observable Plot's window transform with reduce: "median" (a moving median: d3.median
// on every window) against rankwise, where the k window offsets are k views of the series.
// Plot's default (strict: false, anchor: "middle") shrinks windows at the ends; those k-1
// points keep d3.median.
import * as Plot from "@observablehq/plot";
import * as d3 from "d3";
import { best, loadRankwise, sameArray } from "./common.mjs";

const rw = await loadRankwise();

// Plot's transform API is internal; call it the way marks do and read the transformed channel.
function plotMedian(values, k) {
  const opts = Plot.windowY({ k, reduce: "median" }, { y: Plot.identity });
  const index = Uint32Array.from(d3.range(values.length));
  const { data } = opts.transform(values, [index]);
  return Float64Array.from(opts.y.transform(data));
}

function rwMedian(values, k) {
  const n = values.length, half = Math.floor(k / 2), lo = half, hi = k - 1 - half;   // anchor middle
  const out = new Float64Array(n);
  const inner = n - k + 1;
  const frames = [];
  for (let j = 0; j < k; j++) frames.push(values.subarray(j, j + inner));
  out.set(rw.median(frames), lo);
  for (let i = 0; i < lo; i++) out[i] = d3.median(values.subarray(0, i + hi + 1));
  for (let i = n - hi; i < n; i++) out[i] = d3.median(values.subarray(i - lo, n));
  return out;
}

const n = 1_000_000;
const values = new Float64Array(n);
let s = 3;
for (let i = 0; i < n; i++) { s = (s * 1103515245 + 12345) >>> 0; values[i] = Math.sin(i / 500) + (s / 2 ** 32 - 0.5); }
for (const k of [7, 25, 101]) {
  const [ta, a] = best(1, () => plotMedian(values, k));
  const [tb, b] = best(3, () => rwMedian(values, k));
  console.log(`Plot.windowY({k: ${k}, reduce: "median"}) over ${n / 1e6}M points: Plot ${ta.toFixed(2)} s, rankwise ${tb.toFixed(3)} s ` +
    `(${(ta / tb).toFixed(0)}x), identical: ${sameArray(a, b)}`);
}
