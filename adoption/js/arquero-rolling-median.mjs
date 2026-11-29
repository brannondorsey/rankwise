// PoC: Arquero's rolling median, derive({ m: aq.rolling(d => op.median(d.y), [-h, h]) }) (frames
// shrink at the ends, like Plot) against rankwise on k shifted views of the column.
import * as aq from "arquero";
import * as d3 from "d3";
import { best, loadRankwise, sameArray } from "./common.mjs";

const rw = await loadRankwise();
const n = 1_000_000;
const y = new Float64Array(n);
let s = 5;
for (let i = 0; i < n; i++) { s = (s * 1103515245 + 12345) >>> 0; y[i] = Math.cos(i / 300) + (s / 2 ** 32 - 0.5); }
const dt = aq.table({ y });

function rwRolling(values, h) {
  const k = 2 * h + 1, inner = values.length - k + 1, out = new Float64Array(values.length);
  const frames = [];
  for (let j = 0; j < k; j++) frames.push(values.subarray(j, j + inner));
  out.set(rw.median(frames), h);
  for (let i = 0; i < h; i++) out[i] = d3.median(values.subarray(0, i + h + 1));
  for (let i = values.length - h; i < values.length; i++) out[i] = d3.median(values.subarray(i - h));
  return out;
}

for (const h of [3, 12, 50]) {
  const [ta, a] = best(1, () => dt.params({ h }).derive({ m: aq.rolling((d) => aq.op.median(d.y), [-h, h]) }).array("m"));
  const [tb, b] = best(3, () => rwRolling(y, h));
  console.log(`arquero rolling median, window ${2 * h + 1}, ${n / 1e6}M rows: arquero ${ta.toFixed(2)} s, rankwise ${tb.toFixed(3)} s ` +
    `(${(ta / tb).toFixed(0)}x), identical: ${sameArray(Float64Array.from(a), b)}`);
}
