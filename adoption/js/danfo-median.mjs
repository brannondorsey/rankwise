// PoC: danfo.js DataFrame.median({ axis: 1 }) (row-wise, the default) against rankwise.
// The rankwise path pulls each column out as a Float64Array (timed) and reduces the list of
// columns with nanmedian (danfo drops missing values per row before mathjs' median).
import dfd from "danfojs";
import { best, loadRankwise, sameArray } from "./common.mjs";

const rw = await loadRankwise();
for (const [rows, cols] of [[200_000, 5], [200_000, 31]]) {
  const data = [];
  let s = 7;
  for (let i = 0; i < rows; i++) {
    const row = new Array(cols);
    for (let j = 0; j < cols; j++) { s = (s * 1103515245 + 12345) >>> 0; row[j] = (s % 1e6) / 1e3; }
    if (i % 97 === 0) row[i % cols] = NaN;
    data.push(row);
  }
  const df = new dfd.DataFrame(data);
  const [ta, a] = best(1, () => df.median({ axis: 1 }));
  const [tb, b] = best(3, () => {
    const colsArr = df.columns.map((c) => Float64Array.from(df[c].values));
    return new dfd.Series(rw.nanmedian(colsArr), { index: df.index });
  });
  console.log(`danfo ${rows} x ${cols}: df.median({axis:1}) ${ta.toFixed(2)} s, rankwise (incl. column extraction) ${tb.toFixed(3)} s ` +
    `(${(ta / tb).toFixed(0)}x), identical: ${sameArray(a.values, Array.from(b.values))}`);
}
