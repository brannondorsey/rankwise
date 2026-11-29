// Shared helpers: load rankwise from this repository and time functions.
import { init } from "../../rankwise-js/js/node.js";

export async function loadRankwise() {
  const backend = process.env.RANKWISE_BACKEND || "native";
  const rw = await init({ backend });
  return rw;
}

export function best(reps, f) {
  let t = Infinity, r;
  for (let i = 0; i < reps; i++) {
    const t0 = performance.now();
    r = f();
    t = Math.min(t, performance.now() - t0);
  }
  return [t / 1000, r];
}

export function sameArray(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    const x = a[i], y = b[i];
    if (!(x === y || (Number.isNaN(x) && Number.isNaN(y)))) return false;
  }
  return true;
}
