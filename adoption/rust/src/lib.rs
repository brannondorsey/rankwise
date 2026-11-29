//! Shared timing helpers for the PoCs.
use std::time::Instant;

/// Best wall time of `reps` runs, in seconds, and the last result.
pub fn best<R>(reps: usize, mut f: impl FnMut() -> R) -> (f64, R) {
    let mut best = f64::INFINITY;
    let mut out = None;
    for _ in 0..reps {
        let t = Instant::now();
        let r = f();
        best = best.min(t.elapsed().as_secs_f64());
        out = Some(r);
    }
    (best, out.unwrap())
}
