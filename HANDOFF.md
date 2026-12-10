# rankwise: handoff after v0.1 implementation

**Owner:** Brannon Dorsey · **Written:** 2026-11-09 · **State:** v0.1 feature-complete on `main`;
CI covers Linux x86-64/aarch64, macOS arm64 and Windows. Not published; names not registered.

Read this first, then the scope doc (*rankwise — Scope & Case Studies*, ask Brannon) and the
original handoff (Brannon has it; its §4 facts are all folded into [docs/conformance.md](docs/conformance.md)).

---

## 0. TL;DR

1. **Done.** Every v0.1 scope item: `select_ranks`, median, 13 NumPy quantile methods,
   min/max/ptp, arg-variants, trimmed mean/IQR/MAD, five rejection algorithms with
   astropy/Siril/PixInsight presets, NaN and `nodata`, f32/f64/u16 (u8 widened), any axis or
   frame lists, n ≤ 512, AVX-512/AVX2/NEON/portable chosen at runtime. Rust crate, C ABI +
   header, abi3 Python wheel. 1,178 conformance tests pass on every ISA.
2. **Speed (one core, AVX-512, vs the fastest alternative):** sigma clip 20×, median 22×
   (31 × 2048²); ≥ 7.2× at every depth 8–511; real GEFS quantiles 76×; real Landsat uint16
   nodata median 25×; end to end with FITS reads 8–13×. Targets were ≥ 5×.
3. **Real-data validation done:** CCD calibration frames (3 × 16.8 Mpx stacks) give masks
   identical to astropy and ccdproc on every pixel; Siril 1.2.1 presets match except exact
   ties (documented, `precision="f32"` reproduces them). Power-of-two strides: 1.07–1.29× of
   padded frames at every depth (was up to 1.92×).
4. **Before 0.1.0 can ship** (§4): validation against Siril 1.4 / DSS / PixInsight on real
   light frames, desktop CPUs (Zen 4/5, AVX2-only Intel, Apple M), the PCL license check, a
   legal review (TI US9665542), and Brannon registering the names.

## 1. Working agreements for this repo

* For v0.1 Brannon said: **commit and push straight to `main`, no PRs, don't register the
  crate/PyPI names.** Ask before changing either.
* Never write "identical" in docs without a conformance run showing it.
* Licensing: no Siril (GPLv3) code; check the PCL license before porting from PixInsight;
  implement from docs plus black-box comparison; keep [docs/design.md](docs/design.md)'s
  provenance table current.
* Results must stay **bit-identical across ISAs and thread counts** (the Rust oracle test
  enforces it): no FMA, sums through the 4-accumulator `acc4` keyed by `k % 4`.
* Out-of-scope work goes in a GitHub issue labelled `v0.2` (none filed yet; list in §5).
* Brannon wants short updates, and screenshots for anything visual.

## 2. Repo map

| Path | What |
|---|---|
| `rankwise/` | Core crate. `build.rs` emits register-resident networks (n = 2..32) to `$OUT_DIR/unrolled.rs`. |
| `rankwise/src/simd/` | `Vector` trait; `avx512.rs`, `avx2.rs`, `neon.rs`, `scalar.rs` (portable, AVX2 lane counts); `resolve_isa`, `set_isa_override`. |
| `rankwise/src/netgen.rs`, `net.rs` | Batcher networks, rank pruning (backwards liveness), bitonic merge; `NetPlan` = Trivial / Unrolled / Hybrid / Interp. |
| `rankwise/src/plan.rs` | Validation, ISA resolution, staging decision (`DEEP_STAGE = 96`, `CONFLICT_STAGE = 48`), threading, `describe()`. |
| `rankwise/src/engine.rs` | Per-block pipeline: load/stage, normalize, NaN/nodata masks, sort/select, epilogues. |
| `rankwise/src/clip.rs` | Rejection: per-lane rank bounds, sigma/MAD/median-sigma/winsorized/percentile, astropy final mask. |
| `rankwise/src/quantile.rs`, `spec.rs` | NumPy/SciPy quantile arithmetic; every op, option and preset type. |
| `rankwise/src/arch.rs` | `#[target_feature]` entry points per ISA × dtype (`entries!` macro). |
| `rankwise/tests/` | `networks.rs` (0-1 principle, n ≤ 20, exhaustive), `oracle.rs` (every ISA vs scalar oracle, bit for bit). |
| `rankwise-capi/` | `rw_*` C ABI, `catch_unwind` everywhere, `include/rankwise.h` (cbindgen 0.29.4; CI diffs it). |
| `rankwise-py/` | PyO3 0.30 abi3-py39 extension (`src/lib.rs`) + NumPy-style API (`python/rankwise/__init__.py`). |
| `rankwise-js/` | The `@rankwise-js/rankwise` npm package, two backends behind one API. Rust: `src/request.rs` (the f64 request format both share), `src/wasm.rs` (raw `rw_*` exports, no wasm-bindgen), `src/node.rs` (napi-rs addon, `--features node`, bounds-checked segmented addresses). JS: `js/core.js` (NumPy-style API, engine-agnostic), `js/wasm.js` + `js/native.js` (engines), `js/node.js` (Node/Bun/Deno entry: addon first, WebAssembly fallback), `js/rankwise.js` (browser entry), `js/platforms.js` (addon platforms). `scripts/build.mjs` (`dist/*.wasm`, `--native` → `npm/<platform>/`), `scripts/pack.mjs` (release tarballs, injects `optionalDependencies`), `test/` (fixtures, API, conformance, install-from-registry, Chromium), `bench/bench.mjs`. Design and numbers: [docs/javascript.md](docs/javascript.md). |
| `conformance/` | pytest suite vs pinned NumPy 2.5.3, SciPy 1.18.1, astropy 8.0.2; Siril preset checks; C ABI vs Python. |
| `bench/` | One-core benchmarks → `bench/results/*.json` → `figures.py` (charts) and `report.py` (`docs/benchmarks.md`). |
| `examples/` | `c/stack.c`, `python/astro_demo.py` (README hero, comparison and rejection images), `js/` (Node stacking, Bun server, worker threads, browser page). |
| `docs/` | `design.md` (architecture + provenance), `conformance.md`, `presets.md`, generated `benchmarks.md`, `diagrams.py` → SVGs. |

## 3. How to build, test and benchmark

```bash
cargo run --release -q -p rankwise --example describe     # ISAs this CPU has, networks chosen
cargo test --release -p rankwise --features ndarray       # 0-1 principle + oracle on every ISA
RANKWISE_ISA=scalar cargo test --release -p rankwise --test oracle
cargo test --release -p rankwise-capi
cargo fmt --all --check && cargo clippy --workspace --all-targets --features rankwise/ndarray -- -D warnings

pip install -r conformance/requirements.txt
maturin build --release -m rankwise-py/Cargo.toml -o dist && pip install --find-links dist rankwise
python -m pytest conformance -q                           # 1,178 tests, ~1.5 min

pip install -r bench/requirements.txt                     # read its header: two packages need --no-deps
bash bench/run_all.sh                                     # pins taskset -c 1, then charts + report
```

JavaScript (`rustup target add wasm32-unknown-unknown wasm32-wasip1`; Node 18+, Bun, Deno):

```bash
node rankwise-js/scripts/build.mjs --all [--dev]        # dist/*.wasm + npm/<platform>/ addon (--dev: `ci` profile, no fat LTO)
node rankwise-js/test/package.test.mjs                  # pack, local registry, npm/bun install, run, bundle
python rankwise-js/test/make_fixtures.py                # needs conformance/requirements.txt
node rankwise-js/test/api.test.mjs && node rankwise-js/test/conformance.test.mjs   # also bun / deno run -A
NODE_PATH=$(npm root -g) node rankwise-js/test/browser.mjs                          # headless Chromium
RUSTFLAGS="-C target-feature=+simd128" CARGO_TARGET_WASM32_WASIP1_RUNNER="node $PWD/rankwise-js/scripts/wasi-run.mjs" \
  cargo test --release -p rankwise --target wasm32-wasip1  # oracle tests on simd128
cd rankwise-js && npm install && taskset -c 1 node bench/bench.mjs --json ../bench/results/js_node.json
```

NEON on an x86 box: `apt-get install qemu-user gcc-aarch64-linux-gnu libc6-dev-arm64-cross`,
`rustup target add aarch64-unknown-linux-gnu`, set
`CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc` and
`CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUNNER="qemu-aarch64 -L /usr/aarch64-linux-gnu"`, then
`cargo test --release -p rankwise --target aarch64-unknown-linux-gnu`. CI also runs native
aarch64 Linux and macOS arm64. MSRV is 1.89 (checked in CI).

### Releasing

`release.yml` runs on `v*` tags: it checks the tag matches the workspace version, builds
wheels and the sdist (`wheels.yml`), then publishes to PyPI, crates.io and npm with trusted
publishing (OIDC). The repo stores no registry tokens. One-time setup per registry:

* **crates.io**: the first `cargo publish -p rankwise` is manual (trusted publishing needs
  the crate to exist). Then crate Settings → Trusted Publishing: repo `brannondorsey/rankwise`,
  workflow `release.yml`, environment `crates-io`.
* **PyPI**: project (or pending publisher) Settings → Publishing → GitHub: repo
  `brannondorsey/rankwise`, workflow `release.yml`, environment `pypi`.
* **npm**: everything lives in the `@rankwise-js` scope, because someone else holds the
  unscoped `rankwise`. `npm.yml` builds `@rankwise-js/rankwise` and the five
  `@rankwise-js/<platform>` addon packages; `release.yml` publishes the platform packages, then
  the main one, skipping versions already on npm. One-time setup: create the `@rankwise-js` org
  (free, public); publish a `0.0.1` placeholder of each of the six names by hand (trusted
  publishing needs the packages to exist; `platformManifest(key, "0.0.1")` writes a platform
  one); then each package's Settings → Trusted Publisher → GitHub Actions: repo
  `brannondorsey/rankwise`, workflow `release.yml`, environment `npm`. Only `pack.mjs` output
  is publishable: the checkout's `package.json` is `private` and lacks the
  `optionalDependencies`, so `npm publish` from `rankwise-js/` fails instead of shipping a
  package without addons. If npm ever transfers the unscoped `rankwise`, publish there and
  deprecate the scoped name with a pointer.

Optionally add required reviewers to the `pypi`, `crates-io` and `npm` environments in the repo
settings so a pushed tag waits for approval before publishing.

To retry npm without republishing Python or Rust, run the **Release** workflow manually on
`main` (`gh workflow run release.yml --ref main`). It rebuilds the npm packages from that ref
and publishes its current package version, skipping versions already on npm. Do not move an
existing release tag to retry publishing.

## 4. Open items, in priority order

Each has a recommendation; go ahead with it unless Brannon says otherwise.

| # | Item | State | Recommendation |
|---|---|---|---|
| 1 | **M7 validation on real light frames** | Done on real calibration frames (`bench/ccd_real.py`: astropy and ccdproc identical, Siril 1.2.1 presets per docs/presets.md). Not done: real registered light frames, Siril 1.4, DSS, PixInsight. | Get a registered light set from Brannon; extend `bench/ccd_real.py` (it already drives `siril-cli` with `-rejmaps`). |
| 2 | **Desktop CPUs** | All numbers are from one 2.1 GHz Xeon cloud VM with bursty noise (back-to-back runs vary 11–16 ns/px). | Run `bench/run_all.sh` on Zen 4/5, an AVX2-only Intel and an Apple M chip; commit each JSON with its machine block; extend `report.py` to show a per-CPU table. |
| 3 | **Power-of-two strides** | Fixed for NumPy's 2 MiB pages: skewed reads (8–47 frames) and staging (48+) give 1.07–1.29× of padded frames (`bench/stride.py`, design.md). With 4 KiB pages a 1.3× gap at 31 frames remains, cause unknown (no perf counters on the VM). | Profile the 4 KiB case on a machine with `perf` (L1 vs L2 vs 4K aliasing); `cargo run --release --example stridebench -- 31 1024 0 auto 0` reproduces it. |
| 4 | **Landsat** | Done with real data via Microsoft Planetary Computer (no AWS credentials needed). | — |
| 5 | **End-to-end with file reads** | Done (`bench/e2e.py`): reading 31 FITS files takes 0.11 s, more than rankwise's median. | A faster reader (fitsio, or memory-mapped native-endian files) would show more of the kernel's gain. |
| 6 | **Siril presets** | sigma, median-sigma, percentile identical on synthetic data; on real frames one exact tie per 16.8 Mpx stack goes the other way in f64 (Siril computes in float32; `precision="f32"` matches every pixel). Winsorized 99.8% at 10 frames, small-stack gap as documented. k-MAD (`rej a`) not reproduced; `preset="siril", method="mad"` raises. | Retest against Siril 1.4 before more black-box work. Do not read Siril source. |
| 7 | **PixInsight winsorized preset** | Implemented from PCL's public docs (Sn·1.1926 start, cutoff 5); never run against PixInsight. | Check the PCL license, then validate on Brannon's PixInsight install or drop the preset from 0.1.0. |
| 8 | **Legal** | Design log notes TI US9665542 (different method). | Brannon arranges review before 1.0. |
| 9 | **Release** | `release.yml` publishes `v*` tags to PyPI (wheels + sdist from `wheels.yml`), crates.io and npm (packages from `npm.yml`) via trusted publishing; no secrets. Names not yet claimed. | Claim the names (§3, Releasing), add the trusted publishers, tag `v0.1.0`, move the CHANGELOG entry out of "unreleased". capi stays unpublished. |
| 11 | **JavaScript** | Done: simd128 backend; `rankwise-js` with a Node-API addon (preferred in Node/Bun/Deno) and WebAssembly (browsers, fallback); identical to NumPy on Node, Bun, Deno (native + wasm) and Chromium; install flow tested against a local registry; `npm.yml` builds all platform packages. Not done: Firefox, Safari; addon not run on macOS/Windows/arm64 except in CI; `@rankwise-js` scope not yet claimed. | Claim `@rankwise-js` and do the first npm release by hand (§3, Releasing). Do **not** add `optionalDependencies` to the repo's `package.json` (until the scope is owned that invites dependency confusion, and the checkout stays unpublishable); `pack.mjs` injects them. musl and other platforms fall back to WebAssembly; add them to `js/platforms.js` + `npm.yml` if users ask. |
| 10 | Known differences | Signed-zero sign bit (x86 vs NEON min/max); `median(out=float64)` on f32 averages in f32; `trimmed_mean` more accurate than SciPy's f32; `nanarg*` all-NaN returns −1 (+ `strict=True`). All in [docs/conformance.md](docs/conformance.md#known-differences). | Leave unless a user needs it; −0 canonicalization would cost a blend per output. |

## 5. v0.2 backlog (from the scope doc; file as `v0.2` issues)

* Rolling windows and grouped reductions.
* ~~Weighted median and quantiles.~~ Done: NumPy's `weights=` (`method="inverted_cdf"`),
  frame indices carried through the network (`wquant.rs`).
* More than 512 frames (`MAX_FRAMES` in `lib.rs`; the hybrid network and tile sizes assume it).
* Linear-fit clipping and generalized ESD. These break v0.1's "kept is exactly
  `v_lo <= x <= v_hi`" rescan trick, so frame identity has to ride through the network.
* R and Julia bindings (the C ABI is the base), xarray/dask helpers, and a Siril script.
* A threaded WebAssembly build (`+atomics`, nightly `build-std`, cross-origin isolation in
  browsers); today JS scales with one instance per worker (`examples/js/node-parallel.mjs`).

## 6. Things that cost time and aren't obvious

* **NumPy's quantile arithmetic depends on how `q` and `out=` are passed.** The original
  handoff said `out=` means "float64 math, rounded once"; that holds only for the `t < 0.5`
  branch. NumPy's `_lerp` does the `t >= 0.5` subtraction in `out.dtype`.
* **`np.nanmedian` on ndim ≥ 2** goes through `np.ma.median` and computes `(x + x) / 2` for odd
  counts (overflows to inf above FLT_MAX/2). **`scipy.stats.iqr`** uses `scipy.stats.quantile`,
  not NumPy's, and its normal constant is 1.3489795003921636.
* **Power-of-two penalty depends on page size.** L2 is physically indexed; NumPy madvises big
  arrays onto 2 MiB transparent huge pages, which keeps the conflict. A test that allocates
  with 4 KiB pages will not reproduce it.
* **Register budget.** Unrolled networks stop at 32 because AVX-512 has 32 zmm registers;
  `Vector::UNROLL` per ISA (AVX-512 32, AVX2 16, NEON 24, portable 0) picks unrolled vs
  interpreted. `MAXL = 32` lanes is the widest block (u16 on AVX-512).
* **The cloud VM is noisy.** rankwise rows are best of 7; competitors best of 2–3. Pin with
  `taskset` and set every `*_NUM_THREADS=1` before imports (`bench/common.py` does this).
* **Tooling quirks.** `siril-cli -d DIR -s /abs/path/script.ssf` (relative script paths fail).
  `imcombiners`/`ccdproc` depend on `pims`, which fails to build on Python 3.13: install them
  with `--no-deps`. The capi crate must not build an rlib named `rankwise` (it collides with
  the core crate), so it is cdylib + staticlib with `doctest = false`. Windows skips the
  Unix-only C example test.
* **GEFS data** comes from `https://data.dynamical.org/noaa/gefs/forecast-35-day/latest.zarr`
  (needs `aiohttp`); `bench/gefs.py` caches a 310 MB `.npz` in `bench/data/` (gitignored) and
  `--figures-only` redraws the charts from the cache.
* **NumPy places large arrays 16 bytes into a cache line**; rankwise starts each row with a
  short head block so full blocks are vector-aligned (measured within noise here, kept for
  other CPUs).
* **Closures inside `#[target_feature]` functions may not inline** and then lose the target
  features: a closure in the skewed-read loop made it 3× slower. Use `macro_rules!` for
  per-block helpers. A runtime branch in the block loop cost the direct path 6%; the skewed
  path is a separate `const SKEW: bool` instantiation.
* **No runtime `match` inside per-frame loops.** `match job.missing` inside the load loop
  compiled to a jump table per frame (three taken branches per frame with the normalization
  check), about as costly as the loads; `by_missing!` in `engine.rs` resolves the mode once
  per block. Likewise, calls from AVX-512 code into helpers LLVM left out of line (iterator
  adapters, `copy_from_slice`) cost a `vzeroupper` and a spill of every live register: use
  indexed loops in kernels.
* **Build time grows with the per-ISA block loop.** Everything inlined into `run_avx512` & co.
  is one huge LLVM function; adding the paired clip code to it took the build from ~6 to
  20+ minutes. Kernels big enough to amortize a call per block (networks, clipping) are
  separate `#[target_feature]` functions per vector type (`SortVec`).
* **Measure with interleaved rounds.** This VM's noise comes in bursts of seconds; `stride.py`
  and `sweep.py` alternate configurations within rounds and keep each one's best. A/B two
  builds with two `stridebench` binaries in the same loop.
* **ccdproc 2.5 clips through astropy's pure-Python path** (callable `func`/`dev_func`,
  `maxiters=1`), which counts passes like the C path at `maxiters=1` but not at 0 or 2+.
* **Data sources that work from this VM:** Landsat via Planetary Computer (`pystac-client`,
  `planetary-computer`, `rasterio`); CCD frames from Zenodo 3245296; GEFS from dynamical.org.
  All cache under `bench/data/` (gitignored).
* **Native addon debug builds** overflow Node's 8 MB main-thread stack (unoptimized kernels);
  `scripts/build.mjs` always builds optimized code (`--dev` uses the `ci` profile: release without fat LTO).
* **The registry test serves from its own event loop**: installs there must be async
  (`execFileSync` deadlocks).
* **WebAssembly tiering.** V8 runs wasm in its baseline compiler until a hot function is
  optimized in the background, and a running call never switches over. One huge inlined
  function per ISA kept calls 3–4× slow; on wasm the per-block helpers and networks are
  `inline(never)` (`cfg_attr`, native unchanged). Check `node --no-liftoff` when a wasm
  benchmark looks slow, and warm up before timing. Uint8 `out` arrays are boolean in the core;
  the JS layer writes uint16 and narrows.
* **Charts** use `bench/figures.py`'s `THEMES` (light/dark), Inter, and `headline()`; README
  images are `<picture>` pairs. Regenerate both themes when changing any chart.

## 7. Suggested first session

1. `cargo test` + conformance on your machine to confirm a clean baseline.
2. Items 1–2 if Brannon can provide light frames and hardware; item 3's 4 KiB case if you have
   `perf`; otherwise the v0.2 backlog.
3. File the §5 backlog as `v0.2` issues once Brannon confirms he wants issues created.
