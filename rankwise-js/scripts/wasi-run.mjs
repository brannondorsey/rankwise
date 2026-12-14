// Cargo runner for wasm32-wasip1 test binaries: runs them under Node's WASI, so the core
// crate's oracle tests check the simd128 kernels against the portable ones bit for bit.
//   CARGO_TARGET_WASM32_WASIP1_RUNNER="node rankwise-js/scripts/wasi-run.mjs"
import { readFile } from "node:fs/promises";
import v8 from "node:v8";
import { WASI } from "node:wasi";

// Node 22's WASI fd_write fast-API callback can start a garbage collection (external memory
// pressure once linear memory has grown by hundreds of MB, as the 65,535-frame oracle test
// does) that crashes V8 walking the optimized frame. The slow call path is safe.
v8.setFlagsFromString("--no-turbo-fast-api-calls");

const [file, ...args] = process.argv.slice(2);
const wasi = new WASI({ version: "preview1", args: [file, ...args], env: process.env, preopens: { ".": "." }, returnOnExit: true });
const module = await WebAssembly.compile(await readFile(file));
const instance = await WebAssembly.instantiate(module, wasi.getImportObject());
process.exitCode = wasi.start(instance);
