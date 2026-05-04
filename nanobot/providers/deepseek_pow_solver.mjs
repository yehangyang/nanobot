// Called from Python subprocess:
// node deepseek_pow_solver.js <challenge> <salt> <difficulty> <expire_at>
// Outputs JSON: {"answer": 12345}
import { readFileSync } from 'fs';
import { createRequire } from 'module';
import { fileURLToPath } from 'url';
import path from 'path';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const wasmPath = path.join(__dirname, 'deepseek_pow.wasm');
const wasmBuffer = readFileSync(wasmPath);

const { instance } = await WebAssembly.instantiate(wasmBuffer, {
  wbg: { __wbindgen_throw: (ptr, len) => { throw new Error('wasm throw'); } }
});

const { memory, wasm_solve,
        __wbindgen_add_to_stack_pointer, __wbindgen_export_0 } = instance.exports;

const enc = new TextEncoder();
let WASM_VECTOR_LEN = 0;

function passStr(str) {
  const buf = enc.encode(str);
  const ptr = __wbindgen_export_0(buf.length, 1) >>> 0;
  new Uint8Array(memory.buffer).set(buf, ptr);
  WASM_VECTOR_LEN = buf.length;
  return ptr;
}

const [challenge, salt, difficulty, expireAt] = process.argv.slice(2);
const prefix = `${salt}_${expireAt}_`;

const retPtr = __wbindgen_add_to_stack_pointer(-16) >>> 0;
const cp = passStr(challenge); const cl = WASM_VECTOR_LEN;
const pp = passStr(prefix); const pl = WASM_VECTOR_LEN;

wasm_solve(retPtr, cp, cl, pp, pl, parseFloat(difficulty));

const view = new DataView(memory.buffer);
const ok = view.getInt32(retPtr, true);
const answer = view.getFloat64(retPtr + 8, true);
__wbindgen_add_to_stack_pointer(16);

if (ok === 0) {
  process.stderr.write('PoW failed: no solution found\n');
  process.exit(1);
}
process.stdout.write(JSON.stringify({answer: answer}) + '\n');
