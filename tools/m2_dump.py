#!/usr/bin/env python3
"""Capture one q4m gemm_gs launch (24 rows, 4 experts) for the raw C replay.

Targets the selected Q2_K checkpoint's shard 2 (whose `ffn_down_exps` are Q4_K),
poisons C before launch (`poison=True`), writes zero-filled `c.bin` (never
post-run output!) and stores expected output strictly in `c_expected.bin`.
"""
import ctypes, hashlib, json, os, struct, sys
from pathlib import Path

os.environ.update(
    DEV='ZHOUYI', ZHOUYI_CORES='3', ZHOUYI_CHAIN_MAX='1', AIPU_JOB_TIMEOUT='3',
    CACHELEVEL='0', ZHOUYI_GM='0', ZHOUYI_GEMM_GB='0', ZHOUYI_GEMM_DRAIN='dma',
    ZHOUYI_TEXT_GM='0', OPENBLAS_NUM_THREADS='1',
)
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)

import numpy as np
from screen import library, read_expert
from matrix import Matrix

LIB = Path(os.environ.get('ZHOUYI_EXPERT_LIB',
    '/home/me/.local/lib/llama-qwen4/86adb3135-zhouyi-staged/worker/expert.so'))
MODEL = Path(os.environ.get('ZHOUYI_MODEL',
    '/home/me/models/Qwen4-35B-A3B-Q2_K-ggml-org/Qwen4-35B-A3B-Q2_K-00002-of-00003.gguf'))
K, N, ROWS, EXPERTS = 512, 2048, 24, [0, 7, 14, 21]

lib = library(LIB)
weights = [read_expert(lib, MODEL, 1, 12, e) for e in EXPERTS]
for i, (w, kk, nn) in enumerate(weights):
    assert (kk, nn) == (K, N), 'expected Qwen4 down-projection shape'
    (out / f'raw_w{i}.bin').write_bytes(w)
banks = [[w for w, _, _ in weights]]

rng = np.random.default_rng(535)
x = rng.uniform(-1, 1, size=(len(EXPERTS), ROWS, K)).astype(np.float32)

matrix = Matrix(np, lib, banks, K, N, ROWS, 'q4m')
# Run with poison=True so stale C bytes are caught during capture too
got, phases = matrix.run(x, native=False, poison=True)
got = np.ascontiguousarray(got).copy()
assert np.all(np.isfinite(got)), 'non-finite values in captured output'

# Independent FP16-activation oracle: dequantize raw Q4_K bytes via q4k_split and
# compute float64 dots, never reusing matrix.decode or the accelerator output.
from extra.zhouyi import gemm_fp16 as layout
independent = np.empty((len(EXPERTS), N, ROWS), dtype=np.float64)
for i, (raw_w, _, _) in enumerate(weights):
    qblk = np.frombuffer(raw_w, np.uint8).reshape(N, K // 256, 144)
    u, a, b = layout.q4k_split(qblk)
    wf = (a.repeat(32, axis=1) * u + b.repeat(32, axis=1)).astype(np.float64)
    independent[i] = wf @ x[i].astype(np.float16).astype(np.float64).T
ref16 = independent.astype(np.float32)
delta = got.astype(np.float64) - independent
nrmse = float(np.sqrt(np.mean(delta * delta)) / np.sqrt(np.mean(independent * independent)))
assert np.isfinite(nrmse) and nrmse <= 0.001, f'NPU differs from FP16 reference: nrmse={nrmse:.6g}'

# Native CPU Q4_K graph oracle (Q8_K activation path) from expert.so. This is a
# separate reference used only by the promotion/replay verifier.
lib.routed_cpu_create.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
lib.routed_cpu_create.restype = ctypes.c_void_p
lib.routed_cpu_run.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
lib.routed_cpu_run.restype = ctypes.c_int
lib.routed_cpu_free.argtypes = [ctypes.c_void_p]
raw_all = bytes().join(w for w, _, _ in weights)
raw_buf = ctypes.create_string_buffer(raw_all)
route = lib.routed_cpu_create(12, K, N, ROWS, len(EXPERTS), raw_buf)
assert route, 'cannot create CPU routed oracle'
cpu_ref = np.empty_like(got, dtype=np.float32)
try:
    assert lib.routed_cpu_run(route, x.ctypes.data, cpu_ref.ctypes.data) == 0, 'CPU routed oracle failed'
finally:
    lib.routed_cpu_free(route)
assert np.all(np.isfinite(cpu_ref)), 'non-finite CPU routed output'

prg = matrix.item.prg
assert prg.nl == 1, f'expected one launch, got {prg.nl}'
lay = prg.launches[0]
raw = matrix.dev.raw
ntasks = len(lay.stacks)
assert ntasks == 13 and len(lay.params) == 13 and len(lay.privs) == 13

manifest = {
    'model_path': str(MODEL),
    'expert_ids': EXPERTS,
    'expert_lib_sha256': hashlib.sha256(LIB.read_bytes()).hexdigest(),
    'isa_version': raw.isa_version, 'grid_id': raw.grid_id, 'asid0': raw.asid0,
    'kernel': prg.display_name, 'ks': prg.ks, 'ns': prg.ns, 'nrb': prg.nrb,
    'heads': prg.heads, 'ng': prg.ngroups, 'rows': ROWS,
    'group_widths': [4, 4, 4, 1], 'dep': [0, 0, 0, 2 << 4],
    'buffers': [], 'params': [], 'expected': {},
}

def dump_buf(role, buf, name, zero_payload=False):
    b = getattr(buf, '_buf', buf)
    manifest['buffers'].append({
        'role': role, 'pa': b.pa, 'dev_addr': raw.dev_addr(b),
        'nbytes': b.nbytes, 'map_bytes': getattr(b, 'map_bytes', b.nbytes),
        'file': name,
    })
    payload = b'\x00' * b.map_bytes if zero_payload else ctypes.string_at(b.va, b.map_bytes)
    (out / name).write_bytes(payload)

text_bytes = ctypes.string_at(lay.text.va, lay.text.nbytes)
cnst_bytes = ctypes.string_at(lay.cnst.va, lay.cnst.nbytes)
(out / 'blob.bin').write_bytes(struct.pack('<II', len(text_bytes), len(cnst_bytes)) + text_bytes + cnst_bytes)
manifest['blob'] = {'text_len': len(text_bytes), 'rodata_len': len(cnst_bytes)}

dump_buf('desc', prg.desc, 'desc.bin')
dump_buf('text', lay.text, 'text.bin')
dump_buf('cnst', lay.cnst, 'cnst.bin')
dump_buf('tcbs', lay.tcb_bufs[0], 'tcbs_reference.bin')
for i, (s, p, d) in enumerate(zip(lay.stacks, lay.params, lay.privs)):
    dump_buf(f'stack{i}', s, f'stack{i}.bin')
    dump_buf(f'param{i}', p, f'param{i}.bin')
    dump_buf(f'priv{i}', d, f'priv{i}.bin')
dump_buf('a', matrix.a._buf, 'a.bin')
# Store zeroed placeholder for `c.bin` so replay can NEVER pass by reading pre-populated output!
dump_buf('c', matrix.c._buf, 'c.bin', zero_payload=True)

# Poison-resistant stale-output test: repeat with x*0.25 and capture the exact
# packed A and raw C bytes separately. Replay alternates these two fixtures.
raw1 = np.ascontiguousarray(matrix.raw).copy()
x2 = (x * np.float32(0.25)).astype(np.float32)
got2, phases2 = matrix.run(x2, native=False, poison=True)
got2 = np.ascontiguousarray(got2).copy()
assert np.all(np.isfinite(got2)), 'non-finite scaled-input output'
assert not np.array_equal(got, got2), 'scaled input did not change accelerator output'
# matrix.raw now holds the second run; raw1 preserves the first C buffer.
(out / 'a2.bin').write_bytes(ctypes.string_at(matrix.a._buf.va, matrix.a._buf.map_bytes))
(out / 'c_expected2.bin').write_bytes(memoryview(matrix.raw).cast('B').tobytes())
(out / 'got_decoded2.bin').write_bytes(np.ascontiguousarray(got2).tobytes())
(out / 'x_input2.bin').write_bytes(x2.tobytes())
manifest['expected']['c_scaled'] = {'file': 'c_expected2.bin', 'nbytes': len(matrix.raw.tobytes()), 'dtype': 'f32'}
manifest['expected']['x_scaled'] = {'file': 'x_input2.bin', 'nbytes': x2.nbytes, 'dtype': 'f32'}

cbuf, abuf = matrix.c._buf, matrix.a._buf
staged = prg._staged_key
assert staged and len(staged) >= 3
b_dev = staged[2]
bbuf = None
for b in raw.bufs:
    if raw.dev_addr(b) == b_dev and b is not cbuf and b is not abuf and b is not prg.desc:
        bbuf = b
        break
assert bbuf is not None, 'could not locate packed-weight buffer'
dump_buf('b', bbuf, 'b.bin')

slots = []
for i in range(ntasks):
    s, p, d = lay.stacks[i], lay.params[i], lay.privs[i]
    slots.append({'sp': raw.dev_addr(s) + s.nbytes, 'pp': raw.dev_addr(p), 'dp': raw.dev_addr(d),
                  'stack': i, 'param': i, 'priv': i})
manifest['tasks'] = slots
manifest['text_dev_addr'] = raw.dev_addr(lay.text)
manifest['cnst_dev_addr'] = raw.dev_addr(lay.cnst)

(out / 'c_expected.bin').write_bytes(memoryview(raw1).cast('B').tobytes())
manifest['expected']['c'] = {'file': 'c_expected.bin', 'nbytes': len(matrix.raw.tobytes()), 'dtype': 'f32'}
(out / 'x_input.bin').write_bytes(x.tobytes())
manifest['expected']['x'] = {'file': 'x_input.bin', 'nbytes': x.nbytes, 'dtype': 'f32'}
(out / 'got_decoded.bin').write_bytes(np.ascontiguousarray(got).tobytes())
(out / 'fp16_ref.bin').write_bytes(np.ascontiguousarray(ref16).tobytes())
(out / 'cpu_ref.bin').write_bytes(np.ascontiguousarray(cpu_ref).tobytes())
manifest['expected']['decoded'] = {'file': 'got_decoded.bin', 'nbytes': got.nbytes, 'dtype': 'f32',
                                   'shape': list(got.shape)}
manifest['expected']['fp16_ref'] = {'file': 'fp16_ref.bin', 'nbytes': ref16.nbytes, 'dtype': 'f32',
                                    'shape': list(ref16.shape), 'nrmse': nrmse}
manifest['expected']['cpu_ref'] = {'file': 'cpu_ref.bin', 'nbytes': cpu_ref.nbytes, 'dtype': 'f32',
                                   'shape': list(cpu_ref.shape)}

(out / 'manifest.json').write_text(json.dumps(manifest, indent=1))
print(f'dumped to {out}: {len(manifest["buffers"])} buffers, {len(slots)} tasks, kernel={prg.display_name}')
