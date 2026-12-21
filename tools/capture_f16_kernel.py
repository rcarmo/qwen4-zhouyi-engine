#!/usr/bin/env python3
"""One-shot capture of the generic Zhouyi FP16 gemm_gs kernel used for Q2_K gate/up panels.

Inputs are synthetic offline; only the compiled kernel image and DMA descriptor are promoted
into `assets/gemm_f16_24x2048x512/`. Runtime never imports this script or tinygrad.
"""
import ctypes, hashlib, json, os, struct, sys
from pathlib import Path

os.environ.update(DEV='ZHOUYI', ZHOUYI_CORES='3', ZHOUYI_CHAIN_MAX='1', AIPU_JOB_TIMEOUT='3',
                  CACHELEVEL='0', ZHOUYI_GM='0', ZHOUYI_GEMM_GB='0', ZHOUYI_GEMM_DRAIN='dma',
                  ZHOUYI_TEXT_GM='0', OPENBLAS_NUM_THREADS='1')
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)

import numpy as np
from extra.zhouyi import gemm_fp16 as layout
from extra.zhouyi.ops import gemm_gs, GemmGSRunner
from tinygrad import Tensor, dtypes, Device

M, K, N, HEADS, NS, KS, NRB = 24, 2048, 512, 4, 3, 32, 2
NG = (N + 16 * NS - 1) // (16 * NS)
assert NG == 11
rng = np.random.default_rng(9917)
x = rng.normal(0, 0.15, (HEADS, M, K)).astype(np.float32)
w = rng.normal(0, 0.04, (HEADS, N, K)).astype(np.float16)
padded = np.zeros((HEADS, 24, K), np.float16); padded[:, :M, :] = x
packed_a = np.ascontiguousarray([layout.pack_a_slices(padded[h], KS).reshape(-1) for h in range(HEADS)]).reshape(-1)
def pack_f16_group(b, group):
    rows = np.zeros((16 * NS, K), np.float16)
    r0 = 16 * NS * group
    nr = max(0, min(16 * NS, N - r0))
    if nr: rows[:nr] = b[r0:r0+nr]
    t = rows.reshape(NS, 4, 4, K // (4 * KS), KS, 4)
    return np.ascontiguousarray(t.transpose(3, 0, 4, 1, 2, 5)).view(np.uint16).reshape(-1)
packed_b = np.ascontiguousarray([
    np.concatenate([pack_f16_group(w[h], g) for g in range(NG)])
    for h in range(HEADS)
]).reshape(-1)
a_tensor = Tensor.empty(packed_a.shape, device='ZHOUYI', dtype=dtypes.uint16)
b_tensor = Tensor(packed_b, device='ZHOUYI').realize()
c_stride = NG * NRB * NS * 192
c_tensor = Tensor.empty(HEADS * c_stride, device='ZHOUYI', dtype=dtypes.float32)
out_tensor = gemm_gs(a_tensor, b_tensor, out=c_tensor, ks=KS, ns=NS, nrb=NRB,
                    nslices=K // 128, ngroups=NG, heads=HEADS,
                    a_stride=packed_a.size // HEADS, b_stride=packed_b.size // HEADS,
                    c_stride=c_stride, piece=2)
item = out_tensor.schedule()
assert len(item) == 1 and isinstance(item[0].lower().prg, GemmGSRunner)
prg = item[0].lower().prg
assert prg.nl == 1 and len(prg.tasks) == 12
dev = Device['ZHOUYI']
raw = dev.raw
raw_a = a_tensor._buffer(); raw_b = b_tensor._buffer(); raw_c = c_tensor._buffer()
raw_a.copyin(memoryview(packed_a).cast('B'))
item[0].run(wait=True, do_update_stats=False)
dev.synchronize()
c_raw = np.empty(HEADS * c_stride, np.float32)
raw_c.copyout(memoryview(c_raw).cast('B'))
got = np.empty((HEADS, N, M), np.float32)
for h in range(HEADS):
    tiles = c_raw[h*c_stride:(h+1)*c_stride].reshape(NG, NRB, NS, 3, 4, 4, 4)
    decoded = tiles.transpose(1, 3, 5, 0, 2, 4, 6).reshape(NRB * 12, NG * NS * 16)
    got[h] = decoded[:M, :N].T
ref = w.astype(np.float64) @ x.astype(np.float16).astype(np.float64).transpose(0, 2, 1)
diff = got.astype(np.float64) - ref
nrmse = float(np.sqrt(np.mean(diff*diff)) / np.sqrt(np.mean(ref*ref)))
assert np.isfinite(got).all() and nrmse <= 0.0015, nrmse

lay = prg.launches[0]
text = ctypes.string_at(lay.text.va, lay.text.nbytes)
cnst = ctypes.string_at(lay.cnst.va, lay.cnst.nbytes)
(out / 'blob.bin').write_bytes(struct.pack('<II', len(text), len(cnst)) + text + cnst)
(out / 'desc.bin').write_bytes(ctypes.string_at(prg.desc.va, prg.desc.nbytes))
(out / 'tcbs_reference.bin').write_bytes(ctypes.string_at(lay.tcb_bufs[0].va, lay.tcb_bufs[0].nbytes))
(out / 'a.bin').write_bytes(memoryview(packed_a).cast('B').tobytes())
(out / 'b.bin').write_bytes(memoryview(packed_b).cast('B').tobytes())
(out / 'c_expected.bin').write_bytes(c_raw.tobytes())
(out / 'got_decoded.bin').write_bytes(got.tobytes())
(out / 'w_f16.bin').write_bytes(w.tobytes())
(out / 'x.bin').write_bytes(x.tobytes())
(out / 'x_f16_ref.bin').write_bytes(ref.astype(np.float32).tobytes())

manifest = {
  'shape': {'M': M, 'K': K, 'N': N, 'heads': HEADS, 'ks': KS, 'ns': NS, 'nrb': NRB, 'ngroups': NG},
  'kernel': prg.display_name, 'tasks': [], 'group_widths': [4,4,4,1], 'dep': [0,0,0,32],
  'a_bytes': packed_a.nbytes, 'b_bytes': packed_b.nbytes, 'c_bytes': c_raw.nbytes,
  'nrmse_fp16': nrmse,
}
for i in range(13):
    s,p,d = lay.stacks[i],lay.params[i],lay.privs[i]
    manifest['tasks'].append({'sp':raw.dev_addr(s)+s.nbytes,'pp':raw.dev_addr(p),'dp':raw.dev_addr(d),
                              'params': list(struct.unpack('<9I',ctypes.string_at(p.va,36)))})
(out / 'manifest.json').write_text(json.dumps(manifest, indent=2))
(out / 'SHA256SUMS').write_text('\n'.join(hashlib.sha256((out / n).read_bytes()).hexdigest() + '  ' + n
    for n in ('blob.bin','desc.bin','tcbs_reference.bin')) + '\n')
print(f'captured {out}: kernel={prg.display_name} A={packed_a.nbytes} B={packed_b.nbytes} C={c_raw.nbytes} nrmse={nrmse:.6g}')
