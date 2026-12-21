#!/usr/bin/env python3
"""Offline GGUF v3 tensor census with strict read-length, version, and data-span checks.

Usage: gguf_census.py <file.gguf> [type-filter] [--dump]
"""
import struct, sys
from collections import Counter

TYPES = {0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',6:'Q5_0',7:'Q5_1',8:'Q8_0',9:'Q8_1',
         10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',15:'Q8_K',
         16:'IQ2_XXS',17:'IQ2_XS',18:'IQ3_XXS',19:'IQ1_S',20:'IQ4_NL',
         21:'IQ3_S',22:'IQ2_S',23:'IQ4_XS',29:'IQ1_M',30:'BF16',
         34:'TQ1_0',35:'TQ2_0',39:'MXFP4',40:'NVFP4',41:'Q1_0'}

BLOCK_INFO = {
    0:(1,4), 1:(1,2), 2:(32,18), 3:(32,20), 6:(32,22), 7:(32,24), 8:(32,34), 9:(32,36),
    10:(256,84), 11:(256,110), 12:(256,144), 13:(256,176), 14:(256,210), 15:(256,292),
    20:(32,18), 23:(256,136), 30:(1,2), 34:(256,54), 35:(256,66),
}

def rexact(f, n):
    b = f.read(n)
    if len(b) != n:
        sys.exit(f'EOF reading {n} bytes at {f.tell()}')
    return b

def rstr(f, limit=1 << 24):
    n, = struct.unpack('<Q', rexact(f, 8))
    if n > limit:
        sys.exit(f'BAD STRING LEN {n} at {f.tell()-8}')
    return rexact(f, n).decode('utf-8')

def rval(f, t):
    if t in (0, 1, 7): return rexact(f, 1)
    if t in (2, 3): return rexact(f, 2)
    if t in (4, 5, 6): return rexact(f, 4)
    if t == 8: return rstr(f)
    if t == 9:
        et, n = struct.unpack('<IQ', rexact(f, 12))
        for _ in range(n): rval(f, et)
        return None
    if t in (10, 11, 12): return rexact(f, 8)
    raise ValueError(f'unknown KV type {t}')

def main():
    path = sys.argv[1]
    want = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith('--') else None
    with open(path, 'rb') as f:
        fsize = f.seek(0, 2); f.seek(0)
        if rexact(f, 4) != b'GGUF':
            sys.exit('not a GGUF file')
        ver, nten, nkv = struct.unpack('<IQQ', rexact(f, 20))
        if ver != 3:
            sys.exit(f'unsupported GGUF version {ver} (expected 3)')
        align = 32
        for _ in range(nkv):
            k = rstr(f)
            t, = struct.unpack('<I', rexact(f, 4))
            raw = rval(f, t)
            if k == 'general.alignment' and t == 4:
                align, = struct.unpack('<I', raw)
        cnt = Counter()
        rows = []
        for i in range(nten):
            name = rstr(f, 255)
            nd, = struct.unpack('<I', rexact(f, 4))
            if nd == 0 or nd > 8:
                sys.exit(f'tensor {i} ({name}): bad ndim {nd}')
            dims = struct.unpack('<' + 'Q' * nd, rexact(f, 8 * nd))
            t, off = struct.unpack('<IQ', rexact(f, 12))
            rows.append((t, name, dims, off))
            cnt[TYPES.get(t, f'type{t}')] += 1
        pos = f.tell()
        data_off = (pos + align - 1) & ~(align - 1)
        for i, (t, name, dims, off) in enumerate(rows):
            if t not in BLOCK_INFO:
                sys.exit(f'tensor {i} ({name}): unsupported type {t}')
            bs, ts = BLOCK_INFO[t]
            if dims[0] == 0 or dims[0] % bs != 0:
                sys.exit(f'tensor {i} ({name}): dim0 {dims[0]} unaligned for block {bs}')
            nbytes = (dims[0] // bs) * ts
            for d in dims[1:]:
                nbytes *= d
            if off % align != 0 or data_off + off + nbytes > fsize:
                sys.exit(f'tensor {i} ({name}): invalid span off={off} nbytes={nbytes}')
    print(f'gguf v{ver}, {nten} tensors, align={align}, all spans validated OK')
    for tn in sorted(cnt, key=lambda k: -cnt[k]):
        print(f'  {tn}: {cnt[tn]}')
    dump = '--dump' in sys.argv
    for t, name, dims, _ in rows:
        tn = TYPES[t]
        if dump or (want and tn == want):
            print(f'{tn:8s} {name} dims={dims}')

if __name__ == '__main__':
    main()
