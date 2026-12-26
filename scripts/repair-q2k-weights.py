#!/usr/bin/env python3
# SCRIPT_JDOC: {"summary":"Upgrade RCO-critical Qwen4-35B-A3B Q2_K MoE gate/up tensors to official ggml-org Q4_K via HTTP Range","kind":"mutating","weight":"heavy","role":"entrypoint"}
"""
Build a mixed Q2_K/Q4_K Qwen4-35B-A3B GGUF shard set by replacing selected
routed MoE gate/up tensors (`blk.L.ffn_gate_exps.weight`, `blk.L.ffn_up_exps.weight`)
in `ggml-org`'s 3-shard `Q2_K` build with exact `Q4_K` tensors from `ggml-org`'s
matching `Q4_K_M` build (commit `3491e7cd`), leaving all source shards untouched.

Presets (derived from ISTA-DASLab RCO sensitivity allocations on Qwen4-35B-A3B):
  - rco8  (default): layers 19,21,25,27,32,33,38,39 (+960 MiB RAM, 2.42 GB fetch)
  - rco21          : layers 15,16,19..25,27..30,32..39 (+2.46 GiB RAM, 6.34 GB fetch)
  - q4km           : layers 0..39 (+4.69 GiB RAM, 12.08 GB fetch)
"""

import argparse
import concurrent.futures
import hashlib
import os
import re
import shutil
import stat
import tempfile
import struct
import sys
import time
import urllib.request
from pathlib import Path

HF_COMMIT = "3491e7cd686ae33d406931faf76db98fc6cb9c06"
HF_BASE = f"https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/resolve/{HF_COMMIT}"
REMOTE_SHARDS = [
    f"{HF_BASE}/Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf",
    f"{HF_BASE}/Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf",
]

GGML_T_Q2_K = 10
GGML_T_Q4_K = 12
Q4K_EXP_BYTES = 256 * 512 * (2048 // 256) * 144  # 150,994,944

PRESETS = {
    "rco8":  [19, 21, 25, 27, 32, 33, 38, 39],
    "rco21": [15, 16, 19, 20, 21, 22, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 35, 36, 37, 38, 39],
    "q4km":  list(range(40)),
}


def align_up(x: int, a: int) -> int:
    return ((x + a - 1) // a) * a


def parse_gguf_header_bytes(buf: bytes):
    pos = 0

    def r(fmt: str):
        nonlocal pos
        sz = struct.calcsize(fmt)
        if pos + sz > len(buf):
            raise EOFError("header buffer truncated")
        val = struct.unpack_from(fmt, buf, pos)
        pos += sz
        return val

    def rstr() -> str:
        nonlocal pos
        (n,) = r("<Q")
        if pos + n > len(buf):
            raise EOFError("string truncated")
        s = buf[pos : pos + n].decode("utf-8")
        pos += n
        return s

    def skip_val(vt: int):
        nonlocal pos
        fixed = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if vt in fixed:
            pos += fixed[vt]
        elif vt == 8:
            (n,) = r("<Q")
            pos += n
        elif vt == 9:
            at, al = r("<IQ")
            if al > len(buf) - pos:
                raise EOFError("array truncated")
            for _ in range(al):
                skip_val(at)
        else:
            raise ValueError(f"unsupported GGUF KV type {vt}")

    magic, ver, n_tensors, n_kv = r("<4sIQQ")
    if magic != b"GGUF" or ver != 3:
        raise ValueError(f"unexpected magic/version: {magic!r} v{ver}")

    alignment = 32
    for _ in range(n_kv):
        k = rstr()
        (vt,) = r("<I")
        if k == "general.alignment" and vt == 4:
            (alignment,) = r("<I")
        else:
            skip_val(vt)

    if pos > len(buf):
        raise EOFError("metadata truncated")
    if alignment < 1 or alignment > 65536 or alignment & (alignment - 1):
        raise ValueError(f"unsupported alignment {alignment}")
    kv_end = pos
    tensors = []
    for _ in range(n_tensors):
        name = rstr()
        (ndim,) = r("<I")
        if not 1 <= ndim <= 4:
            raise ValueError(f"invalid dimensions for {name}")
        dims = [r("<Q")[0] for _ in range(ndim)]
        tt, rel_off = r("<IQ")
        tensors.append({
            "name": name,
            "dims": dims,
            "type": tt,
            "rel_off": rel_off,
        })

    data_offset = align_up(pos, alignment)
    return {
        "kv_raw": buf[:kv_end],
        "n_tensors": n_tensors,
        "n_kv": n_kv,
        "alignment": alignment,
        "data_offset": data_offset,
        "tensors": tensors,
    }


def read_local_gguf_header(path: Path):
    with path.open("rb") as f:
        buf = f.read(16 * 1024 * 1024)
    hdr = parse_gguf_header_bytes(buf)
    file_size = path.stat().st_size
    ordered = sorted(hdr["tensors"], key=lambda t: t["rel_off"])
    for i, t in enumerate(ordered):
        abs_off = hdr["data_offset"] + t["rel_off"]
        t["abs_off"] = abs_off
        if i + 1 < len(hdr["tensors"]):
            next_off = hdr["data_offset"] + ordered[i + 1]["rel_off"]
            t["max_span"] = next_off - abs_off
        else:
            t["max_span"] = file_size - abs_off
        if (t["rel_off"] % hdr["alignment"] or abs_off + t["max_span"] > file_size or
                tensor_nbytes(t["dims"], t["type"]) > t["max_span"]):
            raise ValueError(f"invalid tensor span: {t['name']}")
    return hdr


def ggml_row_bytes(tt: int, k: int) -> int:
    if tt == 0:
        return k * 4
    if tt in (1, 30):
        return k * 2
    if tt == 8:
        return (k // 32) * 34
    if tt == 10:
        return (k // 256) * 84
    if tt == 12:
        return (k // 256) * 144
    if tt == 20:
        return (k // 32) * 18
    raise ValueError(f"unsupported ggml type {tt}")


def tensor_nbytes(dims, tt: int) -> int:
    block = {8: 32, 10: 256, 12: 256, 20: 32}.get(tt, 1)
    if not dims or min(dims) <= 0 or dims[0] % block:
        raise ValueError(f"invalid shape {dims} for type {tt}")
    rows = 1
    for d in dims[1:]:
        rows *= d
    return rows * ggml_row_bytes(tt, dims[0])


def fetch_range(url: str, start: int, length: int, retries: int = 5) -> bytes:
    end = start + length - 1
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url,
                headers={
                    "Range": f"bytes={start}-{end}",
                    "User-Agent": "qwen4-zhouyi-engine/1.0",
                },
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                span = resp.headers.get("Content-Range", "")
                match = re.fullmatch(rf"bytes {start}-{end}/(\d+|\*)", span)
                if (resp.status != 206 or not match or
                        (match[1] != "*" and int(match[1]) <= end)):
                    raise IOError(f"unexpected HTTP range: {resp.status} {span}")
                data = resp.read(length + 1)
            if len(data) != length:
                raise IOError(f"wrong response size {len(data)} != {length}")
            return data
        except Exception:
            if attempt + 1 == retries:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("unreachable")


def download_tensor_cached(url: str, abs_off: int, nbytes: int, dst: Path) -> Path:
    tmp = dst.with_suffix(".part")
    for path in (dst, tmp):
        try:
            info = path.lstat()
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError(f"unsafe cache file: {path}")
    if dst.exists() and dst.stat().st_size == nbytes:
        return dst
    if tmp.exists() and tmp.stat().st_size > nbytes:
        tmp.unlink()
    chunk = 16 * 1024 * 1024
    with tmp.open("ab") as f:
        cur = f.tell()
        while cur < nbytes:
            take = min(chunk, nbytes - cur)
            buf = fetch_range(url, abs_off + cur, take)
            f.write(buf)
            cur += take
    if tmp.stat().st_size != nbytes:
        raise IOError(f"wrong cache size: {tmp}")
    tmp.replace(dst)
    return dst


def copy_span(src_f, src_off: int, dst_f, nbytes: int):
    src_f.seek(src_off)
    rem = nbytes
    buf = bytearray(16 * 1024 * 1024)
    mv = memoryview(buf)
    while rem > 0:
        want = min(len(buf), rem)
        got = src_f.readinto(mv[:want])
        if not got:
            raise EOFError("unexpected EOF copying local GGUF span")
        dst_f.write(mv[:got])
        rem -= got


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        buf = bytearray(16 * 1024 * 1024)
        mv = memoryview(buf)
        while True:
            got = f.readinto(mv)
            if not got:
                break
            h.update(mv[:got])
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src-dir", required=True, type=Path, help="Directory with 3 source Q2_K shards")
    ap.add_argument("--dst-dir", required=True, type=Path, help="Output directory for repaired 3 shards")
    ap.add_argument("--cache-dir", required=True, type=Path, help="Workspace cache directory for Q4_K tensor spans")
    ap.add_argument("--preset", choices=sorted(PRESETS.keys()), default="rco8")
    ap.add_argument("--prefix", default=None, help="Output filename prefix (default: Qwen4-35B-A3B-Q2_K-<PRESET>)")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()

    layers = PRESETS[args.preset]
    prefix = args.prefix or f"Qwen4-35B-A3B-Q2_K-{args.preset.upper()}"
    if Path(prefix).name != prefix or "\n" in prefix or "\r" in prefix:
        ap.error("--prefix must be a filename, not a path")
    args.src_dir = args.src_dir.resolve()
    args.dst_dir = args.dst_dir.resolve()
    args.cache_dir = args.cache_dir.resolve()
    if len({args.src_dir, args.dst_dir, args.cache_dir}) != 3:
        ap.error("use separate source, destination and cache directories")
    target_names = {
        f"blk.{b}.{kind}.weight"
        for b in layers
        for kind in ("ffn_gate_exps", "ffn_up_exps")
    }

    src_shards = [
        args.src_dir / f"Qwen4-35B-A3B-Q2_K-0000{i}-of-00003.gguf"
        for i in (1, 2, 3)
    ]
    for p in src_shards:
        if not p.is_file():
            sys.exit(f"missing source shard: {p}")

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    args.dst_dir.mkdir(parents=True, exist_ok=True)

    # Stage all shards before publishing any file. Replace directory entries
    # rather than opening existing files (possibly links to a source shard).
    final = args.dst_dir
    run = Path(os.environ.get("QWEN4_RUN_DIR", final))
    if run.stat().st_dev != final.stat().st_dev:
        ap.error("staging and destination directories must share a filesystem")
    with tempfile.TemporaryDirectory(dir=run, prefix="repair-") as stage:
        args.dst_dir = Path(stage)
        build(args, layers, prefix, target_names, src_shards)
        for path in sorted(args.dst_dir.iterdir(), key=lambda p: p.name == "SHA256SUMS"):
            path.replace(final / path.name)
    print("DONE.", flush=True)


def build(args, layers, prefix, target_names, src_shards):
    print(f"[1/4] Indexing remote ggml-org Q4_K_M headers ({HF_COMMIT[:8]})...", flush=True)
    remote_map = {}
    for url in REMOTE_SHARDS:
        hbuf = fetch_range(url, 0, 12 * 1024 * 1024)
        rh = parse_gguf_header_bytes(hbuf)
        for t in rh["tensors"]:
            if t["name"] in target_names:
                if t["name"] in remote_map or t["type"] != GGML_T_Q4_K or t["dims"] != [2048, 512, 256]:
                    sys.exit(f"unexpected remote tensor spec for {t['name']}: {t}")
                remote_map[t["name"]] = (url, rh["data_offset"] + t["rel_off"], Q4K_EXP_BYTES)

    missing = sorted(target_names - set(remote_map.keys()))
    if missing:
        sys.exit(f"missing target tensors in remote Q4_K_M shards: {missing}")

    print(f"[2/4] Downloading {len(target_names)} Q4_K expert tensors ({len(target_names) * Q4K_EXP_BYTES / 1e9:.2f} GB)...", flush=True)
    t0 = time.time()
    span_files = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as ex:
        futs = {}
        for name in sorted(target_names):
            url, off, nbytes = remote_map[name]
            dst = args.cache_dir / f"{HF_COMMIT[:8]}-{name}.q4k"
            futs[ex.submit(download_tensor_cached, url, off, nbytes, dst)] = name
        done_n = 0
        for fut in concurrent.futures.as_completed(futs):
            name = futs[fut]
            span_files[name] = fut.result()
            done_n += 1
            print(f"  [{done_n:2d}/{len(target_names)}] {name} ready", flush=True)
    print(f"  Download complete in {time.time() - t0:.1f}s", flush=True)

    print(f"[3/4] Writing repaired 3-shard GGUF set to {args.dst_dir}...", flush=True)
    out_shards = []
    # Shard 1 has 0 tensors (metadata + tokenizer only): copy/reflink verbatim
    dst1 = args.dst_dir / f"{prefix}-00001-of-00003.gguf"
    shutil.copy2(src_shards[0], dst1)
    out_shards.append(dst1)

    upgraded_done = set()
    for idx in (1, 2):
        src_p = src_shards[idx]
        dst_p = args.dst_dir / f"{prefix}-0000{idx + 1}-of-00003.gguf"
        out_shards.append(dst_p)
        hdr = read_local_gguf_header(src_p)
        align = hdr["alignment"]

        tinfo_chunks = []
        rel_off = 0
        plan = []
        for t in hdr["tensors"]:
            name = t["name"]
            dims = t["dims"]
            if name in target_names:
                if name in upgraded_done or t["type"] != GGML_T_Q2_K or dims != [2048, 512, 256]:
                    sys.exit(f"unexpected local source tensor {name}: {t}")
                new_type = GGML_T_Q4_K
                nbytes = Q4K_EXP_BYTES
                src_spec = ("cache", span_files[name], 0, nbytes)
                upgraded_done.add(name)
            else:
                new_type = t["type"]
                nbytes = tensor_nbytes(dims, new_type)
                src_spec = ("local", src_p, t["abs_off"], nbytes)

            nb_name = name.encode("utf-8")
            rec = [struct.pack("<Q", len(nb_name)), nb_name, struct.pack("<I", len(dims))]
            for d in dims:
                rec.append(struct.pack("<Q", d))
            rec.append(struct.pack("<IQ", new_type, rel_off))
            tinfo_chunks.append(b"".join(rec))
            padded = align_up(nbytes, align)
            plan.append((name, src_spec, nbytes, padded - nbytes))
            rel_off += padded

        head_bytes = hdr["kv_raw"] + b"".join(tinfo_chunks)
        new_data_off = align_up(len(head_bytes), align)
        head_pad = b"\x00" * (new_data_off - len(head_bytes))

        tmp_dst = dst_p.with_suffix(".gguf.tmp")
        with src_p.open("rb") as sf, tmp_dst.open("wb") as df:
            df.write(head_bytes)
            df.write(head_pad)
            for _name, (kind, spath, soff, nbytes), _raw_len, pad_len in plan:
                if kind == "local":
                    copy_span(sf, soff, df, nbytes)
                else:
                    with spath.open("rb") as cf:
                        copy_span(cf, 0, df, nbytes)
                if pad_len:
                    df.write(b"\x00" * pad_len)
        tmp_dst.replace(dst_p)
        print(f"  Wrote {dst_p.name} ({dst_p.stat().st_size / 1e9:.3f} GB)", flush=True)

    if upgraded_done != target_names:
        sys.exit(f"upgrade mismatch: {target_names - upgraded_done}")

    # Symlink sidecars (mtp + mmproj) if present in src_dir so dst_dir is self-contained
    for sidecar in ("mtp-Qwen4-35B-A3B-Q8_0.gguf", "mmproj-Qwen4-35B-A3B-Q8_0.gguf"):
        sp = args.src_dir / sidecar
        dp = args.dst_dir / sidecar
        if sp.is_file() and not dp.exists():
            os.symlink(sp, dp)

    print("[4/4] Computing SHA-256 checksums...", flush=True)
    sums_lines = []
    for p in out_shards:
        digest = sha256_file(p)
        sums_lines.append(f"{digest}  {p.name}\n")
        print(f"  {digest}  {p.name}", flush=True)
    (args.dst_dir / "SHA256SUMS").write_text("".join(sums_lines), encoding="utf-8")
    (args.dst_dir / "SOURCES.txt").write_text(
        f"Base shards: {args.src_dir} (ggml-org/Qwen4-35B-A3B-GGUF @ {HF_COMMIT})\n"
        f"Preset: {args.preset} (layers {layers} ffn_gate_exps + ffn_up_exps -> ggml-org Q4_K_M Q4_K)\n"
        f"Generator: scripts/repair-q2k-weights.py\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
