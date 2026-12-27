# CIX P1 performance audit — 27 December 2026

**Build:** `5c7931d`, staged `engine_main` SHA-256 `ad40c456869d66e6eff514ee5d96ec0d4d29133fe23a07c4fee48ae4ce6574f8`, three original ggml-org Q2_K shards, Q8_0 NextN sidecar for speculation. No change to service defaults. These are CLI timings, not HTTP latency or a Sigma measurement.

## Decode and prefix reuse

Each cell contains two processes in opposite sweep orders. Each process generated 64 tokens from scratch and twice more from the identical prompt. Throughput uses the 63 tokens after the initial prediction. The range includes every run. MTP1/2 set the draft limit, with ranked n-gram and extension enabled; target-only disables both.

| Prompt | Mode | Median tok/s | Range | Median process CPU ms/timed token | Median cached prefill ms | Target passes (six runs) |
|---|---|---:|---:|---:|---:|---:|
| C, 80 tokens | Target | 11.41 | 8.26–13.07 | 609 | 100 | 378 |
| C | MTP1 | 17.53 | 11.72–21.07 | 374 | 88 | 156 |
| C | MTP2 | 18.85 | 18.04–20.03 | 382 | 88 | 154 |
| Prose, 72 tokens | Target | 12.64 | 10.12–12.86 | 600 | 87 | 378 |
| Prose | MTP1 | 11.20 | 10.36–12.37 | 462 | 168 | 208 |
| Prose | MTP2 | 14.29 | 10.31–17.86 | 452 | 100 | 208 |

First-pass prefill plus decode for C averaged 8.60 s target-only vs 6.81 s MTP2. Prose averaged 7.99 s in both modes. On prose both draft limits gave the same 170/208 MTP accepts and zero n-gram offers. Do not attribute their wall-time difference to draft depth: effective CPU time per wall second varied considerably. On C, MTP2 achieved 158/180 MTP accepts plus 66/120 n-gram accepts.

**Output stability:** repeated runs at the same cache state and settings agreed. On C, target and MTP2 agreed within each cache state but cold vs replay first differed at token 45. On prose, cold target vs cold MTP2 and cold target vs target replay differed at token 3. This was compact greedy inference, not the noncompact exact shard gate. The comparison does not establish whether the difference came from batching, accelerator arithmetic, checkpoint restore or speculative verification.

## Prefill and routed-expert offload

First 3,600 bytes of `src/cix/zhouyi.c` (1,242 tokens), one chunk, four generated IDs, no drafts. Same continuation `397 6687 1174 198` for all nine trials. New process per row sample, not a cold OS page cache. CPU seconds include worker threads; RSS is peak process memory including mapped pages, not the service's idle footprint.

| Mode | Prefill tok/s | CPU seconds | Profiled MoE seconds | Peak RSS GiB | Routed NPU rows / 397,440 |
|---|---:|---:|---:|---:|---:|
| CPU only | 48.62 / 73.39 | 123.5 / 113.3 | 7.83 / 6.63 | 16.76–16.77 | 0 |
| NPU dense only | 61.91 / 61.02 | 97.4 / 99.9 | 7.48 / 7.34 | 18.11 | 0 |
| NPU, cap 96 | 58.54 / 64.99 | 93.1 / 96.6 | 8.16 / 7.40 | 19.28 | 91,590 |
| NPU, cap 192 (default) | 58.63 / 58.85 | 99.2 / 98.0 | 9.14 / 8.98 | 19.26–19.27 | 180,235 |
| NPU, cap 288 | 50.50 | 96.9 | 10.87 | 19.26 | 219,333 |

The default saved CPU time but did not consistently beat CPU-only wall time. Dense-only took 20.06–20.35 s vs 21.11–21.18 s default and avoided about 1.15 GiB peak RSS. Only two samples each; the 288-tile case was exploratory. On default runs MoE accounted for ~43% and GDN ~31% of profiled stage time. These stage counters do not include every prefill operation.

First 7,200 bytes of the same source (2,532 tokens), default NPU + MTP2, 16 generated tokens: 45.455 s prefill (55.70 tok/s), then 0.211 s to evaluate the final prompt token with 2,531 cached. All generated IDs matched. QSA increased from 2.33 s in chunk 1 (1,344 tokens) to 3.65 s in chunk 2 (1,188 tokens). This mixes longer attention history and a dispatch boundary; it does not isolate either effect.

## Follow-up priorities

1. **Trace compact parity first.** Compare logits and selected experts at the first divergent position, independently toggling prefix reuse, CPU/NPU, full vs coarse head and draft width. Keep exact-mode goldens unchanged.
2. **Measure routed staging and waits.** Split `npu_submit_moe` packing time, submission, CPU overlap and exposed wait. Alternate caps 0/96/192 on held-out prompts with warm weights and uncached prefixes; test short appends separately. Do not raise the cap based on offloaded row counts.
3. **Profile GDN and wider verification.** Across short decode passes, median GDN was 29.7 ms at T=1 and 36.2 ms at T=2. The vocabulary head was 7.08 ms at T=2 vs 13.70 ms at T=3; `cix_q2h_mx4_i8mm` rescans weights per row pair. Test sharing unpacked weights across two pairs and compare acceptance, not just head latency.
4. **Measure longer contexts and service latency.** Add 8K/32K retrieval, incremental Pi tool turns, streamed time to first visible token, and controlled-load repetitions. This audit does not justify a global change in draft depth or tile cap.

## Reproduction

Run sequentially with the engine service idle and stopped, `aipu` refcount zero, and the project environment sourced. Restore the service afterward. Never retry a timed-out device job. Set `QWEN4_PROFILE=1 QWEN4_CTX_SIZE=8192 QWEN4_PREFILL_CHUNK=1344`. Use `engine_main --compact-hc --temp 0 --prompt-file FILE --max-tokens N --repeat-warm R`, mode flags, then the three shards in order. Use `--npu --spec-type none` or `--cpu-only --spec-type none` for source (`N=4 R=0`), varying `QWEN4_NPU_MAX_TILES` as shown. For short prompts use `N=64 R=2` and either NPU target-only or `--npu --spec-type ngram-simple,draft-mtp --mtp-model PATH --mtp-draft-max 1|2`. Long MTP2 uses `N=16 R=1`.

Short prompts use this exact template, without a trailing newline:

```text
<|im_start|>system
Reasoning effort is set to off.<|im_end|>
<|im_start|>user
QUESTION<|im_end|>
<|im_start|>assistant
<think></think>
```

- C: `Write a compact C function uint32_t fnv1a32(const void *data, size_t len) and a short main() test.`
- Prose: `Explain why the daytime sky is blue but a sunset looks red. Use two paragraphs and give a practical example.`

Order: C target, prose MTP2, C MTP1, prose MTP1, C MTP2, prose target; source CPU, 192, 0, 288, 192; long MTP2; source 96, 0, CPU, 96; reverse short order. No competing jobs were paused. The first sweep saw the host's one-minute load average rise from 1.14 to 7.61.
