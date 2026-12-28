# Offline expert residency thought experiment

This tool reads **proposed normalized input**, not the existing `QWEN4_TRACE` format. No committed producer of selected expert-ID traces was found at `7c9f2df`. The shared trace reports timing/geometry, not a per-layer histogram of the top-8 selected expert IDs. Consequently there are **no real hit-rate results** here. Only synthetic fixtures have been tested. Capturing model routes, validating a producer and acquiring hardware measurements are separate, currently blocked work.

## Input contract

UTF-8 JSONL, in actual call order. First record must be `{"event":"reset"}`; repeat only for a new `prefill_ctx`/empty arena. A full-prompt cache replay need not reset the arena. Each routed multi-row call is:

```
{"event":"route","layer":0,"rows":64,"counts":[...256 integers...]}
```

`counts[e]` is the number of this call's input rows selecting expert ID `e` once among top-8, **before** NPU eligibility, selection or tile budgeting, as produced by the `sel_ids` grouping in `src/engine.c`. IDs 0–255; layer 0–39; positive rows, counts in 0..rows and sum `8*rows`. Zeros must be present. Record actual call order, all relevant layers and calls, including small calls; don't synthesize token ordering from an aggregate across calls. These invariants reject common malformed or partially collected data but cannot establish trace completeness or correct resets. Separately retain input/model/build hashes, prompt lengths, context/cache and quantization, flags including adaptive/fixed budgets, pass purpose and producer version. Verify capture overhead, trace-on/off token parity and completeness; separate traces per representative prompt and cold/warm state. No prompt text is needed.

```
PYTHONDONTWRITEBYTECODE=1 python3 tools/residency_test.py
PYTHONDONTWRITEBYTECODE=1 python3 tools/residency.py normalized.jsonl > analysis.json
```

Only use appropriate approved workspace locations for temporary input/output; the trace hash in the JSON output is SHA-256 of exact input bytes. CLI supports fixed `--min-rows` 4..24 and `--max-tiles` 0..1024, default 12 and 192.

## Model and interpretation

This is a **counterfactual selection model**, not a device emulator or speedup estimator. It assumes successful allocation/packing, original Q2_K/Q2_K/Q4_K tensors, persistent shared arena, no evictions, 40 equal per-layer quotas, enough global capacity and fixed tile cap. Per call it skips rows <16 or cap <4, orders candidates by decreasing frequency then increasing expert ID, probes only experts with at least `min_rows`, admits an absent expert only if rows >=64 and the layer has room, packs tiles up to 24 rows while the remainder meets the threshold, and stops at cap. This reflects the relevant default `src/cix/npu_moe.h` and `src/cix/npu_prefill.c` logic. The current 18 slots are populated by the **current call's** density/order; they are not guaranteed globally hottest. 64/112/160 are hypothetical quota changes, not current support.

Output totals and 40 individual layers contain:

- `probes`, `probe_hits`, `probe_rows`, `probe_hit_rows`: lookups and full candidate counts, where a hit means already resident **before** this call's lookup. `probe_hit_rate` and `probe_row_hit_rate` use only these denominators; null means no probes. The latter counts full candidate rows, even if budget cuts that expert's final selected tile.
- `admissions`, `denied`: cold fills and unsuccessful probes (short cold call or quota full). A new admission is not a hit. Reset clears residents, not aggregate counters.
- `selected_rows`/`selected_tiles` and `selected_assignment_fraction`: simulated tile selection over **all** top-8 assignments, including rows too small to offload. These are not successful device execution counts. `under_four_tile_calls` flags calls selecting 1–3 tiles, for which actual submission is not attempted; their selected rows remain in these indicative counts.

Not modeled: `QWEN4_NPU_MOE_PCT`/adaptive budget, arena allocation/packing failures, global configured expert-MB cap, other graph branches, dispatch outcomes, concurrency, partial job failures, NPU-versus-CPU fallback, actual wait/staging or time. Budget feedback must not be guessed from a trace; replay exact recorded per-call effective caps in a future model. All capacities replay the same fixed input routes; alternate device arithmetic or scheduling could change future routing, which this model cannot predict. Candidate hits are neither token-level hit rates nor evidence of cost savings. A higher quota can alter which candidates are probed before the cap, so denominators can change across capacities. Assess separately by layer, prompt, warm/cold context and count; do not pool unrelated contexts without stating weighting.

## Memory caveat

For the current packed layout, one bundle has 540,672-byte gate + 540,672-byte up + 660,480-byte down = 1,741,824 raw bytes, padded to 1,744,896 bytes. Reserved arena for 40 layers: 18 = 1,256,325,120 B (1.170 GiB); 64 = 4,466,933,760 B (4.160 GiB); 112 = 7,817,134,080 B (7.280 GiB); 160 = 11,167,334,400 B (10.400 GiB). Additional vs 18 = 2.990 / 6.110 / 9.230 GiB for 64/112/160. These are **not** Tripi WBUF sizes, measured RSS, total machine requirements, or feasibility proof. Excludes dense arenas, activations, staging, page cache, KV and operating-system headroom. The current contiguous ASID0 device-address bound is `0xC0000000` (3 GiB) and current maximum is 720 bundles: even the 64 case exceeds that bound before other allocations. WBUF/SLOT address mapping, memory ownership/coherency, pinning and safe reset require independent design and verification; RAM size alone is insufficient.
