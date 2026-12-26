# Live MoE threshold check on Sigma, 26 December 2026

Keep `QWEN4_XE_MOE_MIN_ROWS` at 128. The 96-row candidate changed the greedy completion at 127 tokens. It beat both 128-row runs in only two of the 15 affected prefill comparisons. The [isolated block gains](../c116/README.md) did not carry over to this workload.

## Median prompt time in milliseconds

| Evaluated tokens | Original 128 | Candidate 96 | Restored 128 | Candidate faster than both |
|---:|---:|---:|---:|---:|
| 95 | 1,209.4 | 1,208.6 | 1,204.0 | 2/5 |
| 96 | 1,184.0 | 1,213.6 | 1,195.8 | 2/5 |
| 112 | 1,329.6 | 2,059.4 | 1,332.7 | 0/5 |
| 127 | 1,520.3 | 2,441.2 | 1,530.6 | 0/5 |
| 128 | 1,651.9 | 2,370.2 | 2,103.2 | 0/5 |

Each cell covers five uncached `max_tokens: 0` requests. The 95- and 128-token controls select the same path under both thresholds. The 128-token control also slowed down in the candidate run. This variation makes it difficult to attribute the full timing difference to dispatch. The decision also required matching greedy text.

## Request order and verification

The live RCO8 service used compact HC, BF16 PLE, MTP2 and Iris Xe throughout. The candidate changed the compiled MoE threshold from 128 to 96 in both dispatch checks, using a common helper. It kept the 96-row cooperative split and the 128-row dense threshold. Only one model ran at a time.

[Request records](requests.csv) include three warm-ups, 25 timed prefills and three 16-token greedy completions in each run. Each request used `/v1/completions`, `temperature: 0`, `seed: 817`, `cache_prompt: false`. All 93 responses reported `cache_n: 0` and the requested prompt length. Prompt times come from `timings.prompt_ms`. Client wall times include generation. The [fixture](prompts.jsonl) is in request order. The two 128-row runs returned identical choices in all 31 cases. At index 30 the candidate started with `return max(values)` instead of the original empty-list guard, then repeated the instruction. This failed the output check. The reverse-order comparison was cancelled and the original binaries restored.

The candidate process reported 1,040/1,040 Xe MoE arena dispatches and 560/560 dense batch arena dispatches with no failures. The original process had already served other requests, so its lifetime counters are not comparable. Both installed binaries matched the pre-test backups byte for byte. Offline checks passed on native CPU, native Xe and generic x86 Xe after restoring the source. The rebuilt native Xe binaries differed from the originals only in the build ID and debug information.
