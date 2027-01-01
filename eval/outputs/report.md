# Qwen4 Sanity & Anti-Loop Evaluation (20270101T173029Z)

- **Model**: `qwen4-xe-mtp` (`http://127.0.0.1:9932/v1`)
- **Task**: `qwen4_sanity` (`24` tests, `lm_eval` `local-chat-completions`)
- **Exact Match**: **`24/24` (`100.0%`)**
- **Sanity / Anti-Loop**: **`24/24` sane (`0` loops/truncations)**
- **Prefill Throughput**: **`76.82 tok/s` aggregate** (`74.93 tok/s` median across `2714` prompt tokens)
- **Decode Throughput**: **`20.25 tok/s` aggregate** (`20.24 tok/s` median across `9799` generated tokens; MTP drafts `5420/7878`)
- **Wall Time**: `525.2 s`

## Per-Test Sanity & Output Audit

| # | Finish | Prompt Toks | Gen Toks | Prefill tok/s | Decode tok/s | Sane | Final Answer Tail |
|---:|---|---:|---:|---:|---:|---|---|
| 0 | `stop` | 122 | 470 | 77.05 | 19.94 | PASS | `FINAL_ANSWER: /->~1` |
| 1 | `stop` | 168 | 945 | 82.34 | 20.21 | PASS | `FINAL_ANSWER: True,False` |
| 2 | `stop` | 135 | 395 | 70.49 | 20.06 | PASS | `FINAL_ANSWER: 0` |
| 3 | `stop` | 198 | 639 | 90.52 | 19.52 | PASS | `FINAL_ANSWER: a,1,2` |
| 4 | `stop` | 188 | 807 | 89.55 | 19.68 | PASS | `FINAL_ANSWER: 1,2` |
| 5 | `stop` | 114 | 394 | 76.32 | 20.49 | PASS | `FINAL_ANSWER: 1,2,2` |
| 6 | `stop` | 91 | 157 | 73.83 | 20.85 | PASS | `FINAL_ANSWER: 1475` |
| 7 | `stop` | 55 | 274 | 67.80 | 21.79 | PASS | `FINAL_ANSWER: 32` |
| 8 | `stop` | 79 | 502 | 72.44 | 20.82 | PASS | `FINAL_ANSWER: 7` |
| 9 | `stop` | 119 | 594 | 76.67 | 20.99 | PASS | `FINAL_ANSWER: 52,33,45` |
| 10 | `stop` | 82 | 145 | 71.65 | 20.76 | PASS | `FINAL_ANSWER: 504` |
| 11 | `stop` | 126 | 252 | 77.35 | 19.82 | PASS | `FINAL_ANSWER: 9.2` |
| 12 | `stop` | 139 | 229 | 66.26 | 21.51 | PASS | `FINAL_ANSWER: 157` |
| 13 | `stop` | 105 | 216 | 75.25 | 19.00 | PASS | `FINAL_ANSWER: 1.2.0-alpha.2\|1.2.0-alpha.10\|1.2.0-rc.1\|1.2.0` |
| 14 | `stop` | 92 | 215 | 74.60 | 20.70 | PASS | `FINAL_ANSWER: 4:say "hi"` |
| 15 | `stop` | 93 | 521 | 75.95 | 21.46 | PASS | `FINAL_ANSWER: 08:15` |
| 16 | `stop` | 64 | 431 | 71.35 | 20.26 | PASS | `FINAL_ANSWER: /srv/app/current/config/app.toml` |
| 17 | `stop` | 87 | 323 | 72.47 | 20.00 | PASS | `FINAL_ANSWER: 0` |
| 18 | `stop` | 97 | 253 | 74.58 | 19.88 | PASS | `FINAL_ANSWER: 110011001100` |
| 19 | `stop` | 87 | 774 | 72.98 | 20.54 | PASS | `FINAL_ANSWER: 20` |
| 20 | `stop` | 92 | 285 | 76.51 | 19.54 | PASS | `FINAL_ANSWER: AA` |
| 21 | `stop` | 120 | 539 | 77.87 | 19.90 | PASS | `FINAL_ANSWER: 2,4` |
| 22 | `stop` | 76 | 57 | 72.29 | 22.00 | PASS | `FINAL_ANSWER: retry-ok-warn-retry-ok-fail` |
| 23 | `stop` | 185 | 382 | 83.48 | 19.28 | PASS | `FINAL_ANSWER: S2` |
