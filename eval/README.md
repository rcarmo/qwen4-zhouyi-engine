# Containerized `lm_eval[api]` Sanity & Anti-Loop Harness (`eval/`)

Lightweight containerized [`lm_eval[api]`](https://github.com/EleutherAI/lm-evaluation-harness) client harness (`<= 30` deterministic tests) verifying generation sanity, task accuracy, and absence of token/line repetition loops against an already-running OpenAI-compatible Qwen4 server (`http://127.0.0.1:9932/v1`). Do not containerize the server; only the evaluation client runs inside the container.

## Layout

- `Dockerfile` — minimal `python:3.12-slim` image with `lm_eval[api]==0.4.13` (no PyTorch or model weights).
- `harness.py` — local pass-through HTTP recorder + `lm_eval` (`local-chat-completions`) runner + deterministic anti-loop auditor over both `reasoning_content` and `content`.
- `tasks/qwen4_sanity.yaml` — `lm_eval` task definition (`generate_until`, `exact_match`).
- `inputs/qwen4_sanity.jsonl` — 24 deterministic prompts across 4 categories (`swe_bugfix`, `math_logic`, `instruction_format`, `anti_loop`).
- `outputs/summary.json` & `outputs/report.md` — latest verified evaluation summary and per-item audit table (raw `responses.jsonl` and `lm_eval/` logs are archived under `$PROJECT_TMP_ROOT/runs/eval-<timestamp>/` and gitignored).

## Usage

```bash
bash eval/run.sh build
bash eval/run.sh test
BASE_URL=http://127.0.0.1:9932/v1 MODEL=qwen4-xe-mtp bash eval/run.sh run
```

Direct container run with a mounted folder sandbox:

```bash
podman run --rm --network host -v "$PWD/eval:/work:Z" qwen4-eval:local \
  python3 /work/harness.py --base-url http://127.0.0.1:9932/v1 --model qwen4-xe-mtp
```

## Sigma Iris Xe + 4P+8E AVX-VNNI Results (`dc6a655`, `qwen4-xe-mtp`)

Evaluated against live `qwen4-cix-sigma-lan.service` (`--xe --no-npu --compact-hc --reasoning-effort low`, RCO8 + `IQ3_XXS` PLE + MTP2/Tree2/N-Gram, `temperature=0, seed=421, cache_prompt=false`):

| Category | Tests | Exact Match | Sane / No-Loop | Prompt Toks | Gen Toks | Prefill (`agg` / `med` tok/s) | Decode (`agg` / `med` tok/s) | MTP Accepted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `swe_bugfix` | 6 | `6/6` (`100%`) | `6/6` | 925 | 3,650 | `81.72` / `79.69` | `19.95` / `20.00` | `1,899 / 2,647` (`71.7%`) |
| `math_logic` | 6 | `6/6` (`100%`) | `6/6` | 552 | 1,924 | `74.00` / `73.14` | `20.86` / `20.83` | `1,105 / 1,578` (`70.0%`) |
| `instruction_format` | 6 | `6/6` (`100%`) | `6/6` | 580 | 1,935 | `72.07` / `73.54` | `20.56` / `20.48` | `1,082 / 1,530` (`70.7%`) |
| `anti_loop` | 6 | `6/6` (`100%`) | `6/6` | 657 | 2,290 | `77.26` / `75.54` | `20.00` / `19.89` | `1,334 / 2,123` (`62.8%`) |
| **Total / Overall** | **24** | **`24/24` (`100.0%`)** | **`24/24` (`0` loops)** | **2,714** | **9,799** | **`76.82` / `74.93`** | **`20.25` / `20.24`** | **`5,420 / 7,878` (`68.8%`)** |

*(Prompts in `qwen4_sanity` are short `55–198`-token uncached inputs; on `512–2048`-token prompts, cooperative `--xe` prefill reaches `122.38–129.58 tok/s` median and `130.59 tok/s` peak.)*
