# Containerized `lm_eval[api]` Sanity & Anti-Loop Harness (`eval/`)

Lightweight containerized [`lm_eval[api]`](https://github.com/EleutherAI/lm-evaluation-harness) client harness (`40` deterministic tests) verifying generation sanity, task accuracy, and absence of token/line repetition loops against an already-running OpenAI-compatible Qwen4 server (`http://127.0.0.1:9932/v1`). Do not containerize the server; only the evaluation client runs inside the container.

## Layout

- `Dockerfile` — minimal `python:3.12-slim` image with `lm_eval[api]==0.4.13` (no PyTorch or model weights).
- `harness.py` — local pass-through HTTP recorder + `lm_eval` (`local-chat-completions`) runner + deterministic anti-loop auditor over both `reasoning_content` and `content`.
- `tasks/qwen4_sanity.yaml` — `lm_eval` task definition (`generate_until`, `exact_match`).
- `inputs/qwen4_sanity.jsonl` — 40 deterministic prompts (`10` per category: `swe_bugfix`, `math_logic`, `instruction_format`, `anti_loop`).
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
| `swe_bugfix` | 10 | `9/10` (`90%`) | `10/10` | 2,407 | 8,894 | `98.33` / `89.31` | `19.76` / `19.83` | `4,907 / 7,351` (`66.8%`) |
| `math_logic` | 10 | `8/10` (`80%`) | `10/10` | 1,065 | 5,687 | `76.17` / `75.03` | `20.53` / `20.67` | `3,325 / 5,081` (`65.4%`) |
| `instruction_format` | 10 | `10/10` (`100%`) | `10/10` | 1,389 | 3,847 | `82.17` / `74.73` | `20.42` / `20.28` | `2,200 / 3,256` (`67.6%`) |
| `anti_loop` | 10 | `9/10` (`90%`) | `10/10` | 1,276 | 6,239 | `78.05` / `76.59` | `20.05` / `20.14` | `3,563 / 5,490` (`64.9%`) |
| **Total / Overall** | **40** | **`36/40` (`90.0%`)** | **`40/40` (`0` loops)** | **6,137** | **24,667** | **`85.58` / `76.67`** | **`20.11` / `20.15`** | **`13,995 / 21,178` (`66.1%`)** |

*(Prompts in `qwen4_sanity` are short `55–198`-token uncached inputs; on `512–2048`-token prompts, cooperative `--xe` prefill reaches `122.38–129.58 tok/s` median and `130.59 tok/s` peak.)*
