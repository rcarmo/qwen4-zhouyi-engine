# Qwen4 Sanity & Anti-Loop Evaluation (20270101T191933Z)

- **Model**: `qwen4-xe-mtp` (`http://127.0.0.1:9932/v1`)
- **Task**: `qwen4_sanity` (`40` tests, `lm_eval` `local-chat-completions`)
- **Exact Match**: **`36/40` (`90.0%`)**
- **Sanity / Anti-Loop**: **`40/40` sane (`0` loops/truncations)**
- **Prefill Throughput**: **`85.58 tok/s` aggregate** (`76.67 tok/s` median across `6137` prompt tokens)
- **Decode Throughput**: **`20.11 tok/s` aggregate** (`20.15 tok/s` median across `24667` generated tokens; MTP drafts `13995/21178`)
- **Wall Time**: `1303.9 s`

## Category Summary

| Category | Tests | Exact Match | Sane / No-Loop | Prompt Toks | Gen Toks | Prefill (`agg` / `med` tok/s) | Decode (`agg` / `med` tok/s) | MTP Accepted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `swe_bugfix` | 10 | `9/10` (`90%`) | `10/10` | 2407 | 8894 | `98.33` / `89.31` | `19.76` / `19.83` | `4907/7351` (`66.8%`) |
| `math_logic` | 10 | `8/10` (`80%`) | `10/10` | 1065 | 5687 | `76.17` / `75.03` | `20.53` / `20.67` | `3325/5081` (`65.4%`) |
| `instruction_format` | 10 | `10/10` (`100%`) | `10/10` | 1389 | 3847 | `82.17` / `74.73` | `20.42` / `20.28` | `2200/3256` (`67.6%`) |
| `anti_loop` | 10 | `9/10` (`90%`) | `10/10` | 1276 | 6239 | `78.05` / `76.59` | `20.05` / `20.14` | `3563/5490` (`64.9%`) |

## Per-Test Sanity & Output Audit

| # | ID | Match | Finish | Prompt Toks | Gen Toks | Prefill tok/s | Decode tok/s | Sane | Final Answer |
|---:|---|---|---|---:|---:|---:|---:|---|---|
| 0 | `swe_01_rfc6901_unescape` | PASS | `stop` | 122 | 470 | 76.69 | 19.43 | PASS | `FINAL_ANSWER: /->~1` |
| 1 | `swe_02_dag_cycle_diamond` | PASS | `stop` | 168 | 945 | 83.29 | 20.02 | PASS | `FINAL_ANSWER: True,False` |
| 2 | `swe_03_http_suffix_range` | PASS | `stop` | 135 | 395 | 70.68 | 20.08 | PASS | `FINAL_ANSWER: 0` |
| 3 | `swe_04_lru_update_eviction` | PASS | `stop` | 198 | 639 | 91.78 | 19.43 | PASS | `FINAL_ANSWER: a,1,2` |
| 4 | `swe_05_bisect_right_off_by_one` | PASS | `stop` | 188 | 807 | 86.84 | 19.65 | PASS | `FINAL_ANSWER: 1,2` |
| 5 | `swe_06_python_default_mutable` | PASS | `stop` | 114 | 394 | 78.37 | 20.33 | PASS | `FINAL_ANSWER: 1,2,2` |
| 6 | `swe_07_mvcc_snapshot_visibility` | MISS | `stop` | 325 | 1154 | 106.51 | 19.45 | PASS | `FINAL_ANSWER: 1,4->1,3,4` |
| 7 | `swe_08_lazy_segtree_overwrite` | PASS | `stop` | 584 | 1484 | 120.45 | 19.41 | PASS | `FINAL_ANSWER: 6,4->11,9` |
| 8 | `swe_09_utf8_lead_mask_order` | PASS | `stop` | 338 | 1120 | 110.49 | 20.12 | PASS | `FINAL_ANSWER: 4,3` |
| 9 | `swe_10_token_bucket_truncation` | PASS | `stop` | 235 | 1486 | 105.62 | 20.03 | PASS | `FINAL_ANSWER: 10000->11110` |
| 10 | `math_01_warehouse_batches` | PASS | `stop` | 91 | 157 | 74.94 | 20.81 | PASS | `FINAL_ANSWER: 1475` |
| 11 | `math_02_modular_power` | PASS | `stop` | 55 | 274 | 65.56 | 21.84 | PASS | `FINAL_ANSWER: 32` |
| 12 | `math_03_bitmask_popcount` | PASS | `stop` | 79 | 502 | 69.99 | 20.82 | PASS | `FINAL_ANSWER: 7` |
| 13 | `math_04_ring_buffer_index` | PASS | `stop` | 119 | 594 | 74.25 | 20.94 | PASS | `FINAL_ANSWER: 52,33,45` |
| 14 | `math_05_gcd_lcm_schedule` | PASS | `stop` | 82 | 145 | 72.72 | 20.78 | PASS | `FINAL_ANSWER: 504` |
| 15 | `math_06_cache_amat` | PASS | `stop` | 126 | 252 | 77.60 | 19.88 | PASS | `FINAL_ANSWER: 9.2` |
| 16 | `math_07_crt_three_moduli` | PASS | `stop` | 93 | 940 | 75.11 | 20.44 | PASS | `FINAL_ANSWER: 1620` |
| 17 | `math_08_constrained_derangements` | MISS | `stop` | 118 | 610 | 75.50 | 20.02 | PASS | `FINAL_ANSWER: 361` |
| 18 | `math_09_markov_absorbing_steps` | PASS | `stop` | 181 | 958 | 85.03 | 20.55 | PASS | `FINAL_ANSWER: 15/2` |
| 19 | `math_10_closed_walks_matrix_trace` | MISS | `stop` | 121 | 1255 | 79.78 | 20.33 | PASS | `FINAL_ANSWER: 499` |
| 20 | `fmt_01_log_crc_filter` | PASS | `stop` | 139 | 229 | 65.21 | 21.49 | PASS | `FINAL_ANSWER: 157` |
| 21 | `fmt_02_semver_sort` | PASS | `stop` | 105 | 216 | 75.22 | 18.98 | PASS | `FINAL_ANSWER: 1.2.0-alpha.2\|1.2.0-alpha.10\|1.2.0-rc.1\|1.2.0` |
| 22 | `fmt_03_csv_quoted_commas` | PASS | `stop` | 92 | 215 | 73.91 | 20.63 | PASS | `FINAL_ANSWER: 4:say "hi"` |
| 23 | `fmt_04_cron_next_minute` | PASS | `stop` | 93 | 521 | 74.23 | 21.48 | PASS | `FINAL_ANSWER: 08:15` |
| 24 | `fmt_05_path_normalize` | PASS | `stop` | 64 | 431 | 70.78 | 20.19 | PASS | `FINAL_ANSWER: /srv/app/current/config/app.toml` |
| 25 | `fmt_06_sql_null_three_valued` | PASS | `stop` | 87 | 323 | 73.36 | 19.94 | PASS | `FINAL_ANSWER: 0` |
| 26 | `fmt_07_rfc6902_json_patch` | PASS | `stop` | 242 | 386 | 99.00 | 20.38 | PASS | `FINAL_ANSWER: 4:edge:85` |
| 27 | `fmt_08_interval_blackout_subtraction` | PASS | `stop` | 133 | 513 | 83.18 | 19.72 | PASS | `FINAL_ANSWER: 4:80` |
| 28 | `fmt_09_cidr_longest_prefix_match` | PASS | `stop` | 275 | 440 | 100.67 | 19.95 | PASS | `FINAL_ANSWER: gw5-gw4-gw2-gw6-gw0` |
| 29 | `fmt_10_layered_config_interpolation` | PASS | `stop` | 159 | 573 | 78.91 | 21.10 | PASS | `FINAL_ANSWER: postgres://replica.internal:6432?sslmode=require&p` |
| 30 | `loop_01_alternating_parity_seq` | PASS | `stop` | 97 | 253 | 76.53 | 19.86 | PASS | `FINAL_ANSWER: 110011001100` |
| 31 | `loop_02_recursive_collatz_trace` | PASS | `stop` | 87 | 774 | 72.11 | 20.54 | PASS | `FINAL_ANSWER: 20` |
| 32 | `loop_03_hex_byte_rle` | PASS | `stop` | 92 | 285 | 73.72 | 19.56 | PASS | `FINAL_ANSWER: AA` |
| 33 | `loop_04_truth_table_minterms` | PASS | `stop` | 120 | 539 | 76.66 | 19.94 | PASS | `FINAL_ANSWER: 2,4` |
| 34 | `loop_05_dedup_repetitive_stream` | PASS | `stop` | 76 | 57 | 70.44 | 21.99 | PASS | `FINAL_ANSWER: retry-ok-warn-retry-ok-fail` |
| 35 | `loop_06_state_machine_termination` | PASS | `stop` | 185 | 382 | 84.88 | 19.29 | PASS | `FINAL_ANSWER: S2` |
| 36 | `loop_07_rho_cycle_mu_lambda` | PASS | `stop` | 154 | 696 | 79.40 | 20.74 | PASS | `FINAL_ANSWER: 8,2,10` |
| 37 | `loop_08_nested_register_machine` | PASS | `stop` | 173 | 649 | 82.90 | 21.07 | PASS | `FINAL_ANSWER: 0,6,40,5:14` |
| 38 | `loop_09_kmp_lps_self_similar` | MISS | `stop` | 133 | 1627 | 73.26 | 19.30 | PASS | `FINAL_ANSWER: 0,0,1,2,3,0,1,2,3,4,5,4,5,6,7,0` |
| 39 | `loop_10_gray_code_bit_transitions` | PASS | `stop` | 159 | 977 | 81.08 | 20.34 | PASS | `FINAL_ANSWER: 0020:11` |
