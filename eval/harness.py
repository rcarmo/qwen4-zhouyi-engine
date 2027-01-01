#!/usr/bin/env python3
"""Containerized lm_eval[api] sanity and anti-loop harness for Qwen4 OpenAI servers."""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import glob
import http.server
import json
import os
import pathlib
import re
import shutil
import socketserver
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any

LEAK_PATTERNS = (
    "<tool_call>",
    "</tool_call>",
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
)


def detect_loop_issues(
    content: str,
    reasoning: str,
    finish_reason: str | None,
) -> list[str]:
    """Audit both reasoning and visible reply for repetition loops or malformed output."""
    issues: list[str] = []

    if finish_reason == "length":
        issues.append("truncated_at_max_tokens")

    if not content or not content.strip():
        issues.append("empty_visible_content")

    for label, text in (("content", content or ""), ("reasoning", reasoning or "")):
        if not text:
            continue
        for pat in LEAK_PATTERNS:
            if pat in text:
                issues.append(f"{label}:leaked_control_token:{pat}")
                break
        if "<think>" in text and "</think>" not in text:
            issues.append(f"{label}:unclosed_think_tag")

        # 1. Alphanumeric runaway ('aaaaaa...') or multi-symbol periodic loop ('010101...', 'ab ab ...'),
        #    excluding Markdown table horizontal rules ('|---|---|' / '------').
        if re.search(r"([A-Za-z0-9])\1{31,}", text):
            issues.append(f"{label}:char_runaway_32x")
        for m in re.finditer(r"(.{2,16}?)\1{9,}", text):
            unit = m.group(1)
            if len(set(unit)) >= 2 and not re.fullmatch(r"[\s|\-:+=_*]+", unit):
                issues.append(f"{label}:substring_repeat_10x")
                break

        # 2. Consecutive identical non-trivial lines (>= 4 times in a row)
        lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 6]
        run = 1
        for i in range(1, len(lines)):
            if lines[i] == lines[i - 1]:
                run += 1
                if run >= 4:
                    issues.append(f"{label}:consecutive_line_loop")
                    break
            else:
                run = 1

        # 3. Word 8-gram repetition / low-diversity loop on prose (strip Markdown table pipes)
        words = [w for w in text.split() if not re.fullmatch(r"[|\-:]+", w)]
        if len(words) >= 64:
            ngrams = [tuple(words[i : i + 8]) for i in range(len(words) - 7)]
            counts = collections.Counter(ngrams)
            _, top_cnt = counts.most_common(1)[0]
            unique_ratio = len(counts) / len(ngrams)
            if unique_ratio < 0.50 or (top_cnt >= 8 and unique_ratio < 0.80):
                issues.append(
                    f"{label}:ngram8_loop(max={top_cnt},uniq={unique_ratio:.2f})"
                )

    return issues


class ProxyRecorder:
    """Thread-safe pass-through proxy capturing server timings and reasoning_content."""

    def __init__(self, upstream_base: str, max_gen_toks: int) -> None:
        self.upstream_base = upstream_base.rstrip("/")
        if self.upstream_base.endswith("/chat/completions"):
            self.upstream_base = self.upstream_base[: -len("/chat/completions")]
        self.max_gen_toks = max_gen_toks
        self.records: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw_req = self.rfile.read(length)
                try:
                    req_json = json.loads(raw_req.decode("utf-8"))
                except Exception:
                    req_json = {}

                # Normalize deterministic greedy parameters & cap max_tokens
                req_json.setdefault("temperature", 0.0)
                req_json.setdefault("seed", 421)
                req_json.setdefault("cache_prompt", False)
                req_json.setdefault("reasoning_effort", "low")
                if "max_tokens" not in req_json or int(req_json["max_tokens"]) <= 0:
                    req_json["max_tokens"] = outer.max_gen_toks
                req_json.setdefault(
                    "thinking_budget_tokens", max(256, int(req_json["max_tokens"]) // 2)
                )

                target_url = f"{outer.upstream_base}/chat/completions"
                fwd = urllib.request.Request(
                    target_url,
                    data=json.dumps(req_json).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                t0 = time.monotonic()
                try:
                    with outer._opener.open(fwd, timeout=180) as resp:
                        status = resp.status
                        raw_resp = resp.read()
                except urllib.error.HTTPError as exc:
                    status = exc.code
                    raw_resp = exc.read()
                elapsed_ms = (time.monotonic() - t0) * 1000.0

                try:
                    resp_json = json.loads(raw_resp.decode("utf-8"))
                except Exception:
                    resp_json = {}

                choice = (resp_json.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                content = msg.get("content") or ""
                reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
                finish_reason = choice.get("finish_reason")
                timings = resp_json.get("timings") or {}
                usage = resp_json.get("usage") or {}
                server_loop = resp_json.get("loop_detection") or {}

                issues = detect_loop_issues(content, reasoning, finish_reason)
                if server_loop.get("stopped"):
                    issues.append("server_stopped_loop")
                user_msgs = [
                    m.get("content", "")
                    for m in req_json.get("messages", [])
                    if m.get("role") == "user"
                ]
                with outer._lock:
                    idx = len(outer.records)
                    outer.records.append(
                        {
                            "index": idx,
                            "status": status,
                            "wall_ms": round(elapsed_ms, 3),
                            "finish_reason": finish_reason,
                            "prompt_preview": (user_msgs[-1][:100] if user_msgs else ""),
                            "content": content,
                            "reasoning_chars": len(reasoning),
                            "usage": usage,
                            "timings": timings,
                            "server_loop_detection": server_loop,
                            "loop_issues": issues,
                            "sane": (status == 200 and len(issues) == 0),
                        }
                    )
                print(
                    f"  [eval {idx + 1:02d}] status={status} finish={finish_reason} "
                    f"prompt={timings.get('prompt_n', 0)} ({timings.get('prompt_per_second', 0.0):.1f} tok/s) "
                    f"pred={timings.get('predicted_n', 0)} ({timings.get('predicted_per_second', 0.0):.1f} tok/s) "
                    f"sane={status == 200 and len(issues) == 0}",
                    file=sys.stderr,
                    flush=True,
                )

                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw_resp)))
                self.end_headers()
                self.wfile.write(raw_resp)

        class ThreadedServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True

        self._httpd = ThreadedServer(("127.0.0.1", 0), Handler)
        self.port = self._httpd.server_address[1]
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self) -> "ProxyRecorder":
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


def run_self_test() -> int:
    """Offline unit tests for anti-loop auditor and lm_eval task YAML loading."""
    # 1. Clean reply passes
    assert (
        detect_loop_issues(
            "Step 1: 7^13 mod 100 = 7.\nFINAL_ANSWER: 32",
            "Quick check: 7^4 = 2401 == 1 mod 100, so 7^13 == 7. 5^6 = 15625 == 25. 7+25=32.",
            "stop",
        )
        == []
    )
    # 2. Truncation caught
    assert "truncated_at_max_tokens" in detect_loop_issues("partial", "", "length")
    # 3. Empty visible reply caught
    assert "empty_visible_content" in detect_loop_issues("   ", "thinking...", "stop")
    # 4. Character/substring runaway caught
    assert any(
        "substring_repeat_10x" in x
        for x in detect_loop_issues("0 1 " * 20, "", "stop")
    )
    # 5. Consecutive line loop in reasoning caught
    loop_reasoning = "\n".join(["Let us re-verify step 1 carefully."] * 5)
    assert any(
        "reasoning:consecutive_line_loop" in x
        for x in detect_loop_issues("FINAL_ANSWER: 1", loop_reasoning, "stop")
    )
    # 6. Word 8-gram loop caught, while valid Markdown tables pass
    phrase = "we check the next state transition again now "
    assert any(
        "ngram8_loop" in x for x in detect_loop_issues(phrase * 10, "", "stop")
    )
    md_table = (
        "| Step | Val | Rule |\n|---|---|--------------------------|\n"
        + "\n".join(f"| {i} | {100 - i} | even -> /2 |" for i in range(20))
        + "\nFINAL_ANSWER: 20"
    )
    assert detect_loop_issues(md_table, "", "stop") == []
    # 7. Leaked control token caught
    assert any(
        "leaked_control_token" in x
        for x in detect_loop_issues("ok <|im_end|>", "", "stop")
    )

    # 8. Verify lm_eval loads tasks/qwen4_sanity.yaml & regex filter extracts FINAL_ANSWER
    from lm_eval.tasks import TaskManager

    tasks_dir = str(pathlib.Path(__file__).resolve().parent / "tasks")
    tm = TaskManager(include_path=tasks_dir)
    if hasattr(tm, "load"):
        loaded = tm.load(["qwen4_sanity"])
        task = loaded["tasks"]["qwen4_sanity"] if "tasks" in loaded else loaded["qwen4_sanity"]
    else:
        task = tm.load_task_or_group(["qwen4_sanity"])["qwen4_sanity"]
    docs = list(task.test_docs())
    assert 1 <= len(docs) <= 100, f"expected 1..100 docs, got {len(docs)}"

    # Verify regex filter behavior on sample response
    m = re.findall(
        r"(?m)FINAL_ANSWER:\s*`?([^`\r\n]+?)`?\s*$",
        "Reasoning...\nFINAL_ANSWER: `/->~1`  \n",
    )
    assert m and m[-1] == "/->~1", f"unexpected regex match: {m}"
    print(f"PASS: self-test ok ({len(docs)} qwen4_sanity items validated)")
    return 0


def find_lm_eval_summary(lm_dir: pathlib.Path) -> dict[str, Any]:
    files = sorted(lm_dir.rglob("results_*.json"))
    if not files:
        return {}
    return json.loads(files[-1].read_text(encoding="utf-8"))


def run_eval(args: argparse.Namespace) -> int:
    if args.limit < 1 or args.limit > 200:
        print("ERROR: --limit must be between 1 and 200", file=sys.stderr)
        return 2

    os.environ.setdefault("OPENAI_API_KEY", "EMPTY")
    work_root = pathlib.Path(__file__).resolve().parent
    tasks_dir = work_root / "tasks"
    out_dir = pathlib.Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    lm_tmp = pathlib.Path(os.environ.get("TMPDIR", "/tmp")) / f"lm_eval_{stamp}"
    lm_tmp.mkdir(parents=True, exist_ok=True)

    input_jsonl = work_root / "inputs" / "qwen4_sanity.jsonl"
    input_items = [
        json.loads(ln)
        for ln in input_jsonl.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    dataset_len = len(input_items)

    with ProxyRecorder(args.base_url, args.max_gen_toks) as proxy:
        proxy_url = f"http://127.0.0.1:{proxy.port}/v1/chat/completions"
        model_args = (
            f"model={args.model},"
            f"base_url={proxy_url},"
            f"num_concurrent=1,"
            f"max_retries=1,"
            f"timeout=240,"
            f"max_length=8192,"
            f"eos_string=<|im_end|>"
        )
        cmd = [
            sys.executable,
            "-m",
            "lm_eval",
            "--model",
            "local-chat-completions",
            "--tasks",
            args.tasks,
            "--include_path",
            str(tasks_dir),
            "--model_args",
            model_args,
            "--apply_chat_template",
            "--output_path",
            str(lm_tmp),
            "--log_samples",
        ]
        if args.limit < dataset_len:
            cmd.extend(["--limit", str(args.limit)])
        t_start = time.monotonic()
        proc = subprocess.run(cmd, check=False)
        wall_s = time.monotonic() - t_start
        records = list(proxy.records)

    if proc.returncode != 0:
        print(f"ERROR: lm_eval exited with status {proc.returncode}", file=sys.stderr)
        return proc.returncode

    lm_res = find_lm_eval_summary(lm_tmp)
    task_metrics = (lm_res.get("results") or {}).get(args.tasks, {})
    exact_match = task_metrics.get(
        "exact_match,final_answer",
        task_metrics.get("exact_match,none", 0.0),
    )

    prefill_tps_vals = [
        float(r["timings"]["prompt_per_second"])
        for r in records
        if r.get("timings", {}).get("prompt_per_second", 0) > 0
    ]
    decode_tps_vals = [
        float(r["timings"]["predicted_per_second"])
        for r in records
        if r.get("timings", {}).get("predicted_per_second", 0) > 0
    ]
    total_prompt_toks = sum(int(r.get("timings", {}).get("prompt_n", 0)) for r in records)
    total_prompt_ms = sum(float(r.get("timings", {}).get("prompt_ms", 0.0)) for r in records)
    total_pred_toks = sum(int(r.get("timings", {}).get("predicted_n", 0)) for r in records)
    total_pred_ms = sum(float(r.get("timings", {}).get("predicted_ms", 0.0)) for r in records)
    total_drafts = sum(int(r.get("timings", {}).get("draft_n", 0)) for r in records)
    total_accepted = sum(int(r.get("timings", {}).get("draft_n_accepted", 0)) for r in records)

    # Per-doc exact_match from lm_eval samples JSONL for per-category breakdown
    doc_scores: dict[int, float] = {}
    for sf in sorted(lm_tmp.rglob("samples_*.jsonl")):
        for ln in sf.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                s = json.loads(ln)
                doc_scores[int(s["doc_id"])] = float(s.get("exact_match", 0.0))

    categories: dict[str, dict[str, Any]] = {}
    for i, r in enumerate(records):
        cat = input_items[i]["category"] if i < len(input_items) else "unknown"
        r["id"] = input_items[i]["id"] if i < len(input_items) else f"item_{i}"
        r["category"] = cat
        r["exact_match"] = doc_scores.get(i, 0.0)
        b = categories.setdefault(
            cat,
            {"tests": 0, "exact": 0, "sane": 0, "p_tok": 0, "p_ms": 0.0, "g_tok": 0, "g_ms": 0.0, "p_tps": [], "g_tps": [], "d_n": 0, "d_acc": 0},
        )
        b["tests"] += 1
        b["exact"] += int(r["exact_match"] >= 1.0)
        b["sane"] += int(bool(r["sane"]))
        tm = r.get("timings") or {}
        b["p_tok"] += int(tm.get("prompt_n", 0))
        b["p_ms"] += float(tm.get("prompt_ms", 0.0))
        b["g_tok"] += int(tm.get("predicted_n", 0))
        b["g_ms"] += float(tm.get("predicted_ms", 0.0))
        if tm.get("prompt_per_second", 0) > 0:
            b["p_tps"].append(float(tm["prompt_per_second"]))
        if tm.get("predicted_per_second", 0) > 0:
            b["g_tps"].append(float(tm["predicted_per_second"]))
        b["d_n"] += int(tm.get("draft_n", 0))
        b["d_acc"] += int(tm.get("draft_n_accepted", 0))

    category_summary = {}
    for cat, b in categories.items():
        category_summary[cat] = {
            "tests": b["tests"],
            "exact_match_count": b["exact"],
            "sane_count": b["sane"],
            "prompt_tokens": b["p_tok"],
            "predicted_tokens": b["g_tok"],
            "prefill_tps_aggregate": round(b["p_tok"] * 1000.0 / b["p_ms"], 2) if b["p_ms"] > 0 else 0.0,
            "prefill_tps_median": round(statistics.median(b["p_tps"]), 2) if b["p_tps"] else 0.0,
            "decode_tps_aggregate": round(b["g_tok"] * 1000.0 / b["g_ms"], 2) if b["g_ms"] > 0 else 0.0,
            "decode_tps_median": round(statistics.median(b["g_tps"]), 2) if b["g_tps"] else 0.0,
            "mtp_drafts_offered": b["d_n"],
            "mtp_drafts_accepted": b["d_acc"],
        }

    loop_failures = [r for r in records if not r["sane"]]

    summary = {
        "timestamp_utc": stamp,
        "model": args.model,
        "upstream_base_url": args.base_url,
        "task": args.tasks,
        "num_tests": len(records),
        "wall_seconds": round(wall_s, 3),
        "exact_match": round(float(exact_match), 4),
        "exact_match_count": round(float(exact_match) * len(records)),
        "sane_count": len(records) - len(loop_failures),
        "loop_or_sanity_failures": len(loop_failures),
        "all_sane_no_loops": len(records) > 0 and len(loop_failures) == 0,
        "throughput": {
            "prefill_tps_median": round(statistics.median(prefill_tps_vals), 3) if prefill_tps_vals else 0.0,
            "prefill_tps_aggregate": round(total_prompt_toks * 1000.0 / total_prompt_ms, 3) if total_prompt_ms > 0 else 0.0,
            "decode_tps_median": round(statistics.median(decode_tps_vals), 3) if decode_tps_vals else 0.0,
            "decode_tps_aggregate": round(total_pred_toks * 1000.0 / total_pred_ms, 3) if total_pred_ms > 0 else 0.0,
            "total_prompt_tokens": total_prompt_toks,
            "total_predicted_tokens": total_pred_toks,
            "mtp_drafts_offered": total_drafts,
            "mtp_drafts_accepted": total_accepted,
        },
        "categories": category_summary,
        "lm_eval_metrics": task_metrics,
        "failed_sanity_indices": [
            {"index": r["index"], "id": r.get("id", ""), "issues": r["loop_issues"]}
            for r in loop_failures
        ],
    }

    responses_path = out_dir / "responses.jsonl"
    with responses_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Copy raw lm_eval results + sample logs
    lm_out_sub = out_dir / "lm_eval"
    if lm_out_sub.exists():
        shutil.rmtree(lm_out_sub)
    shutil.copytree(lm_tmp, lm_out_sub)

    tp = summary["throughput"]
    report_lines = [
        f"# Qwen4 Sanity & Anti-Loop Evaluation ({stamp})",
        "",
        f"- **Model**: `{args.model}` (`{args.base_url}`)",
        f"- **Task**: `{args.tasks}` (`{summary['num_tests']}` tests, `lm_eval` `local-chat-completions`)",
        f"- **Exact Match**: **`{summary['exact_match_count']}/{summary['num_tests']}` (`{summary['exact_match'] * 100:.1f}%`)**",
        f"- **Sanity / Anti-Loop**: **`{summary['sane_count']}/{summary['num_tests']}` sane (`{summary['loop_or_sanity_failures']}` loops/truncations)**",
        f"- **Prefill Throughput**: **`{tp['prefill_tps_aggregate']:.2f} tok/s` aggregate** (`{tp['prefill_tps_median']:.2f} tok/s` median across `{tp['total_prompt_tokens']}` prompt tokens)",
        f"- **Decode Throughput**: **`{tp['decode_tps_aggregate']:.2f} tok/s` aggregate** (`{tp['decode_tps_median']:.2f} tok/s` median across `{tp['total_predicted_tokens']}` generated tokens; MTP drafts `{tp['mtp_drafts_accepted']}/{tp['mtp_drafts_offered']}`)",
        f"- **Wall Time**: `{summary['wall_seconds']:.1f} s`",
        "",
        "## Category Summary",
        "",
        "| Category | Tests | Exact Match | Sane / No-Loop | Prompt Toks | Gen Toks | Prefill (`agg` / `med` tok/s) | Decode (`agg` / `med` tok/s) | MTP Accepted |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cat, cs in category_summary.items():
        pct_em = 100.0 * cs["exact_match_count"] / max(1, cs["tests"])
        d_pct = 100.0 * cs["mtp_drafts_accepted"] / max(1, cs["mtp_drafts_offered"])
        report_lines.append(
            f"| `{cat}` | {cs['tests']} | `{cs['exact_match_count']}/{cs['tests']}` (`{pct_em:.0f}%`) "
            f"| `{cs['sane_count']}/{cs['tests']}` | {cs['prompt_tokens']} | {cs['predicted_tokens']} "
            f"| `{cs['prefill_tps_aggregate']:.2f}` / `{cs['prefill_tps_median']:.2f}` "
            f"| `{cs['decode_tps_aggregate']:.2f}` / `{cs['decode_tps_median']:.2f}` "
            f"| `{cs['mtp_drafts_accepted']}/{cs['mtp_drafts_offered']}` (`{d_pct:.1f}%`) |"
        )
    report_lines.extend([
        "",
        "## Per-Test Sanity & Output Audit",
        "",
        "| # | ID | Match | Finish | Prompt Toks | Gen Toks | Prefill tok/s | Decode tok/s | Sane | Final Answer |",
        "|---:|---|---|---|---:|---:|---:|---:|---|---|",
    ])
    for r in records:
        tm = r.get("timings") or {}
        ans_matches = [
            ln.strip()
            for ln in (r.get("content") or "").splitlines()
            if "FINAL_ANSWER:" in ln
        ]
        if ans_matches:
            tail = ans_matches[-1]
        else:
            lines_nc = [ln.strip() for ln in (r.get("content") or "").splitlines() if ln.strip()]
            tail = lines_nc[-1] if lines_nc else ""
        tail = tail.replace("|", "\\|")[:64]
        em_str = "PASS" if r.get("exact_match", 0.0) >= 1.0 else "MISS"
        report_lines.append(
            f"| {r['index']} | `{r.get('id', '')}` | {em_str} | `{r['finish_reason']}` | {tm.get('prompt_n', 0)} | {tm.get('predicted_n', 0)} "
            f"| {tm.get('prompt_per_second', 0.0):.2f} | {tm.get('predicted_per_second', 0.0):.2f} "
            f"| {'PASS' if r['sane'] else 'FAIL: ' + ','.join(r['loop_issues'])} | `{tail}` |"
        )

    report_path = out_dir / "report.md"
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    if args.archive_dir:
        arch = pathlib.Path(args.archive_dir).resolve() / f"eval-{stamp}"
        arch.mkdir(parents=True, exist_ok=True)
        shutil.copy2(summary_path, arch / "summary.json")
        shutil.copy2(report_path, arch / "report.md")
        shutil.copy2(responses_path, arch / "responses.jsonl")

    print(json.dumps(summary, indent=2))
    return 0 if summary["all_sane_no_loops"] else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true", help="Run offline unit tests and exit")
    ap.add_argument("--base-url", default="http://127.0.0.1:9932/v1", help="Upstream OpenAI /v1 base URL")
    ap.add_argument("--model", default="qwen4-xe-mtp", help="Model ID served by upstream")
    ap.add_argument("--tasks", default="qwen4_sanity", help="lm_eval task name")
    ap.add_argument("--limit", type=int, default=40, help="Max test instances (1..200)")
    ap.add_argument("--max-gen-toks", type=int, default=2048, help="Max generated tokens per item")
    ap.add_argument("--output-dir", default="/work/outputs", help="Directory for summary.json & report.md")
    ap.add_argument("--archive-dir", default="", help="Optional workspace tmp/qwen4-eval/runs archive root")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()
    return run_eval(args)


if __name__ == "__main__":
    raise SystemExit(main())
