# Using `engine_server` as a Local Pi Provider

`engine_server` implements the OpenAI Chat Completions streaming API (`/v1/chat/completions`), Qwen4 XML tool-call parsing (`read`, `bash`, `edit`, `write`), `<think>` $\to$ `reasoning_content` splitting, native tool-call ID token-stream replay, and `preserve_thinking: false` reasoning-aware prefix caching (`vllm#75697`).

---

## 1. Start `engine_server` (`systemd` User Service or Foreground)

Install and enable the persistent user unit (`~/.config/systemd/user/qwen4-zhouyi-engine.service`, staged under `~/.local/lib/qwen4-zhouyi-engine/` so `/tmp` cleanups across reboots do not affect it):

```bash
make install-service
systemctl --user status qwen4-zhouyi-engine.service
```

Or run directly in the foreground:

```bash
BUILD=$(make -s -f Makefile <<< $'print:\n\t@echo $(BUILD)' print 2>/dev/null || echo /tmp/llama-cpp/build/zhouyi-engine)

"$BUILD/engine_server" \
  --host 0.0.0.0 --port 9932 \
  --npu \
  --mtp-model /home/me/models/Qwen4-35B-A3B/mtp-Qwen4-35B-A3B-Q8_0.gguf \
  /home/me/models/Qwen4-35B-A3B-Q2_K-ggml-org/Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf \
  /home/me/models/Qwen4-35B-A3B-Q2_K-ggml-org/Qwen4-35B-A3B-Q2_K-00002-of-00003.gguf \
  /home/me/models/Qwen4-35B-A3B-Q2_K-ggml-org/Qwen4-35B-A3B-Q2_K-00003-of-00003.gguf
```

---

## 2. Configure `~/.pi/agent/models.json`

Add the `zhouyi-qwen4` provider entry under `"providers"` in `~/.pi/agent/models.json`:

```json
{
  "$schema": "https://pi.dev/schemas/models.schema.json",
  "providers": {
    "zhouyi-qwen4": {
      "name": "Zhouyi Qwen4 Engine (CIX P1 NPU + SVE2)",
      "baseUrl": "http://127.0.0.1:9932/v1",
      "api": "openai-completions",
      "apiKey": "none",
      "compat": {
        "supportsStore": false,
        "supportsDeveloperRole": false,
        "supportsReasoningEffort": true,
        "supportsUsageInStreaming": true,
        "supportsFinishReason": true,
        "maxTokensField": "max_tokens",
        "thinkingFormat": "chat-template",
        "thinkingTokenBudgetField": "thinking_budget_tokens",
        "chatTemplateKwargs": {
          "enable_thinking": { "$var": "thinking.enabled" },
          "reasoning_effort": { "$var": "thinking.effort" },
          "preserve_thinking": false
        }
      },
      "models": [
        {
          "id": "qwen4-35b-a3b",
          "name": "Qwen4 35B-A3B Q2_K + MTP2 (Zhouyi NPU, CIX P1)",
          "reasoning": true,
          "thinkingLevelMap": {
            "off": "off",
            "minimal": null,
            "low": "low",
            "medium": null,
            "high": "high",
            "xhigh": "xhigh"
          },
          "input": ["text"],
          "contextWindow": 131072,
          "maxTokens": 131072,
          "promptCache": { "short": 300, "long": 3600 },
          "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 }
        }
      ]
    }
  }
}
```

---

## 3. Run Interactive or Headless Pi Sessions

```bash
# Interactive TUI session (use /model and /thinking to switch effort levels)
pi --model zhouyi-qwen4/qwen4-35b-a3b:low

# Non-interactive agentic run + multi-turn continuation (-c)
pi -p --model zhouyi-qwen4/qwen4-35b-a3b:low \
  "Read hello.c, fix the bug in add() using edit, and verify with gcc."
pi -p -c --model zhouyi-qwen4/qwen4-35b-a3b:low \
  "Now add multiply(int a, int b) and verify output."
```

---

## 3b. Sigma (`i5-1340P` `4P + 8E` + Iris Xe) Service and PiClaw Provider

On Sigma, stage the `ENABLE_XE=1` runtime to `~/.local/lib/qwen4-zhouyi-engine` and run `qwen4-cix-sigma-lan.service` with `--xe --compact-hc --mmproj <mmproj-Qwen4-35B-A3B-Q8_0.gguf> --reasoning-effort low`:

```bash
bash scripts/project-env.sh make ENABLE_XE=1 VULKAN_INCLUDE=/path/to/include stage-runtime
XDG_RUNTIME_DIR=/run/user/$(id -u) systemctl --user enable --now qwen4-cix-sigma-lan.service
```

This exposes the Web UI at `http://192.168.1.70:9932/` (`http://sigma.local:9932/`) and the OpenAI API at `http://192.168.1.70:9932/v1`. Register `local-cix/qwen4-xe-mtp` in `<workspace>/.pi/agent/models.json` (PiClaw) and `~/.pi/agent/models.json` (`pi` CLI):

```json
{
  "providers": {
    "local-cix": {
      "name": "Sigma Qwen4 Engine (Xe + MTP2)",
      "baseUrl": "http://127.0.0.1:9932/v1",
      "api": "openai-completions",
      "apiKey": "none",
      "compat": {
        "supportsStore": false,
        "supportsDeveloperRole": false,
        "supportsReasoningEffort": false,
        "supportsStrictMode": false,
        "supportsOpenAIGrammarTools": false,
        "maxTokensField": "max_tokens",
        "thinkingFormat": "chat-template",
        "chatTemplateKwargs": {
          "enable_thinking": { "$var": "thinking.enabled" },
          "reasoning_effort": { "$var": "thinking.effort" }
        }
      },
      "models": [
        {
          "id": "qwen4-xe-mtp",
          "name": "qwen4-xe-mtp",
          "reasoning": true,
          "thinkingLevelMap": {
            "off": "off",
            "minimal": null,
            "low": "low",
            "medium": null,
            "high": "high",
            "xhigh": "xhigh",
            "max": null
          },
          "input": ["text", "image"],
          "contextWindow": 131072,
          "maxTokens": 16384,
          "cost": { "input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0 }
        }
      ]
    }
  }
}
```

---

## 4. How Pi Agentic Prefix Caching Works Under the Hood

1. **Exact Tool-Call Token-ID Replay (`REPLY_CACHE_SLOTS = 64`):**
   - OpenAI clients trim whitespace-only assistant `content` to `null` and `JSON.stringify()` tool arguments on replay, which would normally alter 1–3 BPE tokens around `<tool_call>` and miss the recurrent GDN output checkpoint.
   - Treat `call_chatcmpl-<seq>-<start_ns_hex>_<index>` as an opaque ID. The server checks the assistant text, retained reasoning and every tool ID, function name and argument string before replaying generated tokens. If any field differs, it encodes the supplied history instead. Preserve the original argument string to avoid a miss caused by reformatting JSON.
2. **Reasoning-Aware Tool-Loop Pinning (`preserve_thinking: false`):**
   - Within an active tool loop (`read` $\to$ `edit` $\to$ `bash` $\to$ final answer), `<think>` blocks stay intact and resume from each tool-call output state (`12.3–13.8 tok/s` decode).
   - When the next user message arrives (`pi -c`), prior `<think>` blocks are dropped and the session resumes directly from the pinned tool-loop base checkpoint (`91.8%+` cached tokens).

## 5. Diagnosing incomplete turns

- Inspect the server request ID and `finish`, `cause`, `max_tokens`, `limit_source`, `thinking_budget`, `eos_redirect` and `send_failed` in the journal. Limits are **per request**; negative thinking budget means no separate reasoning quota. `limit_source=context` means the effective cap equals the remaining context, even if a client supplied that exact value. `same_turn_penalty_tokens` and `prior_penalty_tokens` are history sizes, not generated tokens. These diagnostics do not log prompts, reasoning, tool arguments or results.
- `prefill_tps` counts only newly evaluated input. Generation tok/s uses `gen - 1` and `decode_ms`, since the first token comes from prefill. A restart loses the in-memory cache. A long first prefill after restart does not measure decode speed.
- `stop` is a clean EOS or a client stop in visible output. `length` indicates an incomplete response; check the journal for a token limit, loop guard, callback, interrupted structure or cancellation. An engine error, unfinished reasoning at EOS, reasoning-only reply or malformed native tool batch is an error, not a successful empty answer. Streaming errors use a JSON `error` event followed by `[DONE]` if the socket still works. Treat missing terminal events as failure, not permission to execute a partial call.
- For sampled, non-tool chat ending in a user message, an early EOS in the initial reasoning span may be replaced once by `</think>` if there is room to continue. `end_think_on_eos: false` disables this. It never raises a token limit. Greedy requests, inline reasoning, explicit nonnegative thinking budgets, stops, tool requests and structured responses do not use this recovery.
- Native and alternate XML tools are published only on clean EOS. The engine rejects only structurally broken calls: an undeclared function, unclosed markup, duplicate keys, mixed native/text batches or a forced-choice mismatch (`tool_issue=` names the first reason, never the arguments). A complete call to a declared function is published even when a required key is missing, a key is undeclared or a value has the wrong type; it is logged as `tool_issue=schema_mismatch`. The client's validator then returns a tool error the model can correct, instead of failing a whole turn after a long prefill. Literal newlines and tabs inside JSON string values of array/object parameters are escaped. Clients must validate their full schemas and authorization before executing anything. Only dispatch on `finish_reason: tool_calls`. Failure trailers in tool results affect repetition penalties, not execution. A prose promise is not a tool invocation; the engine does not automatically retry commands.
- `prefix_common` is the longest match between the new prompt and the previous live tokens. When it is far above `cached`, the client changed history the engine had already processed and the checkpoint nearest below the edit was reused. Checkpoint eviction keeps evenly spread prefix coverage, so an edit in older history re-evaluates at most a few thousand tokens rather than the whole prompt.
- On clean EOS the server can recover a native call whose complete, validated `</function>` body is followed by a missing or textual outer close. An unfinished body, ambiguous batch or interrupted generation is not dispatched. Recovered markup is not replayed verbatim. `tool_recovery`, `open_call`, `pending_calls` and `call_bytes` provide diagnostics without call contents. Streams with `X-Conversation-Id` also get a visible failure notice for the bundled Web UI, which otherwise ignores top-level SSE errors; the error event and `[DONE]` are still sent if the socket is writable.
