# Sigma chat and inert agent canary

Model-free checks (Python 3.11+, standard library):

```sh
bash scripts/project-env.sh exec python3 -B tools/check_service_agentic.py -v
```

These replace the socket factory with in-memory HTTP fixtures and forbid real sockets. They test the CLI, sequence, deadline, refusals, response framing, truncation, replay, schema and privacy checks. They do not measure inference.

## Authorized service window only

The deployment controller must verify the exact binary and model, exclusive idle window, host limits, deadline and rollback. This script neither manages services nor loads weights. Run it against **one** already running Sigma canary. Example inside the controller, with `$run` a private evidence directory under `$PROJECT_TMP_ROOT/runs/`:

```sh
umask 077
python3 -B scripts/service-agentic-check.py --run-local --port 19932 --deadline 90 > "$run/agentic.json"
```

Require exit 0 and a complete JSON report with `ok: true`. Treat missing evidence, timeout or failure as a failed gate. Do not retry automatically. Verify drain and service health independently. The slot check is a snapshot, not an exclusive lock.

- Fixed `127.0.0.1`, explicit port, no proxy, redirect, retries or concurrent requests. Only `/health`, `/slots` and `/v1/chat/completions`. No tool endpoint, interpreter or generated code execution. No arbitrary input prompts.
- 14 serial POSTs (13 generations plus one expected HTTP 400), at most 527 requested generation tokens across the 13, 17 GETs, 25 s socket timeout and 90 s default overall alarm (1–180 s). Each response is limited to 256 KiB. Seed 421, temperature zero, neutral penalties, thinking off. Normal engine speculation remains enabled per service configuration.
- JSON stdout contains fixed case labels, status, finish, counts, elapsed time and observations. It excludes text, arguments, IDs, reasoning and server error messages. This does not control server-side logging. Keep the report with the controller's commit and binary identity.

## Interpreting the report

**Gates:** correct Sigma health and idle slot; HTTP, JSON, response identity, one choice, strict finish and token accounting; no errors, structured refusals or stopped loops. SSE must have one terminal with usage followed by `[DONE]`. The parser targets `engine_server`'s atomic tool deltas and call IDs, not arbitrary OpenAI-compatible servers.

- Replay a ledger over SSE, branch the inventory history twice, revisit the first branch and compare to cache disabled. Immediate prompt replays and the return to branch A must reuse all but at most one prompt token, with nonzero reuse. The disabled control must reuse none. Compare visible text, calls (excluding request-specific IDs), finish, prompt and completion counts. Call comparison distinguishes booleans, integers and floats, including nested values. This is **not token ID parity** or a performance measurement.
- Reject conflicting continuation flags with HTTP 400. Continue the exact whitespace-bearing assistant prefix in JSON and SSE.
- Offer two read-only fictional functions with `tool_choice:auto`. Accept either a normal answer or a declared, structurally valid call batch. Cap a stream one token before the observed tool completion (one token for prose); only this request may end in `length`, and no call may escape. Compare full JSON and SSE replays.
- Reuse the validated call ID only for the exact stock fixture, otherwise supply fixed history. Supply only canned results. A separate transcript covers parallel calls, one error and a corrected retry. `tool_choice:none` prevents further structured calls on result turns.

**Coverage:** `ok: true` means the protocol gates passed, not that the model proposed a call. If it did not, `coverage.generated_tool` and `coverage.tool_cutoff` are both `inconclusive`. Otherwise `observed_json_and_sse` records a matching proposal and `capped_no_calls` records only that the shorter generation ended at its cap without emitting a call. The API cannot show whether a call was pending internally at cutoff. The canned history does not count as a generated proposal.

**Observations, not gates:** arithmetic, exact copy, tool selection, argument schema matches and whether a proposal linked to the canned result. This server deliberately permits correctable argument type/field mismatches. An absent proposal is not evidence that the generated-call path worked. Invalid argument JSON, duplicate keys, wrong call identity, undeclared names and inconsistent terminals are hard failures.

The simulated stock result asks for “only the unit count”, not explicitly digits only. After trimming outer whitespace the report separates three checks:

| Observation | `17` | `17 units` | `117` | `-17` or `17.0` |
|---|---|---|---|---|
| `stock_value` — one unambiguous expected count | true | true | false | false |
| `stock_digits_only` — ASCII digits regardless of value | true | false | true | false |
| `stock_exact` — exact expected digits (the former `stock_value` check) | true | false | false | false |

Value scoring uses a conservative whole-answer match, not a search for `17`. It permits simple count labels, a unit suffix, a final period and balanced bold or code markup around the number. A stock or count label may identify the fixture with `in bin B7` or `for bin B7`. The bin ID is literal and case-sensitive, not an arbitrary identifier or another count. Wrong bins, partial IDs, negation, hedging, extra clauses, signs, decimals, multiple values and unsupported phrasing receive no credit. This does not change the branch B expectation: 16 free minus 4 shipped plus 1 released equals 13. A reply of 12 is an arithmetic failure even if the protocol passed.
