#!/usr/bin/env python3
"""Opt-in, single-client Sigma canary. Only static fixtures; no tool execution."""
import argparse
import http.client
import json
import math
import re
import signal
import time

MODEL = 'qwen4-xe-mtp'
CHAT = '/v1/chat/completions'
SEED = 421
MAX_BYTES = 256 * 1024
# These are context for a chat completion, not a local tool registry.
TOOLS = [
    dict(type='function', function=dict(name=name, description=description, parameters=dict(
        type='object', properties={key: dict(type=kind)}, required=[key], additionalProperties=False)))
    for name, description, key, kind in (
        ('stock_count', 'Units in a named warehouse bin.', 'bin', 'string'),
        ('held_count', 'Units reserved by a numeric order ID.', 'order', 'integer'))
]


class Failure(Exception):
    """Only fixed labels may be included in the report."""


def require(ok, label):
    if not ok:
        raise Failure(label)


def decode(text):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), 'duplicate_key')
        return obj

    def number(token):
        value = float(token)
        require(math.isfinite(value), 'nonfinite_number')
        return value

    try:
        return json.loads(text, object_pairs_hook=unique, parse_constant=number, parse_float=number)
    except (ValueError, RecursionError):
        raise Failure('invalid_json') from None


def checked(obj):
    require(isinstance(obj, dict), 'object_expected')
    require('error' not in obj and obj.get('refusal') is None, 'error_or_refusal')
    return obj


def request(port, path, body=None, status=200):
    # No DNS names, environment proxies, redirects, retries or arbitrary paths.
    conn = http.client.HTTPConnection('127.0.0.1', port, timeout=25)
    try:
        payload = None if body is None else json.dumps(body).encode()
        require(payload is None or len(payload) <= 16384, 'request_size')
        conn.request('GET' if body is None else 'POST', path, payload, {'Content-Type': 'application/json'})
        with conn.getresponse() as response:
            require(response.status == status, 'unexpected_http_status')
            stream = body is not None and body['stream'] and status == 200
            mime = 'text/event-stream' if stream else 'application/json'
            require(response.headers.get_content_type() == mime, 'content_type')
            size = response.length
            raw = response.read(MAX_BYTES + 1)
            require(0 < len(raw) <= MAX_BYTES and size in (None, len(raw)), 'response_size')
            text = raw.decode('utf-8')
            return text if stream else decode(text)
    finally:
        conn.close()


def packets(text):
    # engine_server emits one complete data line per event plus optional pings.
    frames = text.replace('\r\n', '\n').split('\n\n')
    require(frames[-2:] == ['data: [DONE]', ''], 'missing_or_trailing_done')
    for frame in frames[:-2]:
        if frame == ': ping':
            continue
        require(frame.startswith('data: ') and '\n' not in frame, 'bad_sse_frame')
        yield decode(frame[6:])


def count(obj, key):
    n = checked(obj).get(key)
    require(type(n) is int and 0 <= n <= 131072, 'invalid_count')
    return n


def usage(packet, body, finish):
    u, t = checked(packet.get('usage')), checked(packet.get('timings'))
    prompt, predicted = count(u, 'prompt_tokens'), count(u, 'completion_tokens')
    cache = count(u.get('prompt_tokens_details'), 'cached_tokens')
    require(prompt > 0 and 0 < predicted <= body['max_tokens'] and
            prompt + predicted == count(u, 'total_tokens') and
            predicted == count(t, 'predicted_n') and cache == count(t, 'cache_n') and
            prompt == cache + count(t, 'prompt_n'), 'usage_mismatch')
    require(body['cache_prompt'] or not cache, 'cache_not_disabled')
    require(checked(packet.get('loop_detection')).get('stopped') is False, 'output_loop')
    require(finish != 'length' or predicted == body['max_tokens'], 'early_length')
    return dict(prompt=prompt, predicted=predicted, cached=cache)


def check_call(call, index, stream, completion_id, tools):
    # This server publishes each deferred call atomically, not argument fragments.
    require(checked(call).get('type') == 'function' and index < 16 and
            call.get('id') == f'call_{completion_id}_{index}', 'bad_call_identity')
    if stream:
        require(count(call, 'index') == index, 'bad_call_index')
    fn = checked(call.get('function'))
    name, raw = fn.get('name'), fn.get('arguments')
    definition = next((t['function'] for t in tools if t['function']['name'] == name), None)
    require(definition is not None and isinstance(raw, str), 'undeclared_or_invalid_call')
    args = decode(raw)
    require(isinstance(args, dict), 'arguments_not_object')
    # The server deliberately forwards structurally valid but mistyped arguments
    # for correction. Record schema quality separately; never dispatch them.
    props = definition['parameters']['properties']
    types = {'integer': int, 'string': str}
    matches = args.keys() == props.keys() and all(type(args[k]) is types[p['type']] for k, p in props.items())
    # Canonical JSON compares nested values without Python's True == 1 == 1.0.
    return name, json.dumps(args, sort_keys=True, separators=(',', ':')), matches


def completion(reply, body, *, capped=False):
    stream = body['stream']
    tools = body.get('tools', []) if body.get('tool_choice') == 'auto' else []
    finish = cid = None
    text, calls = [], []
    for packet in packets(reply) if stream else [reply]:
        require(finish is None, 'after_terminal')
        checked(packet)
        ident = packet.get('id')
        require(isinstance(ident, str) and re.fullmatch(r'chatcmpl-[A-Za-z0-9_-]{1,64}', ident)
                and cid in (None, ident), 'bad_completion_id')
        first = cid is None
        cid = ident
        kind = 'chat.completion.chunk' if stream else 'chat.completion'
        require(packet.get('model') == MODEL and packet.get('object') == kind, 'wrong_model_or_object')
        choices = packet.get('choices')
        require(isinstance(choices, list) and len(choices) == 1, 'choice_count')
        choice = checked(choices[0])
        require(count(choice, 'index') == 0 and 'finish_reason' in choice, 'choice_fields')
        msg = checked(choice.get('delta' if stream else 'message'))
        require((not first and 'role' not in msg) or msg.get('role') == 'assistant', 'bad_role')
        content = msg.get('content', '')
        if content is None and not stream and msg.get('tool_calls'):
            content = ''
        require(isinstance(content, str) and isinstance(msg.get('reasoning_content', ''), str), 'bad_content')
        content.encode('utf-8')  # reject escaped unpaired surrogates
        text.append(content)
        if 'tool_calls' in msg:
            batch = msg['tool_calls']
            require(isinstance(batch, list) and batch, 'bad_call_list')
            for call in batch:
                calls.append(check_call(call, len(calls), stream, cid, tools))
        finish = choice['finish_reason']
        require(finish is not None or 'usage' not in packet, 'early_usage')
    require(finish is not None, 'no_terminal')
    expected = 'length' if capped else ('tool_calls' if calls else 'stop')
    require(finish == expected and not (calls and capped), 'wrong_finish')
    answer = ''.join(text)
    require(capped or calls or answer.strip(), 'empty_answer')
    metrics = usage(packet, body, finish)
    return dict(text=answer, calls=calls, id=cid, finish=finish, **metrics)


def message(role, content, **fields):
    return dict(role=role, content=content, **fields)


def fixture(call_id, name, args, result):
    # Match the server's compact argument serialization for exact reply replay.
    raw = json.dumps(args, separators=(',', ':'))
    call = dict(type='function', id=call_id, function=dict(name=name, arguments=raw))
    return call, message('tool', json.dumps(result), tool_call_id=call_id)


def stock_observations(text):
    # Match the entire answer, not an isolated substring of a signed value,
    # decimal, identifier, conflicting answer or negated statement.
    answer = text.strip()
    count = re.fullmatch(
        r'(?:(?:the )?(?:(?:stock|stock count|unit count|count)'
        r'(?: (?:in|for) bin (?-i:B7))?|answer)(?: is |: *)|there are )?'
        r'(?P<mark>\*\*|`|)(?P<number>[0-9]+)(?:(?P=mark)(?: units)?| units(?P=mark))\.?',
        answer, re.IGNORECASE | re.ASCII)
    return dict(stock_value=count is not None and count['number'] == '17',
                stock_digits_only=re.fullmatch(r'[0-9]+', answer) is not None,
                stock_exact=answer == '17')


def run(port, report):
    observations = report['observations']

    def health():
        report['stage'] = 'health'
        h = checked(request(port, '/health'))
        require(h.get('status') == 'ok' and h.get('model') == MODEL and h.get('mtp_ready') is True
                and h.get('npu_prefill') is False, 'wrong_service')

    def idle():
        slots = request(port, '/slots')
        require(isinstance(slots, list) and len(slots) == 1 and
                checked(slots[0]).get('is_processing') is False, 'busy_or_unknown_slot')

    def chat(tag, messages, *, stream=False, cache=True, limit=24, invalid=False, capped=False,
             replay=None, warm=False, **options):
        report['stage'] = tag
        idle()
        body = dict(model=MODEL, seed=SEED, temperature=0, reasoning_effort='off',
                    repeat_penalty=1, dry_multiplier=0, presence_penalty=0, frequency_penalty=0,
                    messages=messages, cache_prompt=cache, stream=stream, max_tokens=limit, **options)
        if stream:
            body['stream_options'] = dict(include_usage=True)
        response = request(port, CHAT, body, 400 if invalid else 200)
        if invalid:
            err = response.get('error') if isinstance(response, dict) else None
            require(isinstance(err, dict) and err.get('code') == 400 and
                    err.get('type') == 'invalid_request_error' and 'choices' not in response, 'wrong_rejection')
            report['cases'].append(dict(tag=tag, status=400))
            return
        out = completion(response, body, capped=capped)
        calls = out['calls']
        row = dict(tag=tag, status=200, stream=stream, calls=len(calls),
                   **{k: out[k] for k in ('finish', 'prompt', 'predicted', 'cached')})
        report['cases'].append(row)
        if calls:
            observations[tag + '_schema_matches'] = sum(match for _, _, match in calls)
        if replay:
            require(all(out[k] == replay[k] for k in ('text', 'calls', 'finish', 'predicted', 'prompt')),
                    'greedy_replay_mismatch')
        if warm:
            require(out['cached'] > 0 and out['cached'] >= out['prompt'] - 1, 'no_prompt_replay')
        return out

    health()
    ledger = '\n'.join(f'Bin B{i}: {10+i} units, {i % 3} held.' for i in range(12))
    history = [message('system', 'Inventory audit. Free units = units minus held. Answer with digits only.'),
               message('user', ledger + '\nHow many free units in B7?')]
    base = chat('inventory', history)
    chat('inventory_stream', history, stream=True, replay=base, warm=True)
    observations['initial_free'] = base['text'].strip() == '16'
    # Feed back only a known literal, even if the answer was unexpected.
    history.append(message('assistant', '16'))
    a = history + [message('user', 'B7 receives 5 units. Hold 2 more. How many free now?')]
    b = history + [message('user', 'B7 ships 4 free units. Release its prior hold. How many free now?')]
    branch = chat('branch_a', a)
    sibling = chat('branch_b', b, stream=True)
    observations.update(branch_a=branch['text'].strip() == '19', branch_b=sibling['text'].strip() == '13')
    chat('branch_return', a, stream=True, replay=branch, warm=True)
    chat('cache_disabled', a, cache=False, replay=branch)

    prefix = 'B7: 16\nB8: '
    resume = [message('user', 'Copy these two lines exactly, without Markdown:\nB7: 16\nB8: 17'),
              message('assistant', prefix)]
    chat('ambiguous_continue', resume, invalid=True, continue_final_message=True, add_generation_prompt=True)
    continuation = dict(continue_final_message=True, add_generation_prompt=False)
    tail = chat('continue', resume, **continuation)
    chat('continue_stream', resume, stream=True, replay=tail, warm=True, **continuation)
    observations['continued_copy'] = prefix + tail['text'].rstrip() == prefix + '17'

    task = [message('user', 'Check stock in bin B7 using a tool. After the result, report only the unit count.')]
    auto = dict(tools=TOOLS, tool_choice='auto')
    proposal = chat('proposal', task, limit=96, **auto)
    # Probe one token before the observed completion length. The API cannot
    # tell us whether the capped generation actually had a pending call.
    cap = proposal['predicted'] - 1 if proposal['calls'] else 1
    require(cap > 0, 'short_tool')
    chat('tool_cap', task, stream=True, limit=cap, capped=True, **auto)
    again = chat('proposal_stream', task, stream=True, limit=96, replay=proposal, warm=True, **auto)
    if again['calls']:
        report['coverage'].update(generated_tool='observed_json_and_sse', tool_cutoff='capped_no_calls')
    # Reuse a returned ID only for the exact known fixture. A prose reply or
    # another declared call does not prevent deterministic history coverage.
    observed = again['calls'] == [('stock_count', '{"bin":"B7"}', True)] and not again['text']
    observations['linked_stock_call'] = observed
    cid = 'call_' + again['id'] + '_0' if observed else 'fixture_stock'
    stock, units = fixture(cid, 'stock_count', {'bin': 'B7'}, {'units': 17})
    step = task + [message('assistant', None, tool_calls=[stock]), units]
    result = chat('simulated_result', step, tools=TOOLS, tool_choice='none')
    observations.update(stock_observations(result['text']))

    # Independent parallel history including a failed lookup and corrected retry.
    stock, units = fixture('fixture_bin', 'stock_count', {'bin': 'B7'}, {'units': 17})
    wrong, failure = fixture('fixture_missing', 'held_count', {'order': 20}, {'error': 'use order 21'})
    retry, held = fixture('fixture_retry', 'held_count', {'order': 21}, {'held': 4})
    recovery = [message('user', 'Check B7 stock and order 20 reservations. Correct any lookup error. '
                        'Subtract held from stock. Reply with free units, digits only.'),
                message('assistant', None, tool_calls=[stock, wrong]), units, failure,
                message('assistant', None, tool_calls=[retry]), held]
    fixed = chat('parallel_retry', recovery, stream=True, tools=TOOLS, tool_choice='none')
    observations['retry_free'] = fixed['text'].strip() == '13'
    health()
    idle()
    report.update(stage='complete', ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--run-local', action='store_true', required=True, help='authorize local inference')
    parser.add_argument('--port', type=int, required=True, help='explicit port on 127.0.0.1')
    parser.add_argument('--deadline', type=int, default=90, help='total seconds (1–180)')
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535 or not 1 <= args.deadline <= 180:
        parser.error('port or deadline out of bounds')

    def expired(*_):
        raise Failure('deadline')

    report = dict(ok=False, seed=SEED, cases=[], observations={}, coverage=dict(
        generated_tool='inconclusive', tool_cutoff='inconclusive', pending_call_at_cutoff='not_observable',
        replay='visible_reply_and_counts', token_id_parity='not_checked'))
    started = time.monotonic()
    previous = signal.signal(signal.SIGALRM, expired)
    signal.alarm(args.deadline)
    try:
        run(args.port, report)
    except Failure as error:
        report.update(ok=False, failure=str(error))
    except (OSError, http.client.HTTPException, UnicodeError):
        report.update(ok=False, failure='transport_or_encoding')
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
    report['elapsed_ms'] = round((time.monotonic() - started) * 1000)
    print(json.dumps(report, sort_keys=True))
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
