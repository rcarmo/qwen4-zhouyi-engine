#!/usr/bin/env python3
"""Offline Sigma protocol tests. Replace the socket factory, never bind or connect."""
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import signal
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('agentic', Path(__file__).resolve().parents[1] /
                                              'scripts/service-agentic-check.py')
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)
CLI = ['--run-local', '--port', '19932']
SECRET = 'private-response-marker'


def frames(stream=False, answer='16', proposal=None, cached=100, cap=False, seq=1):
    cid = f'chatcmpl-{seq}-abc'
    kind = 'chat.completion.chunk' if stream else 'chat.completion'
    n = cap or 4
    usage = dict(prompt_tokens=100, completion_tokens=n, total_tokens=100+n,
                 prompt_tokens_details=dict(cached_tokens=cached))
    timings = dict(cache_n=cached, prompt_n=100-cached, predicted_n=n)

    def packet(msg, finish=None):
        item = dict(index=0, finish_reason=finish)
        item['delta' if stream else 'message'] = msg
        data = dict(id=cid, model=a.MODEL, object=kind, choices=[item])
        if finish:
            data.update(usage=usage, timings=timings, loop_detection=dict(stopped=False))
        return data

    finish = 'length' if cap else 'stop'
    msg = dict(content=answer)
    if proposal:
        name, raw = proposal
        call = dict(type='function', id=f'call_{cid}_0', function=dict(name=name, arguments=raw))
        msg = dict(tool_calls=[call])
        if stream:
            call['index'] = 0
        else:
            msg['content'] = None
        finish = 'tool_calls'
    if not stream:
        return packet(dict(msg, role='assistant'), finish)
    return [packet(dict(role='assistant')), packet({}), packet(msg), packet({}, finish)]


def sse(events):
    return ': ping\n\n' + ''.join('data: ' + json.dumps(e) + '\n\n' for e in events) + 'data: [DONE]\n\n'


class Wire:
    """Minimal engine_server transport fixture, including HTTP framing."""
    def __init__(self, respond):
        self.send = bytearray()
        self.respond = respond

    def sendall(self, data):
        self.send.extend(data)

    def setsockopt(self, *args):
        pass

    def close(self):
        pass

    def makefile(self, mode):
        headers, body = self.send.split(b'\r\n\r\n', 1)
        method, path, _ = headers.decode().split('\r\n')[0].split()
        status, mime, body = self.respond(method, path, json.loads(body) if body else None)
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        length = '' if mime == 'text/event-stream' else f'Content-Length: {len(data)}\r\n'
        return io.BytesIO((f'HTTP/1.1 {status} Mock\r\nContent-Type: {mime}; charset=utf-8\r\n'
                           f'{length}Connection: close\r\n\r\n').encode() + data)


class Runner(unittest.TestCase):
    def setUp(self):
        self.requests = []
        self.posts = []
        self.proposal = ('stock_count', '{"bin":"B7"}')
        self.respond = self.success
        self.enterContext(patch('socket.create_connection', self.connect))
        self.enterContext(patch('socket.socket', side_effect=AssertionError('real socket')))

    def connect(self, address, timeout, source_address):
        self.assertEqual(address, ('127.0.0.1', 19932))
        self.assertEqual(timeout, 25)
        return Wire(self.respond)

    def success(self, method, path, body):
        self.requests.append(path)
        if method == 'GET':
            if path == '/health':
                return 200, 'application/json', dict(status='ok', model=a.MODEL, mtp_ready=True, npu_prefill=False)
            self.assertEqual(path, '/slots')
            return 200, 'application/json', [dict(is_processing=False)]
        self.assertEqual((method, path), ('POST', a.CHAT))
        self.assertEqual((body['temperature'], body['seed'], body['model']), (0, 421, a.MODEL))
        self.posts.append(body)
        if body.get('add_generation_prompt') is True:
            self.assertTrue(body['continue_final_message'])
            return 400, 'application/json', dict(error=dict(code=400, type='invalid_request_error', message=SECRET))
        cap = body['max_tokens'] if body['max_tokens'] < 24 else 0
        proposal = self.proposal if not cap and body.get('tool_choice') == 'auto' else None
        data = frames(body['stream'], SECRET, proposal, 100 if body['cache_prompt'] else 0,
                      cap=cap, seq=len(self.posts))
        if body['stream']:
            self.assertTrue(body['stream_options']['include_usage'])
            return 200, 'text/event-stream', sse(data).encode()
        return 200, 'application/json', data

    def invoke(self, expected=1):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(a.main(CLI), expected)
        self.assertNotIn(SECRET, buf.getvalue())
        self.assertNotIn('chatcmpl-', buf.getvalue())
        self.assertNotIn('B7', buf.getvalue())
        result = json.loads(buf.getvalue())
        self.assertEqual(result['ok'], expected == 0)
        return result

    def test_explicit_opt_in(self):
        for args in ([], ['--port', '19932'], ['--run-local'], ['--run', '--port', '19932'],
                     CLI + ['--port', '0'], CLI + ['--port', '65536'], CLI + ['--deadline', '0'],
                     CLI + ['--deadline', '181'], CLI + ['--host', 'example.org']):
            with self.subTest(args=args), self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                a.main(args)
        self.assertFalse(self.requests)

    def test_sequence(self):
        report = self.invoke(0)
        self.assertEqual(len(report['cases']), 14)
        self.assertEqual(self.requests, ['/health'] + ['/slots', a.CHAT] * 14 + ['/health', '/slots'])
        self.assertEqual(sum(b['max_tokens'] for b in self.posts if not b.get('add_generation_prompt')), 435)
        self.assertEqual(self.posts[10]['max_tokens'], 3)  # observed completion count minus one
        self.assertEqual(report['coverage'], dict(generated_tool='observed_json_and_sse',
                         tool_cutoff='capped_no_calls', pending_call_at_cutoff='not_observable',
                         replay='visible_reply_and_counts', token_id_parity='not_checked'))
        self.assertTrue(report['observations']['linked_stock_call'])
        self.assertFalse(report['observations']['initial_free'])  # not a quality gate
        self.assertEqual(self.posts[2]['messages'], self.posts[4]['messages'])
        self.assertNotEqual(self.posts[2]['messages'], self.posts[3]['messages'])
        self.assertFalse(self.posts[5]['cache_prompt'])
        self.assertTrue(self.posts[7]['messages'][-1]['content'].endswith(' '))
        self.assertFalse(self.posts[7]['add_generation_prompt'])
        self.assertNotIn(SECRET, json.dumps(self.posts))
        link = self.posts[-2]['messages']
        self.assertEqual(link[-1]['tool_call_id'], 'call_chatcmpl-12-abc_0')
        self.assertEqual(link[-2]['tool_calls'][0]['id'], link[-1]['tool_call_id'])
        history = self.posts[-1]['messages']
        self.assertEqual([m['role'] for m in history], ['user', 'assistant', 'tool', 'tool', 'assistant', 'tool'])
        self.assertIn('error', json.loads(history[3]['content']))

    def test_quality_report_keeps_branch_error_and_stock_format_failure(self):
        def changed(method, path, body):
            status, mime, data = self.success(method, path, body)
            if method == 'POST' and len(self.posts) == 4:
                data = sse(frames(True, '12')).encode()
            if method == 'POST' and len(self.posts) == 13:
                data = frames(answer=answer)
            return status, mime, data
        self.respond = changed
        for answer, expected in (('17 units', True), ('The stock count in bin B7 is **17**.', True),
                                 ('The stock count in bin B8 is **17**.', False)):
            with self.subTest(expected=expected):
                self.posts.clear()
                result = self.invoke(0)
                obs = result['observations']
                self.assertFalse(obs['branch_b'])
                self.assertEqual(obs['stock_value'], expected)
                self.assertFalse(obs['stock_digits_only'])
                self.assertFalse(obs['stock_exact'])
                self.assertNotIn(answer, json.dumps(result))
                self.assertEqual(result['coverage']['token_id_parity'], 'not_checked')

    def test_alternate_or_absent_tool_and_correctable_schema(self):
        for value, matches in [(None, None), (('held_count', '{"order":21}'), 1),
                               (('held_count', '{"order":true}'), 0), (('stock_count', '{}'), 0),
                               (('stock_count', '{"bin":"B7","extra":1}'), 0)]:
            with self.subTest(value=value):
                self.proposal = value
                report = self.invoke(0)
                obs = report['observations']
                if value is None:
                    self.assertEqual(report['coverage']['generated_tool'], 'inconclusive')
                    self.assertEqual(report['coverage']['tool_cutoff'], 'inconclusive')
                    self.assertEqual(self.posts[-4]['max_tokens'], 1)
                else:
                    self.assertEqual(report['coverage']['generated_tool'], 'observed_json_and_sse')
                self.assertEqual(obs.get('proposal_schema_matches'), matches)
                self.assertFalse(obs['linked_stock_call'])
                self.assertEqual(self.posts[-2]['messages'][-1]['tool_call_id'], 'fixture_stock')

    def test_branch_return_needs_near_full_cache(self):
        def changed(method, path, body):
            status, mime, data = self.success(method, path, body)
            if method == 'POST' and len(self.posts) == 5:
                data = sse(frames(True, SECRET, cached=cached)).encode()
            return status, mime, data
        self.respond = changed
        for cached in (0, 98, 99):
            with self.subTest(cached=cached):
                self.posts.clear()
                if cached == 99:
                    self.invoke(0)
                else:
                    result = self.invoke()
                    self.assertEqual(result['stage'], 'branch_return')
                    self.assertEqual(result['failure'], 'no_prompt_replay')

    def test_call_replay_distinguishes_nested_json_types(self):
        # Keep both schema observations identical. Only the nested value differs.
        def changed(method, path, body):
            if body and body.get('tool_choice') == 'auto':
                value = right if body['stream'] else left
                self.proposal = ('held_count', json.dumps({'order': [value]}))
            return self.success(method, path, body)
        self.respond = changed
        for left, right in ((True, 1), (1, 1.0), (False, 0.0)):
            with self.subTest(left=left, right=right):
                self.posts.clear()
                result = self.invoke()
                self.assertEqual(result['stage'], 'proposal_stream')
                self.assertEqual(result['failure'], 'greedy_replay_mismatch')

    def test_http_and_readiness_refusal(self):
        for reply in [(302, 'application/json', {}), (503, 'application/json', {'error': SECRET}),
                      (200, 'text/plain', {}), (200, 'application/json', b'\xff'),
                      (200, 'application/json', b'{' + b' ' * a.MAX_BYTES),
                      (200, 'application/json', dict(status='ok', model='wrong'))]:
            self.respond = lambda *args: reply
            self.invoke()
        self.respond = lambda m, p, b: ((200, 'application/json', [{'is_processing': True}])
                                        if p == '/slots' else self.success(m, p, b))
        self.assertEqual(self.invoke()['failure'], 'busy_or_unknown_slot')
        self.assertFalse(self.posts)

    def test_deadline(self):
        with patch('socket.create_connection', side_effect=lambda *args: signal.raise_signal(signal.SIGALRM)):
            self.assertEqual(self.invoke()['failure'], 'deadline')
        self.assertFalse(self.posts)

    def test_fail_fast(self):
        def changed(method, path, body):
            status, mime, data = self.success(method, path, body)
            if len(self.posts) == 2:
                if fault == 'mismatch':
                    data = sse(frames(True, 'wrong')).encode()
                if fault == 'cache':
                    data = sse(frames(True, SECRET, cached=0)).encode()
                if fault == 'truncated':
                    data = data[:-1]
                if fault == 'error':
                    data = sse([{'error': SECRET}]).encode()
            return status, mime, data
        self.respond = changed
        for fault in ('mismatch', 'cache', 'truncated', 'error'):
            self.posts.clear()
            self.invoke()
            self.assertEqual(len(self.posts), 2)


class StockScoring(unittest.TestCase):
    def test_value_and_format_are_independent(self):
        for answer, value, digits in (
                ('17', True, True), (' 17\n', True, True), ('117', False, True), ('12', False, True),
                ('17 units', True, False), ('The unit count is 17.', True, False),
                ('There are 17 units.', True, False), ('Stock: **17** units', True, False),
                ('The stock count is **17 units**.', True, False), ('`17`', True, False),
                ('16 units', False, False)):
            with self.subTest(answer=answer):
                self.assertEqual(a.stock_observations(answer), dict(
                    stock_value=value, stock_digits_only=digits, stock_exact=answer.strip() == '17'))

    def test_bin_qualifier_requires_one_count_and_balanced_markup(self):
        self.assertTrue(a.stock_observations('Unit count for bin B7: `17`')['stock_value'])
        for subject in ('B8', 'B70', 'B7x', 'AB7', 'b7', 'B7 or B8'):
            with self.subTest(subject=subject):
                self.assertFalse(a.stock_observations(f'Stock in bin {subject}: **17**')['stock_value'])
        for tail in ('not 17', 'probably 17', '17, if available', '17 or 18', '17 and 17',
                     '**-17**', '**17.0**', '**17*', '**17`', '`17**', '17**', '**17'):
            with self.subTest(tail=tail):
                self.assertFalse(a.stock_observations(f'Stock in bin B7 is {tail}.')['stock_value'])

    def test_reject_ambiguous_or_non_integer_answers(self):
        for answer in ('', 'unknown', 'seventeen', '-17', '−17', '- 17', '+17', '.17', '17.0', '17,0',
                       '17.5 units', '1.17', '117 units', '17e0', '17%', '17/17', '17 or 18',
                       '17 units, 2 held', '17 17', '17\n17', 'B17', '17x', '17?', 'not 17',
                       'approximately 17', '17 or none', '１７'):
            with self.subTest(answer=answer):
                self.assertFalse(any(a.stock_observations(answer).values()))


class Protocol(unittest.TestCase):
    body = dict(stream=True, max_tokens=96, cache_prompt=True, tools=a.TOOLS, tool_choice='auto')

    def test_stream_boundaries(self):
        events = frames(True)
        text = sse(events)
        self.assertEqual(a.completion(text.replace('\n', '\r\n'), self.body)['text'], '16')
        for bad in (text[:-1], text + 'data: [DONE]\n\n', sse(events[:-1]), sse([]),
                    sse(events + [events[-1]]), sse(events + [events[1]]),
                    sse(events + [{'error': SECRET}]), 'data: {\n\n' + text,
                    sse([events[0], dict(events[-1], id='chatcmpl-other')])):
            with self.assertRaises(a.Failure):
                a.completion(bad, self.body)

    def test_response_integrity(self):
        row = frames()
        for path, value in [('usage.total_tokens', 1), ('usage.completion_tokens', True),
                            ('timings.cache_n', 2), ('loop_detection.stopped', True),
                            ('choices.0.finish_reason', 'length'), ('choices.0.finish_reason', 'tool_calls'),
                            ('choices.0.finish_reason', None), ('choices.0.message.refusal', SECRET),
                            ('choices.0.message.content', ''), ('choices.0.message.role', 'tool'),
                            ('choices.0.error', SECRET), ('error', SECRET), ('choices', [])]:
            damaged = copy.deepcopy(row)
            target = damaged
            keys = path.split('.')
            for k in keys[:-1]:
                target = target[int(k) if k.isnumeric() else k]
            target[keys[-1]] = value
            with self.subTest(path=path), self.assertRaises(a.Failure):
                a.completion(damaged, dict(self.body, stream=False))

    def test_malformed_and_truncated_tools(self):
        for raw in ('{', '[]', 'null', '{"bin":"A","bin":"B"}', '{"bin":NaN}', '{"bin":1e999}'):
            with self.assertRaises(a.Failure):
                a.completion(sse(frames(True, proposal=('stock_count', raw))), self.body)
        events = frames(True, proposal=('stock_count', '{"bin":"B7"}'))
        for fault in ('name', 'duplicate', 'index', 'id', 'truncated', 'stop', 'disabled'):
            items = copy.deepcopy(events)
            calls = items[2]['choices'][0]['delta']['tool_calls']
            body = self.body.copy()
            if fault == 'name':
                calls[0]['function']['name'] = 'undeclared'
            elif fault == 'duplicate':
                calls.append(calls[0])
            elif fault in ('index', 'id'):
                calls[0][fault] = 4
            elif fault == 'disabled':
                body['tool_choice'] = 'none'
            else:
                items[-1]['choices'][0]['finish_reason'] = 'stop' if fault == 'stop' else 'length'
                body['max_tokens'] = 4
            with self.subTest(fault=fault), self.assertRaises(a.Failure):
                a.completion(sse(items), body, capped=fault == 'truncated')


if __name__ == '__main__':
    unittest.main()
