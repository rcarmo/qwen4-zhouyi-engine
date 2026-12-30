#!/usr/bin/env python3
"""Serial CPU-only held-out trials. Never controls services; requires isolation confirmation."""
import argparse
import collections
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

METRIC = re.compile(r"metrics: prompt=(\d+) tokens \(cached=(\d+), eval=(\d+)\) prefill=([\d.]+) ms \[cpu=[\d.]+ ms\] \(([\d.]+) tok/s\), decoded=(\d+) tokens \(post_prefill=(\d+)\), decode_mean=([\d.]+) ms/token \[cpu=[\d.]+ ms\] \(([\d.]+) tok/s\), eos=(\d+)$")
SPEC = re.compile(r"speculative: target_passes=(\d+) ngram=(\d+)/(\d+) \(drafts=(\d+)\) mtp=(\d+)/(\d+) \(drafts=(\d+)\) zero_replay=(\d+) tail_replays=(\d+)")


SPLIT = re.compile(r'draft_split: round=(\d+) ngram=([01]) mtp=([01]) econ=([01]) trace=([01]) native=(\d+)/(\d+) ext=(\d+)/(\d+)')
PHASES = ('cold', 'warm')


def rates_match(ms, tps, count):
    # CLI prints ms and tok/s independently to 0.001. Their rounding
    # intervals must admit a common exact duration (not a percentage fudge).
    if not all(math.isfinite(x) and x >= 0 for x in (ms, tps)): return False
    if not count: return tps == 0
    half = .000500001
    return (ms > 0 and tps > 0 and
            (ms-half)*(tps-half) <= 1000*count <= (ms+half)*(tps+half))


def validate_round(rr, index, prompt):
    n = rr['decode_tokens']
    if (rr['phase'] != PHASES[index] or rr['prompt'] != prompt or prompt < 1 or
            rr['cached'] != (prompt-1 if index else 0) or rr['cached']+rr['evaluated'] != prompt):
        raise ValueError('invalid cold/warm cache or prompt accounting')
    if (not rates_match(rr['prefill_ms'], rr['prefill_tps'], rr['evaluated']) or
            not rates_match(rr['decode_ms_per_token'], rr['decode_tps'], int(n > 0))):
        raise ValueError('inconsistent throughput and time')
    ids = rr['ids']
    eos = {248046, 248044} if rr['eos'] == 248046 else {rr['eos']}
    if not ids or len(ids) != rr['decoded'] or len(ids) != n+1 or any(x in eos for x in ids[:-1]):
        raise ValueError('invalid generated token or stop position')
    passes = rr['target_passes']
    drafts = rr['ngram_drafts'] + rr['mtp_drafts']
    accepted = rr['ngram_accepted'] + rr['mtp_accepted']
    # A matched EOS is counted in accepts but emitted as the final next token.
    extra = passes + accepted - n
    if (not int(n>0) <= passes <= n or drafts > passes or extra not in (0, 1) or
            (extra and (not accepted or ids[-1] not in eos)) or rr['zero_replay'] > drafts or
            any(not rr[k+'_drafts'] <= rr[k+'_offered'] <= 127*rr[k+'_drafts'] for k in ('mtp','ngram'))):
        raise ValueError('inconsistent target/accepted/stop accounting')
    return extra


def validate_passes(rr, widths):
    # The final target_passes entries are decode. Prefill may use chunks.
    split = len(widths) - rr['target_passes']
    if split < 1 or sum(widths[:split]) != rr['evaluated']:
        raise ValueError('missing or inconsistent prefill/target trace passes')
    decode = widths[split:]
    extra = sum(w-1 for w in decode) - rr['mtp_offered'] - rr['ngram_offered']
    # Only a one-position MTP tree may submit one additional alternative.
    if (any(w > 128 for w in decode) or
            sum(w > 1 for w in decode) != rr['mtp_drafts'] + rr['ngram_drafts'] or
            not 0 <= extra <= min(decode.count(3), 2*rr['mtp_drafts'] - rr['mtp_native_offered'])):
        raise ValueError('inconsistent decode trace widths')


def check_econ_fields(event):
    # Old traces omit the counters. Validate fields that exist without
    # assigning legacy events to a request or inventing a starting state.
    plain = event.get('plain_us_per_token')
    if type(plain) not in (int, float) or not math.isfinite(plain) or plain < 0:
        raise ValueError('invalid economics baseline')
    for key in ('mtp_depth', 'depth_before'):
        if key in event and (type(event[key]) is not int or event[key] not in (1, 2)):
            raise ValueError('invalid economics depth')
    for arm in ('ngram', 'mtp'):
        parked = event.get(arm+'_parked')
        probe = event.get(arm+'_probe', 0)
        remaining = event.get(arm+'_remaining', 0)
        if (type(parked) is not int or parked not in (0, 1) or type(probe) is not int or probe not in (0, 1)
                or type(remaining) is not int or not 0 <= remaining <= 256 or (remaining and not parked)):
            raise ValueError('invalid economics park/probe/backoff field')


class GovernorTrace:
    """Check observable scheduler constraints, not unlogged wall-time decisions."""
    def __init__(self):
        self.remaining = [0, 0]
        self.interval = [12, 12]
        self.observations = [0, 0]
        self.mtp_steps = self.full_hits = self.baselines = 0

    def observe(self, event, previous, state):
        # spec_econ_begin ticks both arms before forced baselines and scheduling.
        kind = event['kind']
        forced = self.baselines < 4 or event['step'] % 32 == 0
        if forced and (kind or event['ngram_probe'] or event['mtp_probe']):
            raise ValueError('speculation during forced baseline')
        if self.baselines and not event['plain_us_per_token']:
            raise ValueError('economics baseline reset within round')
        if forced and event['plain_us_per_token'] > 0: self.baselines += 1
        if previous[1] and self.remaining[1] <= 1 and (event['ngram_probe'] or kind == 1):
            raise ValueError('ngram scheduled ahead of due MTP probe')
        for k, arm in enumerate(('ngram', 'mtp')):
            probe = event[arm+'_probe']
            active = kind == k+1
            left = max(0, self.remaining[k]-1)
            if probe and (not previous[k] or left): raise ValueError('premature probe')
            if not previous[k]:
                self.observations[k] += active
                if state[k]:
                    if not active or self.observations[k] < 3: raise ValueError('premature park')
                    left = 12
            elif not state[k]:
                if not probe or not active: raise ValueError('unpark without observed probe')
                self.observations[k] = 0
                self.interval[k] = 12
            elif probe:
                # Missed and expensive probes both restart the same backoff.
                left = self.interval[k] = min(256, self.interval[k]*2)
            elif active:
                raise ValueError('parked arm used without probe')
            # Zero is valid while parked and due but not attempted (e.g. step 32).
            if event[arm+'_remaining'] != left: raise ValueError('incorrect backoff countdown')
            self.remaining[k] = left
        if kind == 2:
            self.mtp_steps += 1
            # The policy uses committed native matches, excluding a matched EOS.
            self.full_hits = self.full_hits + 1 if event['committed']-1 >= event['mtp_native'] else 0
        if state[2] != previous[2]:
            if kind != 2 or self.mtp_steps < 3 or (state[2] > previous[2] and self.full_hits < 3):
                raise ValueError('unsupported MTP depth transition')
            self.mtp_steps = self.full_hits = 0


def trace_summary(trace, rounds):
    # Legacy traces had no round markers. Keep aggregate counts but never
    # infer a transition or reprobe across an unknown request boundary.
    rows = collections.Counter()
    events, transitions, probes = 0, [], []
    current = None
    completed = 0
    for line in trace.splitlines():
        event = json.loads(line)
        if not isinstance(event, dict) or not isinstance(event.get('event'), str): raise ValueError('invalid trace record')
        tag = event['event']
        if tag == 'round_begin':
            if current is not None or completed >= len(rounds) or event['round'] != completed or (not completed and events):
                raise ValueError('duplicate or out-of-order trace round')
            current = rounds[completed]
            current.update(pass_rows={}, economics_events=0, economics_transitions=[], reprobes=[],
                           depth_changes=0, mtp_native_widths={}, parks={'ngram': 0, 'mtp': 0})
            previous = (0, 0, 1)
            governor = GovernorTrace()
            widths = []
            prefill_count = prefill_rows = 0
            native = ext = committed = native_hits = 0
            offers = [0, 0, 0]
            matches = [0, 0, 0]
        elif tag == 'round_end':
            if current is None or event['round'] != completed:
                raise ValueError('unmatched trace round end')
            validate_passes(current, widths)
            if current.get('econ_enabled'):
                if native_hits != current['mtp_native_accepted']:
                    raise ValueError('native economics acceptance mismatch')
                if offers[1:] != [current['ngram_offered'], current['mtp_offered']] or matches[1:] != [current['ngram_accepted'], current['mtp_accepted']]:
                    raise ValueError('economics trace acceptance mismatch')
                if (current['economics_events'], native, ext, committed) != (
                        current['target_passes'], current['mtp_native_offered'],
                        current['mtp_ext_offered'], current['decode_tokens']):
                    raise ValueError('missing or inconsistent economics passes')
            completed += 1
            current = None
        elif tag == 'pass':
            if (type(event.get('pass_rows')) is not int or event['pass_rows'] <= 0 or
                    type(event.get('rc')) is not int or event['rc'] != 0):
                raise ValueError('failed or invalid trace pass')
            width = str(event['pass_rows'])
            rows[width] += 1
            if current is not None:
                widths.append(event['pass_rows'])
                if prefill_rows < current['evaluated']:
                    prefill_rows += event['pass_rows']
                    prefill_count += 1
                counts = current['pass_rows']
                counts[width] = counts.get(width, 0) + 1
            elif 'trace_enabled' in rounds[0]:
                raise ValueError('pass outside marked round')
        elif tag == 'spec_econ':
            check_econ_fields(event)
            events += 1
            if current is None:
                if completed: raise ValueError('economics outside trace round')
                continue
            if not current.get('econ_enabled'):
                raise ValueError('economics in governor-off trace')
            index = current['economics_events']
            fields = ('step','kind','committed','mtp_native','mtp_ext','ngram_parked','mtp_parked',
                      'mtp_depth','depth_before','ngram_probe','mtp_probe','ngram_remaining','mtp_remaining')
            if any(type(event.get(k)) is not int for k in fields): raise ValueError('malformed economics event')
            state = (event['ngram_parked'], event['mtp_parked'], event['mtp_depth'])
            if (event['step'] != index + 1 or event['depth_before'] != previous[2] or
                    event['kind'] not in (0, 1, 2) or event['committed'] < 1 or state[2] not in (1, 2) or
                    event['mtp_native'] < 0 or event['mtp_native'] > previous[2] or
                    (event['kind'] == 2) != bool(event['mtp_native']) or
                    not 0 <= event['mtp_ext'] <= 3 or (event['mtp_ext'] and event['mtp_native'] != 1)):
                raise ValueError('invalid economics step or depth')
            kind = event['kind']
            if not widths or len(widths) != prefill_count + index + 1:
                raise ValueError('missing or out-of-order economics target pass')
            offered = event['mtp_native'] + event['mtp_ext'] if kind == 2 else widths[-1]-1 if kind == 1 else 0
            matched = event['committed'] - 1 + (current['matched_stop'] if index+1 == current['target_passes'] else 0)
            if ((kind == 1 and not offered) or matched > offered or
                    (widths[-1] != 1 + offered and not (kind == 2 and offered == 1 and widths[-1] == 3))):
                raise ValueError('inconsistent economics width or committed tokens')
            native_hits += min(matched, event['mtp_native'])
            offers[kind] += offered
            matches[kind] += matched
            governor.observe(event, previous, state)
            item = dict(event, phase_name=PHASES[completed], event_index=index)
            current['depth_changes'] += state[2] != previous[2]
            for k, arm in enumerate(('ngram', 'mtp')):
                current['parks'][arm] += state[k] and not previous[k]
            if event['mtp_native']:
                histogram = current['mtp_native_widths']
                width = str(event['mtp_native'])
                histogram[width] = histogram.get(width, 0) + 1
            if not index or state != previous:
                transitions.append(item)
                current['economics_transitions'].append(item)
            if event['ngram_probe'] or event['mtp_probe']:
                probes.append(item)
                current['reprobes'].append(item)
            previous = state
            current['economics_events'] += 1
            native += event['mtp_native']
            ext += event['mtp_ext']
            committed += event['committed']
    if current is not None or completed == 1 or ('trace_enabled' in rounds[0] and any(r['trace_enabled'] != int(completed == 2) for r in rounds)):
        raise ValueError('incomplete cold/warm trace')
    return dict(pass_rows=dict(rows), trace_rounds=completed, economics_events=events,
                economics_transitions=transitions, candidate_reprobes=probes)


def parse(log, trace):
    lines = log.splitlines()
    records = [line for line in lines if line.startswith(('token_ids:', 'metrics:', 'speculative:', 'draft_split:'))]
    split = any(line.startswith('draft_split:') for line in records)
    tags = ['token_ids:', 'metrics:', 'speculative:'] + (['draft_split:'] if split else [])
    if [line.split()[0] for line in records] != tags * 2:
        raise ValueError('expected exactly ordered cold and warm IDs, metrics and speculation records')
    rounds = []
    for i, phase in enumerate(PHASES):
        group = records[i * len(tags):(i + 1) * len(tags)]
        tokens = list(map(int, group[0].split()[1:]))
        metric, spec = METRIC.match(group[1]), SPEC.match(group[2])
        if not metric or not spec: raise ValueError('malformed metrics or speculation')
        m, s = metric.groups(), spec.groups()
        if not tokens or any(not 0 <= x < 248320 for x in tokens) or len(tokens) != int(m[5]) or int(m[6]) != len(tokens)-1:
            raise ValueError('token count mismatch')
        rr = dict(phase=phase, ids=tokens, eos=int(m[9]), prompt=int(m[0]), cached=int(m[1]), evaluated=int(m[2]),
                  prefill_ms=float(m[3]), prefill_tps=float(m[4]), decoded=int(m[5]),
                  decode_tokens=int(m[6]), decode_ms_per_token=float(m[7]), decode_tps=float(m[8]),
                  target_passes=int(s[0]), ngram_accepted=int(s[1]), ngram_offered=int(s[2]),
                  ngram_drafts=int(s[3]), mtp_accepted=int(s[4]), mtp_offered=int(s[5]),
                  mtp_drafts=int(s[6]), zero_replay=int(s[7]), tail_replays=int(s[8]))
        if split:
            match = SPLIT.fullmatch(group[3])
            if not match or int(match[1]) != i: raise ValueError('missing or out-of-order draft split')
            rr.update(zip(('ngram_enabled', 'mtp_enabled', 'econ_enabled', 'trace_enabled',
                           'mtp_native_accepted', 'mtp_native_offered', 'mtp_ext_accepted', 'mtp_ext_offered'),
                          map(int, match.groups()[1:])))
            if any(rr['mtp_'+k] != rr['mtp_native_'+k] + rr['mtp_ext_'+k] for k in ('accepted','offered')):
                raise ValueError('inconsistent native/extension totals')
            # Width-two neural drafts cannot also have a suffix. A long
            # history match can append three positions to a width-one draft.
            width_one = 2 * rr['mtp_drafts'] - rr['mtp_native_offered']
            if (not 0 <= width_one <= rr['mtp_drafts'] or rr['mtp_ext_offered'] > 3 * width_one or
                    rr['mtp_ext_accepted'] > 3 * rr['mtp_native_accepted'] or
                    rr['mtp_drafts'] + rr['ngram_drafts'] > rr['target_passes'] or
                    rr['target_passes'] > rr['decode_tokens'] or rr['ngram_drafts'] > rr['ngram_offered']):
                raise ValueError('invalid native/extension positions')
        for kind in ('ngram', 'mtp', 'mtp_native', 'mtp_ext'):
            if rr.get(kind+'_accepted', 0) > rr.get(kind+'_offered', 0):
                raise ValueError('acceptances exceed offers')
        rr['matched_stop'] = validate_round(rr, i, rounds[0]['prompt'] if i else rr['prompt'])
        rounds.append(rr)
    return dict(rounds=rounds, **trace_summary(trace, rounds))


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--confirm-isolated', action='store_true', help='owner-approved window; service already stopped and no other full model loaded')
    p.add_argument('--binary', action='append', required=True, help='label=engine_main, e.g. baseline=...; repeat for lto and pgo')
    p.add_argument('--shard', action='append', required=True)
    p.add_argument('--mtp', required=True)
    p.add_argument('--low', required=True, help='held-out low-acceptance candidate prompt')
    p.add_argument('--code', required=True, help='held-out high-acceptance code candidate prompt')
    p.add_argument('--cpuset', required=True)
    p.add_argument('--threads', type=int, required=True)
    p.add_argument('--simd', default='avx-vnni')
    p.add_argument('--tokens', type=int, default=256)
    p.add_argument('--repetitions', type=int, default=2)
    p.add_argument('--label', required=True, help='new output directory name below QWEN4_RUN_DIR')
    a = p.parse_args()
    if not a.confirm_isolated:
        p.error('requires a separately authorised isolated window; this script does not stop or inspect services')
    if len(a.shard) != 3 or a.threads < 1 or a.tokens < 2 or a.repetitions < 1 or not re.fullmatch(r'[A-Za-z0-9_-]+', a.label):
        p.error('need 3 shards and valid positive settings/label')
    binaries = []
    for b in a.binary:
        label, sep, path = b.partition('=')
        if not sep or not re.fullmatch(r'[A-Za-z0-9_-]+', label) or any(x[0] == label for x in binaries):
            p.error('binary labels must be unique label=path')
        binaries.append((label, str(Path(path).resolve(strict=True))))
    inputs = [str(Path(x).resolve(strict=True)) for x in a.shard + [a.mtp, a.low, a.code]]
    run_root = os.environ.get('QWEN4_RUN_DIR')
    if not run_root:
        p.error('invoke via bash scripts/project-env.sh exec; QWEN4_RUN_DIR is required')
    out = Path(run_root) / a.label
    out.mkdir(exist_ok=False)
    manifest = dict(binaries={k: dict(path=v, sha256=sha(v), bytes=os.path.getsize(v)) for k, v in binaries},
                    shards=inputs[:3], mtp=inputs[3], prompts={k: dict(path=v, sha256=sha(v)) for k, v in zip(('low', 'code'), inputs[4:])},
                    cpuset=a.cpuset, threads=a.threads, simd=a.simd, tokens=a.tokens, repetitions=a.repetitions,
                    note='Serial CPU-only trials; OS page cache is not cleared. Low/high acceptance are hypotheses, not classifications.')
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    base_env = {k: v for k, v in os.environ.items() if not k.startswith(('QWEN4_', 'OMP_', 'GOMP_'))}
    base_env.update(QWEN4_CPUSET=a.cpuset, QWEN4_X86_SIMD=a.simd, OMP_NUM_THREADS=str(a.threads),
                    OMP_DYNAMIC='false', GOMP_SPINCOUNT='20000')
    results = []
    for rep in range(a.repetitions):
        order = binaries if rep % 2 == 0 else list(reversed(binaries))
        for prompt_label, prompt in zip(('low', 'code'), inputs[4:]):
            for sampling, temp in (('greedy', '0'), ('sampled', '0.7')):
                for binary_label, binary in order:
                    for mode in (('plain', 'spec', 'econ') if rep % 2 == 0 else ('econ', 'spec', 'plain')):
                        stem = f'{rep}-{prompt_label}-{sampling}-{binary_label}-{mode}'
                        trace = out / (stem + '.jsonl')
                        env = dict(base_env, QWEN4_TRACE=str(trace))
                        if mode == 'econ': env['QWEN4_SPEC_ECON'] = '1'
                        args = [binary, '--cpu-only', '--temp', temp, '--seed', '817', '--prompt-file', prompt,
                                '--max-tokens', str(a.tokens), '--repeat-warm', '1']
                        if mode == 'plain': args += ['--spec-type', 'none']
                        else: args += ['--spec-type', 'ngram-simple,draft-mtp', '--mtp-model', inputs[3], '--mtp-draft-max', '2']
                        args += inputs[:3]
                        proc = subprocess.run(args, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                        (out / (stem + '.log')).write_text(proc.stdout)
                        if proc.returncode: raise RuntimeError(f'{stem} failed: exit {proc.returncode}')
                        if not trace.exists(): raise RuntimeError(f'{stem}: missing trace')
                        data = parse(proc.stdout, trace.read_text())
                        if mode == 'econ' and not data['economics_events']: raise RuntimeError(f'{stem}: missing economics events')
                        if mode == 'plain' and any(r['ngram_offered'] or r['mtp_offered'] for r in data['rounds']):
                            raise RuntimeError(f'{stem}: supposedly target-only leg offered drafts')
                        results.append(dict(rep=rep, prompt=prompt_label, sampling=sampling, binary=binary_label,
                                            mode=mode, argv=args, **data))
                        (out / 'results.json').write_text(json.dumps(results, indent=2) + '\n')
    comparisons = []
    for rep in range(a.repetitions):
        for prompt in ('low', 'code'):
            for sampling in ('greedy', 'sampled'):
                group = [r for r in results if r['rep'] == rep and r['prompt'] == prompt and r['sampling'] == sampling]
                reference = next(r for r in group if r['binary'] == binaries[0][0] and r['mode'] == 'plain')
                for r in group:
                    comparisons.append(dict(rep=rep, prompt=prompt, sampling=sampling, binary=r['binary'], mode=r['mode'],
                                            cold_equal=r['rounds'][0]['ids'] == reference['rounds'][0]['ids'],
                                            warm_equal=r['rounds'][1]['ids'] == reference['rounds'][1]['ids']))
    (out / 'comparisons.json').write_text(json.dumps(comparisons, indent=2) + '\n')
    print(f'Results: {out}; inspect greedy IDs and sampled diagnostics; timings are not promotion evidence without a controlled window.')


if __name__ == '__main__':
    try: main()
    except (OSError, RuntimeError, ValueError, KeyError, json.JSONDecodeError) as e:
        print(f'heldout-cpu: {e}', file=sys.stderr)
        sys.exit(1)
