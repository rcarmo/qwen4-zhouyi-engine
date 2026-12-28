#!/usr/bin/env python3
"""Serial CPU-only held-out trials. Never controls services; requires isolation confirmation."""
import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

METRIC = re.compile(r"metrics: prompt=(\d+) tokens \(cached=(\d+), eval=(\d+)\) prefill=([\d.]+) ms \[cpu=[\d.]+ ms\] \(([\d.]+) tok/s\), decoded=(\d+) tokens \(post_prefill=(\d+)\), decode_mean=([\d.]+) ms/token \[cpu=[\d.]+ ms\] \(([\d.]+) tok/s\)")
SPEC = re.compile(r"speculative: target_passes=(\d+) ngram=(\d+)/(\d+) \(drafts=(\d+)\) mtp=(\d+)/(\d+) \(drafts=(\d+)\) zero_replay=(\d+) tail_replays=(\d+)")


def parse(log, trace):
    ids = [list(map(int, line.split()[1:])) for line in log.splitlines() if line.startswith('token_ids:')]
    metrics = [m.groups() for m in METRIC.finditer(log)]
    specs = [m.groups() for m in SPEC.finditer(log)]
    if not (len(ids) == len(metrics) == len(specs) == 2):
        raise ValueError('expected exactly cold and warm IDs, metrics and speculation records')
    rounds = []
    for tokens, m, s in zip(ids, metrics, specs):
        if len(tokens) != int(m[5]):
            raise ValueError('token count mismatch')
        rounds.append(dict(ids=tokens, prompt=int(m[0]), cached=int(m[1]), evaluated=int(m[2]),
                           prefill_ms=float(m[3]), prefill_tps=float(m[4]), decoded=int(m[5]),
                           decode_tokens=int(m[6]), decode_ms_per_token=float(m[7]), decode_tps=float(m[8]),
                           target_passes=int(s[0]), ngram_accepted=int(s[1]), ngram_offered=int(s[2]),
                           ngram_drafts=int(s[3]), mtp_accepted=int(s[4]), mtp_offered=int(s[5]),
                           mtp_drafts=int(s[6]), zero_replay=int(s[7]), tail_replays=int(s[8])))
    rows = collections.Counter()
    econ = []
    for line in trace.splitlines():
        event = json.loads(line)
        if event.get('event') == 'pass':
            rows[str(event['pass_rows'])] += 1
        if event.get('event') == 'spec_econ':
            econ.append({k: event[k] for k in ('kind', 'committed', 'plain_us_per_token',
                                               'ngram_parked', 'mtp_parked', 'mtp_depth')})
    transitions = []
    probes = []
    previous = None
    for i, event in enumerate(econ):
        state = (event['ngram_parked'], event['mtp_parked'], event['mtp_depth'])
        if state != previous:
            transitions.append(dict(event_index=i, **event))
        # A speculation event following a parked state is a candidate reprobe;
        # trace inspection is still needed to distinguish all scheduling details.
        if previous and ((event['kind'] == 1 and previous[0]) or (event['kind'] == 2 and previous[1])):
            probes.append(dict(event_index=i, **event))
        previous = state
    return dict(rounds=rounds, pass_rows=dict(rows), economics_events=len(econ),
                economics_transitions=transitions, candidate_reprobes=probes)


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
