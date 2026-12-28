#!/usr/bin/env python3
"""Bounded serial CPU trial planner/runner; never controls the inference service."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
parse = runpy.run_path(str(ROOT / 'scripts/heldout-cpu.py'))['parse']


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def label_path(value):
    label, sep, path = value.partition('=')
    if not sep or not re.fullmatch(r'[A-Za-z0-9_-]+', label):
        raise argparse.ArgumentTypeError('expected label=path')
    return label, path


def schedule(binaries, prompts, samplings, modes, repetitions):
    cases = []
    for rep in range(repetitions):
        for pi, (prompt, path) in enumerate(prompts):
            reverse = (rep + pi) % 2 == 1
            for sampling in samplings:
                for binary, executable in (list(reversed(binaries)) if reverse else binaries):
                    for mode in (list(reversed(modes)) if reverse else modes):
                        cases.append(dict(rep=rep, prompt=prompt, prompt_path=path, sampling=sampling,
                                          binary=binary, executable=executable, mode=mode))
    return cases


def summarize(rows, baseline):
    comparisons, calibration = [], []
    for row in rows:
        same = lambda x: x['rep'] == row['rep'] and x['prompt'] == row['prompt'] and x['sampling'] == row['sampling']
        target = next((x for x in rows if same(x) and x['binary'] == row['binary'] and x['mode'] == 'plain'), None)
        base = next((x for x in rows if same(x) and x['binary'] == baseline and x['mode'] == row['mode']), None)
        match = dict(rep=row['rep'], prompt=row['prompt'], sampling=row['sampling'], binary=row['binary'], mode=row['mode'])
        for i, phase in enumerate(('cold', 'warm')):
            rr = row['rounds'][i]
            match[phase + '_ids_equal_target'] = rr['ids'] == target['rounds'][i]['ids'] if target else None
            match[phase + '_ids_equal_baseline_binary'] = rr['ids'] == base['rounds'][i]['ids'] if base else None
            # Raw ratios only, not aggregate performance conclusions. Null for missing/zero denominator.
            den = base['rounds'][i]['decode_ms_per_token'] if base else 0
            match[phase + '_decode_ms_ratio_to_baseline'] = rr['decode_ms_per_token'] / den if den else None
            if row['mode'] != 'plain':
                for kind in ('ngram', 'mtp'):
                    offered, accepted = rr[kind + '_offered'], rr[kind + '_accepted']
                    calibration.append(dict(**{k: match[k] for k in ('rep', 'prompt', 'sampling', 'binary', 'mode')},
                                            phase=phase, kind=kind, accepted=accepted, offered=offered,
                                            rate=accepted / offered if offered else None))
        comparisons.append(match)
    return dict(comparisons=comparisons, calibration=calibration,
                caveat='Per-round case records, not a promotion decision. Null acceptance means no offers; prompt labels are hypotheses. Timing ratios are confounded by cache/order and must not be treated as claims. Sampled IDs need not match with speculation.')


def named(values, name, p):
    if not values or len({x[0] for x in values}) != len(values):
        p.error(name + ' labels must be unique and nonempty')
    return [(k, str(Path(v).resolve(strict=True))) for k, v in values]


def snapshots():
    out = dict(timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(), load=os.getloadavg())
    for name, path in [('meminfo', '/proc/meminfo'), ('vmstat', '/proc/vmstat'),
                       ('cpu_pressure', '/proc/pressure/cpu'), ('memory_pressure', '/proc/pressure/memory'),
                       ('io_pressure', '/proc/pressure/io')]:
        try:
            data = Path(path).read_text()
            if name == 'meminfo': data = '\n'.join(x for x in data.splitlines() if x.startswith(('MemTotal:', 'MemAvailable:', 'SwapTotal:', 'SwapFree:')))
            if name == 'vmstat': data = '\n'.join(x for x in data.splitlines() if x.startswith(('pswpin ', 'pswpout ')))
            out[name] = data
        except OSError as e: out[name] = str(e)
    return out


def run_leg(args, env, logfile, deadline):
    # Ask the launcher to stop its transient cgroup and wait for drain on every
    # interruption. The outer timeout is only a failsafe for a broken launcher.
    child = subprocess.Popen(args, env=env, stdout=logfile, stderr=subprocess.STDOUT)
    previous = {}
    def interrupted(signum, _frame):
        raise InterruptedError(f'interrupted by signal {signum}')
    for sig in (signal.SIGINT, signal.SIGTERM):
        previous[sig] = signal.signal(sig, interrupted)
    try:
        return child.wait(timeout=deadline + 15)
    except (InterruptedError, subprocess.TimeoutExpired):
        child.terminate()
        try:
            child.wait(timeout=15)
        except subprocess.TimeoutExpired:
            # Do not declare the cgroup drained or automatically restore a model.
            raise RuntimeError('launcher did not drain after TERM; operator must verify transient unit before service restore')
        raise RuntimeError('leg interrupted or outer launcher deadline exceeded; transient drain requested')
    finally:
        for sig, handler in previous.items(): signal.signal(sig, handler)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--binary', type=label_path, action='append', required=True)
    p.add_argument('--prompt', type=label_path, action='append', required=True, help='e.g. low=...; labels are unverified hypotheses')
    p.add_argument('--baseline', required=True, help='baseline binary label')
    p.add_argument('--shard', action='append', required=True)
    p.add_argument('--mtp', required=True)
    p.add_argument('--sampling', choices=['greedy', 'sampled'], action='append')
    p.add_argument('--mode', choices=['plain', 'spec', 'econ'], action='append')
    p.add_argument('--stage', choices=['timing', 'diagnostic'], required=True)
    p.add_argument('--cpuset', required=True)
    p.add_argument('--threads', type=int, required=True)
    p.add_argument('--simd', default='avx-vnni')
    p.add_argument('--tokens', type=int, required=True)
    p.add_argument('--repetitions', type=int, default=1)
    p.add_argument('--seed', type=int, default=817)
    p.add_argument('--leg-seconds', type=int, required=True)
    p.add_argument('--total-seconds', type=int, required=True)
    p.add_argument('--memory-mib', type=int, required=True)
    p.add_argument('--reserve-mib', type=int, required=True)
    p.add_argument('--io-device', required=True)
    p.add_argument('--io-bytes-per-sec', type=int, required=True)
    p.add_argument('--io-iops', type=int, required=True)
    p.add_argument('--launcher', required=True, help='budget-enforcing launcher, separate from service orchestration')
    p.add_argument('--label', required=True)
    p.add_argument('--confirm-isolated', action='store_true')
    p.add_argument('--require-greedy-match', action='store_true', help='abort if any greedy cold/warm IDs differ from target-only or each other')
    p.add_argument('--plan-only', action='store_true', help='print schedule and empirical smoke-based ETA, do not launch')
    a = p.parse_args()
    if len(a.shard) != 3 or any(x < 1 for x in (a.tokens, a.repetitions, a.threads, a.leg_seconds, a.total_seconds, a.memory_mib, a.reserve_mib, a.io_bytes_per_sec, a.io_iops)) or not re.fullmatch(r'[A-Za-z0-9_-]+', a.label):
        p.error('need three shards, positive budgets/settings, and a safe label')
    if not re.fullmatch(r'[0-9]+(?:,[0-9]+)*', a.cpuset) or a.threads > len(set(a.cpuset.split(','))): p.error('explicit CPU list must contain at least threads distinct CPUs')
    binaries = named(a.binary, 'binary', p); prompts = named(a.prompt, 'prompt', p)
    if a.baseline not in dict(binaries): p.error('baseline must name a selected binary')
    shards = [str(Path(x).resolve(strict=True)) for x in a.shard]
    mtp = str(Path(a.mtp).resolve(strict=True)); launcher = str(Path(a.launcher).resolve(strict=True))
    modes = a.mode or ['plain', 'spec', 'econ']; samplings = a.sampling or ['greedy']
    if len(set(modes)) != len(modes) or len(set(samplings)) != len(samplings): p.error('duplicate selectors')
    if a.require_greedy_match and ('plain' not in modes or 'greedy' not in samplings): p.error('greedy matching requires plain and greedy selectors')
    cases = schedule(binaries, prompts, samplings, modes, a.repetitions)
    info = dict(stage=a.stage, legs=len(cases), smoke_extrapolation_seconds=68 + 12 * (len(cases) - 1),
                timeout_ceiling_seconds=min(a.total_seconds, len(cases) * a.leg_seconds), cases=cases,
                eta_caveat='68s first + 12s subsequent observed for one 8-token warm-replay smoke under a 160 MB/s cap; longer prompts/tokens, cache, training, builds and restore can change duration substantially. Not a guarantee or performance estimate.')
    if a.plan_only:
        print(json.dumps(info, indent=2)); return
    if not a.confirm_isolated: p.error('requires separately dispatched isolated window; no service controls here')
    root = os.environ.get('QWEN4_RUN_DIR')
    if not root: p.error('use project-env.sh exec; QWEN4_RUN_DIR required')
    out = Path(root) / a.label; out.mkdir(exist_ok=False)
    budget = dict(memory_mib=a.memory_mib, reserve_mib=a.reserve_mib, io_device=a.io_device,
                  io_bytes_per_sec=a.io_bytes_per_sec, io_iops=a.io_iops, leg_seconds=a.leg_seconds, total_seconds=a.total_seconds)
    manifest = dict(**info, baseline=a.baseline, shards=[dict(path=x, bytes=os.path.getsize(x)) for x in shards],
                    mtp=dict(path=mtp, bytes=os.path.getsize(mtp)),
                    binaries={k: dict(path=v, sha256=sha(v), bytes=os.path.getsize(v)) for k,v in binaries},
                    prompts={k: dict(path=v, sha256=sha(v)) for k,v in prompts}, launcher=dict(path=launcher, sha256=sha(launcher)),
                    budget=budget, cpuset=a.cpuset, threads=a.threads, simd=a.simd, tokens=a.tokens, seed=a.seed,
                    environment_start=snapshots(), note='CPU only; service isolation is an external operator responsibility. Timing stage has no trace. File cache is never cleared.')
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    rows = []; start = time.monotonic(); status = dict(state='running', reason=None)
    try:
        for i, case in enumerate(cases):
            remain = int(a.total_seconds - (time.monotonic() - start))
            if remain < 1: raise RuntimeError('overall wall budget exhausted before next leg')
            stem = f'{i:03d}-{case["rep"]}-{case["prompt"]}-{case["sampling"]}-{case["binary"]}-{case["mode"]}'
            trace = out/(stem+'.jsonl'); log = out/(stem+'.log')
            env = {k:v for k,v in os.environ.items() if not k.startswith(('QWEN4_', 'OMP_', 'GOMP_', 'BENCH_'))}
            env.update(QWEN4_CPUSET=a.cpuset, QWEN4_X86_SIMD=a.simd, QWEN4_NO_NPU='1', OMP_NUM_THREADS=str(a.threads),
                       OMP_DYNAMIC='false', OMP_WAIT_POLICY='PASSIVE', GOMP_SPINCOUNT='0',
                       BENCH_LEG_SECONDS=str(min(a.leg_seconds, remain)), BENCH_MEMORY_MIB=str(a.memory_mib),
                       BENCH_RESERVE_MIB=str(a.reserve_mib), BENCH_IO_DEVICE=a.io_device,
                       BENCH_IO_BYTES_PER_SEC=str(a.io_bytes_per_sec), BENCH_IO_IOPS=str(a.io_iops),
                       BENCH_CPUSET=a.cpuset, BENCH_GUARD_LOG=str(out/(stem+'.guard.tsv')))
            if case['mode'] == 'econ': env['QWEN4_SPEC_ECON'] = '1'
            if a.stage == 'diagnostic': env['QWEN4_TRACE'] = str(trace)
            args = [case['executable'], '--cpu-only', '--temp', '0' if case['sampling']=='greedy' else '0.7',
                    '--seed', str(a.seed), '--prompt-file', case['prompt_path'], '--max-tokens', str(a.tokens), '--repeat-warm', '1']
            args += ['--spec-type', 'none'] if case['mode'] == 'plain' else ['--spec-type', 'ngram-simple,draft-mtp', '--mtp-model', mtp, '--mtp-draft-max', '2']
            args += shards
            case['argv'] = args; case['launcher_argv'] = [launcher] + args
            case['environment_before'] = snapshots()
            with log.open('w') as f:
                rc = run_leg([launcher]+args, env, f, min(a.leg_seconds, remain))
            case['environment_after'] = snapshots(); case['returncode'] = rc
            if rc: raise RuntimeError(f'{stem}: launcher/leg failed exit {rc}; see log and guard')
            data = parse(log.read_text(), trace.read_text() if trace.exists() else '')
            if a.stage == 'diagnostic' and not trace.exists(): raise RuntimeError(f'{stem}: missing diagnostic trace')
            if case['mode'] == 'econ' and a.stage == 'diagnostic' and not data['economics_events']: raise RuntimeError(f'{stem}: missing economics events')
            if case['mode'] == 'plain' and any(r['ngram_offered'] or r['mtp_offered'] for r in data['rounds']): raise RuntimeError(f'{stem}: target-only offered drafts')
            rows.append(dict(**case, **data)); (out/'results.json').write_text(json.dumps(rows, indent=2)+'\n')
        if a.require_greedy_match:
            comparison = summarize(rows, a.baseline)['comparisons']
            if any(r['rounds'][0]['ids'] != r['rounds'][1]['ids'] for r in rows if r['sampling'] == 'greedy') or any(
                c['cold_ids_equal_target'] is not True or c['warm_ids_equal_target'] is not True
                for c in comparison if c['sampling'] == 'greedy'):
                raise RuntimeError('greedy cold/warm IDs differ from target-only or replay')
        status['state'] = 'complete'
    except (OSError, RuntimeError, ValueError, KeyError, json.JSONDecodeError) as e:
        status.update(state='aborted', reason=str(e)); raise
    finally:
        status.update(elapsed_seconds=time.monotonic()-start, completed_legs=len(rows), environment_end=snapshots())
        (out/'status.json').write_text(json.dumps(status, indent=2)+'\n')
        (out/'summary.json').write_text(json.dumps(summarize(rows, a.baseline), indent=2)+'\n')
    print('Results:', out, '(inspect IDs/calibration; smoke extrapolation and ratios are not acceptance)')


if __name__ == '__main__':
    try: main()
    except (OSError, RuntimeError, ValueError, KeyError, json.JSONDecodeError) as e:
        print('staged-cpu:', e, file=sys.stderr); sys.exit(1)
