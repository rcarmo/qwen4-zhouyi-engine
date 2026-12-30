#!/usr/bin/env python3
"""Bounded serial CPU trial planner/runner; never controls the inference service."""
import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import runpy
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
heldout = runpy.run_path(str(ROOT / 'scripts/heldout-cpu.py'))
parse = heldout['parse']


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


PHASES = ('cold', 'warm')
MODES = ('plain', 'spec', 'econ')
EXPECTED_CLASS = {'low': 'low', 'code': 'high'}
CASE_KEY = ('rep', 'prompt', 'sampling', 'binary', 'mode')


def schedule(binaries, prompts, samplings, modes, repetitions):
    cases = []
    for rep in range(repetitions):
        for pi, (prompt, path) in enumerate(prompts):
            reverse = (rep + pi) % 2 == 1
            # Each adjacent pair is a rotation and its reverse. Offset the
            # second prompt so each prompt sees all six orders independently.
            offset = (rep // 2) % len(modes)
            order = modes[offset:] + modes[:offset]
            for sampling in samplings:
                for binary, executable in (list(reversed(binaries)) if reverse else binaries):
                    for mode in (order[::-1] if reverse else order):
                        cases.append(dict(rep=rep, prompt=prompt, prompt_path=path, sampling=sampling,
                                          binary=binary, executable=executable, mode=mode))
    return cases


def classification(rr):
    offered = rr.get('mtp_native_offered')
    if offered is None: return 'unknown_split'
    if not offered: return 'no_offers'
    if offered < 16: return 'too_few_offers'
    if rr['decoded'] != 64: return 'short_or_wrong_limit'
    rate = rr['mtp_native_accepted'] / offered
    return 'low' if rate <= .25 else 'high' if rate >= .75 else 'intermediate'


def paired(group, index):
    plain, spec, econ = (group[k]['rounds'][index]['decode_tps'] for k in MODES)
    if not all(math.isfinite(x) and x > 0 for x in (plain, spec, econ)):
        raise ValueError('zero or invalid decode throughput')
    return dict(spec_over_plain=spec/plain, econ_over_plain=econ/plain, econ_over_spec=econ/spec,
                gain_retained=(econ-plain)/(spec-plain) if spec > plain else None)


def summarize(rows, baseline, stage='timing'):
    comparisons, calibration, pairs = [], [], []
    table = {}
    for row in rows:
        key = tuple(row[k] for k in CASE_KEY)
        if key in table: raise ValueError('duplicate trial')
        table[key] = row
    for key, row in table.items():
        target = table.get((*key[:-1], 'plain'))
        base = table.get((*key[:-2], baseline, row['mode']))
        case = dict(zip(CASE_KEY, key))
        match = case.copy()
        for i, phase in enumerate(PHASES):
            rr = row['rounds'][i]
            match[phase + '_ids_equal_target'] = rr['ids'] == target['rounds'][i]['ids'] if target else None
            match[phase + '_ids_equal_baseline_binary'] = rr['ids'] == base['rounds'][i]['ids'] if base else None
            den = base['rounds'][i]['decode_ms_per_token'] if base else 0
            match[phase + '_decode_ms_ratio_to_baseline'] = rr['decode_ms_per_token']/den if den and stage == 'timing' else None
            if row['mode'] != 'plain':
                for kind in ('ngram', 'mtp', 'mtp_native', 'mtp_ext'):
                    if kind + '_offered' not in rr: continue
                    offered, accepted = rr[kind + '_offered'], rr[kind + '_accepted']
                    calibration.append(dict(**case, phase=phase, kind=kind, accepted=accepted, offered=offered,
                                            rate=accepted / offered if offered else None))
            if row['mode'] == 'spec': match[phase + '_native_class'] = classification(rr)
        comparisons.append(match)
        if row['mode'] != 'econ' or row['sampling'] != 'greedy' or stage != 'timing': continue
        group = {mode: table.get((*key[:-1], mode)) for mode in MODES}
        if not all(group.values()): continue
        if any(leg['economics_events'] or leg['trace_rounds'] or any(r.get('trace_enabled') for r in leg['rounds'])
               for leg in group.values()): raise ValueError('trace in timing leg')
        ids = target['rounds'][0]['ids']
        if not all(r['ids'] == ids for leg in group.values() for r in leg['rounds']): continue
        for i, phase in enumerate(PHASES):
            if any(not leg['rounds'][i]['decode_tps'] for leg in group.values()): continue
            pairs.append(dict(**case, phase=phase, **paired(group, i)))
    return dict(comparisons=comparisons, calibration=calibration, paired_throughput=pairs,
                caveat='Null rate means no offers. Paired greedy ratios require matching IDs. Inspect guard and restoration evidence separately. No promotion decision.')


def verify_ids(rows, references):
    for row in rows:
        if row['sampling'] == 'greedy':
            for rr in row['rounds']:
                if references.setdefault(row['prompt'], rr['ids']) != rr['ids']:
                    raise ValueError('greedy cold/warm IDs differ across modes, replays or repeats')


def validate_study_leg(row, stage):
    diagnostic = stage == 'diagnostic'
    if row['trace_rounds'] != (2 if diagnostic else 0):
        raise ValueError('missing or unexpected round trace')
    spec = row['mode'] != 'plain'
    if len(row['rounds']) != 2: raise ValueError('missing study round')
    for i, rr in enumerate(row['rounds']):
        heldout['validate_round'](rr, i, row['rounds'][0]['prompt'])
        flags = tuple(rr[k+'_enabled'] for k in ('ngram','mtp','econ','trace'))
        if flags != (spec, spec, row['mode']=='econ', diagnostic):
            raise ValueError('effective mode mismatch')
        if rr['decoded'] > 64 or rr['prompt'] <= 1 or rr['eos'] != 248046:
            raise ValueError('invalid token cap, prompt or EOS identity')
        if diagnostic:
            if not rr['pass_rows'] or any(int(k) < 1 or n < 1 for k,n in rr['pass_rows'].items()):
                raise ValueError('empty or invalid diagnostic round')
        else:
            if rr['decoded'] != 64 or not math.isfinite(rr['decode_tps']) or rr['decode_tps'] <= 0:
                raise ValueError('short or invalid timing round')
            if row['mode'] == 'spec' and classification(rr) != EXPECTED_CLASS[row['prompt']]:
                raise ValueError('timing prompt lost acceptance calibration')


def study_report(rows, cases, stage):
    if not cases or len(rows) != len(cases) or len(rows) % 6:
        raise ValueError('incomplete economics study')
    verify_ids(rows, {})
    seen = set()
    prompts = {}
    for row, case in zip(rows, cases):
        key = tuple(row[k] for k in CASE_KEY)
        if key in seen or any(row[k] != case[k] for k in case):
            raise ValueError('duplicate or out-of-order study case')
        seen.add(key)
        validate_study_leg(row, stage)
        count = row['rounds'][0]['prompt']
        if prompts.setdefault(row['prompt'], count) != count: raise ValueError('prompt token count drift')
    reports = []
    for start in range(0, len(rows), 3):
        legs = rows[start:start+3]
        group = {x['mode']: x for x in legs}
        if set(group) != set(MODES): raise ValueError('missing mode')
        prompt = legs[0]['prompt']
        for i, phase in enumerate(PHASES):
            kind = classification(group['spec']['rounds'][i])
            result = dict(prompt=prompt, phase=phase, rep=legs[0]['rep'], order=list(group),
                          native_class=kind, calibrated=kind == EXPECTED_CLASS[prompt])
            if stage == 'diagnostic':
                econ = group['econ']['rounds'][i]
                result.update(depth_changes=econ['depth_changes'], mtp_native_widths=econ['mtp_native_widths'],
                              parks=econ['parks'], probe_attempts=len(econ['reprobes']))
            else:
                ratios = paired(group, i)
                ok = (ratios['econ_over_plain'] >= .95 if prompt == 'low' else
                      ratios['gain_retained'] is not None and ratios['gain_retained'] >= .90)
                result.update(**ratios, threshold_met=ok)
            reports.append(result)
    summary = dict(paired_rounds=reports, calibrated=all(x['calibrated'] for x in reports))
    if stage == 'timing':
        spread = []
        for prompt in ('low', 'code'):
            for phase in PHASES:
                samples = [x for x in reports if x['prompt']==prompt and x['phase']==phase]
                if len({tuple(x['order']) for x in samples}) != 6: raise ValueError('incomplete order balance')
                hits = sum(x['threshold_met'] for x in samples)
                stats = dict(prompt=prompt, phase=phase, n=len(samples), hits=hits,
                             consistent=hits in (0, len(samples)))
                for metric in ('spec_over_plain','econ_over_plain','econ_over_spec','gain_retained'):
                    vals = [x[metric] for x in samples if x[metric] is not None]
                    stats[metric] = dict(n=len(vals), minimum=min(vals), median=statistics.median(vals), maximum=max(vals)) if vals else None
                spread.append(stats)
        summary['spread'] = spread
    return summary


# SHA-256 of the original Sigma ggml-org SHA256SUMS declaration (three
# original Q2_K shards in order and the matching Q8_0 MTP sidecar).
WEIGHT_PIN = '52c4495a47eb2da0fc5f4e12e379a94c714ff22adeba0e7e4c161895ead65c61'


def weight_identity(files):
    paths = list(map(Path, files))
    sums = paths[0].parent/'SHA256SUMS'
    data = sums.read_bytes()
    if hashlib.sha256(data).hexdigest() != WEIGHT_PIN:
        raise ValueError('wrong original Q2_K SHA256SUMS declaration')
    records = [line.split('  ') for line in data.decode('ascii').splitlines()]
    if paths != [sums.parent/name for _, name in records]:
        raise ValueError('unexpected weight directory, order or names')
    result = []
    for path, (digest, _) in zip(paths, records):
        st = path.stat()
        if not path.is_file() or st.st_size <= 0: raise ValueError('invalid weight file')
        result.append(dict(path=str(path), declared_sha256=digest, bytes=st.st_size, dev=st.st_dev,
                           ino=st.st_ino, mtime_ns=st.st_mtime_ns, ctime_ns=st.st_ctime_ns))
    return dict(manifest=str(sums), sha256=WEIGHT_PIN, files=result)


def source_identity():
    # Include the entire working source tree used by Make, including new
    # files and local headers, not only the instrumentation or HEAD.
    paths = [ROOT/'Makefile']
    for folder in ('src', 'tools', 'scripts'):
        paths.extend(p for p in (ROOT/folder).rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True, timeout=5).strip()
    if not re.fullmatch(r'[0-9a-f]{40}(?:[0-9a-f]{24})?', head): raise ValueError('invalid source HEAD')
    return dict(head=head, root=str(ROOT), sha256={str(p.relative_to(ROOT)):sha(p) for p in sorted(paths)})


def build_identity(executable, source):
    command = os.environ['QWEN4_CC']
    compiler = shutil.which(shlex.split(command)[0])
    if not compiler: raise ValueError('missing build compiler')
    log = executable.parent/'study-build.log'
    if not log.stat().st_size: raise ValueError('missing build commands')
    return dict(source=source, binary=str(executable), binary_sha256=sha(executable),
                options='GPU_BACKEND=none NPU_BACKEND=none CPU_ISA=x86_64 LTO=0 PGO=off',
                compiler=command, compiler_sha256=sha(compiler), build_log_sha256=sha(log))


def check_build(binary, pin, source):
    executable = Path(binary)
    receipt = executable.parent/'study-build.json'
    data = receipt.read_bytes()
    if (hashlib.sha256(data).hexdigest() != pin or
            json.loads(data) != build_identity(executable, source)):
        raise ValueError('study build receipt, binary, compiler or source mismatch')


GUARD_HEADER = 'time\tavailable_kib\tpswpout\tload1\tcpu_some_avg10\tmemory_some_avg10\tio_full_avg10\tdisk_busy_delta_ms'


def check_guard(path, reserve_mib, before, after, *, with_digest=False):
    # Hash the exact bytes that passed validation, never a second path read.
    raw = path.read_bytes()
    samples = check_guard_bytes(raw, reserve_mib, before, after)
    return (samples, hashlib.sha256(raw).hexdigest()) if with_digest else samples


def check_guard_bytes(raw, reserve_mib, before, after):
    lines = raw.decode('utf-8').splitlines()
    if len(lines) < 2 or lines[0] != GUARD_HEADER: raise ValueError('missing guard header or samples')
    start, end = [datetime.datetime.fromisoformat(x['timestamp']).timestamp() for x in (before, after)]
    swap = [int(dict(line.split() for line in x['vmstat'].splitlines())['pswpout']) for x in (before, after)]
    previous = start
    busy = 0
    for line in lines[1:]:
        items = line.split('\t')
        if (len(items) != 8 or not all(items[i].isascii() and items[i].isdigit() for i in (1,2,7)) or
                not all(re.fullmatch(r'[0-9]+(?:\.[0-9]+)?', x) for x in items[3:7])):
            raise ValueError('malformed guard sample')
        when = datetime.datetime.fromisoformat(items[0])
        stamp = when.timestamp()
        if (when.tzinfo is None or not previous < stamp <= end or stamp-previous > 3):
            raise ValueError('out-of-order, stale or missing guard samples')
        previous = stamp
        if int(items[1]) < reserve_mib*1024: raise ValueError('guard: reserve violation')
        if swap != [int(items[2])]*2: raise ValueError('guard: swap-out changed')
        load, cpu, memory, io = map(float, items[3:7])
        if load >= 4 or cpu >= 3 or memory >= 2 or io > 100: raise ValueError('guard: load or PSI violation')
        busy = busy+1 if int(items[7]) >= 850 else 0
        if busy >= 3: raise ValueError('guard: sustained disk saturation')
    if end-previous > 3: raise ValueError('guard: truncated samples')
    return len(lines)-1


def load_calibration(path, manifest, cases):
    status = json.loads((path/'status.json').read_text())
    prior = json.loads((path/'manifest.json').read_text())
    if (status['state'] != 'complete' or not prior['economics_study'] or prior['stage'] != 'diagnostic' or
            status['results_sha256'] != sha(path/'results.json') or status['manifest_sha256'] != sha(path/'manifest.json')):
        raise ValueError('incomplete or changed calibration')
    for key in ('baseline', 'source', 'build_pin', 'weights', 'binaries', 'prompts', 'shards', 'mtp', 'launcher', 'cpuset', 'threads', 'simd', 'tokens', 'seed'):
        if prior[key] != manifest[key]: raise ValueError('calibration mismatch: '+key)
    results = json.loads((path/'results.json').read_text())
    for i, row in enumerate(results):
        raw = {}
        for suffix, key in (('guard.tsv', 'guard_sha256'), ('jsonl', 'trace_sha256'), ('log', 'log_sha256')):
            evidence = list(path.glob(f'{i:03d}-*.{suffix}'))
            if len(evidence) != 1: raise ValueError('missing or duplicate calibration evidence: '+suffix)
            raw[suffix] = evidence[0].read_bytes()
            if hashlib.sha256(raw[suffix]).hexdigest() != row[key]:
                raise ValueError('changed calibration evidence: '+suffix)
        check_guard_bytes(raw['guard.tsv'], prior['budget']['reserve_mib'],
                          row['environment_before'], row['environment_after'])
        parsed = parse(raw['log'].decode('utf-8'), raw['jsonl'].decode('utf-8'))
        if any(row[k] != v for k,v in parsed.items()): raise ValueError('calibration raw evidence mismatch')
    if not study_report(results, cases[:6], 'diagnostic')['calibrated']:
        raise ValueError('uncalibrated current-spec workload; do not time')
    references = {}
    verify_ids(results, references)
    return references


def named(values, name, p, strict=True):
    if not values or len({x[0] for x in values}) != len(values):
        p.error(name + ' labels must be unique and nonempty')
    return [(k, str(Path(v).resolve(strict=strict))) for k, v in values]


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


def run_leg(args, env, logfile, deadline, *, stderr=subprocess.STDOUT, grace=15):
    # Ask the launcher to stop its transient cgroup and wait for drain on every
    # interruption. The outer timeout is only a failsafe for a broken launcher.
    child = subprocess.Popen(args, env=env, stdout=logfile, stderr=stderr)
    previous = {}
    def interrupted(signum, _frame):
        raise InterruptedError(f'interrupted by signal {signum}')
    for sig in (signal.SIGINT, signal.SIGTERM):
        previous[sig] = signal.signal(sig, interrupted)
    try:
        return child.wait(timeout=deadline + grace)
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
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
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
    p.add_argument('--economics-study', action='store_true', help='enforce Sigma #3/#8 design and stop on invalid evidence')
    p.add_argument('--build-pin', help='reviewed SHA-256 of the fresh CPU study-build.json receipt')
    p.add_argument('--calibration', type=Path, help='completed diagnostic study directory required for study timing')
    p.add_argument('--plan-only', action='store_true', help='print schedule and empirical smoke-based ETA, do not launch')
    a = p.parse_args()
    if len(a.shard) != 3 or any(x < 1 for x in (a.tokens, a.repetitions, a.threads, a.leg_seconds, a.total_seconds, a.memory_mib, a.reserve_mib, a.io_bytes_per_sec, a.io_iops)) or not re.fullmatch(r'[A-Za-z0-9_-]+', a.label):
        p.error('need three shards, positive budgets/settings, and a safe label')
    if not re.fullmatch(r'[0-9]+(?:,[0-9]+)*', a.cpuset) or a.threads > len(set(a.cpuset.split(','))): p.error('explicit CPU list must contain at least threads distinct CPUs')
    binaries = named(a.binary, 'binary', p, strict=not a.plan_only); prompts = named(a.prompt, 'prompt', p)
    if a.baseline not in dict(binaries): p.error('baseline must name a selected binary')
    # Planning must also work before the build and without touching any weights.
    shards = [os.path.abspath(x) if a.plan_only else str(Path(x).resolve(strict=True)) for x in a.shard]
    mtp = os.path.abspath(a.mtp) if a.plan_only else str(Path(a.mtp).resolve(strict=True))
    launcher = str(Path(a.launcher).resolve(strict=True))
    modes = a.mode or ['plain', 'spec', 'econ']; samplings = a.sampling or ['greedy']
    if len(set(modes)) != len(modes) or len(set(samplings)) != len(samplings): p.error('duplicate selectors')
    if a.require_greedy_match and ('plain' not in modes or 'greedy' not in samplings): p.error('greedy matching requires plain and greedy selectors')
    if a.calibration and not (a.economics_study and a.stage == 'timing'):
        p.error('--calibration is only for economics study timings')
    if a.economics_study:
        if (len(binaries) != 1 or [k for k,_ in prompts] != ['low', 'code'] or sha(prompts[0][1]) == sha(prompts[1][1]) or
                len(set(shards+[mtp])) != 4 or samplings != ['greedy'] or tuple(modes) != MODES or
                (a.tokens, a.seed, a.threads, a.cpuset, a.simd) != (64, 817, 2, '0,2', 'avx-vnni') or
                a.repetitions != (1 if a.stage == 'diagnostic' else 6)):
            p.error('study requires one binary, distinct low/code prompts, greedy plain/spec/econ, 64 tokens, 0,2 CPUs, two threads, 1 diagnostic or 6 timing repeats')
        if not a.plan_only and not re.fullmatch('[a-f0-9]{64}', a.build_pin or ''): p.error('study requires --build-pin')
        if a.stage == 'timing' and not a.plan_only and not a.calibration: p.error('study timing requires --calibration')
        a.require_greedy_match = True
    cases = schedule(binaries, prompts, samplings, modes, a.repetitions)
    info = dict(stage=a.stage, legs=len(cases), smoke_extrapolation_seconds=68 + 12 * (len(cases) - 1),
                timeout_ceiling_seconds=min(a.total_seconds, len(cases) * a.leg_seconds), cases=cases,
                eta_caveat='68s first + 12s subsequent observed for one 8-token warm-replay smoke under a 160 MB/s cap; longer prompts/tokens, cache, training, builds and restore can change duration substantially. Not a guarantee or performance estimate.')
    info.update(economics_study=a.economics_study, cpuset=a.cpuset, threads=a.threads,
                simd=a.simd, tokens=a.tokens, seed=a.seed, require_greedy_match=a.require_greedy_match,
                calibration=str(a.calibration) if a.calibration else None)
    if a.economics_study: info.update(source=source_identity(), build_pin=a.build_pin, weight_manifest_pin=WEIGHT_PIN)
    budget = dict(memory_mib=a.memory_mib, reserve_mib=a.reserve_mib, io_device=a.io_device,
                  io_bytes_per_sec=a.io_bytes_per_sec, io_iops=a.io_iops, leg_seconds=a.leg_seconds, total_seconds=a.total_seconds)
    if a.plan_only:
        info.update(budget=budget, shard_paths=shards, mtp_path=mtp, prompt_sha256={k:sha(v) for k,v in prompts})
        print(json.dumps(info, indent=2)); return
    if not a.confirm_isolated: p.error('requires separately dispatched isolated window; no service controls here')
    root = os.environ.get('QWEN4_RUN_DIR')
    if not root: p.error('use project-env.sh exec; QWEN4_RUN_DIR required')
    out = Path(root) / a.label
    if a.economics_study:
        check_build(binaries[0][1], a.build_pin, info['source'])
        info['weights'] = weight_identity(shards+[mtp])
    manifest = dict(**info, baseline=a.baseline, shards=[dict(path=x, bytes=os.path.getsize(x)) for x in shards],
                    mtp=dict(path=mtp, bytes=os.path.getsize(mtp)),
                    binaries={k: dict(path=v, sha256=sha(v), bytes=os.path.getsize(v)) for k,v in binaries},
                    prompts={k: dict(path=v, sha256=sha(v)) for k,v in prompts}, launcher=dict(path=launcher, sha256=sha(launcher)),
                    budget=budget,
                    environment_start=snapshots(), note='CPU only; service isolation is an external operator responsibility. Timing stage has no trace. File cache is never cleared.')
    references = load_calibration(a.calibration, manifest, cases) if a.calibration else {}
    if a.calibration: manifest['calibration_results_sha256'] = sha(a.calibration/'results.json')
    out.mkdir(mode=0o700, exist_ok=False)
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    rows = []; start = time.monotonic(); status = dict(state='running', reason=None, manifest_sha256=sha(out/'manifest.json'))
    study = None
    try:
        for i, planned in enumerate(cases):
            case = planned.copy()
            if a.economics_study:
                if (weight_identity(shards+[mtp]) != manifest['weights'] or
                        sha(case['executable']) != manifest['binaries'][case['binary']]['sha256'] or
                        sha(case['prompt_path']) != manifest['prompts'][case['prompt']]['sha256'] or
                        sha(launcher) != manifest['launcher']['sha256']):
                    raise ValueError('study weights, binary, prompt or launcher changed')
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
            if a.economics_study: env['QWEN4_BENCH_IDS_ONLY'] = '1'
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
            output = log.read_text()
            reason = next((line[:200] for line in output.splitlines() if line.startswith(('ABORT:', 'ABORT ', 'FATAL:'))), '')
            if rc or reason: raise RuntimeError(f'{stem}: launcher/leg failed exit {rc}; {reason or "see log and guard"}')
            if a.stage == 'timing' and trace.exists(): raise ValueError('unexpected timing trace')
            if a.economics_study:
                guard = Path(env['BENCH_GUARD_LOG'])
                case['log_sha256'] = sha(log)
                case['guard_samples'], case['guard_sha256'] = check_guard(
                    guard, a.reserve_mib, case['environment_before'], case['environment_after'], with_digest=True)
                if time.monotonic() - start > a.total_seconds: raise ValueError('overall wall budget exceeded')
                if a.stage == 'diagnostic': case['trace_sha256'] = sha(trace)
            data = parse(output, trace.read_text() if trace.exists() else '')
            if a.stage == 'timing' and any(rr.get('trace_enabled') for rr in data['rounds']): raise ValueError('trace in timing leg')
            if a.stage == 'diagnostic' and not trace.exists(): raise RuntimeError(f'{stem}: missing diagnostic trace')
            if case['mode'] == 'econ' and a.stage == 'diagnostic' and not data['economics_events']: raise RuntimeError(f'{stem}: missing economics events')
            if case['mode'] == 'plain' and any(r['ngram_offered'] or r['mtp_offered'] for r in data['rounds']): raise RuntimeError(f'{stem}: target-only offered drafts')
            rows.append(dict(**case, **data)); (out/'results.json').write_text(json.dumps(rows, indent=2)+'\n')
            if a.require_greedy_match: verify_ids(rows[-1:], references)
            if a.economics_study: validate_study_leg(rows[-1], a.stage)
        if a.economics_study:
            check_build(binaries[0][1], a.build_pin, source_identity())
            if weight_identity(shards+[mtp]) != manifest['weights']: raise ValueError('study weights changed')
            study = study_report(rows, cases, a.stage)
            status['calibrated'] = study['calibrated']
        status['results_sha256'] = sha(out/'results.json')
        status['state'] = 'complete'
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as e:
        status.update(state='aborted', reason=str(e)); raise
    finally:
        status.update(elapsed_seconds=time.monotonic()-start, completed_legs=len(rows), environment_end=snapshots())
        (out/'status.json').write_text(json.dumps(status, indent=2)+'\n')
        summary = summarize(rows, a.baseline, a.stage)
        summary['state'] = status['state']
        if status['state'] != 'complete': summary['paired_throughput'] = []
        if study is not None: summary['study'] = study
        (out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print('Results:', out, '(inspect IDs/calibration; smoke extrapolation and ratios are not acceptance)')


if __name__ == '__main__':
    try: main()
    except (OSError, RuntimeError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as e:
        print('staged-cpu:', e, file=sys.stderr); sys.exit(1)
