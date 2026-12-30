#!/usr/bin/env python3
"""Fixed QSA observer or four-leg parity matrix for sigma-window.sh. No service controls or CLI overrides."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import resource
import runpy
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent/'tmp/qwen4-zhouyi-engine'
WEIGHTS = ROOT.parent/'projects/models/Qwen4-35B-A3B-Q2_K-ggml-org'
FILES = [WEIGHTS/f'Qwen4-35B-A3B-Q2_K-0000{i}-of-00003.gguf' for i in range(1,4)]
FILES.append(WEIGHTS/'mtp-Qwen4-35B-A3B-Q8_0.gguf')
parity = runpy.run_path(str(ROOT/'scripts/parity-cpu.py'))
stage, sha, require = (parity[k] for k in ('stage','sha','require'))
LAUNCHER, PROMPT = parity['LAUNCHER'], parity['PROMPT']
LAUNCHER_PIN = '321080d2ac759dcec6a07b76fae9f0c934060cba319f1014aafc709235104183'
LEG = 240
MATRIX = ('off-plain','off-spec','on-plain','on-spec')


def weights_pin(verify=False):
    for path in FILES+[WEIGHTS/'SHA256SUMS']:
        require(path.resolve(strict=True) == path)
    identity = stage['weight_identity'](FILES)
    if verify:  # Operator preflight only. Never read all weights during downtime.
        for path, spec in zip(FILES, identity['files']):
            require(sha(path) == spec['declared_sha256'])
        require(stage['weight_identity'](FILES) == identity)
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def source_pin():
    # Bind the reviewed working inputs across preflight, isolation and audit.
    # This is a drift check, not a substitute for independent binary review.
    source = stage['source_identity']()
    # HEAD is part of the externally pinned digest, not a fixed campaign commit.
    return hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()


def inputs(exe_pin, weight_pin, align):
    require(align in ('off','on','matrix') and 'QWEN4_QSA_ALIGN_64' not in os.environ)
    def directory(name):
        value = os.environ[name]
        path = Path(value).resolve(strict=True)
        require(path.is_dir() and str(path) == value)
        return path
    build, root = directory('QWEN4_BUILD_DIR'), directory('QWEN4_RUN_DIR')
    require(directory('PROJECT_TMP_ROOT') == PROJECT and build.parent == PROJECT/'build')
    require(root.is_relative_to(PROJECT/'runs') and root != PROJECT/'runs' and directory('TMPDIR') == root/'tmp')
    exe = build/('parity_align' if align == 'matrix' else 'qsa_replay')
    for f in (exe, LAUNCHER, PROMPT):
        require(f.resolve(strict=True) == f and f.is_file())
    require(os.access(exe, os.X_OK) and os.access(LAUNCHER, os.X_OK))
    require(exe.stat().st_size <= 64*1024*1024)
    image = exe.read_bytes()
    require(image[:7] == b'\x7fELF\x02\x01\x01' and image[16:20] in (b'\x02\0\x3e\0', b'\x03\0\x3e\0'))
    if align == 'matrix':
        markers = (b'--parity-align', b'--confirm-isolated', b'--mode', b'--align', b'QWEN4_QSA_ALIGN_64',
                   b'parity-align round=', b'effective=', b'mixed=', b'applied=', b'token_ids:')
        require(all(marker in image for marker in markers))
    else:
        require(all(marker in image for marker in (b'--qsa-replay', b'--confirm-isolated', b'observer ids_equal=', b'serial block=3 pass=1')))
        if align == 'on':
            require(all(marker in image for marker in (b'--align', b'QWEN4_QSA_ALIGN_64', b' align=on')))
    require(hashlib.sha256(image).hexdigest() == exe_pin and sha(LAUNCHER) == LAUNCHER_PIN)
    require(sha(PROMPT) == parity['PROMPT_PIN'] and weights_pin() == weight_pin)
    destination = {'matrix':'parity-align', 'off':'qsa-observer', 'on':'qsa-observer-on'}
    return exe, root/destination[align], source_pin()


def parse(text, align):
    # Never persist raw streams. Require all six lines, including both controls.
    lines = text.split('\n')
    require(len(lines) == 7 and not lines[-1])
    tag = ' align=on' if align == 'on' else ''
    require(lines[0] == 'observer ids_equal=1 first_id_index=-1 geometry_equal=1 first_pass_index=-1'+tag)
    match = re.fullmatch(r'window tree_passes=([01]) advanced_positions=([123])', lines[1])
    require(match)
    tree, advanced = map(int, match.groups())
    require(advanced <= 3-tree and lines[2] == 'batch block=3 pass=1 equal=1 first_index=-1')
    first = []
    for t in range(3):
        match = re.fullmatch(fr'serial block=3 pass=1 row={t} equal=([01]) first_index=(-1|0|[1-9][0-9]{{0,3}})', lines[t+3])
        require(match)
        equal, index = map(int, match.groups())
        require(index < 4096 and equal == (index == -1) and (equal or (t and align == 'off')))
        first.append(index)
    return dict(align=align, ids_equal=True, geometry_equal=True, batch_equal=True, tree_passes=tree,
                advanced_positions=advanced, first_serial_indices=first)


def locked_output(out):
    # Only the locked controller inherits this open file description through setsid.
    lock = PROJECT/'runs/sigma-window.lock'
    require(os.path.samefile(9, lock))
    with lock.open() as probe:
        try: fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError: pass
        else: raise ValueError()
    fcntl.flock(9, fcntl.LOCK_EX | fcntl.LOCK_NB)
    out.mkdir(mode=0o700)


def environment(guard, seconds):
    return dict(parity['BUDGET'], HOME=os.environ['HOME'], TMPDIR=os.environ['TMPDIR'],
               PATH='/usr/bin:/bin', LANG='C', QWEN4_X86_SIMD='avx-vnni', OMP_NUM_THREADS='2',
               BENCH_LEG_SECONDS=str(seconds), BENCH_GUARD_LOG=str(guard))


def run(exe, out, source, pins):
    align = pins[2]
    guard = out/'guard.tsv'
    env = environment(guard, LEG)
    # Keep the shared launcher unchanged. The diagnostic sets its own fixed
    # alignment variable after topology re-exec, never from an inherited env.
    argv = [LAUNCHER, exe, '--cpu-only', '--qsa-replay', '--confirm-isolated']
    if align == 'on': argv += ['--align', 'on']
    argv += [PROMPT, FILES[3], *FILES[:3]]
    with parity['capture']('stdout') as stdout, parity['capture']('stderr') as stderr:
        before = stage['snapshots']()
        start = time.monotonic()
        rc = stage['run_leg'](list(map(str, argv)), env, stdout, LEG, stderr=stderr, grace=0)
        after = stage['snapshots']()
        require(rc == 0 and time.monotonic()-start <= LEG)
        samples, digest = stage['check_guard'](guard, parity['RESERVE'], before, after, with_digest=True)
        result = parse(parity['read_capture'](stdout, 1024), align)
    require(inputs(*pins) == (exe, out, source) and sha(guard) == digest)
    result.update(source_sha256=source, exe_sha256=pins[0], weights_pin=pins[1], launcher_sha256=LAUNCHER_PIN,
                  prompt_sha256=parity['PROMPT_PIN'], guard_sha256=digest, samples=samples,
                  before=before['timestamp'], after=after['timestamp'])
    (out/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    print('QSA inner leg validated; require final controller guards and verified restoration')


def matrix_ids(text, case):
    align, mode = case.split('-')
    mixed = int(mode == 'spec')
    applied = mixed * int(align == 'on')
    lines = text.split('\n')
    require(len(lines) == 5 and not lines[-1])
    rounds = []
    for r in range(2):
        require(lines[2*r] == f'parity-align round={r} effective={align} mode={mode} mixed={mixed} applied={applied}')
        line = lines[2*r+1]
        require(re.fullmatch(r'token_ids:(?: (?:0|[1-9][0-9]{0,5})){64}', line))
        ids = list(map(int, line.split()[1:]))
        require(max(ids) < 248320)
        rounds.append(ids)
    return rounds


def matrix_acceptance(comparisons):
    # The expected control mismatch makes a successful test a raw mismatch.
    # Use the same first-difference evidence that the operator can audit.
    first = {(c['left'], c['right']): c['first_mismatch'] for c in comparisons}
    require(len(first) == len(comparisons) == 16)
    def both(left, right, expected=None):
        return all(first[left+'-'+phase, right+'-'+phase] == expected for phase in ('cold','warm'))
    stable = all(first[case+'-cold', case+'-warm'] is None for case in MATRIX)
    plain = both('off-plain', 'on-plain')
    baseline = both('off-plain', 'off-spec', 10)
    aligned = both('on-plain', 'on-spec')
    if not (stable and plain and aligned):
        verdict = 'fail'
    else:
        verdict = 'pass' if baseline else 'inconclusive'
    return dict(provisional_verdict=verdict, repeats_stable=stable, plain_unchanged=plain,
                baseline_reproduced=baseline, aligned_equal=aligned)


def run_matrix(exe, out, source, pins):
    deadline = time.monotonic() + parity['TOTAL']
    ids, guards = {}, {}
    swap = None
    for case in MATRIX:
        require(inputs(*pins) == (exe, out, source))
        align, mode = case.split('-')
        argv = [LAUNCHER, exe, '--cpu-only', '--parity-align', '--confirm-isolated',
                '--align', align, '--mode', mode, PROMPT]
        if mode == 'spec': argv.append(FILES[3])
        argv += FILES[:3]
        guard = out/(case+'.guard.tsv')
        with parity['capture']('stdout') as stdout, parity['capture']('stderr') as stderr:
            before = stage['snapshots']()
            current = dict(line.split() for line in before['vmstat'].splitlines())['pswpout']
            require(swap is None or swap == current)
            swap = current
            start = time.monotonic()
            limit = min(parity['LEG'], int(deadline-start))
            require(limit > 0)
            rc = stage['run_leg'](list(map(str, argv)), environment(guard, limit), stdout, limit, stderr=stderr, grace=0)
            after = stage['snapshots']()
            require(rc == 0 and time.monotonic()-start <= limit and os.fstat(stderr.fileno()).st_size == 0)
            samples, digest = stage['check_guard'](guard, parity['RESERVE'], before, after, with_digest=True)
            guards[case] = dict(samples=samples, sha256=digest, before=before['timestamp'], after=after['timestamp'])
            ids[case] = matrix_ids(parity['read_capture'](stdout, 2048), case)
    require(inputs(*pins) == (exe, out, source))
    for case, evidence in guards.items():
        require(sha(out/(case+'.guard.tsv')) == evidence['sha256'])
    comparisons = parity['comparisons'](ids, MATRIX)
    require(time.monotonic() <= deadline)
    equal = all(c['equal'] for c in comparisons)
    report = dict(state='equal' if equal else 'mismatch', comparisons=comparisons, guards=guards,
                  acceptance=matrix_acceptance(comparisons),
                  exe_sha256=pins[0], weights_pin=pins[1], source_sha256=source,
                  launcher_sha256=LAUNCHER_PIN, prompt_sha256=parity['PROMPT_PIN'])
    (out/'result.json').write_text(json.dumps(report, indent=2)+'\n')
    print('parity-align', report['state'], '; require final controller guards and verified restoration')
    return 0 if equal else 3


def main(args):
    resource.setrlimit(resource.RLIMIT_CORE, (0,0))
    os.umask(0o077)
    if args == ['--verify-weights']:
        print(weights_pin(verify=True))
        return
    if len(args) == 4 and args[0] in ('--matrix-preflight','--matrix-window'):
        pins = [args[1], args[2], 'matrix']
        exe, out, source = inputs(*pins)
        require(source == args[3] and not out.exists() and not out.is_symlink())
        if args[0] == '--matrix-window':
            locked_output(out)
            return run_matrix(exe, out, source, pins)
        return
    require((len(args) == 4 and args[0] == '--preflight') or
            (len(args) == 5 and args[0] == '--inside-window'))
    require(args[3] in ('on','off'))
    pins = args[1:4]
    exe, out, source = inputs(*pins)
    require(not out.exists() and not out.is_symlink())
    if args[0] == '--preflight':
        print(source)
        return
    require(source == args[4])
    locked_output(out)
    run(exe, out, source, pins)


if __name__ == '__main__':
    try: sys.exit(main(sys.argv[1:]))
    except (Exception, KeyboardInterrupt):
        sys.exit('ABORT: invalid QSA input, guard, launcher or replay evidence; do not retry')
