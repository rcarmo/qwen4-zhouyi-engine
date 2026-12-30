#!/usr/bin/env python3
"""One prebuilt CPU verifier leg, only inside an approved Sigma budget window.

No service control. The controller must pin the reviewed binary digest and the
storage device (major:minor), verify shard provenance and enforce restoration.
"""
import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys

UNIT = 'qwen4-cix-sigma-lan.service'
MODEL_NAMES = {'engine_server', 'engine_main', 'llama-server', 'llama_server', 'llama-cli', 'ollama',
               'verify_model_exact', 'verify_model_exact'[:15]}
PROJECT_TMP = Path(__file__).resolve().parents[2] / 'tmp/qwen4-zhouyi-engine'


def require(ok, why):
    if not ok:
        raise ValueError('ABORT: ' + why)


def validate_cgroup(cgroup, device):
    memory = (cgroup / 'memory.max').read_text().strip()
    swap = (cgroup / 'memory.swap.max').read_text().strip()
    io = (cgroup / 'io.max').read_text().splitlines()
    require(memory.isdecimal() and 0 < int(memory) <= 24 * 1024**3 and swap == '0',
            'missing bounded memory/no-swap cgroup')
    require(re.fullmatch(r'[0-9]+:[0-9]+', device), 'expected approved device major:minor')
    rows = [line.split()[1:] for line in io if line.split()[:1] == [device]]
    require(len(rows) == 1, 'missing or ambiguous I/O limit for approved device')
    for key, cap in [('rbps', 160_000_000), ('riops', 3000)]:
        values = [part[len(key)+1:] for part in rows[0] if part.startswith(key+'=')]
        require(len(values) == 1 and values[0].isdecimal() and 0 < int(values[0]) <= cap,
                'missing or excessive ' + key + ' limit')


def validate_service(run=subprocess.run):
    def query(*args):
        return run(list(args), capture_output=True, text=True, timeout=5,
                   env={'PATH': '/usr/bin:/bin', 'LANG': 'C', 'XDG_RUNTIME_DIR': f'/run/user/{os.getuid()}'})
    result = query('systemctl', '--user', 'is-active', '--quiet', UNIT)
    require(result.returncode == 3, 'service not verifiably inactive')
    details = query('systemctl', '--user', 'show', UNIT, '-p', 'LoadState', '-p', 'ActiveState', '-p', 'MainPID')
    require(details.returncode == 0 and sorted(details.stdout.splitlines()) ==
            ['ActiveState=inactive', 'LoadState=loaded', 'MainPID=0'], 'service state unknown or unit not drained')
    ps = query('ps', '-eo', 'pid=,comm=')
    require(ps.returncode == 0 and ps.stdout.strip(), 'cannot enumerate model processes')
    for line in ps.stdout.splitlines():
        parts = line.split(maxsplit=1)
        require(len(parts) == 2 and parts[0].isdigit(), 'unexpected process listing')
        require(parts[1].strip() not in MODEL_NAMES, 'model process still running: ' + line)
    listeners = query('ss', '-Hltn', '( sport = :9932 )')
    require(listeners.returncode == 0 and not listeners.stdout.strip(), 'cannot verify free Sigma service port')


def validate_paths(binary, scratch, audit, state, shards, root=PROJECT_TMP):
    require(binary.is_absolute() and binary.resolve() == binary and root/'build' in binary.parents
            and binary.name == 'verify_model_exact' and binary.is_file() and os.access(binary, os.X_OK),
            'wrong verifier binary')
    require(scratch.is_absolute() and scratch.resolve() == scratch and root/'runs' in scratch.parents
            and scratch.is_dir() and scratch.stat().st_uid == os.getuid() and not scratch.stat().st_mode & 0o077,
            'TMPDIR must be a private project run directory')
    require(audit != state, 'evidence names must differ')
    for p in (audit, state):
        require(p.parent == scratch and not p.exists() and not p.is_symlink(),
                'evidence must be new files directly under TMPDIR')
    require(len(shards) == 3 and all(p.is_absolute() and p.resolve() == p and p.is_file() for p in shards),
            'expected three canonical shard paths')
    require(len({(p.stat().st_dev, p.stat().st_ino) for p in shards}) == 3, 'duplicate shard')
    require(shutil.disk_usage(scratch).free >= 512 * 1024**2, 'need at least 512 MiB free for evidence')


def validate_binary(f, digest):
    info = os.fstat(f.fileno())
    require(stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid() and not info.st_mode & 0o022,
            'verifier not private to builder')
    require(f.read(4) == b'\x7fELF', 'verifier is not ELF')
    f.seek(0)
    sha = hashlib.sha256()
    for chunk in iter(lambda: f.read(1024 * 1024), b''):
        sha.update(chunk)
    require(sha.hexdigest() == digest, 'verifier does not match approved SHA-256')


def model_env(source):
    # taskset is inherited from the launcher. Use Sigma's system runtime;
    # do not let library overrides change the pinned executable's behavior.
    allowed = ('TMPDIR', 'TMP', 'TEMP', 'QWEN4_CPUSET', 'QWEN4_X86_SIMD',
               'OMP_NUM_THREADS', 'OMP_WAIT_POLICY', 'GOMP_SPINCOUNT')
    env = {k: source[k] for k in allowed if k in source}
    env.update(PATH='/usr/bin:/bin', LANG='C', OMP_DYNAMIC='false', QWEN4_EXACT_VERIFY_GUARDED='1',
               QWEN4_CTX_SIZE='1024', QWEN4_NO_NPU='1')
    return env


def current_cgroup():
    for line in Path('/proc/self/cgroup').read_text().splitlines():
        if line.startswith('0::'):
            p = (Path('/sys/fs/cgroup') / line[3:].lstrip('/')).resolve()
            require(Path('/sys/fs/cgroup') in p.parents and re.fullmatch(r'qwen4-bench-[0-9]+\.service', p.name),
                    'not in a benchmark launcher cgroup')
            return p
    raise ValueError('ABORT: unified cgroup unavailable')


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--cpu-only', action='store_true', required=True)
    p.add_argument('--binary', type=Path, required=True)
    p.add_argument('--binary-sha256', required=True)
    p.add_argument('--io-device', required=True, help='approved backing device major:minor')
    p.add_argument('--mode', choices=('ordinary', 'constrained'), required=True)
    p.add_argument('--audit', type=Path, required=True)
    p.add_argument('--state', type=Path, required=True)
    p.add_argument('--shards', type=Path, nargs=3, required=True)
    a = p.parse_args()
    validate_cgroup(current_cgroup(), a.io_device)
    scratch = Path(os.environ['TMPDIR'])
    validate_paths(a.binary, scratch, a.audit, a.state, a.shards, PROJECT_TMP)
    env = model_env(os.environ)
    cmd = [str(a.binary), '--cpu-only', '--confirm-isolated', '--mode', a.mode,
           str(a.audit), str(a.state), *(str(x) for x in a.shards)]
    # Execute the checked file descriptor, not a second lookup of its name.
    with os.fdopen(os.open(a.binary, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as binary:
        validate_binary(binary, a.binary_sha256)
        validate_service()
        print('guard: service inactive, port free, bounded cgroup; mode=' + a.mode, flush=True)
        os.execve(binary.fileno(), cmd, env)


if __name__ == '__main__':
    try:
        main()
    except (KeyError, OSError, ValueError, subprocess.TimeoutExpired) as ex:
        print(ex, file=sys.stderr)
        sys.exit(2)
