#!/usr/bin/env python3
"""Model-free checks: only synthetic files and mock process/service responses."""
import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('guard', Path(__file__).resolve().parents[1]/'scripts/verify-exact-guard.py')
g = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g)


def rejects(fn):
    try:
        fn()
    except (ValueError, OSError):
        return
    raise AssertionError('expected rejection')


def check_budget(p):
    defaults = {'memory.max': str(24 * 1024**3), 'memory.swap.max': '0',
                'io.max': '1:2 rbps=160000000 wbps=max riops=3000 wiops=max\n'}
    for key, value in defaults.items():
        (p/key).write_text(value)
    g.validate_cgroup(p, '1:2')
    rejects(lambda: g.validate_cgroup(p, '1:3'))
    for key, bad in [('memory.max', ['max', '0', str(24 * 1024**3+1)]), ('memory.swap.max', ['1']),
                     ('io.max', ['1:2 rbps=max riops=1', '1:2 rbps=1 riops=max', '1:2 rbps=1 riops=3001',
                                 '1:2 rbps=160000001 riops=1', '1:2 rbps=1 riops=1 riops=max',
                                 '1:2 rbps=1\n1:3 riops=1', '1:2 rbps=1 riops=1\n1:2 riops=max'])]:
        for value in bad:
            (p/key).write_text(value)
            rejects(lambda: g.validate_cgroup(p, '1:2'))
        (p/key).write_text(defaults[key])


def check_paths(p):
    binary = p/'build/verify_model_exact'
    binary.parent.mkdir()
    binary.write_bytes(b'\x7fELF')
    binary.chmod(0o755)
    digest = hashlib.sha256(binary.read_bytes()).hexdigest()
    with binary.open('rb') as f:
        g.validate_binary(f, digest)
        f.seek(0)
        rejects(lambda: g.validate_binary(f, '0'*64))
        binary.chmod(0o777)
        f.seek(0)
        rejects(lambda: g.validate_binary(f, digest))
        binary.chmod(0o755)
    shards = [p/f'shard{i}' for i in range(3)]
    for shard in shards:
        shard.write_bytes(b'fake')
    scratch = p/'runs/private'
    scratch.mkdir(mode=0o700, parents=True)
    a, b = scratch/'a', scratch/'b'

    def check(audit=a, state=b, inputs=shards):
        g.validate_paths(binary, scratch, audit, state, inputs, p)

    with patch.object(g.shutil, 'disk_usage', return_value=SimpleNamespace(free=512*1024**2)):
        check()
        # Exercise the entire launch decision, but never run the stand-in ELF
        # or query the host's service manager, process table, or cgroup.
        argv = ['guard', '--cpu-only', '--binary', str(binary), '--binary-sha256', digest,
                '--io-device', '1:2', '--mode', 'ordinary', '--audit', str(a), '--state', str(b),
                '--shards', *map(str, shards)]
        def mock_exec(fd, cmd, env):
            assert os.fstat(fd).st_ino == binary.stat().st_ino
            assert cmd == [str(binary), '--cpu-only', '--confirm-isolated', '--mode', 'ordinary',
                           str(a), str(b), *map(str, shards)]
            assert env['QWEN4_EXACT_VERIFY_GUARDED'] == '1'
        with patch.object(g, 'PROJECT_TMP', p), patch.object(g, 'current_cgroup', return_value=p), \
             patch.object(g, 'validate_service') as service, patch.object(sys, 'argv', argv), \
             patch.dict(os.environ, TMPDIR=str(scratch)), patch.object(g.os, 'execve', side_effect=mock_exec) as launch:
            service.side_effect = ValueError('not idle')
            rejects(g.main)
            launch.assert_not_called()
            service.side_effect = None
            with patch('builtins.print'):
                g.main()
            launch.assert_called_once()
        scratch.chmod(0o755)
        rejects(check)
        scratch.chmod(0o700)
        rejects(lambda: check(a, a))
        rejects(lambda: check(p/'outside'))
        a.symlink_to(scratch/'new')
        rejects(check)
        a.unlink()
        a.write_text('exists')
        rejects(check)
        a.unlink()
        alias = p/'alias'
        alias.symlink_to(scratch)
        rejects(lambda: check(alias/'a'))
        rejects(lambda: check(inputs=[shards[0]]*3))
        os.link(shards[0], p/'link')
        rejects(lambda: check(inputs=[shards[0], shards[1], p/'link']))
        target = p/'other'
        binary.rename(target)
        binary.symlink_to(target)
        rejects(check)


def runner(status=3, processes='123 bash\n456 user process\n', pid=0, listener='', ss_rc=0, loaded='loaded'):
    def run(cmd, **kw):
        if cmd[0] == 'systemctl' and 'show' in cmd:
            return SimpleNamespace(returncode=0, stdout=f'LoadState={loaded}\nActiveState=inactive\nMainPID={pid}\n')
        if cmd[0] == 'ss':
            return SimpleNamespace(returncode=ss_rc, stdout=listener)
        return SimpleNamespace(returncode=status if cmd[0] == 'systemctl' else 0, stdout=processes)
    return run


def check_denial(p, binary, npu):
    # Even a regression in the binary's early guard sees only a private
    # scratch directory and nonexistent synthetic inputs, never the checkout.
    cmd = [binary, '--cpu-only', '--confirm-isolated', '--mode', 'ordinary', 'a', 'b', 'c', 'd', 'e']
    for flag in (('', '1') if npu != 'none' else ('', '0')):
        result = subprocess.run(cmd, cwd=p, env=dict(os.environ, QWEN4_EXACT_VERIFY_GUARDED=flag),
                                capture_output=True, text=True, timeout=10)
        reason = 'requires an approved isolated' if npu == 'none' else 'requires a no-GPU/no-NPU binary'
        assert result.returncode == 2 and reason in result.stderr and not list(p.iterdir()), result


def main():
    with tempfile.TemporaryDirectory(prefix='exact-guard-', dir=os.environ['TMPDIR']) as tmp:
        if len(sys.argv) > 1:
            check_denial(Path(tmp), *sys.argv[1:])
        check_budget(Path(tmp))
        check_paths(Path(tmp))
    env = g.model_env({'QWEN4_TRACE': '1', 'QWEN4_SPEC_ECON': '1', 'QWEN4_VERIFY_EXPERT_REUSE': '1',
                       'LD_PRELOAD': 'bad', 'LD_LIBRARY_PATH': 'bad', 'QWEN4_CACHE_MB': '64',
                       'QWEN4_TRUNK_Q2H': '1', 'QWEN4_CPUSET': '0,2'})
    assert env['QWEN4_CPUSET'] == '0,2' and env['QWEN4_NO_NPU'] == '1'
    assert env['QWEN4_EXACT_VERIFY_GUARDED'] == '1' and env['QWEN4_CTX_SIZE'] == '1024'
    assert not any(k in env for k in ('QWEN4_TRACE', 'QWEN4_SPEC_ECON', 'QWEN4_VERIFY_EXPERT_REUSE',
                                      'LD_PRELOAD', 'LD_LIBRARY_PATH', 'QWEN4_CACHE_MB', 'QWEN4_TRUNK_Q2H'))
    g.validate_service(runner())
    for run in [runner(0), runner(4), runner(processes=''), runner(processes='123 engine_server\n'),
                runner(processes='123 verify_model_ex\n'), runner(processes='123 verify_model_exact\n'),
                runner(pid=55), runner(loaded='not-found'), runner(listener='LISTEN'), runner(ss_rc=1)]:
        rejects(lambda: g.validate_service(run))
    print('PASS guard: matching capped device, private evidence, pinned binary, inactive unit and free port (mocks)')


if __name__ == '__main__':
    main()
