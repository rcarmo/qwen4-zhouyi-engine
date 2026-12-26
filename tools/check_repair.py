"""Offline range, cache and publication fixtures. No network or model files."""
import importlib.util
import io
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('repair', Path(__file__).resolve().parents[1] / 'scripts/repair-q2k-weights.py')
repair = importlib.util.module_from_spec(spec)
spec.loader.exec_module(repair)


class RepairTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=os.environ['QWEN4_RUN_DIR'])
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_ranges(self):
        for status, span, data in [(200, '', b'abc'), (206, 'bytes 1-3/7', b'abc'),
                                   (206, 'bytes 2-4/4', b'abc'), (206, 'bytes 2-4/7', b'ab'),
                                   (206, 'bytes 2-4/7', b'abcd'), (206, 'bytes 2-4/7', b'abc')]:
            resp = io.BytesIO(data)
            resp.status, resp.headers = status, {'Content-Range': span}
            with patch('urllib.request.urlopen', return_value=resp):
                args = ('https://example.invalid/x', 2, 3, 1)
                if span == 'bytes 2-4/7' and data == b'abc':
                    self.assertEqual(repair.fetch_range(*args), data)
                else:
                    with self.assertRaises(IOError):
                        repair.fetch_range(*args)

    def test_cache(self):
        dst = self.root / 'x.q4k'
        part = dst.with_suffix('.part')
        for prior, offset in [(b'ab', 12), (b'oversized', 10)]:
            part.write_bytes(prior)
            with patch.object(repair, 'fetch_range', return_value=b'abcd'[offset-10:]) as fetch:
                repair.download_tensor_cached('test', 10, 4, dst)
                fetch.assert_called_once_with('test', offset, 14-offset)
            self.assertEqual(dst.read_bytes(), b'abcd')
            dst.unlink()
        part.symlink_to(dst)
        with self.assertRaises(ValueError):
            repair.download_tensor_cached('test', 10, 4, dst)

    def test_tensor_span(self):
        hdr = struct.pack('<4sIQQQ1sIQIQ', b'GGUF', 3, 1, 0, 1, b'x', 1, 256, 10, 0)
        shard = self.root / 'fixture.gguf'
        shard.write_bytes(hdr.ljust(64, b'\0') + bytes(83))
        with self.assertRaises(ValueError):
            repair.read_local_gguf_header(shard)
        with self.assertRaises(ValueError):
            repair.tensor_nbytes([257], 10)

    def test_publication(self):
        src, dst = self.root / 'src', self.root / 'out'
        src.mkdir()
        dst.mkdir()
        for i in range(1, 4):
            (src / f'Qwen4-35B-A3B-Q2_K-0000{i}-of-00003.gguf').write_bytes(b'source')
        original = next(src.iterdir())
        out = dst / 'SHA256SUMS'
        out.symlink_to(original)
        argv = ['repair', '--src-dir', str(src), '--dst-dir', str(dst), '--cache-dir', str(self.root / 'cache')]

        def write(args, *_):
            (args.dst_dir / out.name).write_bytes(b'new')

        def fail(*args):
            write(*args)
            raise IOError('interrupted')

        with patch.object(sys, 'argv', argv), patch.object(repair, 'build', fail), self.assertRaises(IOError):
            repair.main()
        self.assertTrue(out.is_symlink())
        with patch.object(sys, 'argv', argv), patch.object(repair, 'build', write):
            repair.main()
        self.assertEqual(out.read_bytes(), b'new')
        self.assertEqual(original.read_bytes(), b'source')


if __name__ == '__main__':
    unittest.main()
