#!/usr/bin/env python3
import json
import subprocess
import sys
import unittest
import residency


def route(layer, rows, counts):
    return {'event': 'route', 'layer': layer, 'rows': rows, 'counts': counts}


def parse(events):
    return residency.read_events(('\n'.join(json.dumps(e) for e in events)).encode())


class ResidencyTest(unittest.TestCase):
    def test_capacity_and_reuse(self):
        # 32 equally frequent experts; equal-count order is expert ID.
        events = parse([{'event': 'reset'}, route(0, 64, [16] * 32 + [0] * 224),
                        route(0, 64, [16] * 32 + [0] * 224)])
        a = residency.simulate(events, 18)['totals']
        b = residency.simulate(events, 64)['totals']
        self.assertEqual((a['probes'], a['probe_hits'], a['admissions'], a['denied']), (64, 18, 18, 28))
        self.assertEqual((b['probes'], b['probe_hits'], b['admissions'], b['denied']), (64, 32, 32, 0))
        self.assertEqual((a['selected_rows'], b['selected_rows']), (576, 1024))
        self.assertEqual(residency.simulate(events, 18)['reserved_bytes'], 1256325120)

    def test_cold_eligibility_reset_and_layer_isolation(self):
        counts64 = [64] * 8 + [0] * 248
        counts32 = [32] * 8 + [0] * 248
        events = parse([{'event': 'reset'}, route(0, 32, counts32), route(0, 64, counts64),
                        route(1, 32, counts32), route(0, 32, counts32), {'event': 'reset'},
                        route(0, 32, counts32)])
        x = residency.simulate(events, 18)
        self.assertEqual(x['resets'], 2)
        self.assertEqual((x['totals']['admissions'], x['totals']['probe_hits'], x['totals']['denied']), (8, 8, 24))
        self.assertEqual(x['layers'][1]['probe_hits'], 0)

    def test_tile_cap_and_short_pass(self):
        events = parse([{'event': 'reset'}, route(0, 8, [8] * 8 + [0] * 248),
                        route(0, 64, [64] * 8 + [0] * 248)])
        a = residency.simulate(events, 18, max_tiles=4)['totals']
        self.assertEqual((a['probes'], a['admissions'], a['selected_tiles'], a['selected_rows']), (2, 2, 4, 88))
        self.assertEqual(residency.simulate(events, 18, max_tiles=0)['totals']['probes'], 0)

    def test_cli_and_bad_json(self):
        payload = "\n".join(json.dumps(e) for e in [
            {"event": "reset"}, route(0, 64, [64] * 8 + [0] * 248)])
        script = residency.__file__
        ok = subprocess.run([sys.executable, script, "-"], input=payload, text=True, capture_output=True)
        self.assertEqual(ok.returncode, 0, ok.stderr)
        report = json.loads(ok.stdout)
        self.assertEqual([r["capacity_per_layer"] for r in report["capacities"]], [18, 64, 112, 160])
        bad = subprocess.run([sys.executable, script, "-"], input="{", text=True, capture_output=True)
        self.assertEqual(bad.returncode, 2)
        self.assertFalse(bad.stdout)

    def test_invalid_inputs(self):
        for events in ([], [route(0, 64, [64] * 8 + [0] * 248)],
                       [{'event': 'reset'}, route(40, 64, [64] * 8 + [0] * 248)],
                       [{'event': 'reset'}, route(0, 64, [65] * 8 + [0] * 248)],
                       [{'event': 'reset'}, route(0, 64, [0] * 256)],
                       [{'event': 'reset'}, route(0, True, [0] * 256)]):
            with self.subTest(events=events), self.assertRaises(ValueError):
                parse(events)


if __name__ == '__main__':
    unittest.main()
