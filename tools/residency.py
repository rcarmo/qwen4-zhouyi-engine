#!/usr/bin/env python3
"""Offline hypothetical CIX resident-bundle sweep; see tools/residency.md."""
import argparse
import hashlib
import json
import sys

LAYERS, EXPERTS, TOP_K = 40, 256, 8
STRIDE = 1744896
CAPACITIES = (18, 64, 112, 160)


def read_events(raw):
    records = []
    for line_no, line in enumerate(raw.splitlines(), 1):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
            if not isinstance(event, dict):
                raise ValueError('event must be an object')
            if event.get('event') == 'reset':
                if set(event) != {'event'}:
                    raise ValueError('reset takes no other fields')
            elif event.get('event') == 'route':
                if set(event) != {'event', 'layer', 'rows', 'counts'}:
                    raise ValueError('route requires exactly event, layer, rows, counts')
                layer, rows, counts = event['layer'], event['rows'], event['counts']
                if type(layer) is not int or not 0 <= layer < LAYERS:
                    raise ValueError('layer must be an integer 0..39')
                if type(rows) is not int or rows < 1:
                    raise ValueError('rows must be a positive integer')
                if not isinstance(counts, list) or len(counts) != EXPERTS:
                    raise ValueError('counts must have exactly 256 entries')
                if any(type(n) is not int or n < 0 or n > rows for n in counts):
                    raise ValueError('counts must be integers in 0..rows')
                if sum(counts) != rows * TOP_K:
                    raise ValueError('counts must sum to rows * 8')
            else:
                raise ValueError('unknown event')
            records.append(event)
        except (ValueError, json.JSONDecodeError) as exc:
            raise ValueError(f'line {line_no}: {exc}') from exc
    if not records or records[0]['event'] != 'reset':
        raise ValueError('first event must be reset')
    if not any(e['event'] == 'route' for e in records):
        raise ValueError('no route events')
    return records


def simulate(records, capacity, min_rows=12, max_tiles=192):
    # Models allocation success, fixed cap, no eviction, and one arena/context.
    # Probe hit means present *before* this expert's candidate lookup.
    def blank():
        return dict(calls=0, all_assignments=0, probes=0, probe_hits=0,
                    probe_hit_rows=0, probe_rows=0, admissions=0,
                    denied=0, selected_rows=0, selected_tiles=0,
                    under_four_tile_calls=0)
    totals = blank()
    layers = [blank() for _ in range(LAYERS)]
    resident = [set() for _ in range(LAYERS)]
    resets = 0
    for event in records:
        if event['event'] == 'reset':
            resident = [set() for _ in range(LAYERS)]
            resets += 1
            continue
        layer, rows, counts = event['layer'], event['rows'], event['counts']
        stats = layers[layer]
        def add(key, value):
            stats[key] += value
            totals[key] += value
        add('calls', 1)
        add('all_assignments', rows * TOP_K)
        if rows < 16 or max_tiles < 4:
            continue
        candidates = sorted((eid for eid, count in enumerate(counts) if count >= min_rows),
                            key=lambda eid: (-counts[eid], eid))
        tiles = 0
        for eid in candidates:
            if tiles >= max_tiles:
                break
            count = counts[eid]
            add('probes', 1)
            add('probe_rows', count)
            if eid in resident[layer]:
                add('probe_hits', 1)
                add('probe_hit_rows', count)
            elif rows >= 64 and len(resident[layer]) < capacity:
                resident[layer].add(eid)
                add('admissions', 1)
            else:
                add('denied', 1)
                continue
            remaining = count
            while remaining >= min_rows and tiles < max_tiles:
                take = min(remaining, 24)
                remaining -= take
                tiles += 1
                add('selected_rows', take)
                add('selected_tiles', 1)
        if 0 < tiles < 4:
            add('under_four_tile_calls', 1)
    def ratios(stats):
        stats['probe_hit_rate'] = stats['probe_hits'] / stats['probes'] if stats['probes'] else None
        stats['probe_row_hit_rate'] = stats['probe_hit_rows'] / stats['probe_rows'] if stats['probe_rows'] else None
        stats['selected_assignment_fraction'] = stats['selected_rows'] / stats['all_assignments'] if stats['all_assignments'] else None
        return stats
    return {'capacity_per_layer': capacity, 'reserved_bytes': LAYERS * capacity * STRIDE,
            'increment_bytes_vs_18': LAYERS * (capacity - 18) * STRIDE,
            'resets': resets, 'totals': ratios(totals),
            'layers': [dict(layer=i, **ratios(s)) for i, s in enumerate(layers)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', help='normalized JSONL trace (NOT QWEN4_TRACE), or - for stdin')
    parser.add_argument('--min-rows', type=int, default=12, choices=range(4, 25))
    parser.add_argument('--max-tiles', type=int, default=192, choices=range(0, 1025))
    args = parser.parse_args()
    try:
        if args.trace == '-':
            raw = sys.stdin.buffer.read()
        else:
            with open(args.trace, 'rb') as f:
                raw = f.read()
        records = read_events(raw)
        result = {'schema': 'residency-analysis-v1', 'trace_sha256': hashlib.sha256(raw).hexdigest(),
                  'parameters': {'min_rows': args.min_rows, 'max_tiles': args.max_tiles},
                  'warning': 'Hypothetical selection, not measured NPU hits or throughput; see tools/residency.md',
                  'capacities': [simulate(records, c, args.min_rows, args.max_tiles) for c in CAPACITIES]}
        json.dump(result, sys.stdout, indent=2, allow_nan=False)
        print()
    except (OSError, ValueError, UnicodeError) as exc:
        print(f'residency: {exc}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
