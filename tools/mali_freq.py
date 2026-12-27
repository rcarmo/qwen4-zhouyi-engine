#!/usr/bin/env python3
"""Read-only CIX GPU devfreq sampling around one command. No governor changes."""
import collections
import os
from pathlib import Path
import re
import subprocess
import sys
import time


def residency(root):
    values = {}
    for line in (root / 'trans_stat').read_text().splitlines():
        match = re.match(r'\s*\*?\s*(\d+):\s+.*\s+(\d+)$', line)
        if match:
            values[int(match[1]) // 1000000] = int(match[2])
    return values


def main():
    if len(sys.argv) < 2:
        sys.exit('usage: mali_freq.py COMMAND [ARG ...]')
    root = Path(os.environ.get('MALI_DEVFREQ', '/sys/class/devfreq/CIXH5000:00'))
    governor = (root / 'governor').read_text().strip()
    before = residency(root)
    samples = collections.Counter()
    suspended = 0
    power = root / 'device/power'
    active_start = int((power / 'runtime_active_time').read_text())
    start = time.monotonic()
    with subprocess.Popen(sys.argv[1:]) as child:
        while child.poll() is None:
            # A suspended GPU can still report the last clock setting.
            if (power / 'runtime_status').read_text().strip() == 'active':
                samples[int((root / 'cur_freq').read_text()) // 1000000] += 1
            else:
                suspended += 1
            time.sleep(0.01)
    elapsed = time.monotonic() - start
    after = residency(root)
    active = int((power / 'runtime_active_time').read_text()) - active_start
    print(f'devfreq governor={governor} wall_s={elapsed:.3f} active_ms={active} '
          f'inactive_samples={suspended} exit={child.returncode}', file=sys.stderr)
    for mhz in sorted(set(samples) | set(before)):
        delta = after[mhz] - before[mhz] if mhz in before and mhz in after else None
        print(f'MHz={mhz} samples={samples[mhz]} residency_ms={delta}', file=sys.stderr)
    return child.returncode


if __name__ == '__main__':
    sys.exit(main())
