#!/usr/bin/env python3
"""Convert m2_dump's manifest.json to the flat binary manifest read by m2_replay.

Validates duplicate buffer roles, group_widths == dep count, sum(group_widths) == ntasks,
and valid task buffer references before writing `manifest.bin`.
"""
import json, struct, sys
from pathlib import Path

src = Path(sys.argv[1])
m = json.loads((src / 'manifest.json').read_text())

role_index = {}
for i, b in enumerate(m['buffers']):
    role = b['role']
    if role in role_index:
        raise ValueError(f"duplicate buffer role '{role}' in manifest.json")
    if b['nbytes'] <= 0 or b['map_bytes'] < b['nbytes']:
        raise ValueError(f"invalid sizes on buffer '{role}'")
    role_index[role] = i

for req in ('a', 'b', 'c', 'desc', 'text', 'cnst', 'tcbs'):
    if req not in role_index:
        raise ValueError(f"missing required buffer role '{req}'")

if len(m['dep']) != len(m['group_widths']) or len(m['group_widths']) == 0:
    raise ValueError("mismatched or empty dep / group_widths")
if sum(m['group_widths']) != len(m['tasks']):
    raise ValueError(f"sum(group_widths)={sum(m['group_widths'])} != ntasks={len(m['tasks'])}")

out = bytearray(b'ZMR1')
out += struct.pack('<IIQIIIIIIIII', m['isa_version'], m['grid_id'], m['asid0'],
                   len(m['tasks']), len(m['buffers']), m['blob']['text_len'],
                   m['blob']['rodata_len'], len(m['dep']), len(m['group_widths']),
                   m['ns'], m['heads'], m['ng'])
out += struct.pack(f'<{len(m["dep"])}I', *m['dep'])
out += struct.pack(f'<{len(m["group_widths"])}I', *m['group_widths'])
for b in m['buffers']:
    role = b['role'].encode()
    name = b['file'].encode()
    out += struct.pack('<I', len(role)) + role
    out += struct.pack('<QQQQ', b['pa'], b['dev_addr'], b['nbytes'], b['map_bytes'])
    out += struct.pack('<I', len(name)) + name

for t in m['tasks']:
    s_role, p_role, d_role = f"stack{t['stack']}", f"param{t['param']}", f"priv{t['priv']}"
    if s_role not in role_index or p_role not in role_index or d_role not in role_index:
        raise ValueError(f"missing task trio buffer: {s_role}/{p_role}/{d_role}")
    out += struct.pack('<III', role_index[s_role], role_index[p_role], role_index[d_role])

dst = src / 'manifest.bin'
dst.write_bytes(bytes(out))
print(f"wrote {dst} ({len(out)} bytes), buffers={len(m['buffers'])}, tasks={len(m['tasks'])}")
