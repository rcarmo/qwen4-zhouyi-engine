# Pinned NPU binaries: owner-approved shipping exception

The project owner explicitly instructed that the following existing binary
reference assets be treated as a shipping exception during GitHub release
preparation:

| Directory | Files |
| --- | --- |
| `assets/q4m_24x512x2048/` | `blob.bin`, `desc.bin`, `tcbs_reference.bin` |
| `assets/gemm_f16_24x2048x512/` | `blob.bin`, `desc.bin`, `tcbs_reference.bin` |

Scope is limited to these six files, identified by each directory's existing
`SHA256SUMS`. No new binaries, vendor compiler libraries, firmware, models,
or system/driver components are authorized by this exception.

## Provenance and license scope

These are pinned Zhouyi v3 kernel text, DMA descriptor, and TCB reference
captures from the staged tinygrad `35d7790` Zhouyi workflow. See `plan.md`
(Pinned Provenance) and `ARCHITECTURE.md`; their presence is also used for
byte-exact offline regression checks of the standalone C emitter.

They are **excluded from the root MIT license grant**. The project does not
supply a separate upstream redistribution license for these captures, and
does not claim that tinygrad's MIT license automatically covers generated
vendor-toolchain output. Inclusion is an explicit owner-approved exception
to the project's normal license-clearance policy, not proof of permission
from any third-party rights holder. Downstream redistribution/use remains
subject to any applicable rights and terms.

Keep the original checksums, this notice, and provenance with the assets.
Revisit clearance before adding or replacing assets. This exception does not
cover Web UI artwork, fonts, or dependencies.
