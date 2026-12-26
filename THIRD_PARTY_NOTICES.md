# Third-party attribution and distribution scope

Original engine code and documentation are Copyright (c) 2026 Rui Carmo,
licensed under [MIT](LICENSE). Third-party material retains its own copyrights
and license terms. The root MIT license does **not** relicense the entire
contents of `webui/` or the pinned NPU binaries.

## Engine sources

- **llama.cpp / ggml**, The ggml authors:
  <https://github.com/ggml-org/llama.cpp>, MIT. The engine reuses/adapts
  quantization and Q4_K packing patterns, model graph conventions, and
  speculative/n-gram decoding patterns. See `src/quant*`, `src/layers*`,
  `src/engine*`, and `src/speculative*`; the reuse record is in `plan.md`.
  Full notice: [`licenses/llama.cpp-MIT.txt`](licenses/llama.cpp-MIT.txt).
- **tinygrad**, the tiny corp: <https://github.com/tinygrad/tinygrad>, MIT.
  Driver ioctl/launch and TCB construction patterns were adapted from the
  staged Zhouyi support at revision `35d7790`, principally in `src/cix/zhouyi*`
  and `tools/m2_replay.c`. Full notice:
  [`licenses/tinygrad-MIT.txt`](licenses/tinygrad-MIT.txt).
- **stb_image**, Sean Barrett and contributors:
  <https://github.com/nothings/stb>, dual-licensed MIT or Unlicense (public
  domain). Vendored at `src/stb_image.h` (as shipped in `llama.cpp/vendor/stb`)
  for standalone image decoding in `src/vision.c`.
- **Arm China Zhouyi driver UAPI**: `src/cix/zhouyi.h` includes the externally
  installed `armchina_aipu.h` from the target's DKMS driver when available.
  That header and the driver are not vendored here and are not relicensed by
  this project. Live Zhouyi support requires the driver development headers;
  the fallback declarations in `src/cix/zhouyi.h` are for offline tests.

These are source/pattern attributions, not claims that either upstream project
endorses this engine. No upstream runtime library is linked merely by virtue
of these adaptations.

## Vendored Web UI

The Llama Chat application is MIT-licensed by ggml, but its compiled
third-party dependencies, fonts, and artwork have additional licenses:

- [`webui/LICENSE`](webui/LICENSE): upstream application MIT notice.
- [`webui/THIRD_PARTY_NOTICES.txt`](webui/THIRD_PARTY_NOTICES.txt): full
  upstream/dependency license texts and copyright notices, including the
  vendored Nerdamer, BigInteger, and decimal.js sources, PDF.js (Apache-2.0),
  and other MIT/BSD/ISC components.
- [`webui/third-party-inventory.json`](webui/third-party-inventory.json):
  package versions, registry integrity values, notice sources, and SHA-256
  checksums. The dependency list is a conservative browser runtime closure,
  not a claim that every listed package survives bundle tree-shaking.
- **Llama artwork** from `@ggml-org/llama-brand` 0.1.0 is under
  **CC-BY-NC-4.0**, not MIT. This includes the upstream logos/favicons,
  derived app/PWA icons and splash images, and artwork embedded in bundles.
  Source: <https://www.npmjs.com/package/@ggml-org/llama-brand/v/0.1.0>.
  Attribution: ggml / the Llama brand contributors. Upstream artwork is
  preserved as vendored; generated PNG/ICO/splash and gzip forms are retained.
  Brand CSS is MIT; **Llama Sans and Llama Mono** are **OFL-1.1**, with the
  upstream Geist Project Authors copyright. The separate license texts and
  upstream `BRAND-USAGE.md` permission are preserved in
  `webui/THIRD_PARTY_NOTICES.txt`.

**Brand permission:** notwithstanding the NonCommercial term, ggml-org
expressly permits commercial redistribution of these marks in software,
packages, and operating systems **for identifying or referring to Llama.app
and Llama.cpp**, including specified technical adaptations. This does not
permit unrelated rebranding, merchandise, or implied endorsement. Retain the
upstream permission and attribution; the source is
<https://www.npmjs.com/package/@ggml-org/llama-brand/v/0.1.0>. The vendored UI
continues to identify the upstream Llama Chat application.

**Do not describe the complete Web UI distribution as MIT-only or as
unrestricted for commercial use.** Uses outside the brand permission require
separate permission or replacement of the affected artwork. The owner's NPU
binary shipping exception does not waive these conditions. Provider icons in
`webui/recommended-mcp/` remain their respective owners' marks; no broader
trademark rights or endorsement are granted by the engine's MIT license.

Use Bun to verify or refresh notices as described in
[`webui/PROVENANCE.md`](webui/PROVENANCE.md). Preserve these files alongside
redistributed copies of the UI.

## Pinned NPU binary shipping exception

See [`assets/SHIPPING_EXCEPTION.md`](assets/SHIPPING_EXCEPTION.md). The six
explicitly listed `.bin` files are retained for shipping at the owner's
instruction. This is a project release-policy exception, **not** an MIT
relicensing or a representation that third-party redistribution rights have
been established.

## External models and system libraries

Model weights, tokenizer data read from external GGUF files, the optional MTP
checkpoint, system libraries (including libgomp), firmware, and the NPU driver
are not distributed in this source tree. They retain their respective terms.
A binary release that bundles any of them needs its own applicable notices
and compliance review.
