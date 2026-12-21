# Vendored Llama Chat Web UI

- Source: <https://github.com/ggml-org/llama.cpp/tree/1cca1774b2a06c2698de560b1d1a9824d02f2e6b/ui/apps/chat> (build `13144`)
- Local capture checkout: `/home/me/llama-cpp/ui/apps/chat`
- `index.html` SHA-256: `f0b241870084a75749258313898f847b7d48e439ec09b61d7f94822bceeee41f`
- `build.json` SHA-256: `d241c307c10b742605ed4f7e9e0cb3b1a133b74e41a951c8fde4586e138a94f4`
- Pre-compressed `.gz` assets under `_gzip/`: `214` files (saves `5141770` bytes on transfer)

## Licenses and attribution

Upstream application copyright (c) ggml, MIT: [`LICENSE`](LICENSE).
Compiled dependencies and vendored math libraries retain the notices in
[`THIRD_PARTY_NOTICES.txt`](THIRD_PARTY_NOTICES.txt). Llama brand artwork is
CC-BY-NC-4.0, brand CSS is MIT, and Llama Sans/Mono are OFL-1.1 (Geist Project
Authors). The retained artwork includes generated icons and splash images.
Upstream `BRAND-USAGE.md`, reproduced in the notices, expressly permits
commercial redistribution and nominative use of the marks for identifying or
referring to Llama.app/llama.cpp. It does not permit unrelated rebranding,
merchandise, or implied endorsement. See the repository's
[`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md) for scope and exceptions.
The UI assets themselves have not been rebuilt or edited in this notice pass.

## Bun notice workflow

No Node/npm installation, dependency lifecycle scripts, or runtime JavaScript
service is required. The C server continues to serve the prebuilt UI.

```bash
# Offline integrity check of all recorded UI assets and notices:
bun tools/webui_notices.ts --check

# Refresh from the pinned upstream commit (network access for package notices):
# First source the project's environment to set PROJECT_TMP_ROOT.
bun tools/webui_notices.ts /path/to/llama.cpp
```

The Bun tool reads the pinned commit's lockfile and local-library/vendor
licenses, downloads registry archives into `$PROJECT_TMP_ROOT`, verifies
registry integrity, and extracts license/notice texts without installing or
executing packages. It collects a conservative browser runtime dependency
closure (some entries may be tree-shaken out), plus vendored math notices.
Where an archive omits a license file it records the upstream notice URL;
for MIT packages without one, it preserves the author/README and explicitly
labels the registry declaration and reproduced standard MIT terms.

[`third-party-inventory.json`](third-party-inventory.json) records the package
versions and archive integrity values, notice sources, and SHA-256 checksums
of the distributed files. Refreshing records new checksums, so review asset
differences independently; `--check` does not prove a future asset update has
no new dependencies. Review package/license changes before release.
