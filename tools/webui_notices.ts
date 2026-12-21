#!/usr/bin/env bun
/** Refresh notices with Bun; no npm install, lifecycle scripts, or UI rebuild.
 * bun tools/webui_notices.ts /path/to/llama.cpp
 * bun tools/webui_notices.ts --check  (offline)
 */
import { resolve } from "node:path";
import { mkdir } from "node:fs/promises";

const root = resolve(import.meta.dir, "..");
const out = resolve(root, "webui");
const revision = "1cca1774b2a06c2698de560b1d1a9824d02f2e6b";
const hash = (data: string | Uint8Array) => new Bun.CryptoHasher("sha256").update(data).digest("hex");
const run = async (args: string[]) => {
  const p = Bun.spawn(args, { stdout: "pipe", stderr: "pipe" });
  const [text, error, status] = await Promise.all([new Response(p.stdout).text(), new Response(p.stderr).text(), p.exited]);
  if (status) throw new Error(`${args[0]} failed: ${error}`);
  return text;
};
if (Bun.argv[2] === "--check") {
  const inventory = await Bun.file(`${out}/third-party-inventory.json`).json();
  if (inventory.revision !== revision) throw new Error("Unexpected UI revision");
  for (const [file, expected] of Object.entries(inventory.files)) {
    if (hash(new Uint8Array(await Bun.file(resolve(out, file)).arrayBuffer())) !== expected)
      throw new Error(`Notice/asset checksum mismatch: ${file}`);
  }
  console.log(`PASS: ${inventory.packages.length} dependency records; ${Object.keys(inventory.files).length} notice/asset checksums`);
  process.exit(0);
}
const upstream = Bun.argv[2];
if (!upstream) throw new Error("Usage: bun tools/webui_notices.ts <llama.cpp checkout> | --check");
const scratchRoot = process.env.PROJECT_TMP_ROOT;
if (!scratchRoot) throw new Error("Source tools/local/env.sh first (PROJECT_TMP_ROOT required)");
const scratch = resolve(scratchRoot, "zhouyi-webui-notices");
await mkdir(scratch, { recursive: true });
const source = (path: string) => run(["git", "-C", upstream, "show", `${revision}:${path}`]);
const lock = JSON.parse(await source("ui/apps/chat/package-lock.json"));
const packages = lock.packages;
// Conservative browser runtime closure; excludes optional native/server modules
// and unrelated build/test tools. This is not an exact bundle module map.
const roots = ["@codemirror/commands", "@codemirror/lang-markdown", "@codemirror/language", "@codemirror/state", "@codemirror/view", "@ggml-org/llama-brand", "@internationalized/date", "@lezer/highlight", "@lucide/svelte", "@modelcontextprotocol/sdk", "@sveltejs/kit", "bits-ui", "clsx", "dexie", "dompurify", "fflate", "highlight.js", "katex", "lowlight", "mode-watcher", "pele", "pdfjs-dist", "rehype-highlight", "rehype-katex", "rehype-stringify", "remark", "remark-breaks", "remark-gfm", "remark-html", "remark-math", "remark-rehype", "svelte", "svelte-sonner", "tailwind-merge", "tailwind-variants", "unified", "unist-util-visit", "unist-util-visit-parents", "vaul-svelte"];
const selected = new Set<string>();
function locate(name: string, parent = ""): string | undefined {
  let prefix = parent;
  while (prefix) {
    const key = `${prefix}/node_modules/${name}`;
    if (packages[key]) return key;
    prefix = prefix.includes("/node_modules/") ? prefix.slice(0, prefix.lastIndexOf("/node_modules/")) : "";
  }
  const key = `node_modules/${name}`;
  return packages[key] ? key : undefined;
}
function visit(key: string) {
  if (selected.has(key)) return;
  selected.add(key);
  const entry = packages[key];
  for (const dep of Object.keys(entry.dependencies ?? {}).filter(dep => !entry.optionalDependencies?.[dep])) {
    const found = locate(dep, key);
    if (found) visit(found);
    else if (!entry.optionalDependencies?.[dep]) throw new Error(`Unresolved dependency ${key}: ${dep}`);
  }
}
for (const name of roots) {
  const found = locate(name);
  if (found) visit(found);
  else console.log(`Not present in pinned lockfile: ${name}`);
}
// Local UI packages may declare additional runtime dependencies.
const localFiles = ["ui/apps/chat/LICENSE", "ui/lib/ui/LICENSE", "ui/lib/harness/LICENSE", "ui/lib/huggingface/LICENSE", "ui/lib/voice/LICENSE"];
const localNotices: string[] = [];
for (const path of localFiles) {
  localNotices.push(`===== ${path} (${revision}) =====\n${await source(path)}`);
  const manifest = JSON.parse(await source(path.replace(/LICENSE$/, "package.json")));
  for (const name of Object.keys(manifest.dependencies ?? {})) {
    const found = locate(name);
    if (found) visit(found);
  }
}
for (const path of ["ui/apps/chat/src/lib/vendors/big-integer/LICENSE", "ui/apps/chat/src/lib/vendors/decimal.js/LICENCE.md", "ui/apps/chat/src/lib/vendors/nerdamer-prime/LICENSE"])
  localNotices.push(`===== ${path} (${revision}) =====\n${await source(path)}`);
const keys = [...selected].sort();
const results = new Map<string, { record: any; text: string }>();
let cursor = 0;
await Promise.all(Array.from({ length: 6 }, async () => {
  while (cursor < keys.length) {
    const key = keys[cursor++];
    const p = packages[key];
    const name = key.slice(key.lastIndexOf("node_modules/") + 13);
    if (!p.resolved?.startsWith("https://registry.npmjs.org/")) throw new Error(`Unexpected registry: ${key}`);
    const cache = resolve(scratch, `${hash(p.resolved)}.tgz`);
    if (!(await Bun.file(cache).exists())) {
      const response = await fetch(p.resolved, { signal: AbortSignal.timeout(60000) });
      if (!response.ok) throw new Error(`Download ${name}: ${response.status}`);
      await Bun.write(cache, response);
    }
    const bytes = new Uint8Array(await Bun.file(cache).arrayBuffer());
    const [algorithm, expected] = (p.integrity ?? "").split("-");
    if (!["sha512", "sha1"].includes(algorithm) || new Bun.CryptoHasher(algorithm as "sha512").update(bytes).digest("base64") !== expected)
      throw new Error(`Registry integrity mismatch: ${name}`);
    const members = (await run(["tar", "-tzf", cache])).trim().split("\n");
    const docs = members.filter(f => /\/(?:licen[cs]e[^/]*|copying[^/]*|notice[^/]*|ofl\.txt|BRAND-USAGE\.md)$/i.test(f) && !f.endsWith("/"));
    const texts: string[] = [];
    if (!docs.length) {
      // Some registry archives omit LICENSE. Preserve their README and obtain
      // the actual copyright/permission notice from the upstream repository.
      const metadataResponse = await fetch(`https://registry.npmjs.org/${name}/${p.version}`);
      if (!metadataResponse.ok) throw new Error(`Missing package metadata: ${name}`);
      const metadata: any = await metadataResponse.json();
      const repoMatch = (typeof metadata.repository === "string" ? metadata.repository : metadata.repository?.url ?? "").match(/(github|gitlab)\.com[/:]([^/]+\/[^/#]+?)(?:\.git)?(?:\/|#|$)/);
      if (!repoMatch) throw new Error(`No license file or supported source: ${name}`);
      const repo = repoMatch[2];
      let found = false;
      for (const branch of [metadata.gitHead, "main", "master"].filter(Boolean)) {
        for (const filename of ["LICENSE", "license", "LICENSE.md", "LICENSE.txt", "license.md"]) {
          // Rich Harris's former GitLab projects have GitHub mirrors.
          const url = `https://raw.githubusercontent.com/${repo}/${branch}/${filename}`;
          const response = await fetch(url);
          if (!response.ok) continue;
          docs.push(url);
          texts.push(`--- Upstream notice: ${url} ---\n${await response.text()}`);
          found = true; break;
        }
        if (found) break;
      }
      if (!found) {
        if (p.license !== "MIT") throw new Error(`No upstream license found: ${name}`);
        // Do not invent a copyright year or pretend a notice was supplied.
        const mit = await Bun.file(resolve(root, "LICENSE")).text();
        texts.push(`Registry declares MIT. Package author: ${JSON.stringify(metadata.author ?? metadata.maintainers)}.\nNo separate license text was supplied in the archive; standard MIT terms follow.\n\n${mit.slice(mit.indexOf("Permission is hereby granted"))}`);
        docs.push("registry:license-and-author (standard MIT terms; no supplied copyright notice)");
      }
      for (const file of members.filter(f => /\/readme(?:\.md|\.txt)?$/i.test(f)))
        texts.push(`--- ${file} ---\n${await run(["tar", "-xOzf", cache, "--", file])}`);
    } else {
      for (const file of docs.sort()) texts.push(`--- ${file} ---\n${await run(["tar", "-xOzf", cache, "--", file])}`);
    }
    results.set(key, {
      record: { name, version: p.version, license: p.license ?? "See license text", url: p.resolved, integrity: p.integrity, files: docs.sort() },
      text: `===== ${name}@${p.version} (${p.license ?? "see text"}) =====\nSource: ${p.resolved}\n\n${texts.join("\n")}\n`,
    });
  }
}));
const notice = "Vendored Llama Chat Web UI — upstream and dependency notices\n\n" +
  "Generated with Bun from llama.cpp " + revision + ".\n" +
  "Conservative runtime dependency closure; some listed modules may be tree-shaken out.\n" +
  "These components retain their own licenses, not this project's MIT license.\n\n" +
  localNotices.join("\n") + "\n" + keys.map(k => results.get(k)!.text).join("\n");
await Bun.write(`${out}/THIRD_PARTY_NOTICES.txt`, notice);
await Bun.write(`${out}/LICENSE`, await source("ui/apps/chat/LICENSE"));
const files: Record<string, string> = {};
for (const file of ["LICENSE", "THIRD_PARTY_NOTICES.txt", ...await Array.fromAsync(new Bun.Glob("**/*").scan({ cwd: out, onlyFiles: true }))]) {
  if (file === "third-party-inventory.json" || file === "PROVENANCE.md") continue;
  files[file] = hash(new Uint8Array(await Bun.file(resolve(out, file)).arrayBuffer()));
}
await Bun.write(`${out}/third-party-inventory.json`, JSON.stringify({ revision, scope: "Conservative browser runtime dependency closure plus upstream vendored math libraries; not an exact bundle module map", packages: keys.map(k => results.get(k)!.record), files }, null, 2) + "\n");
console.log(`Wrote notices and inventory for ${keys.length} packages`);
