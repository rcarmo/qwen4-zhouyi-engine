#!/usr/bin/env bun
// Generate a checked, cache-busted overlay without modifying the vendor tree.
import { readFileSync, writeFileSync, mkdirSync, readdirSync, statSync, existsSync } from 'node:fs';
import { resolve, join, dirname, relative, extname } from 'node:path';
import { createHash } from 'node:crypto';
import { fileURLToPath } from 'node:url';
const [inputArg, outputArg] = process.argv.slice(2);
if (!inputArg || !outputArg) throw Error('Usage: bun scripts/generate-integrity-webui.mjs <vendored-webui> <new-output-root>');
const input = resolve(inputArg), output = resolve(outputArg);
if (existsSync(output) || output.startsWith(input + '/') || input.startsWith(output + '/')) throw Error('Output must be a new, separate directory');
const here = dirname(fileURLToPath(import.meta.url));
const reader = readFileSync(join(here, 'ui-integrity-reader.js'), 'utf8').trim();
const helpers = readFileSync(join(here, 'ui-integrity-helpers.js'), 'utf8').trim();
const nonstream = readFileSync(join(here, 'ui-integrity-nonstream.js'), 'utf8').trim();
const self = readFileSync(fileURLToPath(import.meta.url));
const files = [];
function walk(dir) { for (const name of readdirSync(dir).sort()) { const p = join(dir, name), rel = relative(input, p); if (rel === '_gzip') continue; const st = statSync(p); if (st.isDirectory()) walk(p); else if (st.isFile()) files.push(rel); else throw Error(`Unsupported input: ${rel}`); } }
walk(input);
const hash = createHash('sha256').update(self).update(reader).update(helpers).update(nonstream);
for (const f of files) hash.update(f).update(readFileSync(join(input, f)));
const version = 'integrity-' + hash.digest('hex').slice(0, 16);
const target = 'chunks/D_JBaYyZ.js';
function one(s, before, after, label) { const n = s.split(before).length - 1; if (n !== 1) throw Error(`${label}: expected exactly one match, got ${n}`); return s.replace(before, after); }
function patch(s) {
  const begin = 'static async handleStreamResponse(', end = 'static async lookupStreamSessions(';
  const i = s.indexOf(begin), j = s.indexOf(end, i);
  if (i < 0 || j < 0 || s.indexOf(begin, i + 1) !== -1) throw Error('reader anchors changed');
  s = s.slice(0, i) + helpers + '\n' + reader + s.slice(j);
  const nonStart = s.indexOf('static async handleNonStreamResponse('), nonEnd = s.indexOf('static mergeToolCallDeltas(', nonStart);
  if (nonStart < 0 || nonEnd < 0 || s.indexOf('static async handleNonStreamResponse(', nonStart + 1) !== -1) throw Error('non-stream anchors changed');
  s = s.slice(0, nonStart) + nonstream + s.slice(nonEnd);
  s = one(s, 'e.handleStreamResponse(a,b,x,w,E,ee,T,S,D,r,i,C,n.model)', 'e.handleStreamResponse(a,b,x,w,E,ee,T,S,D,r,i,C,n.model,ce)', 'stream tool definitions');
  s = one(s, 'e.handleNonStreamResponse(a,x,w,ee,T)', 'e.handleNonStreamResponse(a,x,w,ee,T,ce,b)', 'nonstream tool definitions');
  s = one(s, 'static async cancelServerStream(t,n){if(t)try{let r=RT(t,n);await fetch(e.buildStreamUrl(r),{headers:VC(),method:`DELETE`})}catch(e){console.warn(`cancelServerStream failed:`,e)}}', 'static async cancelServerStream(t){if(typeof t===`string`&&/^chatcmpl-[A-Za-z0-9_-]+$/.test(t))try{await fetch(`/v1/stream/`+encodeURIComponent(t),{headers:VC(),method:`DELETE`})}catch(e){console.warn(`cancelServerStream failed:`,e)}}', 'scoped cancel');
  s = one(s, 'async stopGenerationForChat(e){await this.savePartialResponseIfNeeded(e);let t=this.chatStreamingStates.get(e)?.model??tV.getStreamState(e)?.model;tV.cancelServerStream(e,t),tV.clearStreamState(e),this.streams.cancelResumeRetry(e),this.abortRequest(e),this.setChatLoading(e,!1),this.clearChatStreaming(e),this.processing.setState(e,null),this.clearPendingMessage(e)}', 'async stopGenerationForChat(e){let t=this.abortControllers.get(e),n=t?.signal.__q4CompletionId,m=globalThis.__q4StopSaves??=new Map,r=Promise.all([m.get(e),this.savePartialResponseIfNeeded(e)]);m.set(e,r);r.then(()=>{if(m.get(e)===r)m.delete(e)},()=>{if(m.get(e)===r)m.delete(e)});tV.cancelServerStream(n),tV.clearStreamState(e),this.streams.cancelResumeRetry(e),this.abortRequest(e),this.setChatLoading(e,!1),this.clearChatStreaming(e),this.processing.setState(e,null),this.clearPendingMessage(e);await r}', 'stop ordering');
  s = one(s, 'async streamChatCompletion(e,t,n,r,i,a){let o;', 'async streamChatCompletion(e,t,n,r,i,a){await globalThis.__q4StopSaves?.get(t.convId);let o;', 'save gate for new stream');
  s = one(s, 'async continueAssistantMessage(e){let t=Q.activeConversation;if(!t||this.host.isChatLoadingInternal(t.id))return;', 'async continueAssistantMessage(e){let t=Q.activeConversation;if(!t)return;await globalThis.__q4StopSaves?.get(t.id);if(Q.activeConversation?.id!==t.id||this.host.isChatLoadingInternal(t.id))return;', 'save gate for continuation');
  s = one(s, 'let i=r[r.length-1];if(i?.role!==Fm.ASSISTANT)return;let a=n.response', 'let i=r.find(e=>e.id===n.messageId);if(i?.role!==Fm.ASSISTANT)return;let a=n.response', 'partial target');
  s = one(s, 'if(a.trim()||o.trim()||s)try{let e={toolCalls:``};a.trim()&&(e.content=a),o.trim()&&(e.reasoningContent=o);', 'if(a.length||o.length||s)try{let e={toolCalls:``};a.length&&(e.content=a),o.length&&(e.reasoningContent=o);', 'preserve whitespace-only partial');
  s = one(s, 'let a=await fetch(Up.COMPLETIONS,{body:JSON.stringify(fe),headers:t,method:`POST`,signal:i});', 'i&&(i.__q4CompletionId=void 0);let a=await fetch(Up.COMPLETIONS,{body:JSON.stringify(fe),headers:t,method:`POST`,signal:i});', 'reset completion');
  s = one(s, 'if(!a.ok){r&&e.clearStreamState(r);let t=await e.parseErrorResponse(a);throw w&&w(t),t}', 'if(!a.ok){r&&e.clearStreamState(r);let t=await e.parseErrorResponse(a);throw t}', 'single HTTP error notification');
  s = one(s, 'w&&w(t),t}}static async stopReasoning', 'w&&!t.__q4Reported&&w(t),t}}static async stopReasoning', 'single error notification');
  s = one(s, 'g=!1,_=e=>{if(!e||g)return;g=!0;let t=Q.findMessageIndex(c);', 'g=null,_=e=>{if(!e||g===e||s.signal.aborted||this.abortControllers.get(p)!==s)return;g=e;let t=Q.findMessageIndex(c);', 'track completion per assistant step');
  s = one(s, 'onAssistantTurnComplete:async(e,t,n,r)=>{let i=', 'onAssistantTurnComplete:async(e,t,n,r)=>{if(s.signal.aborted||this.abortControllers.get(p)!==s)return;let i=', 'agent old turn guard');
  s = one(s, 'await DO.updateMessage(c,i);let a=Q.findMessageIndex(c)', 'await DO.updateMessage(c,i);if(s.signal.aborted||this.abortControllers.get(p)!==s)return;let a=Q.findMessageIndex(c)', 'agent old turn post-save guard');
  s = one(s, 'onError:async e=>{if(sD(e)){y();', 'onError:async e=>{if(s.signal.aborted||this.abortControllers.get(p)!==s)return;if(sD(e)){y();', 'agent old error guard');
  s = one(s, 'await this.savePartialResponseIfNeeded(p),y(),this.clearPendingMessage(p);let t=e.contextInfo;', 'await this.savePartialResponseIfNeeded(p);if(s.signal.aborted||this.abortControllers.get(p)!==s)return;y(),this.clearPendingMessage(p);let t=e.contextInfo;', 'agent old error post-save guard');
  s = one(s, 'onFlowComplete:e=>{if(e){let n=Q.findMessageIndex(t.id);', 'onFlowComplete:e=>{if(s.signal.aborted||this.abortControllers.get(p)!==s)return;if(e){let n=Q.findMessageIndex(t.id);', 'agent old completion guard');
  s = one(s, 'onComplete:async(e,t,r,i)=>{let s=l||e||``,m=u||t,h=', 'onComplete:async(e,t,r,i)=>{if(s.signal.aborted||this.abortControllers.get(p)!==s)return;let q=l||e||``,m=u||t,h=', 'non-agent old completion guard');
  s = one(s, 'h={content:s,reasoningContent:m||void 0,timings:r,toolCalls:i||``};d&&!f&&(h.model=d),await DO.updateMessage(c,h);let g=Q.findMessageIndex(c),_={content:s,reasoningContent:m||void 0,toolCalls:i||``};', 'h={content:q,reasoningContent:m||void 0,timings:r,toolCalls:i||``};d&&!f&&(h.model=d),await DO.updateMessage(c,h);if(s.signal.aborted||this.abortControllers.get(p)!==s)return;let g=Q.findMessageIndex(c),_={content:q,reasoningContent:m||void 0,toolCalls:i||``};', 'non-agent old completion post-save guard');
  s = one(s, 'n&&await n(s),dC.isRouterMode&&$.fetchRouterModels()', 'n&&await n(q),dC.isRouterMode&&$.fetchRouterModels()', 'non-agent result variable');
  const resumeAnchor = 'async discoverActiveStream(e){if(e&&!this.host.chatStreamingStates.has(e)', resumeStart = s.indexOf(resumeAnchor), resumeEnd = s.indexOf('getResumeModel(e){', resumeStart);
  if (resumeStart < 0 || resumeEnd < 0 || s.indexOf(resumeAnchor, resumeStart + 1) !== -1) throw Error('resume discovery anchors changed');
  s = s.slice(0, resumeStart) + 'async discoverActiveStream(e){if(e&&!this.host.activity.isLocal(e))tV.clearStreamState(e)}' + s.slice(resumeEnd);
  const syncStart = s.indexOf('async syncRemoteRunningStreams(){let e;'), syncEnd = s.indexOf('async attachServerStream(', syncStart);
  if (syncStart < 0 || syncEnd < 0) throw Error('resume sync anchors changed');
  s = s.slice(0, syncStart) + 'async syncRemoteRunningStreams(){this.host.activity.applyRemoteSnapshot([])}' + s.slice(syncEnd);
  return s;
}
// Fail all anchor checks before creating any output.
const chunk = `_app/immutable/${target}`;
if (!files.includes(chunk)) throw Error(`Missing ${chunk}`);
const source = readFileSync(join(input, chunk), 'utf8');
if (createHash('sha256').update(source).digest('hex') !== '3a319d5015def6e732b5f09207aefedf7d0349c279758a12ccd4ee909b3f0ea2') throw Error('Unexpected vendored UI bundle SHA-256');
const patched = patch(source);
mkdirSync(output, { recursive: false });
for (const f of files) {
  let out = f.startsWith('_app/immutable/') ? f.replace('_app/immutable/', `_app/immutable/${version}/`) : f;
  const path = join(output, out); mkdirSync(dirname(path), { recursive: true });
  const text = ['.html', '.js', '.mjs', '.css', '.json', '.webmanifest'].includes(extname(f));
  let data = f === chunk ? patched : readFileSync(join(input, f), text ? 'utf8' : null);
  if (typeof data === 'string') {
    data = data.replaceAll('_app/immutable/', `_app/immutable/${version}/`);
    if (f === 'service-worker.js') data = one(data, 'version:`1797870910493`', `version:\`${version}\``, 'service worker version');
    if (f === 'index.html' || f === '_app/version.json') data = one(data, '1797870910493', version, `application version ${f}`);
  }
  writeFileSync(path, data);
}
console.log(JSON.stringify({ output, version, files: files.length }));
