#!/usr/bin/env bun
// Offline tests execute the patched vendored methods, not a parallel implementation.
import { readFileSync, existsSync, readdirSync, statSync, rmSync } from 'node:fs';
import { join, resolve, dirname } from 'node:path';
import assert from 'node:assert/strict';
const scratch = process.env.TMPDIR;
if (!scratch || !process.env.TMP || !process.env.TEMP || !process.env.BUN_TMPDIR) throw Error('Set all temporary directory variables to the owned UI scratch directory');
const output = join(resolve(scratch), 'regression-' + process.pid);
const exec = Bun.spawnSync([process.execPath, 'scripts/generate-integrity-webui.mjs', 'webui', output], { env: process.env, stdout: 'pipe', stderr: 'pipe' });
assert.equal(exec.exitCode, 0, new TextDecoder().decode(exec.stderr));
process.on('exit', () => rmSync(output, { recursive: true, force: true }));
const { version } = JSON.parse(new TextDecoder().decode(exec.stdout));
const chunk = readFileSync(join(output, `_app/immutable/${version}/chunks/D_JBaYyZ.js`), 'utf8');
const slice = (a,b) => { let i=chunk.indexOf(a),j=chunk.indexOf(b,i); assert(i>=0&&j>i, a); return chunk.slice(i,j); };
const Reader = Function('e','Nm', 'return class {' + slice('static async handleStreamResponse(', 'static async lookupStreamSessions(') + '}');
const merge = Function('return class {'+slice('static mergeToolCallDeltas(', 'static notifyTimings(')+'}')().mergeToolCallDeltas;
const validate = Function('return class {'+slice('static validateToolCalls(', 'static async handleStreamResponse(')+'}')().validateToolCalls;
const api = { mergeToolCallDeltas:merge, validateToolCalls:validate, extractModelName:p=>p.model, clearStreamState(){}, notifyTimings(){} };
const readerClass = Reader(api,{STREAMING:'streaming'});
const event = x => `data: ${typeof x === 'string' ? x : JSON.stringify(x)}\n\n`;
const delta = content => ({id:'chatcmpl-a',choices:[{delta:{content}}]});
const terminal = finish => ({id:'chatcmpl-a',choices:[{delta:{},finish_reason:finish}]});
const call = {id:'chatcmpl-a',choices:[{delta:{tool_calls:[{index:0,id:'call-1',type:'function',function:{name:'safe',arguments:'{}'}}]}}]};
const defs=[{type:'function',function:{name:'safe',parameters:{type:'object'}}}];
async function probe(wire, { signal = new AbortController().signal, split = 1, onId, onFinish, definitions=defs }={}) {
  const bytes = new TextEncoder().encode(wire), result = { content:'', tools:[], complete:[], errors:[], cancel:0, id:[] }; let pos=0;
  const reader={async read(){ if(pos>=bytes.length)return {done:true}; const value=bytes.slice(pos,pos+=split); return {done:false,value}; },cancel(){result.cancel++;},releaseLock(){}};
  try { await readerClass.handleStreamResponse({body:{getReader:()=>reader}}, x=>result.content+=x, (...x)=>{result.complete.push(x);onFinish?.(signal)}, x=>result.errors.push(x.message), null, x=>result.tools.push(JSON.parse(x)), null, x=>{result.id.push(x);onId?.(x,signal)}, null, 'scope',signal,undefined,undefined,definitions); } catch {}
  return result;
}
const good = await probe(event(delta('  α\n'))+event(terminal('stop'))+event('[DONE]'));
assert.equal(good.content,'  α\n'); assert.equal(good.complete.length,1); assert.equal(good.complete[0][4],'stop'); assert.deepEqual(good.errors,[]); assert.equal(good.cancel,0);
for (const [label, wire] of [
  ['server error',event(delta('partial'))+event(call)+event({error:{message:'incomplete_tool'}})+event('[DONE]')],
  ['EOF',event(delta('partial'))+event(call)],
  ['missing finish',event(call)+event('[DONE]')],
  ['malformed',event(call)+'data: {oops}\n\n'+event('[DONE]')],
  ['wrong finish',event(call)+event(terminal('stop'))+event('[DONE]')],
  ['length',event(call)+event(terminal('length'))+event('[DONE]')],
  ['post-terminal choice',event(terminal('stop'))+event(delta('late'))+event('[DONE]')],
  ['duplicate terminal',event(terminal('stop'))+event(terminal('stop'))+event('[DONE]')],
  ['changed completion ID',event(delta('x'))+event({...terminal('stop'),id:'chatcmpl-other'})+event('[DONE]')],
  ['malformed completion ID',event({...call,id:'../bad'})+event(terminal('tool_calls'))+event('[DONE]')],
  ['duplicate call ID',event({...call,choices:[{delta:{tool_calls:[...call.choices[0].delta.tool_calls,{index:1,id:'call-1',type:'function',function:{name:'safe',arguments:'{}'}}]}}]})+event(terminal('tool_calls'))+event('[DONE]')],
  ['bad JSON arguments',event({...call,choices:[{delta:{tool_calls:[{index:0,id:'call-1',type:'function',function:{name:'safe',arguments:'{bad'}}]}}]})+event(terminal('tool_calls'))+event('[DONE]')],
]) { const r=await probe(wire); assert.equal(r.complete.length,0,label); assert.equal(r.errors.length,1,label); assert.equal(r.tools.length,0,label); }
const okTool = await probe(event(call)+event(terminal('tool_calls'))+event('[DONE]'));
assert.equal(okTool.tools.length,1); assert.equal(okTool.complete[0][4],'tool_calls');
const requiredDefs=[{type:'function',function:{name:'safe',parameters:{type:'object',additionalProperties:false,required:['value'],properties:{value:{anyOf:[{type:'integer'}]}}}}}];
for (const args of ['{}','{"value":"bad"}','{"value":1,"extra":true}']) {
  const c=structuredClone(call);c.choices[0].delta.tool_calls[0].function.arguments=args;
  const bad=await probe(event(c)+event(terminal('tool_calls'))+event('[DONE]'),{definitions:requiredDefs});
  assert.equal(bad.errors.length,1);assert.equal(bad.tools.length,0);
}
const partial=await probe(event(delta('partial α\n'))+event(terminal('length'))+event('[DONE]'));assert.equal(partial.content,'partial α\n');assert.equal(partial.errors.length,1);assert.equal(partial.complete.length,0);
// Execute the actual non-stream method and its shared tool/schema checks.
const Nonstream=Function('e','return class {'+slice('static async handleNonStreamResponse(', 'static mergeToolCallDeltas(')+'}')(api);
async function nonstream(packet,definitions=defs){const out={errors:[],complete:[],tools:[],content:''};try{await Nonstream.handleNonStreamResponse({text:async()=>JSON.stringify(packet)},(...x)=>out.complete.push(x),x=>out.errors.push(x.message),x=>out.tools.push(x),null,definitions,x=>out.content+=x)}catch{}return out}
const response=(finish,message)=>({id:'chatcmpl-a',choices:[{finish_reason:finish,message}]});
assert.equal((await nonstream(response('stop',{role:'assistant',content:'ok'}))).complete.length,1);
for(const packet of [response(null,{content:'x'}),response('stop',{tool_calls:[call.choices[0].delta.tool_calls[0]]}),response('tool_calls',{tool_calls:[{id:'x',type:'function',function:{name:'safe',arguments:'no'}}]}),{error:{message:'broken'}},response('tool_calls',{tool_calls:[{id:'x',type:'function',function:{name:'safe',arguments:'{}'}}]})]){
  const r=await nonstream(packet,requiredDefs);assert.equal(r.errors.length,1);assert.equal(r.tools.length,0);assert.equal(r.complete.length,0);
}
const cut=await nonstream(response('length',{content:'partial α\n'}));assert.equal(cut.content,'partial α\n');assert.equal(cut.errors.length,1);assert.equal(cut.complete.length,0);
// Run the shipped agent loop against actual reader outcomes, including an onError that throws.
const agentSource = slice('async function*lv(', 'var uv=');
const runAgent = Function('iv','av','ov','nv','sv', `${agentSource}; return lv`)(()=>({}),()=>({}), x=>x, ()=>false, String);
async function agentCase(firstWire) {
  let turn=0, executions=0;
  const client={async *stream({signal}) {
    const wire=turn++===0?firstWire:event(terminal('stop'))+event('[DONE]');
    const bytes=new TextEncoder().encode(wire);let pos=0;let events=[];
    const stream={async read(){return pos<bytes.length?{done:false,value:bytes.slice(pos,pos+=7)}:{done:true}},releaseLock(){}};
    await readerClass.handleStreamResponse({body:{getReader:()=>stream}},x=>events.push({type:'text',delta:x}),()=>{},error=>{throw error},null,x=>events.push({type:'tool_calls',toolCalls:JSON.parse(x)}),null,null,null,'scope',signal,undefined,undefined,defs);
    yield* events;
  }};
  const tools=[{definition:{function:{name:'safe'}},async execute(){executions++;return {content:'ok'}}}];
  const events=[]; for await(const item of runAgent(client,[],tools,new AbortController().signal,{maxTurns:3}))events.push(item);
  return {executions,events};
}
const badAgent=await agentCase(event(call)+event({error:{message:'broken'}})+event('[DONE]'));
assert.equal(badAgent.executions,0);assert(badAgent.events.some(x=>x.type==='error'));
const goodAgent=await agentCase(event(call)+event(terminal('tool_calls'))+event('[DONE]'));
assert.equal(goodAgent.executions,1);assert(goodAgent.events.some(x=>x.type==='done'));
const crlf = await probe((event(delta('β'))+event(terminal('stop'))+event('[DONE]')).replaceAll('\n','\r\n'));
assert.equal(crlf.content,'β'); assert.equal(crlf.errors.length,0);
let seenId; const ctl = new AbortController(); await probe(event(delta('x'))+event(terminal('stop'))+event('[DONE]'), {signal:ctl.signal,onId:(_,s)=>seenId=s.__q4CompletionId}); assert.equal(seenId,'chatcmpl-a'); assert.equal(ctl.signal.__q4CompletionId,undefined);
await probe(event(delta('x'))+event(terminal('stop'))+event('[DONE]'), {signal:ctl.signal,onFinish:s=>s.__q4CompletionId='chatcmpl-next'});assert.equal(ctl.signal.__q4CompletionId,'chatcmpl-next');
// Actual Stop implementation, with delayed partial persistence and a newer request.
let urls=[], aborted=0, release; const gate=new Promise(r=>release=r);
const apiStop = Function('fetch','VC','return class {'+slice('static async cancelServerStream(', 'static clearStreamState(')+'}')(async(url,init)=>{urls.push([url,init.method]);return {}},()=>({}));
const stop = Function('tV','return class {'+slice('async stopGenerationForChat(', 'async streamChatCompletion(')+'}')( {cancelServerStream:apiStop.cancelServerStream,clearStreamState(){}} );
const old = new AbortController(); old.signal.__q4CompletionId='chatcmpl-old';
let saveCount=0;
const host = {abortControllers:new Map([['c',old]]),savePartialResponseIfNeeded(){return saveCount++===0?gate:Promise.resolve()},streams:{cancelResumeRetry(){}},abortRequest(id){const c=this.abortControllers.get(id);if(c){c.abort();this.abortControllers.delete(id);aborted++}},setChatLoading(){},clearChatStreaming(){},processing:{setState(){}},clearPendingMessage(){}};
const waiting=stop.prototype.stopGenerationForChat.call(host,'c'); assert(old.signal.aborted); assert.deepEqual(urls,[['/v1/stream/chatcmpl-old','DELETE']]);
const duplicate=stop.prototype.stopGenerationForChat.call(host,'c');
const fresh = new AbortController(); fresh.signal.__q4CompletionId='chatcmpl-new'; host.abortControllers.set('c',fresh);
const Conversation={activeConversation:{id:'c'}}; let loadingChecks=0;
const Continue=Function('Q','return class {'+slice('async continueAssistantMessage(', 'async deleteMessage(')+'}')(Conversation);
const continued=Continue.prototype.continueAssistantMessage.call({host:{isChatLoadingInternal(){loadingChecks++;return true}}},'message');
await Promise.resolve();assert.equal(loadingChecks,0,'Continue must wait for old partial save');
release(); await waiting; await duplicate; await continued; assert.equal(loadingChecks,1);assert(!fresh.signal.aborted); assert.equal(aborted,1); assert.equal(urls.length,1);
const none=new AbortController();host.abortControllers.set('c',none);await stop.prototype.stopGenerationForChat.call(host,'c');assert(none.signal.aborted);assert.equal(urls.length,1);
await apiStop.cancelServerStream('conversation::model');await apiStop.cancelServerStream('chatcmpl-../bad');assert.equal(urls.length,1);
// The shipped partial-save method must target its snapshotted message, not a later last message.
let releaseLoad; const loadGate=new Promise(r=>releaseLoad=r), writes=[];
const messages=[{id:'old',role:'assistant',content:'old'},{id:'new',role:'assistant',content:'new'}];
const Save=Function('Q','Fm','DO','return class {'+slice('async savePartialResponseIfNeeded(', 'async sendQueuedMessage(')+'}')(
  {activeConversation:{id:'other'},async getConversationMessages(){await loadGate;return messages}},
  {ASSISTANT:'assistant'}, {async updateMessage(id,data){writes.push([id,data])}});
const saveHost={getChatStreamingState(){return {messageId:'old',response:'old partial'}},processing:{getState(){return null}}};
const saving=Save.prototype.savePartialResponseIfNeeded.call(saveHost,'c');releaseLoad();await saving;
assert.equal(writes[0][0],'old');assert.equal(writes[0][1].content,'old partial');assert.equal(messages[1].content,'new');
// Exercise the actual controller, streaming-state, save, and Stop methods together.
let liveWrite=[];const liveQ={activeConversation:{id:'live'},activeMessages:[{id:'m1',role:'assistant',content:''}]};
const actualMethods=slice('getOrCreateAbortController(e){', 'getPendingMessageContent(')+slice('setChatStreaming(e,t,n,r){','setEditModeActive(')+slice('getChatStreamingState(e){','async preEncodeBranch(')+slice('async savePartialResponseIfNeeded(', 'async sendQueuedMessage(')+slice('abortRequest(e){','compactionPreserve(')+slice('async stopGenerationForChat(', 'async streamChatCompletion(');
const Actual=Function('Q','Fm','DO','tV','return class {'+actualMethods+'}')(liveQ,{ASSISTANT:'assistant'},{async updateMessage(id,data){liveWrite.push([id,data])}},{cancelServerStream:apiStop.cancelServerStream,clearStreamState(){}});
const actual=new Actual();Object.assign(actual,{abortControllers:new Map(),chatStreamingStates:new Map(),streams:{cancelResumeRetry(){}},setChatLoading(){},clearChatStreaming(id){this.chatStreamingStates.delete(id)},processing:{setState(){},getState(){return null}},clearPendingMessage(){}});
const active=actual.getOrCreateAbortController('live');active.signal.__q4CompletionId='chatcmpl-real';actual.setChatStreaming('live','  partial\n','m1');assert.equal(actual.getChatStreamingState('live').messageId,'m1');
await actual.stopGenerationForChat('live');assert(active.signal.aborted);assert.deepEqual(liveWrite[0][0],'m1');assert.equal(liveWrite[0][1].content,'  partial\n');assert.deepEqual(urls.at(-1),['/v1/stream/chatcmpl-real','DELETE']);assert.notEqual(actual.getOrCreateAbortController('live'),active);
liveQ.activeMessages.push({id:'m2',role:'assistant',content:''});actual.setChatStreaming('live','  \n','m2');await actual.savePartialResponseIfNeeded('live');assert.equal(liveWrite.at(-1)[1].content,'  \n');
// The shipped discovery/sync methods no longer attempt unsupported replay.
const discover=slice('async discoverActiveStream(e){if(e&&!this.host.activity.isLocal(e))','getResumeModel(e){');
const sync=slice('async syncRemoteRunningStreams(){this.host.activity.applyRemoteSnapshot([])}','async attachServerStream(');
let cleared=[],snapshot;const Streams=Function('tV','return class {'+discover+sync+'}')({clearStreamState:id=>cleared.push(id)});
const streams=new Streams();streams.host={activity:{isLocal:id=>id==='local',applyRemoteSnapshot:x=>snapshot=x}};
await streams.discoverActiveStream('local');await streams.discoverActiveStream('remote');await streams.syncRemoteRunningStreams();assert.deepEqual(cleared,['remote']);assert.deepEqual(snapshot,[]);
// A second assistant step in an agent flow must get its own reasoning-control ID.
const idPatch = slice('g=null,_=e=>{if(!e||g===e', ',v=()=>{this.setChatStreaming(p,l,c,o)');
const ids = [], saveIds = Function('Q','DO','s','p','return function(){let c="a",'+idPatch+';_("chatcmpl-1");c="b";_("chatcmpl-2")}')(
  {findMessageIndex:x=>x,updateMessageAtIndex(){}}, {async updateMessage(id,d){ids.push([id,d.completionId])}},fresh,'c');
saveIds.call({abortControllers:new Map([['c',fresh]])});
assert.deepEqual(ids, [['a','chatcmpl-1'],['b','chatcmpl-2']]);
// A stale agent completion cannot clean up a replacement request.
const flowStart=chunk.indexOf('onFlowComplete:e=>{if(s.signal.aborted');const flowEnd=chunk.indexOf(',onModel:e=>h(e)',flowStart);assert(flowStart>0&&flowEnd>flowStart);
const flowExpr=chunk.slice(flowStart+'onFlowComplete:'.length,flowEnd);
const runFlow=Function('s','p','return function(e){return ('+flowExpr+')(e)}');const stale=new AbortController();stale.abort();let didClean=false;
runFlow(stale,'c').call({abortControllers:new Map([['c',new AbortController()]]),setChatLoading(){didClean=true}},null);assert.equal(didClean,false);
// Exercise actual request construction for continuation, preserving exact content.
let request;
const sendSource = slice('static async sendMessage(', 'static async stopReasoning(');
const sendApi = { async normalizeMessagesForApi(m){return m}, saveStreamState(){},clearStreamState(){},async handleStreamResponse(){},async handleNonStreamResponse(){} };
const Send = Function('e','$','Lm','Pm','HC','Dy','RT','Up','fetch','sD', 'return class {'+sendSource+'}')(sendApi,{props:{modelSupportsVision:()=>true}}, {IMAGE_URL:'image_url',TEXT:'text'}, {NONE:'none',AUTO:'auto'},()=>({}),{X_CONVERSATION_ID_HEADER:'X-Conversation-ID'},x=>x,{COMPLETIONS:'/v1/chat/completions'}, async(_url,init)=>{request=JSON.parse(init.body);return {ok:true}},()=>false);
const exact=' \n    value = "α"\n\n'; await Send.sendMessage([{role:'assistant',content:exact}],{continueFinalMessage:true,stream:true},'c',new AbortController().signal); assert.equal(request.messages[0].content,exact);assert.equal(request.continue_final_message,true);assert.equal(request.add_generation_prompt,false);
// Actual outer sendMessage must not repeat a reader or HTTP error callback.
sendApi.handleStreamResponse=readerClass.handleStreamResponse;sendApi.handleNonStreamResponse=Nonstream.handleNonStreamResponse;sendApi.parseErrorResponse=async()=>Error('http failure');
let mode='stream', notifications=0;const SendErrors=Function('e','$','Lm','Pm','HC','Dy','RT','Up','fetch','sD','console','return class {'+sendSource+'}')(sendApi,{props:{modelSupportsVision:()=>true}},{IMAGE_URL:'image_url',TEXT:'text'},{NONE:'none',AUTO:'auto'},()=>({}),{X_CONVERSATION_ID_HEADER:'X-Conversation-ID'},x=>x,{COMPLETIONS:'/v1/chat/completions'},async()=>{
 if(mode==='http')return {ok:false};
 if(mode==='nonstream')return {ok:true,text:async()=>JSON.stringify(response('tool_calls',{tool_calls:[{id:'x',type:'function',function:{name:'safe',arguments:'bad'}}]}))};
 let sent=false;return {ok:true,body:{getReader:()=>({async read(){if(sent)return {done:true};sent=true;return {done:false,value:new TextEncoder().encode(event({error:{message:'broken'}})+event('[DONE]'))}},releaseLock(){}})}};
},()=>false,{error(){},log(){},warn(){}});
for(mode of ['stream','nonstream','http']){notifications=0;try{await SendErrors.sendMessage([{role:'user',content:'x'}],{stream:mode!=='nonstream',tools:defs,onError:()=>notifications++},'c',new AbortController().signal)}catch{}assert.equal(notifications,1,mode)}
// Check all service worker precache entries and every literal relative module import.
const sw=readFileSync(join(output,'service-worker.js'),'utf8'); assert(sw.includes(version));assert(!sw.includes('version:`1797870910493`'));
const html=readFileSync(join(output,'index.html'),'utf8');assert(html.includes(`_app/immutable/${version}/`));assert(!html.includes('_app/immutable/entry/'));assert.equal(JSON.parse(readFileSync(join(output,'_app/version.json'),'utf8')).version,version);
for (const match of sw.matchAll(/path:`([^`]+)`/g)) assert(existsSync(join(output,match[1])),`missing SW path ${match[1]}`);
let imports=0;
function walk(dir){for(const name of readdirSync(dir)){const path=join(dir,name);if(statSync(path).isDirectory())walk(path);else if(/\.m?js$/.test(path)){const text=readFileSync(path,'utf8');for(const m of text.matchAll(/(?:from\s*|import\s*\()\s*[`'"](\.{1,2}\/[^`'"]+)[`'"]/g)){if(m[1].includes('${'))continue;assert(existsSync(resolve(dirname(path),m[1])),`missing import ${path} -> ${m[1]}`);imports++}}}}
walk(join(output,`_app/immutable/${version}`));assert(imports>20);
const compiled = await Bun.build({ entrypoints: readdirSync(join(output, `_app/immutable/${version}/entry`)).filter(f => f.endsWith('.js')).map(f => join(output, `_app/immutable/${version}/entry`, f)), target: 'browser', write: false });
assert(compiled.success && compiled.outputs.length, 'Patched browser bundle must link');
const server=readFileSync('tools/engine_server.c','utf8');assert(server.includes('strncmp(rel, "_app/immutable/", 15) == 0'));assert(server.includes('strstr(rel, "..") != NULL'));assert(/^[A-Za-z0-9_-]+$/.test(version));
console.log(`PASS: patched reader, terminals, tool gate, scoped Stop race, continuation bytes, ${imports} imports, SW assets and server path assumptions (${version})`);
