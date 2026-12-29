// Replacement method for the vendored ChatService. Inserted by the checked overlay generator.
static async handleStreamResponse(response, onChunk, onComplete, onError, onReasoning,
    onTools, onModel, onId, onTimings, scope, signal, onConnection, model, definitions) {
  const reader = response.body?.getReader();
  if (!reader) throw Error('No response body');
  const decoder = new TextDecoder('utf-8', { fatal: true });
  let pending = '', content = '', reasoning = '', tools = [], timings, finish;
  let done = false, reportedModel = false, reportedId = false, ownedId, callBoundary = 0, inCalls = false;
  const endCalls = () => { if (inCalls) { callBoundary = tools.length; inCalls = false; } };
  onConnection?.(Nm.STREAMING);
  try {
    while (!done && !signal?.aborted) {
      const part = await reader.read();
      if (part.done) break;
      pending += decoder.decode(part.value, { stream: true }).replace(/\r\n/g, '\n');
      // A CRLF may be split between reads; normalize before searching for event boundaries.
      pending = pending.replace(/\r\n/g, '\n');
      let boundary;
      while ((boundary = pending.indexOf('\n\n')) >= 0 && !done) {
        const event = pending.slice(0, boundary); pending = pending.slice(boundary + 2);
        const data = event.split('\n').filter(line => line.startsWith('data:'))
          .map(line => line.slice(5).replace(/^ /, '')).join('\n');
        if (!data) continue;
        if (data === '[DONE]') { done = true; break; }
        let packet;
        try { packet = JSON.parse(data); } catch { throw Error('Malformed stream event'); }
        if (!packet || typeof packet !== 'object' || Array.isArray(packet)) throw Error('Malformed stream event');
        if (packet.error) throw Error(typeof packet.error === 'string' ? packet.error : packet.error.message || 'Server stream error');
        if (packet.id !== undefined && (typeof packet.id !== 'string' || !/^chatcmpl-[A-Za-z0-9_-]+$/.test(packet.id) || (ownedId && packet.id !== ownedId))) throw Error('Malformed or changed completion ID');
        if (packet.choices !== undefined && (!Array.isArray(packet.choices) || packet.choices.length > 1 || packet.choices.length && (!packet.choices[0] || typeof packet.choices[0] !== 'object' || Array.isArray(packet.choices[0])))) throw Error('Malformed stream choices');
        const choice = packet.choices?.[0];
        if (choice) {
          if (finish) throw Error('Choice data after stream terminal');
          if (typeof packet.id !== 'string' || typeof choice !== 'object' || Array.isArray(choice) || (choice.index != null && choice.index !== 0)) throw Error('Malformed stream choice');
          if (choice.finish_reason != null && (typeof choice.finish_reason !== 'string' || !choice.finish_reason)) throw Error('Malformed stream terminal');
          const delta = choice.delta;
          if (!delta || typeof delta !== 'object' || Array.isArray(delta)) throw Error('Malformed stream delta');
          if (delta.content != null && typeof delta.content !== 'string' || delta.reasoning_content != null && typeof delta.reasoning_content !== 'string') throw Error('Malformed stream content');
          if (delta.content) { endCalls(); content += delta.content; if (!signal?.aborted) onChunk?.(delta.content); }
          if (delta.reasoning_content) { endCalls(); reasoning += delta.reasoning_content; if (!signal?.aborted) onReasoning?.(delta.reasoning_content); }
          if (delta.tool_calls !== undefined) {
            if (!Array.isArray(delta.tool_calls)) throw Error('Malformed tool call deltas');
            const indices = new Set();
            for (const item of delta.tool_calls) {
              if (!item || typeof item !== 'object' || !Number.isSafeInteger(item.index) || item.index < 0 || item.index > 1024 || indices.has(item.index)) throw Error('Malformed tool call index');
              indices.add(item.index);
              const prior = tools[item.index + callBoundary];
              if (item.id !== undefined && (typeof item.id !== 'string' || !item.id.trim() || prior?.id && prior.id !== item.id) ||
                  item.type !== undefined && (item.type !== 'function' || prior?.type && prior.type !== item.type) ||
                  item.function !== undefined && (!item.function || typeof item.function !== 'object' || Array.isArray(item.function)) ||
                  item.function?.name !== undefined && (typeof item.function.name !== 'string' || !item.function.name.trim() || prior?.function?.name && prior.function.name !== item.function.name) ||
                  item.function?.arguments !== undefined && typeof item.function.arguments !== 'string') throw Error('Malformed or changed tool call');
            }
            if (delta.tool_calls.length) { tools = e.mergeToolCallDeltas(tools, delta.tool_calls, callBoundary); inCalls = true; }
          }
          if (choice.finish_reason != null) finish = choice.finish_reason;
        }
        const name = e.extractModelName(packet);
        if (name && !reportedModel) { reportedModel = true; onModel?.(name); }
        if (packet.id && !reportedId) { reportedId = true; ownedId = packet.id; if (signal) signal.__q4CompletionId = ownedId; onId?.(packet.id); }
        if (packet.timings || packet.prompt_progress) e.notifyTimings(packet.timings, packet.prompt_progress, onTimings);
        if (packet.timings) timings = packet.timings;
      }
    }
    if (signal?.aborted) return;
    if (!done || !finish) throw Error('Stream ended without a successful terminal');
    if (finish === 'length') throw Error('Generation reached the output limit; continue the message to resume.');
    if (finish !== 'stop' && finish !== 'tool_calls') throw Error(`Generation ended: ${finish}`);
    if (tools.length && finish !== 'tool_calls') throw Error('Tool calls received without a tool_calls terminal');
    if (finish === 'tool_calls') e.validateToolCalls(tools, definitions);
    if (tools.length) onTools?.(JSON.stringify(tools));
    if (scope) e.clearStreamState(scope);
    onComplete?.(content, reasoning || undefined, timings, tools.length ? JSON.stringify(tools) : undefined, finish);
  } catch (error) {
    if (signal?.aborted) return;
    const failure = error instanceof Error ? error : Error('Stream error');
    if (scope) e.clearStreamState(scope);
    failure.__q4Reported = true;
    onError?.(failure);
    throw failure;
  } finally {
    if (signal && ownedId && signal.__q4CompletionId === ownedId) signal.__q4CompletionId = undefined;
    try { reader.releaseLock(); } catch {}
  }
}
