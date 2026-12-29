static async handleNonStreamResponse(response, onComplete, onError, onTools, onModel, definitions, onChunk) {
  try {
    const text = await response.text();
    if (!text.trim()) throw Error('No response received from server. Please try again.');
    let packet; try { packet = JSON.parse(text); } catch { throw Error('Malformed completion JSON'); }
    if (!packet || typeof packet !== 'object' || Array.isArray(packet)) throw Error('Malformed completion');
    if (packet.error) throw Error(typeof packet.error === 'string' ? packet.error : packet.error.message || 'Server error');
    if (typeof packet.id !== 'string' || !/^chatcmpl-[A-Za-z0-9_-]+$/.test(packet.id)) throw Error('Malformed completion ID');
    if (!Array.isArray(packet.choices) || packet.choices.length !== 1) throw Error('Malformed completion choices');
    const choice = packet.choices[0], message = choice?.message;
    if (!choice || typeof choice !== 'object' || Array.isArray(choice) || (choice.index != null && choice.index !== 0) || !message || typeof message !== 'object' || Array.isArray(message) || (message.role != null && message.role !== 'assistant') || (message.content != null && typeof message.content !== 'string') ||
        (message.reasoning_content != null && typeof message.reasoning_content !== 'string')) throw Error('Malformed completion message');
    const content = message.content || '', reasoning = message.reasoning_content, finish = choice.finish_reason;
    if (finish === 'length') { if (content) onChunk?.(content); throw Error('Generation reached the output limit; continue the message to resume.'); }
    if (finish !== 'stop' && finish !== 'tool_calls') throw Error(`Generation ended without a successful terminal: ${finish}`);
    const calls = message.tool_calls;
    if (calls !== undefined && !Array.isArray(calls)) throw Error('Malformed tool calls');
    if (calls?.length && finish !== 'tool_calls') throw Error('Tool calls received without a tool_calls terminal');
    if (finish === 'tool_calls') e.validateToolCalls(calls, definitions);
    const serialized = calls?.length ? JSON.stringify(calls) : undefined;
    const model = e.extractModelName(packet); if (model) onModel?.(model);
    if (serialized) onTools?.(serialized);
    onComplete?.(content, reasoning, undefined, serialized, finish);
    return content;
  } catch (error) {
    const failure = error instanceof Error ? error : Error('Completion error');
    failure.__q4Reported = true; onError?.(failure); throw failure;
  }
}
