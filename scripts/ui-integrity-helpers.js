// Checked structural and basic JSON Schema validation before publishing any tool calls.
static validateToolCalls(calls, definitions) {
  if (!Array.isArray(calls) || !calls.length) throw Error('Tool terminal contained no calls');
  const ids = new Set();
  const check = (value, schema) => {
    if (!schema || typeof schema !== 'object' || Array.isArray(schema)) return;
    if (value === null && schema.nullable === true) return;
    if (Array.isArray(schema.anyOf)) {
      const valid = schema.anyOf.some(opt => { try { check(value, opt); return true; } catch { return false; } });
      if (!valid) throw Error('Tool argument does not match any allowed type');
    }
    const type = schema.type;
    const isType = t => t === 'null' ? value === null : t === 'array' ? Array.isArray(value) :
      t === 'object' ? value !== null && typeof value === 'object' && !Array.isArray(value) :
      t === 'integer' ? Number.isInteger(value) : t === 'number' ? typeof value === 'number' && Number.isFinite(value) :
      t === 'string' || t === 'boolean' ? typeof value === t : true;
    if (type && !(Array.isArray(type) ? type.some(isType) : isType(type))) throw Error('Tool arguments have an invalid type');
    if (value && typeof value === 'object' && !Array.isArray(value)) {
      if (schema.additionalProperties === false && Object.keys(value).some(k => !Object.hasOwn(schema.properties ?? {}, k))) throw Error('Unexpected tool argument');
      if (Array.isArray(schema.required)) for (const key of schema.required) if (!Object.hasOwn(value, key)) throw Error(`Tool argument missing: ${key}`);
      if (schema.properties && typeof schema.properties === 'object') for (const [key, child] of Object.entries(schema.properties)) if (Object.hasOwn(value, key)) check(value[key], child);
    }
    if (Array.isArray(value) && schema.items && !Array.isArray(schema.items)) for (const item of value) check(item, schema.items);
  };
  for (const call of calls) {
    if (!call || typeof call !== 'object' || typeof call.id !== 'string' || !call.id.trim() || ids.has(call.id) || call.type !== 'function' ||
        !call.function || typeof call.function.name !== 'string' || !call.function.name.trim() || typeof call.function.arguments !== 'string') throw Error('Malformed or duplicate tool call');
    ids.add(call.id);
    let args; try { args = JSON.parse(call.function.arguments); } catch { throw Error('Malformed tool arguments JSON'); }
    if (!args || typeof args !== 'object' || Array.isArray(args)) throw Error('Tool arguments must be an object');
    if (!Array.isArray(definitions)) throw Error(`Unrequested tool: ${call.function.name}`);
    const def = definitions.find(x => x?.type === 'function' && x.function?.name === call.function.name);
    if (!def) throw Error(`Unrequested tool: ${call.function.name}`);
    check(args, def.function.parameters);
  }
}
