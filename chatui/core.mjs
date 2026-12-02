// Display-only formatting never changes captured HTTP bodies.
export const PREVIEW_LENGTH = 50;
export const DISPLAY_CHARS = 24000;
export const DISPLAY_EVENTS = 40;
export const FULL_PAGE_CHARS = 24000;

export function assistantMessages(record) {
  if (Array.isArray(record.response?.choices)) {
    return record.response.choices.map(choice => choice.message).filter(Boolean);
  }
  const choices = new Map();
  for (const event of Array.isArray(record.response_events) ? record.response_events : []) {
    for (const choice of Array.isArray(event?.choices) ? event.choices : []) {
      if (!choice || typeof choice !== 'object') continue;
      const index = choice.index ?? 0;
      if (!choices.has(index)) choices.set(index, { role: 'assistant', content: '', tool_calls: [] });
      const message = choices.get(index);
      const delta = choice.delta || {};
      for (const key of ['content', 'reasoning_content']) {
        if (typeof delta[key] === 'string') message[key] = (message[key] || '') + delta[key];
      }
      for (const fragment of Array.isArray(delta.tool_calls) ? delta.tool_calls : []) {
        if (!fragment || typeof fragment !== 'object') continue;
        const callIndex = fragment.index ?? 0;
        let call = message.tool_calls.find(item => item.index === callIndex);
        if (!call) {
          call = { index: callIndex, function: { name: '', arguments: '' } };
          message.tool_calls.push(call);
        }
        if (fragment.id) call.id = (call.id || '') + fragment.id;
        if (fragment.type) call.type = fragment.type;
        for (const key of ['name', 'arguments']) {
          if (typeof fragment.function?.[key] === 'string') call.function[key] += fragment.function[key];
        }
      }
    }
  }
  return [...choices.values()];
}

export function traceEntries(record) {
  if (!record) return [];
  const entries = [];
  const pending = new Map();
  let round = 0;
  const add = (id, title, value, kind = 'message', extra = {}) =>
    entries.push({ id, title, value, kind, ...extra });
  function assistant(message, id, source) {
    if (!message || typeof message !== 'object') return;
    round++;
    add(id, (round === 1 ? '模型首次响应' : '模型第 ' + round + ' 轮响应') + ' · ' + source, message, 'assistant');
    const calls = Array.isArray(message.tool_calls) ? message.tool_calls : [];
    for (const [index, call] of calls.entries()) {
      if (!call || typeof call !== 'object') continue;
      const name = call.function?.name || '未知工具';
      const raw = call.function?.arguments;
      let args = raw;
      let invalid = false;
      if (typeof raw === 'string') {
        try { args = JSON.parse(raw); } catch { invalid = true; }
      }
      add(id + '-call-' + index, '工具调用 · ' + name,
        { tool_call_id: call.id, name, arguments: args, arguments_raw: raw }, 'tool-call',
        { note: invalid ? '参数不是完整合法 JSON，保留原文；流式片段可能尚未收齐。' : '' });
      if (call.id) pending.set(call.id, name);
    }
  }
  const request = record.request;
  const parameters = requestInspection(record)?.parameters;
  const tools = request?.tools ?? parameters?.tools;
  if (tools) add('tools', '本次可用工具与参数定义',
    { tools, tool_choice: request?.tool_choice ?? parameters?.tool_choice }, 'definitions');
  const history = Array.isArray(request?.messages) && !record.request_preview_limited
    ? request.messages.map((message, index) => ({ message, message_index: index }))
    : Array.isArray(record.tool_history_preview?.[0]) ? record.tool_history_preview[0] : [];
  for (const item of history) {
    const message = item?.message;
    if (message?.role === 'assistant') assistant(message, 'history-' + item.message_index, '本次请求携带的历史');
    if (message?.role === 'tool') {
      const name = pending.get(message.tool_call_id) || message.name || '未匹配工具';
      add('history-' + item.message_index, '工具响应 · ' + name, message, 'tool-result');
      pending.delete(message.tool_call_id);
    }
  }
  for (const exchange of Array.isArray(record.exchanges) ? record.exchanges : []) {
    if (!exchange || typeof exchange !== 'object') continue;
    for (const kind of ['request', 'response']) {
      add('exchange-' + exchange.id + '-' + kind,
        '网关 ' + (kind === 'request' ? '→ 模型 · 实际请求' : '← 模型 · 实际响应') + ' #' + exchange.sequence,
        exchange[kind], 'upstream-' + kind, { body: exchange, bodyKind: kind,
          note: 'POST ' + exchange.path + ' · HTTP ' + (exchange.http_status ?? '—') + ' · ' +
            (exchange.duration_ms ?? 0) + ' ms' +
            (exchange[kind + '_truncated'] ? ' · 抓取已截断' : '') +
            (!exchange[kind + '_complete'] ? ' · 尚未完整结束' : '') +
            (exchange.error ? ' · ' + exchange.error : '') +
            (exchange.response_representation && kind === 'response' ? ' · 保留 HTTP 解码后的流式正文' : '') });
    }
  }
  assistantMessages(record).forEach((message, index) => assistant(message, 'current-' + index,
    record.content_type?.includes('text/event-stream') ? '当前 SSE 分片合并展示，原始分片见导出' : '当前返回给调用方'));
  for (const [id, name] of pending) add('pending-' + id, '等待工具结果 · ' + name,
    { tool_call_id: id, name, status: '尚未在本次请求历史中观察到对应 role=tool 结果' }, 'pending');
  return entries;
}

export function traceEntryText(entry, rawMode = false) {
  if (entry.body) return fullBodyText(entry.body, entry.bodyKind, rawMode);
  return JSON.stringify(entry.value, null, 2) ?? '';
}

// Full snapshots are never passed through the lossy preview formatter.
export function fullBodyText(record, kind, rawMode = false) {
  const stream = kind === 'response' && record.content_type.includes('text/event-stream');
  const value = stream ? record.response_events : record[kind];
  if (rawMode || value == null) return record[kind + '_raw'] || '';
  try { return JSON.stringify(value, null, 2); }
  catch { return record[kind + '_raw'] || ''; } // Deep valid JSON remains readable as raw text.
}

export function textPage(text, page = 0) {
  const pages = Math.max(1, Math.ceil(text.length / FULL_PAGE_CHARS));
  page = Math.max(0, Math.min(pages - 1, Math.trunc(page) || 0));
  // Move both adjacent boundaries together so an emoji is never split or lost.
  function boundary(offset) {
    const index = Math.min(offset, text.length);
    return index > 0 && /[\uD800-\uDBFF]/.test(text[index - 1]) &&
      /[\uDC00-\uDFFF]/.test(text[index] || '') ? index - 1 : index;
  }
  const start = boundary(page * FULL_PAGE_CHARS);
  const end = boundary((page + 1) * FULL_PAGE_CHARS);
  return { text: text.slice(start, end), page, pages, start, end, length: text.length };
}

export function requestInspection(record) {
  if (record.request_inspection) return record.request_inspection;
  // Older gateways cannot prove absence when they supplied only a preview.
  const request = record.request;
  if (!request || typeof request !== 'object' || Array.isArray(request)) return null;
  return { fields: Object.keys(request), parameters: Object.fromEntries(
    Object.entries(request).filter(([key]) => !['messages', 'message', 'images'].includes(key))),
    limited: Boolean(record.request_preview_limited || record.request_truncated),
    complete: Boolean(record.request_complete && !record.request_preview_limited && !record.request_truncated) };
}

export function bodyView(record, kind, rawMode = false, shorten = true) {
  const stream = kind === 'response' && record.content_type.includes('text/event-stream');
  let value = stream ? record.response_events : record[kind];
  let limited = Boolean(record[kind + '_preview_limited']);
  if (stream && Array.isArray(value) && value.length > DISPLAY_EVENTS) {
    value = value.slice(-DISPLAY_EVENTS); limited = true;
  }
  if (rawMode || value == null) {
    const raw = record[kind + '_raw'] || '';
    limited ||= raw.length > DISPLAY_CHARS;
    return { text: stream ? raw.slice(-DISPLAY_CHARS) : raw.slice(0, DISPLAY_CHARS), limited };
  }
  let nodes = 1500, chars = DISPLAY_CHARS;
  function bound(item, depth = 0, key = '') {
    if (--nodes < 0 || depth > 12 || chars <= 0) { limited = true; return '…'; }
    if (typeof item === 'string') {
      const limit = Math.min(chars, shorten && ['content', 'reasoning_content', 'text'].includes(key) ? 50 : 2000);
      // Slice before iterating Unicode so large base64/text never allocates a huge array.
      const sample = Array.from(item.slice(0, limit * 2)).slice(0, limit).join('');
      chars -= sample.length;
      if (sample.length < item.length) { limited = true; return sample + '…'; }
      return item;
    }
    if (Array.isArray(item)) {
      const result = [];
      for (const child of item) {
        if (result.length >= 100 || nodes <= 0 || chars <= 0) { limited = true; break; }
        result.push(bound(child, depth + 1, depth === 1 && key === 'messages' ? key : ''));
      }
      return result;
    }
    if (item && typeof item === 'object') {
      const result = [];
      for (const childKey of Object.keys(item)) {
        if (result.length >= 100 || nodes <= 0 || chars <= 0) { limited = true; break; }
        if (childKey.length > 256) { limited = true; continue; }
        chars -= childKey.length;
        let child = item[childKey];
        if (kind === 'request' && depth === 0 && childKey === 'tools' && Array.isArray(child)) {
          limited ||= child.length > 0;
          child = [];
        }
        if (kind === 'request' && depth === 2 && key === 'messages' &&
          item.role === 'system' && childKey === 'content') {
          limited ||= child !== '你是一个智能助手';
          child = '你是一个智能助手';
        }
        result.push([childKey, bound(child, depth + 1, childKey)]);
      }
      return Object.fromEntries(result);
    }
    return item;
  }
  const bounded = bound(value);
  const json = JSON.stringify(bounded, null, 2);
  if (json.length > DISPLAY_CHARS) return { text: json.slice(0, DISPLAY_CHARS), limited: true };
  return { html: highlightJson(bounded, false), limited };
}


export function preview(value) {
  if (Array.isArray(value)) return value.map(preview);
  if (value !== null && typeof value === 'object') {
    return Object.fromEntries(Object.entries(value).map(([key, item]) => {
      if ((key === 'content' || key === 'reasoning_content') && typeof item === 'string') {
        const characters = Array.from(item);
        return [key, characters.length > PREVIEW_LENGTH
          ? characters.slice(0, PREVIEW_LENGTH).join('') + '…' : item];
      }
      if (key === 'content' && Array.isArray(item)) {
        return [key, item.map(part => part?.type === 'text'
          ? { ...preview(part), text: preview({ content: part.text }).content } : preview(part))];
      }
      return [key, preview(item)];
    }));
  }
  return value;
}

export function escapeHtml(text) {
  return text.replace(/[&<>"']/g, character => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[character]);
}

export function highlightJson(value, shorten = true) {
  const json = JSON.stringify(shorten ? preview(value) : value, null, 2);
  const tokens = /"(?:\\.|[^"\\])*"\s*(?=:)|"(?:\\.|[^"\\])*"|\b(?:true|false|null)\b|-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?/g;
  let result = '', cursor = 0;
  for (const match of json.matchAll(tokens)) {
    result += escapeHtml(json.slice(cursor, match.index));
    const token = match[0];
    const type = token.startsWith('"') ? (json.slice(match.index + token.length).trimStart().startsWith(':') ? 'key' : 'string')
      : /true|false/.test(token) ? 'boolean' : token === 'null' ? 'null' : 'number';
    result += '<span class="json-' + type + '">' + escapeHtml(token) + '</span>';
    cursor = match.index + token.length;
  }
  return result + escapeHtml(json.slice(cursor));
}

