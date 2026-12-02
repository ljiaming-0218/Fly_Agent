import { textPage } from './core.mjs';

// This projection leaves the captured HTTP body and SSE events untouched.
export function finalResponse(record) {
  if (!record?.response_complete || record.response_truncated || record.response_preview_limited) return null;
  if (!record.content_type?.includes('text/event-stream')) return record.response ?? null;
  const result = {};
  const choices = new Map();
  const calls = new Map();
  for (const event of record.response_events || []) {
    if (!event || typeof event !== 'object' || Array.isArray(event)) continue;
    if (event.error) return structuredClone(event);
    for (const [key, value] of Object.entries(event)) {
      if (key !== 'choices') result[key] = value;
    }
    for (const fragment of Array.isArray(event.choices) ? event.choices : []) {
      if (!fragment || typeof fragment !== 'object') continue;
      const index = fragment.index ?? 0;
      if (!choices.has(index)) choices.set(index, { index, message: { role: 'assistant', content: null }, finish_reason: null });
      const choice = choices.get(index);
      const { delta, message, ...metadata } = fragment;
      for (const [key, value] of Object.entries(metadata)) {
        if (key === 'logprobs' && value) {
          choice.logprobs ??= {};
          mergeDelta(choice.logprobs, value);
        } else if (value != null || choice[key] == null) choice[key] = value;
      }
      if (message) choice.message = structuredClone(message);
      if (!delta || typeof delta !== 'object') continue;
      for (const [key, value] of Object.entries(delta)) {
        if (key === 'tool_calls' && Array.isArray(value)) {
          if (!calls.has(index)) calls.set(index, new Map());
          const toolCalls = calls.get(index);
          for (const call of value) {
            if (!call || typeof call !== 'object') continue;
            const { index: callIndex = 0, ...fields } = call;
            if (!toolCalls.has(callIndex)) toolCalls.set(callIndex, {});
            mergeDelta(toolCalls.get(callIndex), fields);
          }
          choice.message.tool_calls = [...toolCalls.entries()].sort(([a], [b]) => a - b).map(([, call]) => call);
        } else mergeDelta(choice.message, { [key]: value });
      }
    }
  }
  if (result.object === 'chat.completion.chunk') result.object = 'chat.completion';
  if (choices.size) result.choices = [...choices.values()].sort((a, b) => a.index - b.index);
  return Object.keys(result).length ? result : null;
}

function mergeDelta(target, fields) {
  for (const [key, value] of Object.entries(fields)) {
    if (typeof value === 'string' && !['role', 'type'].includes(key)) target[key] = (target[key] ?? '') + value;
    else if (value && typeof value === 'object' && !Array.isArray(value)) {
      if (!target[key] || typeof target[key] !== 'object') target[key] = {};
      mergeDelta(target[key], value);
    } else if (Array.isArray(value)) target[key] = [...(Array.isArray(target[key]) ? target[key] : []), ...structuredClone(value)];
    else if (value != null || !Object.hasOwn(target, key)) target[key] = structuredClone(value);
  }
}

export function createFinalResponsePanel(get, notice) {
  const $ = id => document.getElementById(id);
  let selected = null, version = null, epoch = 0, loading = false, resolved = false, text = '', pageIndex = 0;

  function show(message = '') {
    const page = textPage(text, pageIndex);
    pageIndex = page.page;
    $('response-code').textContent = text ? page.text : message;
    $('response-code').scrollTop = 0;
    $('copy-response').disabled = !text;
    $('response-pagination').hidden = !text || page.pages === 1;
    $('response-page').textContent = (page.page + 1) + ' / ' + page.pages + ' 页 · ' + page.length.toLocaleString() + ' 字符';
    $('response-prev').disabled = page.page === 0;
    $('response-next').disabled = page.page + 1 >= page.pages;
  }

  for (const [direction, delta] of [['prev', -1], ['next', 1]]) {
    $('response-' + direction).addEventListener('click', () => { pageIndex += delta; show(); });
  }
  $('copy-response').addEventListener('click', async () => {
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      notice('已复制最终完整响应 JSON（包含全部分页内容）。');
    } catch { notice('复制失败，请重试或使用导出保存原始正文。', true); }
  });

  return async function load(record) {
    const id = record?.id ?? null;
    if (selected !== id || version !== record?.version) {
      selected = id; version = record?.version; epoch++; loading = false; resolved = false; text = ''; pageIndex = 0;
    }
    $('response-title').textContent = '最终完整响应 JSON';
    $('response-meta').textContent = record
      ? (record.content_type || '等待响应头') + ' · ' + record.duration_ms + ' ms · ' + record.response_bytes.toLocaleString() + ' bytes'
      : '等待响应';
    const labels = { pending: '处理中', complete: '已完成', error: '失败', interrupted: '已中断' };
    $('response-status').textContent = record ? 'HTTP ' + (record.http_status ?? '—') + ' · ' + (labels[record.status] || record.status) : '—';
    $('response-status').className = 'status-chip ' + (record?.status === 'complete' ? 'success' : ['error', 'interrupted'].includes(record?.status) ? 'failed' : '');
    if (!record) { show('选择请求后，这里仅展示最终完整响应 JSON。'); return; }
    if (record.response_truncated) { show('响应抓取已截断，无法展示完整响应。已保留的原始数据可通过导出查看。'); return; }
    if (!record.response_complete || record.status === 'pending') {
      show(['error', 'interrupted'].includes(record.status)
        ? '响应未完整结束，无法展示最终完整响应。' : '正在等待响应完成…完成后自动展示完整 JSON。');
      return;
    }
    if (resolved || loading) return;
    const ticket = epoch;
    loading = true;
    show('正在加载最终完整响应…');
    try {
      const full = record.preview_only ? await get('/api/captures/' + id) : record;
      if (ticket !== epoch) return;
      if (full.preview_only) throw new Error('网关只返回了预览，请更新网关后重试。');
      if (!full.response_complete || full.response_truncated || full.response_preview_limited) throw new Error('响应未完整保留，无法展示最终完整响应。');
      const value = finalResponse(full);
      resolved = true;
      if (value == null) {
        show(full.response_bytes ? '响应不是可解析的完整 JSON；原始正文可通过导出查看。' : '本次响应正文为空。');
        return;
      }
      text = JSON.stringify(value, null, 2);
      show();
    } catch (error) {
      if (ticket === epoch) { show('最终响应加载失败：' + error.message); notice('最终响应加载失败：' + error.message, true); }
    } finally { if (ticket === epoch) loading = false; }
  };
}
