import { textPage, traceEntries, traceEntryText } from './core.mjs';

export function createTraceRenderer(state, get, notice) {
  const element = id => document.getElementById(id);
  const pages = new Map();
  let renderedKey = '';
  let recordId = null;
  element('trace-full').addEventListener('click', () => element('full').click());
  element('copy-trace').addEventListener('click', async () => {
    const captured = state.detail;
    if (!captured) return;
    try {
      const full = captured.preview_only ? await get('/api/captures/' + captured.id) : captured;
      const steps = traceEntries(full).map(entry => ({ id: entry.id, title: entry.title,
        kind: entry.kind, note: entry.note, content: traceEntryText(entry, true) }));
      await navigator.clipboard.writeText(JSON.stringify({ capture_id: full.id,
        request_complete: full.request_complete, response_complete: full.response_complete,
        request_truncated: full.request_truncated, response_truncated: full.response_truncated, steps }, null, 2));
      notice('已复制当前完整保留链路快照（不受显示分页影响）；未回传、尚未收到或已截断的内容无法补造。');
    } catch (error) {
      notice('复制链路失败：' + error.message + '；可使用上方导出保存含中间交互的完整记录。', true);
    }
  });
  return function renderTrace() {
    const record = state.detail;
    const full = Boolean(state.fullSnapshot);
    element('trace-full').disabled = !record || state.fullLoading;
    element('copy-trace').disabled = !record;
    element('trace-full').textContent = state.fullLoading ? '正在加载…' : full ? '更新完整链路快照' : '加载完整链路';
    const key = [record?.id, record?.version, full, element('view').value].join(':');
    if (renderedKey === key) return;
    renderedKey = key;
    const container = element('trace-entries');
    const opened = new Map([...container.children].map(child => [child.dataset.id, child.open]));
    if (recordId !== record?.id) { pages.clear(); opened.clear(); recordId = record?.id; }
    container.replaceChildren();
    const entries = traceEntries(record);
    element('trace-status').textContent = record ? entries.length + ' 个可见步骤 · ' +
      (full ? '完整保留快照（可手动更新）' : '实时有限预览') : '等待请求';
    const warnings = [];
    if (record && !full) warnings.push('当前为有限预览，长参数、工具结果或 SSE 首段可能省略；点击「加载完整链路」查看全部保留内容。');
    if (record && !record.trace_supported) warnings.push('此记录没有上游抓取信息，请升级并重启网关后重新发送请求。');
    if (!full && record?.tool_history_preview?.[1]) warnings.push('历史工具消息预览不完整，请加载完整链路。');
    if (record && !record.response_complete) warnings.push('响应进行中，尚未结束。');
    if (record?.request_truncated || record?.response_truncated) warnings.push('本次正文已达到保留上限，无法恢复已截断内容。');
    element('trace-warning').textContent = warnings.join(' ');
    if (!entries.length) {
      const empty = document.createElement('p'); empty.className = 'trace-empty';
      empty.textContent = record ? '暂未观察到模型或工具交互。请求校验失败、仍在排队时可能没有模型调用。'
        : '选择请求后，这里展示中间模型交互和工具调用，不重复上方用户请求体。';
      container.append(empty);
    }
    for (const [index, entry] of entries.entries()) {
      const item = document.createElement('details');
      item.className = 'trace-step ' + entry.kind; item.dataset.id = entry.id;
      item.open = opened.get(entry.id) ?? !['definitions', 'upstream-request'].includes(entry.kind);
      const heading = document.createElement('summary');
      heading.textContent = String(index + 1).padStart(2, '0') + ' · ' + entry.title; item.append(heading);
      if (entry.note) {
        const note = document.createElement('p'); note.className = 'trace-note';
        note.textContent = entry.note; item.append(note);
      }
      const code = document.createElement('pre'); code.className = 'trace-code'; code.tabIndex = 0;
      const nav = document.createElement('nav'); nav.className = 'pagination';
      nav.setAttribute('aria-label', entry.title + '正文分页');
      const previous = document.createElement('button'); previous.className = 'secondary'; previous.textContent = '上一页';
      const label = document.createElement('span');
      const next = document.createElement('button'); next.className = 'secondary'; next.textContent = '下一页';
      const text = traceEntryText(entry, element('view').value === 'raw');
      function showPage(delta = 0) {
        const page = textPage(text, (pages.get(entry.id) || 0) + delta); pages.set(entry.id, page.page);
        code.textContent = page.text || (entry.body && !entry.body[entry.bodyKind + '_complete']
          ? '等待正文；预览窗口无完整内容时请加载完整链路。' : '正文为空。');
        code.scrollTop = 0;
        label.textContent = (page.page + 1) + ' / ' + page.pages + ' 页 · ' + page.length.toLocaleString() + ' 字符';
        previous.disabled = page.page === 0; next.disabled = page.page + 1 === page.pages;
      }
      previous.addEventListener('click', () => showPage(-1)); next.addEventListener('click', () => showPage(1));
      showPage(); nav.append(previous, label, next); item.append(code, nav); container.append(item);
    }
  };
}
