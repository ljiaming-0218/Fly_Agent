// Middle panel: what the gateway actually sent to the model, after prompts and tools were merged.
const ROLE_LABELS = { system: '系统提示词 system', user: '用户 user', assistant: '模型 assistant', tool: '工具结果 tool' };

export function modelInputText(exchange, mode) {
  if (!exchange) return '';
  if (exchange.payload == null) return exchange.raw || '';
  if (mode === 'json') return JSON.stringify(exchange.payload, null, 2);
  return (exchange.payload.messages || []).map(message =>
    '【' + (ROLE_LABELS[message.role] || message.role) + '】\n' + messageText(message)).join('\n\n');
}

export function messageText(message) {
  const parts = [];
  if (typeof message.content === 'string') parts.push(message.content);
  else if (Array.isArray(message.content)) {
    for (const part of message.content) parts.push(part?.type === 'text' ? part.text : JSON.stringify(part));
  }
  if (Array.isArray(message.images)) parts.push(...message.images.map(image => '[图片] ' + image));
  if (message.tool_calls) parts.push('tool_calls: ' + JSON.stringify(message.tool_calls, null, 2));
  if (message.tool_call_id) parts.unshift('tool_call_id: ' + message.tool_call_id);
  return parts.join('\n');
}

export function createModelInputPanel(get, notice) {
  const $ = id => document.getElementById(id);
  const view = { recordId: null, version: null, data: null, selected: 0, loading: null, key: '' };

  function render() {
    const body = $('model-input-body');
    const data = view.data;
    const exchanges = data?.exchanges || [];
    $('copy-model-input').disabled = !exchanges.length;
    $('model-input-tabs').hidden = exchanges.length < 2;
    if (!view.recordId) {
      $('model-input-meta').textContent = '等待网关调用模型';
      body.innerHTML = '<p class="model-input-empty">选择左侧请求后，这里显示网关拼接系统提示词、工具定义后实际发给模型的全部输入。</p>';
      return;
    }
    if (!data) {
      $('model-input-meta').textContent = '正在读取…';
      return;
    }
    if (!exchanges.length) {
      $('model-input-meta').textContent = '本次请求没有调用模型';
      body.innerHTML = '<p class="model-input-empty">网关在调用模型前就返回了（例如参数校验失败、鉴权失败或模型名不存在），或者网关是旧版本未记录上游请求。</p>';
      return;
    }
    view.selected = Math.min(view.selected, exchanges.length - 1);
    const tabs = exchanges.map((exchange, index) => {
      const button = document.createElement('button');
      button.textContent = '第 ' + exchange.sequence + ' 次调用';
      button.className = index === view.selected ? 'active' : '';
      button.addEventListener('click', () => { view.selected = index; view.key = ''; render(); });
      return button;
    });
    $('model-input-tabs').replaceChildren(...tabs);
    const exchange = exchanges[view.selected];
    const mode = $('model-input-view').value;
    const key = [data.id, data.version, view.selected, mode].join(':');
    const messages = exchange.payload?.messages || [];
    $('model-input-meta').textContent = 'POST ' + exchange.path + ' · ' + messages.length + ' 条消息 · ' +
      exchange.request_bytes.toLocaleString() + ' bytes' + (exchange.request_truncated ? ' · 已截断' : '') +
      (exchanges.length > 1 ? ' · 共 ' + exchanges.length + ' 次调用' : '');
    const compaction = data.context_compaction;
    if (compaction && compaction.status !== 'unchanged') {
      const label = { compressed: '已压缩', cached: '复用历史摘要', protected_input: '当前问题完整保留' }[compaction.status];
      $('model-input-meta').textContent += ' · ' + (label || compaction.status) + ' · 估算输入 ' +
        compaction.estimated_input_tokens_before.toLocaleString() + ' → ' +
        compaction.estimated_input_tokens_after.toLocaleString() + ' token · 摘要覆盖 ' +
        compaction.covered_rounds + ' 轮';
    }
    if (view.key === key) return;
    view.key = key;
    const top = body.scrollTop;
    body.replaceChildren();
    if (mode === 'json' || exchange.payload == null) {
      const pre = document.createElement('pre');
      pre.textContent = modelInputText(exchange, 'json');
      body.append(pre);
    } else {
      const { messages: _, ...options } = exchange.payload;
      if (options.format && typeof options.format === 'object') options.format = '<结构化输出 schema，见完整 JSON>';
      const block = document.createElement('div');
      block.className = 'model-options';
      const pre = document.createElement('pre');
      pre.textContent = '其余参数：' + JSON.stringify(options, null, 2);
      block.append(pre);
      body.append(block);
      messages.forEach((message, index) => {
        const item = document.createElement('article');
        item.className = 'model-message ' + (message.role || '');
        const header = document.createElement('header');
        const role = document.createElement('strong');
        role.textContent = '#' + (index + 1) + ' ' + (ROLE_LABELS[message.role] || message.role);
        const text = messageText(message);
        const size = document.createElement('span');
        size.textContent = text.length.toLocaleString() + ' 字符';
        header.append(role, size);
        const content = document.createElement('pre');
        content.textContent = text;
        item.append(header, content);
        body.append(item);
      });
    }
    body.scrollTop = top;
  }

  async function load(record) {
    const id = record?.id ?? null;
    if (id !== view.recordId) {
      Object.assign(view, { recordId: id, version: null, data: null, selected: 0, key: '' });
      $('model-input-body').scrollTop = 0;
    }
    render();
    if (!id || view.version === record.version || view.loading === id) return;
    view.loading = id;
    try {
      const data = await get('/api/captures/' + id + '/model-input');
      if (view.recordId !== id) return;
      // Follow the latest call while the request is still running.
      const grew = data.exchanges.length > (view.data?.exchanges.length || 0);
      if (grew && view.selected === (view.data?.exchanges.length || 1) - 1) view.selected = data.exchanges.length - 1;
      view.data = data; view.version = record.version;
      render();
    } catch (error) {
      if (view.recordId === id) notice('读取模型输入失败：' + error.message, true);
    } finally {
      if (view.loading === id) view.loading = null;
    }
  }

  $('model-input-view').addEventListener('change', () => { view.key = ''; render(); });
  $('copy-model-input').addEventListener('click', async () => {
    const exchange = view.data?.exchanges[view.selected];
    try {
      await navigator.clipboard.writeText(modelInputText(exchange, $('model-input-view').value));
      notice('已复制第 ' + exchange.sequence + ' 次模型调用的输入' + ($('model-input-view').value === 'json' ? '（JSON，图片已省略）' : '') + '。');
    } catch { notice('复制失败。', true); }
  });
  return load;
}
