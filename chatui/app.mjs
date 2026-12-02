import { bodyView, fullBodyText, textPage, requestInspection } from './core.mjs';
import { createTraceRenderer } from './trace.mjs';
import { createModelInputPanel } from './model-input.mjs';
import { createFinalResponsePanel } from './final-response.mjs';
import { createRequestBodyPanel } from './request-body.mjs';

const $ = id => document.getElementById(id);
const labels = { pending: '处理中', complete: '已完成', error: '失败', interrupted: '已中断' };
const state = { records: [], selected: null, detail: null, busy: false, paused: false,
  instance: null, after: 0, latest: 0, listKey: '', previewSupported: false,
  detailLoading: null, detailEpoch: 0, fullSnapshot: null, fullLoading: false, fullEpoch: 0,
  pages: { request: 0, response: 0 }, fullTexts: {} };
const rendered = { request: null, response: null };
const renderTrace = createTraceRenderer(state, get, notice);
const loadModelInput = createModelInputPanel(get, notice);
const loadFinalResponse = createFinalResponsePanel(get, notice);
const requestBody = createRequestBodyPanel(get, notice, () => $('view').value === 'json');
try {
  const saved = JSON.parse(sessionStorage.getItem('capture-baseline'));
  if (saved && typeof saved.instance === 'string' && Number.isSafeInteger(saved.after) && saved.after >= 0) {
    state.instance = saved.instance; state.after = saved.after;
  }
} catch {}

function rememberBaseline() {
  try { sessionStorage.setItem('capture-baseline', JSON.stringify({ instance: state.instance, after: state.after })); } catch {}
}
function notice(message = '', error = false) {
  $('notice').textContent = message;
  $('notice').classList.toggle('error', error);
}
async function get(path) {
  const response = await fetch(path, { cache: 'no-store', signal: AbortSignal.timeout(15000) });
  let data;
  try { data = await response.json(); } catch { throw new Error('查看服务未返回 JSON，请确认使用 python chatui/server.py 启动。'); }
  if (!response.ok) throw new Error(data.error?.message || data.detail || ('HTTP ' + response.status));
  return data;
}
function filtered() {
  const term = $('filter').value.trim().toLowerCase();
  return state.records.filter(r => r.sequence > state.after &&
    [r.sequence, r.model, r.path, r.client, r.http_status, labels[r.status]].join(' ').toLowerCase().includes(term));
}
function resetFull() {
  state.fullSnapshot = null; state.fullLoading = false; state.fullEpoch++;
  state.pages = { request: 0, response: 0 }; state.fullTexts = {};
}
function select(id, manual = false) {
  if (manual) $('follow').checked = false;
  if (state.selected !== id) {
    resetFull();
    state.selected = id; state.detail = null;
    renderDetail();
  }
  renderList();
}
function renderFields(record) {
  const inspection = record && requestInspection(record);
  const parameters = inspection?.parameters || {};
  const absent = inspection?.complete ? '本次未发送' : '预览无法确认，请查看完整请求';
  const value = key => {
    if (!Object.hasOwn(parameters, key)) return absent;
    const preview = bodyView({ request: parameters[key], request_raw: 'null', content_type: '' }, 'request', false, false);
    const node = document.createElement('span');
    if (preview.html !== undefined) node.innerHTML = preview.html;
    else node.textContent = preview.text;
    const text = node.textContent;
    return text.length > 300 ? text.slice(0, 300) + '…（值摘要，原值见完整正文）' : text;
  };
  $('thinking-value').textContent = record ? value('thinking') : '等待请求';
  $('effort-value').textContent = record ? value('reasoning_effort') : '等待请求';
  $('mode-value').textContent = record ? '字段映射未确认；请对照实际参数' : '等待请求';
  $('request-fields').textContent = inspection
    ? '实际顶层字段：' + inspection.fields.join('、') + (inspection.limited ? '（参数摘要有限，请查看完整正文）' : '')
    : record ? '当前预览无法解析完整请求。请加载完整正文；不推断未收到的字段。'
      : '收到请求后列出顶层字段，不补造网页未发送的参数。';
  const preview = bodyView({ request: parameters, content_type: '' }, 'request', false, false);
  if (preview.html !== undefined) $('request-parameters').innerHTML = preview.html;
  else $('request-parameters').textContent = preview.text;
}
function renderList() {
  const records = filtered();
  const count = state.records.filter(r => r.sequence > state.after).length;
  $('count').textContent = count + ' 次请求' + ($('filter').value ? ' · 匹配 ' + records.length + ' 条' : '');
  $('show-all').hidden = state.after === 0;
  $('list-empty').hidden = records.length > 0;
  $('list-empty').textContent = count ? '没有匹配的请求。' : '等待新请求。请在原有聊天网页开始测试。';
  const key = JSON.stringify([state.selected, records.map(r => [r.id, r.status, r.http_status, r.model, r.message_count])]);
  if (state.listKey === key) return;
  state.listKey = key;
  const fragment = document.createDocumentFragment();
  for (const r of records) {
    const button = document.createElement('button');
    button.className = 'record-button' + (state.selected === r.id ? ' active' : '');
    button.setAttribute('aria-pressed', String(state.selected === r.id));
    const title = document.createElement('strong');
    title.textContent = '#' + r.sequence + ' · ' + (labels[r.status] || r.status);
    const time = document.createElement('small');
    time.textContent = new Date(r.started_at).toLocaleTimeString('zh-CN', { hour12: false });
    const path = document.createElement('span');
    path.textContent = r.method + ' ' + r.path;
    const model = document.createElement('span');
    model.textContent = (r.model || '未指定模型') + ' · ' + r.message_count + ' 条消息';
    const client = document.createElement('small');
    client.textContent = '来源 ' + r.client + ' · HTTP ' + (r.http_status ?? '等待');
    button.append(title, time, path, model, client);
    button.addEventListener('click', () => { select(r.id, true); void loadDetail(); });
    fragment.append(button);
  }
  $('records').replaceChildren(fragment);
}
function renderDetail() {
  renderTrace();
  void loadModelInput(state.detail);
  void loadFinalResponse(state.detail);
  void requestBody.load(state.detail);
  const r = state.detail;
  const full = Boolean(state.fullSnapshot);
  $('full').disabled = !r || state.fullLoading;
  $('full').textContent = state.fullLoading ? '正在加载完整正文…' : full ? '更新完整快照' : '查看完整请求 / 响应';
  $('preview').hidden = !full;
  $('short').disabled = full;
  $('display-status').textContent = full
    ? (r.request_truncated || r.response_truncated ? '保留快照（已截断，无法恢复超限内容）'
      : !r.request_complete || !r.response_complete ? '当前已接收快照（尚未完整结束）' : '完整保留快照') +
      ' · 所有已保留字段和长文本均可逐页查看，不做 50 字缩短。自动轮询不会替换此快照；可手动更新。'
    : '请求与链路为实时有限预览，可按需加载完整正文；最右侧在响应结束后自动展示最终完整 JSON，不受视图或缩短开关影响。';
  renderFields(r);
  $('export').disabled = !r;
  $('copy-request').disabled = !r?.request_bytes;
  $('roles').replaceChildren();
  $('capture-warning').textContent = '';
  if (!r) {
    $('request-pagination').hidden = true;
    rendered.request = null; rendered.response = null;
    $('selection').textContent = state.selected ? '正在读取请求…' : '尚未选择请求';
    $('request-meta').textContent = '等待网关接收请求';
    $('request-code').textContent = '请求到达后，完整 JSON 请求体会显示在这里。';
    return;
  }
  $('selection').textContent = '#' + r.sequence + ' · ' + new Date(r.started_at).toLocaleString('zh-CN', { hour12: false }) + ' · 来源 ' + r.client;
  $('request-meta').textContent = r.method + ' ' + r.path + ' · ' + r.request_bytes.toLocaleString() + ' bytes';
  const fullRequest = requestBody.current()?.id === r.id ? requestBody.current().payload : null;
  const messages = Array.isArray(fullRequest?.messages) ? fullRequest.messages
    : Array.isArray(r.request?.messages) ? r.request.messages : [];
  for (const message of messages.slice(0, 100)) {
    const pill = document.createElement('span');
    const role = typeof message?.role === 'string' ? message.role : '?';
    pill.className = 'role-pill ' + (['system', 'user', 'assistant'].includes(role) ? role : '');
    pill.textContent = role.slice(0, 80);
    $('roles').append(pill);
  }
  if (messages.length > 100) {
    const remaining = document.createElement('span');
    remaining.className = 'role-pill'; remaining.textContent = '另有 ' + (messages.length - 100) + ' 条，见完整正文';
    $('roles').append(remaining);
  }
  let displayLimited = false;
  for (const kind of ['request']) {
    const element = $(kind + '-code');
    if ($('view').value === 'json') {
      // JSON view always shows the complete body from request-body.mjs, never the preview.
      $(kind + '-pagination').hidden = true;
      if (rendered[kind]?.key !== 'complete-body') requestBody.rerender();
      rendered[kind] = { key: 'complete-body', limited: false };
      continue;
    }
    $(kind + '-pagination').hidden = !full;
    const key = [r.id, r.version, r[kind + '_bytes'], r[kind + '_complete'], $('view').value, $('short').checked, full, state.pages[kind]].join(':');
    if (rendered[kind]?.key !== key) {
      let view;
      if (full) {
        const cacheKey = kind + ':' + $('view').value;
        state.fullTexts[cacheKey] ??= fullBodyText(r, kind, $('view').value === 'raw');
        const page = textPage(state.fullTexts[cacheKey], state.pages[kind]);
        state.pages[kind] = page.page;
        view = { text: page.text, limited: false };
        $(kind + '-page').textContent = (page.page + 1) + ' / ' + page.pages + ' 页 · ' +
          page.length.toLocaleString() + ' 字符' + (page.pages > 1 ? '（连续文本切页）' : '');
        $(kind + '-prev').disabled = page.page === 0;
        $(kind + '-next').disabled = page.page + 1 >= page.pages;
      } else view = bodyView(r, kind, $('view').value === 'raw', $('short').checked);
      const top = element.scrollTop;
      if (view.html !== undefined) element.innerHTML = view.html;
      else element.textContent = view.text || (!full && r[kind + '_preview_limited'] && r[kind + '_bytes']
        ? '预览窗口中没有可展示的完整片段，请查看完整正文。' : r[kind + '_complete'] ? '本次正文为空。' :
        kind === 'request' ? '请求体尚未读完。' : '正在等待响应正文…');
      element.scrollTop = full ? 0 : top;
      rendered[kind] = { key, limited: view.limited };
    }
    displayLimited ||= rendered[kind].limited;
  }
  const warnings = [];
  if (displayLimited) warnings.push('当前仅显示有限预览；完整保留内容请点击「查看完整请求 / 响应」、复制或导出。');
  if (r.request_truncated || r.response_truncated) warnings.push('本条正文超过抓取保留上限，记录已截断；复制和导出也只有已保留的部分。');
  if (!r.request_complete) warnings.push('请求正文尚未完整接收。');
  if (!r.response_complete) warnings.push('响应尚未完整结束，最右侧等待完成后展示最终 JSON。若已固定快照，请稍后更新快照。');
  if (full) warnings.push('导出包含当前快照的全部原始保留正文，不受分页影响。右侧复制为最终完整响应 JSON。');
  if (r.status === 'interrupted' || r.error) warnings.push('请求未正常结束' + (r.error ? '：' + r.error : '') + '，已保留实际经过网关的内容。');
  $('capture-warning').textContent = warnings.join(' ');
}
async function loadDetail(force = false) {
  const id = state.selected;
  if (!id) return;
  if (state.fullSnapshot?.id === id || state.fullLoading) return;
  const summary = state.records.find(r => r.id === id);
  if (!force && state.detail?.id === id && summary?.version === state.detail.version) {
    void loadFinalResponse(state.detail);
    return;
  }
  if (!state.previewSupported && (summary?.request_bytes || 0) + (summary?.response_bytes || 0) > 65536) {
    notice('当前网关仍是旧版。已停止自动加载大正文以避免卡顿，请重启 python app.py 和 python chatui/server.py，再刷新本页。', true);
    return;
  }
  if (state.detailLoading === id) return;
  const epoch = ++state.detailEpoch;
  state.detailLoading = id;
  try {
    const detail = await get('/api/captures/' + id + '?preview=1');
    if (state.selected !== id || epoch !== state.detailEpoch) return;
    state.detail = detail;
    renderDetail();
  } catch (error) { if (state.selected === id && epoch === state.detailEpoch) notice(error.message, true); }
  finally { if (epoch === state.detailEpoch) state.detailLoading = null; }
}
async function refresh(startFresh = false) {
  if (state.busy) return;
  state.busy = true;
  $('refresh').disabled = true;
  $('start').disabled = true;
  try {
    const data = await get('/api/captures');
    const restarted = state.instance && state.instance !== data.instance_id;
    if (state.instance !== data.instance_id) {
      resetFull();
      state.instance = data.instance_id; state.after = 0; state.selected = null; state.detail = null;
      renderDetail(); rememberBaseline();
    }
    state.records = data.records; state.latest = data.latest_sequence;
    state.previewSupported = data.preview_supported === true;
    if (startFresh) {
      resetFull();
      state.after = data.latest_sequence; state.selected = null; state.detail = null;
      $('filter').value = '';
      state.paused = false; $('pause').textContent = '暂停刷新'; $('follow').checked = true;
      rememberBaseline(); renderDetail();
    }
    $('gateway').textContent = data.gateway;
    $('connection').textContent = state.paused ? '已连接 · 刷新已暂停' : '已连接 · 自动抓取中';
    $('connection').className = 'status-chip success';
    $('retention').textContent = '网关内存保留最近 ' + data.max_records + ' 条；单侧正文最多 ' + data.max_body_bytes / 1024 / 1024 + ' MiB，总正文最多 ' + data.max_total_bytes / 1024 / 1024 + ' MiB。已淘汰 ' + data.evicted + ' 条。页面刷新不清空；网关重启后清空。复制和导出保留实际正文。';
    notice(startFresh ? '已开始新的观察批次。现在请到原有聊天网页新建对话并发送消息。'
      : restarted ? '网关已重启，旧记录已清空，正在观察新的请求。' : '');
    const visible = filtered();
    if ($('follow').checked || (!state.fullSnapshot && !visible.some(r => r.id === state.selected))) {
      select(visible[0]?.id ?? null);
    } else renderList();
    await loadDetail();
  } catch (error) {
    $('connection').textContent = '连接失败 · 自动重试';
    $('connection').className = 'status-chip failed';
    notice(error.message, true);
  } finally {
    state.busy = false; $('refresh').disabled = false; $('start').disabled = false;
  }
}

$('pause').addEventListener('click', () => {
  state.paused = !state.paused;
  $('pause').textContent = state.paused ? '恢复刷新' : '暂停刷新';
  $('connection').textContent = state.paused ? '刷新已暂停 · 网关继续记录' : '正在连接网关…';
  if (!state.paused) void refresh();
});
$('refresh').addEventListener('click', () => void refresh());
$('start').addEventListener('click', () => void refresh(true));
$('show-all').addEventListener('click', () => { state.after = 0; rememberBaseline(); void refresh(); });
$('filter').addEventListener('input', () => {
  const rows = filtered();
  if (!rows.some(r => r.id === state.selected)) select(rows[0]?.id ?? null);
  else renderList();
  void loadDetail();
});
$('follow').addEventListener('change', () => { if ($('follow').checked) { select(filtered()[0]?.id ?? null); void loadDetail(); } });
for (const id of ['short', 'view']) $(id).addEventListener('change', () => {
  state.pages = { request: 0, response: 0 }; renderDetail();
});
for (const kind of ['request']) {
  for (const [direction, delta] of [['prev', -1], ['next', 1]]) {
    $(kind + '-' + direction).addEventListener('click', () => {
      state.pages[kind] += delta; renderDetail();
    });
  }
}
$('full').addEventListener('click', async () => {
  const id = state.selected;
  if (!id || state.fullLoading) return;
  const epoch = ++state.fullEpoch;
  // Invalidate any pending preview and keep this capture selected during loading.
  state.detailEpoch++; state.detailLoading = null; state.fullLoading = true;
  $('follow').checked = false; renderDetail();
  try {
    const full = await get('/api/captures/' + id);
    if (state.selected !== id || state.fullEpoch !== epoch) return;
    if (full.preview_only) throw new Error('网关返回了预览，无法将其作为完整正文展示。');
    state.fullSnapshot = full; state.detail = full;
    state.pages = { request: 0, response: 0 }; state.fullTexts = {};
    rendered.request = null; rendered.response = null; notice();
  } catch (error) {
    if (state.selected === id && state.fullEpoch === epoch) notice('完整正文加载失败：' + error.message, true);
  } finally {
    if (state.fullEpoch === epoch) { state.fullLoading = false; renderDetail(); }
  }
});
$('preview').addEventListener('click', () => {
  resetFull(); state.detail = null; renderDetail(); void loadDetail(true);
});
for (const kind of ['request']) $('copy-' + kind).addEventListener('click', async () => {
  const captured = state.detail;
  if (!captured) return;
  try {
    const full = captured.preview_only ? await get('/api/captures/' + captured.id) : captured;
    await navigator.clipboard.writeText(full[kind + '_raw']);
    notice('已复制实际' + (kind === 'request' ? '请求' : '响应') + '正文' + (full[kind + '_truncated'] ? '（抓取已截断）' : '（未按预览缩短）') + (!full[kind + '_complete'] ? '；正文尚未接收完毕，仅包含当前已收到部分。' : '。'));
  } catch { notice('复制失败，请使用「导出本次请求与响应」保存正文。', true); }
});
$('export').addEventListener('click', async () => {
  if (!state.detail) return;
  const captured = state.detail;
  const instance = state.instance;
  try {
  const full = captured.preview_only ? await get('/api/captures/' + captured.id) : captured;
  const payload = { schema_version: 2, exported_at: new Date().toISOString(), instance_id: instance, capture: full };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url; link.download = 'capture-' + captured.sequence + '-' + captured.id.slice(0, 8) + '.json';
  link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
  } catch (error) { notice('导出失败：' + error.message, true); }
});
renderDetail();
async function poll() {
  if (!state.paused && !document.hidden) await refresh();
  setTimeout(poll, 2000);
}
void poll();

