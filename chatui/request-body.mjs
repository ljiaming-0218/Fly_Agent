import { highlightJson } from './core.mjs';

// Left panel, JSON view: the whole body Java sent, with no field shortened or replaced.
const HIGHLIGHT_CHARS = 1024 * 1024;

export function requestBodyText(body) {
  if (!body) return '';
  return body.payload == null ? body.raw || '' : JSON.stringify(body.payload, null, 2);
}

export function createRequestBodyPanel(get, notice, active = () => true) {
  const $ = id => document.getElementById(id);
  const view = { recordId: null, key: null, data: null, loading: null };

  function render() {
    if (!active()) return;
    const element = $('request-code');
    const data = view.data;
    if (!data) {
      element.textContent = view.recordId ? '正在读取完整请求体…' : '请求到达后，完整 JSON 请求体会显示在这里。';
      return;
    }
    if (!data.request_complete) {
      element.textContent = '请求体尚未读完。';
      return;
    }
    const text = requestBodyText(data);
    if (data.payload != null && text.length <= HIGHLIGHT_CHARS) element.innerHTML = highlightJson(data.payload, false);
    else element.textContent = text || '本次正文为空。';
  }

  async function load(record) {
    const id = record?.id ?? null;
    if (id !== view.recordId) {
      Object.assign(view, { recordId: id, key: null, data: null });
      $('request-code').scrollTop = 0;
      render();
    }
    if (!id) return;
    // The request body is fixed once received; response progress does not need a reload.
    const key = id + ':' + record.request_bytes + ':' + record.request_complete;
    if (view.key === key || view.loading === key) return;
    view.loading = key;
    try {
      const data = await get('/api/captures/' + id + '/request-body');
      if (view.recordId !== id) return;
      const top = $('request-code').scrollTop;
      view.data = data; view.key = key;
      render();
      $('request-code').scrollTop = top;
    } catch (error) {
      if (view.recordId === id) notice('读取完整请求体失败：' + error.message, true);
    } finally {
      if (view.loading === key) view.loading = null;
    }
  }

  return { load, rerender: render, current: () => view.data };
}
