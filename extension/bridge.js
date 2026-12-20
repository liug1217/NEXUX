// 只在 NEXUX 的網頁上執行：把網頁送來的指令轉給擴充功能，再把結果送回網頁。
// 其他網站看不到也叫不動這個擴充功能。
(() => {
  const ORIGIN = location.origin;
  let port = null;

  function post(data) { window.postMessage(data, '/'); }
  function hello() { post({ nexux: 'ext-hello', version: chrome.runtime.getManifest().version }); }
  function connect() {
    if (port) return;
    try {
      port = chrome.runtime.connect({ name: 'nexux' });
      port.onMessage.addListener((m) => post(Object.assign({ nexux: 'ext-event' }, m)));
      port.onDisconnect.addListener(() => { port = null; });
    } catch (e) { port = null; }
  }

  window.addEventListener('message', (e) => {
    if (e.source !== window || e.origin !== ORIGIN) return;
    const d = e.data;
    if (!d || typeof d !== 'object') return;
    if (d.nexux === 'ext-ping') { hello(); return; }
    if (d.nexux !== 'ext-req' || typeof d.cmd !== 'string') return;
    connect();
    try {
      chrome.runtime.sendMessage({ type: 'nexux', cmd: d.cmd, args: d.args || {} }, (res) => {
        const err = chrome.runtime.lastError;
        post({
          nexux: 'ext-res', id: d.id,
          ok: !err && !!res && res.ok,
          data: res && res.data,
          error: err ? err.message : (res && res.error) || ''
        });
      });
    } catch (err) {
      post({ nexux: 'ext-res', id: d.id, ok: false, error: '擴充功能已更新，請重新整理 NEXUX 頁面' });
    }
  });

  hello();
  document.addEventListener('DOMContentLoaded', hello);
})();
