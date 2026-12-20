// NEXUX 瀏覽器助手：在使用者的 Chrome 裡替 NEXUX-1 操作網頁。
// 安全規則（和 NEXUX 網頁上的規則一致，這裡再擋一次）：
//   1. 只接受 NEXUX 網頁（bridge.js）送來的指令。
//   2. 只操作自己開的「NEXUX-1」視窗，不讀、不碰使用者其他分頁。
//   3. 封鎖名單上的網站（詐騙、盜版）一律不開；中途被導過去也會擋下。
//   4. 不在密碼、信用卡欄位輸入任何東西；遇到登入、付款交給使用者。

const ALLOWED_ORIGINS = ['https://ai.nexuxai.net', 'http://localhost', 'http://127.0.0.1'];
// 封鎖名單：先放示範網域，之後改接 165 反詐騙公布的清單等正式來源
const BLOCKED_HOSTS = ['scam-invest.example.net', 'free-movies.example.net'];
const SEARCH_URL = 'https://www.google.com/search?hl=zh-TW&q=';

function hostOf(url) { try { return new URL(url).hostname.toLowerCase(); } catch (e) { return ''; } }
function isBlocked(url) {
  const h = hostOf(url);
  return !!h && BLOCKED_HOSTS.some((b) => h === b || h.endsWith('.' + b));
}
function allowedSender(sender) {
  const u = sender.url || (sender.tab && sender.tab.url) || '';
  let origin = '';
  try { origin = new URL(u).origin; } catch (e) { return false; }
  return ALLOWED_ORIGINS.some((o) => origin === o || origin.startsWith(o + ':'));
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/* ---------- 每個 NEXUX 頁面對應一個 NEXUX-1 視窗（service worker 可能被關掉，所以存在 session storage） ---------- */
async function getSession(ownerTabId) {
  const k = 's' + ownerTabId;
  const o = await chrome.storage.session.get(k);
  return o[k] || null;
}
async function setSession(ownerTabId, s) {
  const k = 's' + ownerTabId;
  if (s) await chrome.storage.session.set({ [k]: s }); else await chrome.storage.session.remove(k);
}
async function aiTabOf(ownerTabId) {
  const s = await getSession(ownerTabId);
  if (!s) return null;
  try { const t = await chrome.tabs.get(s.tabId); return t; } catch (e) { await setSession(ownerTabId, null); return null; }
}
async function requireTab(ownerTabId) {
  const t = await aiTabOf(ownerTabId);
  if (!t) throw new Error('NEXUX-1 的視窗已經關閉');
  return t;
}
async function isAiTab(tabId) {
  const all = await chrome.storage.session.get(null);
  return Object.values(all).some((s) => s && s.tabId === tabId);
}

function waitComplete(tabId, ms = 20000) {
  return new Promise((resolve) => {
    let done = false;
    const fin = () => { if (done) return; done = true; chrome.tabs.onUpdated.removeListener(l); clearTimeout(t); resolve(); };
    const l = (id, info) => { if (id === tabId && info.status === 'complete') fin(); };
    chrome.tabs.onUpdated.addListener(l);
    const t = setTimeout(fin, ms);
    setTimeout(() => { chrome.tabs.get(tabId).then((tb) => { if (tb.status === 'complete') fin(); }).catch(fin); }, 400);
  });
}

/* ---------- 在網頁裡執行的函式（會被 chrome.scripting 注入到 NEXUX-1 的分頁） ---------- */
function pageRead() {
  const vis = (el) => {
    const r = el.getBoundingClientRect();
    if (r.width < 2 || r.height < 2) return false;
    const st = getComputedStyle(el);
    return st.visibility !== 'hidden' && st.display !== 'none';
  };
  const clean = (s) => String(s || '').replace(/\s+/g, ' ').trim();
  document.querySelectorAll('[data-nexux-i]').forEach((el) => el.removeAttribute('data-nexux-i'));
  const items = [];
  let n = 0;
  const isSearch = /(^|\.)google\.[a-z.]+$/.test(location.hostname) && location.pathname === '/search';
  document.querySelectorAll('a[href], button, input, textarea, select, [role="button"], [role="link"]').forEach((el) => {
    if (items.length >= 80 || !vis(el)) return;
    const tag = el.tagName.toLowerCase();
    let text = clean(el.innerText || el.value || el.getAttribute('aria-label') || el.getAttribute('placeholder') || el.title);
    const href = tag === 'a' ? el.href : '';
    let kind = tag === 'a' ? 'link' : (tag === 'input' || tag === 'textarea' || tag === 'select') ? 'field' : 'button';
    if (isSearch && tag === 'a' && el.querySelector('h3')) {
      kind = 'result';
      text = clean(el.querySelector('h3').innerText);
      if (/(^|\.)google\./.test(new URL(href, location.href).hostname)) return;
    }
    if (!text && kind !== 'field') return;
    el.setAttribute('data-nexux-i', String(++n));
    items.push({ i: n, kind, tag, text: text.slice(0, 120), href, type: el.type || '' });
  });
  // 取正文：先找內文區塊，再挑裡面的段落，避開選單、工具列這些介面文字
  const main = document.querySelector('#mw-content-text, article, main, [role="main"]') || document.body;
  const paras = [...main.querySelectorAll('p, li, h1, h2, h3')]
    .filter((el) => !el.closest('nav, header, footer, aside, [role="navigation"], .toc, #toc') && vis(el))
    .map((el) => clean(el.innerText))
    .filter((t) => t.length >= 20);
  const text = paras.length >= 2 ? paras.join('\n') : clean(main ? main.innerText : '');
  return {
    url: location.href,
    title: document.title,
    text: text.slice(0, 6000),
    items,
    // 驗證碼（證明你不是機器人）：NEXUX-1 不會代為作答，交給使用者
    isCaptcha: /\/sorry\//.test(location.pathname) ||
      !!document.querySelector('iframe[src*="recaptcha"], iframe[src*="hcaptcha"], iframe[src*="challenges.cloudflare.com"], #challenge-form'),
    hasPassword: !!document.querySelector('input[type="password"]'),
    hasPayment: !!document.querySelector('input[autocomplete^="cc-"], input[name*="card" i], input[id*="card" i], input[name*="cvc" i], input[name*="cvv" i]')
  };
}
function pageClick(i) {
  const el = document.querySelector('[data-nexux-i="' + i + '"]');
  if (!el) return { ok: false, error: '找不到要點的地方（頁面可能已經變了）' };
  el.scrollIntoView({ block: 'center' });
  if (el.tagName === 'A') el.removeAttribute('target');   // 在同一個分頁開啟
  el.click();
  return { ok: true, href: el.href || '' };
}
function pageType(i, text) {
  const el = document.querySelector('[data-nexux-i="' + i + '"]');
  if (!el) return { ok: false, error: '找不到輸入框' };
  const ac = (el.getAttribute('autocomplete') || '').toLowerCase();
  const nm = ((el.name || '') + ' ' + (el.id || '')).toLowerCase();
  if (el.type === 'password' || ac.startsWith('cc-') || ac.includes('password') || /card|cvc|cvv/.test(nm)) {
    return { ok: false, error: '這是密碼或付款欄位，NEXUX-1 不會輸入，請你親自操作' };
  }
  el.focus();
  const proto = el.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
  const setter = Object.getOwnPropertyDescriptor(proto, 'value').set;
  setter.call(el, text);
  el.dispatchEvent(new Event('input', { bubbles: true }));
  el.dispatchEvent(new Event('change', { bubbles: true }));
  return { ok: true };
}
function pageScroll(dy) { window.scrollBy({ top: dy, behavior: 'instant' }); return { y: window.scrollY }; }

async function run(tabId, func, args) {
  const [r] = await chrome.scripting.executeScript({ target: { tabId }, func, args: args || [] });
  return r && r.result;
}
async function info(tab) {
  const t = await chrome.tabs.get(tab.id);
  return { url: t.url || '', title: t.title || '' };
}

/* ---------- 指令 ---------- */
const handlers = {
  async hello() { return { version: chrome.runtime.getManifest().version }; },

  async open(owner, { url }) {
    if (!/^https?:\/\//i.test(url || '')) throw new Error('只能開啟 http 或 https 網址');
    if (isBlocked(url)) throw new Error('這個網站在封鎖名單上（詐騙或盜版），NEXUX-1 不會開啟');
    let tab = await aiTabOf(owner);
    if (tab) {
      await chrome.tabs.update(tab.id, { url });
    } else {
      // 開一個獨立的「NEXUX-1」視窗，不打擾你正在用的分頁
      let win;
      // 寬度接近 NEXUX 右側面板的兩倍，傳回來的畫面縮小後字還看得清楚
      try { win = await chrome.windows.create({ url, focused: false, type: 'normal', width: 960, height: 900 }); }
      catch (e) { win = await chrome.windows.create({ url, focused: false, type: 'normal' }); }
      tab = win.tabs[0];
      await setSession(owner, { tabId: tab.id, windowId: win.id });
    }
    await waitComplete(tab.id);
    await sleep(300);
    return info(tab);
  },

  async search(owner, { q }) { return handlers.open(owner, { url: SEARCH_URL + encodeURIComponent(q || '') }); },

  async read(owner) {
    const tab = await requireTab(owner);
    return run(tab.id, pageRead);
  },

  async click(owner, { i }) {
    const tab = await requireTab(owner);
    const before = (await chrome.tabs.get(tab.id)).url;
    const r = await run(tab.id, pageClick, [i]);
    if (!r || !r.ok) throw new Error((r && r.error) || '點擊失敗');
    if (r.href && isBlocked(r.href)) throw new Error('這個連結在封鎖名單上，已擋下');
    await sleep(700);
    const t = await chrome.tabs.get(tab.id);
    if (t.status === 'loading' || t.url !== before) await waitComplete(tab.id);
    await sleep(300);
    return info(tab);
  },

  async type(owner, { i, text }) {
    const tab = await requireTab(owner);
    const r = await run(tab.id, pageType, [i, String(text || '')]);
    if (!r || !r.ok) throw new Error((r && r.error) || '輸入失敗');
    return info(tab);
  },

  async scroll(owner, { dy }) {
    const tab = await requireTab(owner);
    return run(tab.id, pageScroll, [Number(dy) || 600]);
  },

  async shot(owner) {
    const tab = await requireTab(owner);
    try {
      const data = await chrome.tabs.captureVisibleTab(tab.windowId, { format: 'jpeg', quality: 60 });
      return { data };
    } catch (e) {
      return { data: '', error: String(e && e.message || e) };   // 擷取失敗時，NEXUX 改用文字顯示
    }
  },

  // 使用者「接手」：把 NEXUX-1 的視窗叫到最前面
  async focus(owner) {
    const tab = await requireTab(owner);
    await chrome.windows.update(tab.windowId, { focused: true, state: 'normal' });
    await chrome.tabs.update(tab.id, { active: true });
    return info(tab);
  },

  async close(owner) {
    const tab = await aiTabOf(owner);
    if (tab) { await chrome.windows.remove(tab.windowId).catch(() => {}); await setSession(owner, null); }
    return {};
  }
};

chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  if (!msg || msg.type !== 'nexux') return false;
  if (!sender.tab || !allowedSender(sender)) { sendResponse({ ok: false, error: '只接受 NEXUX 網頁的指令' }); return false; }
  const h = handlers[msg.cmd];
  if (!h) { sendResponse({ ok: false, error: '不認得的指令：' + msg.cmd }); return false; }
  Promise.resolve(h(sender.tab.id, msg.args || {}))
    .then((data) => sendResponse({ ok: true, data }))
    .catch((e) => sendResponse({ ok: false, error: String(e && e.message || e) }));
  return true;   // 非同步回覆
});

/* ---------- NEXUX 頁面的連線：用來通知「NEXUX-1 的視窗被關掉了」 ---------- */
const ports = new Map();   // ownerTabId → port
chrome.runtime.onConnect.addListener((port) => {
  if (port.name !== 'nexux' || !port.sender || !port.sender.tab || !allowedSender(port.sender)) { port.disconnect(); return; }
  const owner = port.sender.tab.id;
  ports.set(owner, port);
  port.onDisconnect.addListener(() => { if (ports.get(owner) === port) ports.delete(owner); });
});
chrome.tabs.onRemoved.addListener(async (tabId) => {
  const all = await chrome.storage.session.get(null);
  for (const [k, s] of Object.entries(all)) {
    if (s && s.tabId === tabId) {
      await chrome.storage.session.remove(k);
      const p = ports.get(Number(k.slice(1)));
      if (p) p.postMessage({ type: 'closed' });
    }
  }
});

/* ---------- 中途被導到封鎖網站（例如轉址）也擋下 ---------- */
chrome.tabs.onUpdated.addListener(async (tabId, change) => {
  if (!change.url || !isBlocked(change.url)) return;
  if (!(await isAiTab(tabId))) return;
  chrome.tabs.update(tabId, { url: chrome.runtime.getURL('blocked.html') + '#' + encodeURIComponent(hostOf(change.url)) });
});
