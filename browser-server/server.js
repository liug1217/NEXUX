// NEXUX 雲端瀏覽器服務
// 在這台電腦用 Chrome（無視窗模式、獨立的設定檔）替 NEXUX-1 開網頁，
// 畫面即時串流到 ai.nexuxai.net 右側的瀏覽器面板；使用者接手時可以直接在畫面上點擊、捲動、打字。
//
// 安全規則：
//   1. 只接受 NEXUX 網頁（ai.nexuxai.net、本機開發用的 localhost）發起的連線。
//   2. 每個連線一個全新的無痕環境，關掉就清空，不會留下別人的登入狀態。
//   3. 不准連到這台電腦或家裡區網（localhost、192.168.x.x、Tailscale 內網等），避免被拿來入侵內部設備。
//   4. 封鎖名單網站（詐騙、盜版）一律擋下；不准下載檔案；彈出視窗改成在同一頁開。
//   5. 同時連線數、閒置時間、單次使用時間都有上限。

const http = require('http');
const net = require('net');
const dns = require('dns').promises;
const path = require('path');
const { WebSocketServer } = require('ws');
const puppeteer = require('puppeteer-core');
const { pageRead, pageClick, pageType, pageScroll } = require('./page-tools');

const PORT = Number(process.env.PORT || 8787);
const CHROME = process.env.CHROME_PATH || 'C:/Program Files/Google/Chrome/Application/chrome.exe';
const ALLOWED_ORIGINS = ['https://ai.nexuxai.net', 'http://localhost', 'http://127.0.0.1'];
const MAX_SESSIONS = Number(process.env.MAX_SESSIONS || 4);   // i5-6400 四執行緒，先開 4 個
const IDLE_MS = 5 * 60 * 1000;      // 5 分鐘沒動作就關閉
const MAX_MS = 20 * 60 * 1000;      // 一次最多用 20 分鐘
const VIEW = { width: 820, height: 1000 };
const SEARCH_URL = 'https://html.duckduckgo.com/html/?kl=tw-tzh&q=';
// 封鎖名單：先放示範網域，之後改接 165 反詐騙公布的清單等正式來源
const BLOCKED_HOSTS = ['scam-invest.example.net', 'free-movies.example.net'];

const log = (...a) => console.log(new Date().toISOString().slice(11, 19), ...a);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/* ---------- 網址檢查 ---------- */
function isBlockedHost(h) {
  h = (h || '').toLowerCase();
  return BLOCKED_HOSTS.some((b) => h === b || h.endsWith('.' + b));
}
function privIp(ip) {
  if (net.isIPv4(ip)) {
    const [a, b] = ip.split('.').map(Number);
    return a === 0 || a === 10 || a === 127 || a >= 224 || (a === 169 && b === 254) ||
      (a === 172 && b >= 16 && b <= 31) || (a === 192 && b === 168) || (a === 100 && b >= 64 && b <= 127);
  }
  const l = ip.toLowerCase();
  if (l.startsWith('::ffff:')) return privIp(l.slice(7));
  return l === '::1' || l === '::' || l.startsWith('fc') || l.startsWith('fd') || l.startsWith('fe80');
}
const dnsCache = new Map();
async function isPrivateHost(host) {
  const h = (host || '').replace(/^\[|\]$/g, '').toLowerCase();
  if (!h) return true;
  if (h === 'localhost' || /\.(localhost|local|internal|lan|home|ts\.net)$/.test(h)) return true;
  if (net.isIP(h)) return privIp(h);
  if (dnsCache.has(h)) return dnsCache.get(h);
  let r = false;
  try { r = (await dns.lookup(h, { all: true })).some((a) => privIp(a.address)); } catch (e) { r = false; }
  dnsCache.set(h, r);
  setTimeout(() => dnsCache.delete(h), 60000);
  return r;
}
const blockedPage = (host, why) => '<!DOCTYPE html><meta charset="utf-8"><title>NEXUX 已封鎖</title>' +
  '<body style="margin:0;min-height:100vh;display:grid;place-items:center;font-family:system-ui,\'Microsoft JhengHei\',sans-serif;background:#fff;color:#1f1f1f">' +
  '<div style="max-width:440px;padding:24px;text-align:center"><h1 style="font-size:22px">NEXUX 已封鎖這個網站</h1>' +
  '<p style="color:#5f5f5f;line-height:1.7">' + String(host).replace(/[<>&"]/g, '') + ' ' + why + '</p></div>';

/* ---------- 瀏覽器 ---------- */
let browserP = null;
function getBrowser() {
  if (!browserP) {
    browserP = puppeteer.launch({
      executablePath: CHROME,
      headless: true,
      userDataDir: path.join(__dirname, '.profile'),   // 獨立的設定檔，不碰任何人的 Chrome
      defaultViewport: VIEW,
      args: ['--no-first-run', '--no-default-browser-check', '--lang=zh-TW', '--disable-dev-shm-usage', '--mute-audio']
    }).then((b) => {
      b.on('disconnected', () => { log('chrome closed'); browserP = null; });
      return b;
    });
  }
  return browserP;
}

/* ---------- 連線 ---------- */
const sessions = new Set();

class Session {
  constructor(ws) {
    this.ws = ws;
    this.t0 = Date.now();
    this.last = Date.now();
    this.closed = false;
  }
  send(o) {
    if (this.ws.readyState !== 1) return;
    if (o.t === 'frame' && this.ws.bufferedAmount > 2 * 1024 * 1024) return;   // 網路塞住時略過畫面，不堆積
    this.ws.send(JSON.stringify(o));
  }
  async start() {
    const browser = await getBrowser();
    this.ctx = await browser.createBrowserContext();   // 全新的無痕環境
    this.page = await this.ctx.newPage();
    await this.page.setViewport(VIEW);
    const p = this.page;
    // 不准下載檔案
    try {
      const bc = await browser.target().createCDPSession();
      await bc.send('Browser.setDownloadBehavior', { behavior: 'deny', browserContextId: this.ctx.id });
      await bc.detach();
    } catch (e) {}
    // 每個請求都檢查：內網、封鎖名單、非 http(s)
    await p.setRequestInterception(true);
    p.on('request', async (req) => {
      let u;
      try { u = new URL(req.url()); } catch (e) { return req.abort().catch(() => {}); }
      if (u.protocol === 'data:' || u.protocol === 'blob:') return req.continue().catch(() => {});
      const nav = req.isNavigationRequest() && req.frame() === p.mainFrame();
      let why = '';
      if (u.protocol !== 'http:' && u.protocol !== 'https:') why = '不是一般網址';
      else if (isBlockedHost(u.hostname)) why = '被列為詐騙或盜版網站，NEXUX-1 不會前往。';
      else if (await isPrivateHost(u.hostname)) why = '是內部網路位址，NEXUX 的雲端瀏覽器不能連過去。';
      if (!why) return req.continue().catch(() => {});
      if (nav) return req.respond({ status: 200, contentType: 'text/html; charset=utf-8', body: blockedPage(u.hostname, why) }).catch(() => {});
      return req.abort().catch(() => {});
    });
    p.on('dialog', (d) => d.dismiss().catch(() => {}));
    // 彈出視窗、另開分頁：關掉，改在同一頁開
    this.ctx.on('targetcreated', async (t) => {
      if (t.type() !== 'page') return;
      const np = await t.page().catch(() => null);
      if (!np || np === p) return;
      const url = t.url();
      await np.close().catch(() => {});
      if (/^https?:/.test(url)) p.goto(url, { waitUntil: 'domcontentloaded', timeout: 20000 }).catch(() => {});
    });
    p.on('framenavigated', async (f) => {
      if (f !== p.mainFrame()) return;
      await sleep(50);
      this.send({ t: 'nav', url: p.url(), title: await p.title().catch(() => '') });
    });
    p.on('load', async () => this.send({ t: 'nav', url: p.url(), title: await p.title().catch(() => '') }));
    // 即時畫面：畫面有變化才送
    this.cdp = await p.createCDPSession();
    this.cdp.on('Page.screencastFrame', (f) => {
      this.send({ t: 'frame', data: f.data, w: Math.round(f.metadata.deviceWidth), h: Math.round(f.metadata.deviceHeight) });
      this.cdp.send('Page.screencastFrameAck', { sessionId: f.sessionId }).catch(() => {});
    });
    await this.cdp.send('Page.startScreencast', { format: 'jpeg', quality: 60, maxWidth: VIEW.width, maxHeight: VIEW.height, everyNthFrame: 1 });
    await p.goto('about:blank');
  }
  async info() { return { url: this.page.url(), title: await this.page.title().catch(() => '') }; }
  async waitSettled(before) {
    await sleep(600);
    if (this.page.url() !== before) {
      await this.page.waitForNavigation({ waitUntil: 'domcontentloaded', timeout: 15000 }).catch(() => {});
    }
    await sleep(400);
  }
  async cmd(cmd, a) {
    const p = this.page;
    switch (cmd) {
      case 'open': {
        if (!/^https?:\/\//i.test(a.url || '')) throw new Error('只能開啟 http 或 https 網址');
        const h = new URL(a.url).hostname;
        if (isBlockedHost(h)) throw new Error('這個網站在封鎖名單上（詐騙或盜版），NEXUX-1 不會開啟');
        if (await isPrivateHost(h)) throw new Error('這是內部網路位址，雲端瀏覽器不能連過去');
        await p.goto(a.url, { waitUntil: 'domcontentloaded', timeout: 25000 }).catch((e) => { if (!/timeout/i.test(e.message)) throw e; });
        await sleep(500);
        return this.info();
      }
      case 'search': return this.cmd('open', { url: SEARCH_URL + encodeURIComponent(a.q || '') });
      case 'read': return p.evaluate(pageRead);
      case 'click': {
        const before = p.url();
        const r = await p.evaluate(pageClick, a.i);
        if (!r || !r.ok) throw new Error((r && r.error) || '點擊失敗');
        await this.waitSettled(before);
        return this.info();
      }
      case 'type': {
        const r = await p.evaluate(pageType, a.i, String(a.text || ''));
        if (!r || !r.ok) throw new Error((r && r.error) || '輸入失敗');
        return this.info();
      }
      case 'scroll': return p.evaluate(pageScroll, Number(a.dy) || 700);
      case 'back': await p.goBack({ waitUntil: 'domcontentloaded', timeout: 15000 }).catch(() => {}); return this.info();
      case 'forward': await p.goForward({ waitUntil: 'domcontentloaded', timeout: 15000 }).catch(() => {}); return this.info();
      case 'reload': await p.reload({ waitUntil: 'domcontentloaded', timeout: 15000 }).catch(() => {}); return this.info();
      case 'shot': return { data: 'data:image/jpeg;base64,' + await p.screenshot({ type: 'jpeg', quality: 60, encoding: 'base64' }) };
      default: throw new Error('不認得的指令：' + cmd);
    }
  }
  // 使用者接手時的操作：座標是雲端瀏覽器畫面上的像素
  async input(a) {
    const p = this.page;
    const x = Math.max(0, Math.min(VIEW.width, Number(a.x) || 0));
    const y = Math.max(0, Math.min(VIEW.height, Number(a.y) || 0));
    if (a.kind === 'click') await p.mouse.click(x, y);
    else if (a.kind === 'move') await p.mouse.move(x, y);
    else if (a.kind === 'wheel') { await p.mouse.move(x, y); await p.mouse.wheel({ deltaX: Number(a.dx) || 0, deltaY: Number(a.dy) || 0 }); }
    else if (a.kind === 'key') {
      const ok = ['Enter', 'Backspace', 'Tab', 'Escape', 'Delete', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Home', 'End', 'PageUp', 'PageDown', 'Space'];
      if (ok.includes(a.key)) await p.keyboard.press(a.key === 'Space' ? ' ' : a.key);
    } else if (a.kind === 'text') await p.keyboard.type(String(a.text || '').slice(0, 500));
  }
  async close() {
    if (this.closed) return;
    this.closed = true;
    sessions.delete(this);
    try { await this.cdp.send('Page.stopScreencast'); } catch (e) {}
    try { await this.ctx.close(); } catch (e) {}
    try { this.ws.close(); } catch (e) {}
    log('session closed, now', sessions.size);
  }
}

/* ---------- HTTP + WebSocket ---------- */
function originOk(o) {
  if (!o) return false;
  return ALLOWED_ORIGINS.some((a) => o === a || o.startsWith(a + ':'));
}
const server = http.createServer((req, res) => {
  const o = req.headers.origin;
  if (originOk(o)) res.setHeader('Access-Control-Allow-Origin', o);
  if (req.url === '/health') {
    res.writeHead(200, { 'content-type': 'application/json' });
    res.end(JSON.stringify({ ok: true, sessions: sessions.size, max: MAX_SESSIONS }));
    return;
  }
  res.writeHead(404); res.end();
});
const wss = new WebSocketServer({ server, path: '/ws', maxPayload: 64 * 1024 });
// 來源 IP（經過 Tailscale Funnel 時從 X-Forwarded-For 取得）
function clientIp(req) {
  const f = String(req.headers['x-forwarded-for'] || '').split(',')[0].trim();
  return f || req.socket.remoteAddress || '';
}
const PER_IP = 2;                       // 同一個 IP 最多同時 2 個
const recent = new Map();               // IP → 最近一分鐘的連線時間
wss.on('connection', async (ws, req) => {
  if (!originOk(req.headers.origin)) { ws.close(1008, 'origin'); return; }
  const ip = clientIp(req);
  const now = Date.now();
  const hits = (recent.get(ip) || []).filter((t) => now - t < 60000);
  hits.push(now); recent.set(ip, hits);
  const sameIp = [...sessions].filter((x) => x.ip === ip).length;
  if (hits.length > 10 || sameIp >= PER_IP) {
    ws.send(JSON.stringify({ t: 'error', error: '開啟雲端瀏覽器太頻繁，請稍後再試' }));
    ws.close(); return;
  }
  if (sessions.size >= MAX_SESSIONS) {
    ws.send(JSON.stringify({ t: 'error', error: '雲端瀏覽器目前使用的人太多，請稍後再試' }));
    ws.close(); return;
  }
  const s = new Session(ws);
  s.ip = ip;
  sessions.add(s);
  log('session open, now', sessions.size);
  ws.on('close', () => s.close());
  try { await s.start(); }
  catch (e) { log('start failed', e.message); s.send({ t: 'error', error: '雲端瀏覽器啟動失敗' }); s.close(); return; }
  s.send({ t: 'hello', view: VIEW, idleMs: IDLE_MS, maxMs: MAX_MS });
  ws.on('message', async (raw) => {
    let m;
    try { m = JSON.parse(raw); } catch (e) { return; }
    s.last = Date.now();
    if (m.t === 'input') { s.input(m).catch(() => {}); return; }
    if (m.t !== 'cmd') return;
    try { s.send({ t: 'res', id: m.id, ok: true, data: await s.cmd(m.cmd, m.args || {}) }); }
    catch (e) { s.send({ t: 'res', id: m.id, ok: false, error: String(e && e.message || e) }); }
  });
});
setInterval(() => {
  const now = Date.now();
  for (const [ip, hs] of recent) if (!hs.some((t) => now - t < 60000)) recent.delete(ip);
  for (const s of sessions) {
    if (now - s.last > IDLE_MS || now - s.t0 > MAX_MS) { s.send({ t: 'error', error: '雲端瀏覽器閒置太久，已自動關閉' }); s.close(); }
  }
}, 15000);

server.listen(PORT, '127.0.0.1', () => log('NEXUX 雲端瀏覽器服務：http://127.0.0.1:' + PORT + '（WebSocket /ws）'));
getBrowser().then(() => log('chrome ready')).catch((e) => log('chrome failed', e.message));
