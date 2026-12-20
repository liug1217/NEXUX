// 在網頁裡執行的函式（和 extension/background.js 裡的同一套規則）。
// 這些函式會被序列化後送進雲端瀏覽器的分頁執行，所以不能用到外面的變數。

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
  const host = location.hostname;
  const isGoogle = /(^|\.)google\.[a-z.]+$/.test(host) && location.pathname === '/search';
  const isDDG = /(^|\.)duckduckgo\.com$/.test(host);
  document.querySelectorAll('a[href], button, input, textarea, select, [role="button"], [role="link"]').forEach((el) => {
    if (items.length >= 80 || !vis(el)) return;
    const tag = el.tagName.toLowerCase();
    let text = clean(el.innerText || el.value || el.getAttribute('aria-label') || el.getAttribute('placeholder') || el.title);
    let href = tag === 'a' ? el.href : '';
    let kind = tag === 'a' ? 'link' : (tag === 'input' || tag === 'textarea' || tag === 'select') ? 'field' : 'button';
    if (isGoogle && tag === 'a' && el.querySelector('h3')) {
      kind = 'result';
      text = clean(el.querySelector('h3').innerText);
      if (/(^|\.)google\./.test(new URL(href, location.href).hostname)) return;
    }
    if (isDDG && tag === 'a' && el.classList.contains('result__a')) {
      kind = 'result';
      try { const u = new URL(href, location.href); const real = u.searchParams.get('uddg'); if (real) href = real; } catch (e) {}
    }
    if (!text && kind !== 'field') return;
    el.setAttribute('data-nexux-i', String(++n));
    items.push({ i: n, kind, tag, text: text.slice(0, 120), href, type: el.type || '' });
  });
  const main = document.querySelector('#mw-content-text, article, main, [role="main"]') || document.body;
  const paras = main ? [...main.querySelectorAll('p, li, h1, h2, h3')]
    .filter((el) => !el.closest('nav, header, footer, aside, [role="navigation"], .toc, #toc') && vis(el))
    .map((el) => clean(el.innerText))
    .filter((t) => t.length >= 20) : [];
  const text = paras.length >= 2 ? paras.join('\n') : clean(main ? main.innerText : '');
  return {
    url: location.href,
    title: document.title,
    text: text.slice(0, 6000),
    items,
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
  if (el.tagName === 'A') el.removeAttribute('target');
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
  Object.getOwnPropertyDescriptor(proto, 'value').set.call(el, text);
  el.dispatchEvent(new Event('input', { bubbles: true }));
  el.dispatchEvent(new Event('change', { bubbles: true }));
  return { ok: true };
}

function pageScroll(dy) { window.scrollBy({ top: dy, behavior: 'instant' }); return { y: window.scrollY }; }

module.exports = { pageRead, pageClick, pageType, pageScroll };
