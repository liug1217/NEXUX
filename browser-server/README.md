# NEXUX 雲端瀏覽器服務

沒裝「NEXUX 瀏覽器助手」的人，NEXUX-1 會改用這個服務：在 CEO 的電腦用 Chrome（無視窗、獨立設定檔）開網頁，畫面即時串流到 ai.nexuxai.net 右側面板，使用者接手時可以直接在畫面上點擊、捲動、打字。

## 啟動

```powershell
cd browser-server
npm install
node server.js
```

服務只聽本機 `127.0.0.1:8787`，再由 Tailscale Funnel 對外：

```powershell
tailscale funnel --bg 8787
```

對外網址是 `https://node-1.tailfdfee1.ts.net`，NEXUX.html 裡的 `CLOUD_WS` 指向它。關閉對外：`tailscale funnel --https=443 off`。

## 安全規則

- 只接受 ai.nexuxai.net 和本機開發網頁的連線。
- 同一個 IP 最多同時 2 個、一分鐘最多開 10 次；全部最多同時 4 個（i5-6400）。
- 每個連線都是全新的無痕環境，關掉就清空；閒置 5 分鐘或用滿 20 分鐘自動關閉。
- 不能連到這台電腦或家裡區網（localhost、192.168.x.x、Tailscale 內網等），不能開 http/https 以外的網址，不能下載檔案。
- 封鎖名單網站一律擋下；不在密碼和付款欄位代為輸入；驗證碼交給使用者。

## 限制

- 「連線來源」可以被非瀏覽器的程式偽造，真正擋住陌生人要等 NEXUX 有帳號登入後，改成驗證登入憑證。
- 搜尋引擎常對伺服器上的瀏覽器出驗證碼，這時交給使用者親自完成。
- 電腦關機或沒執行 `node server.js` 時，網站會自動退回示範模式。
