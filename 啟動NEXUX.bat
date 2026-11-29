@echo off
chcp 65001 >nul
cd /d "%~dp0"
start "NEXUXAI 帳號與聊天室伺服器" python -m uvicorn server.app:app --host 127.0.0.1 --port 8791 --no-access-log
start "" http://127.0.0.1:8790
python scripts\serve.py %*
pause
