@echo off
chcp 65001 >nul
title 強制關閉 ngrok 隧道工具

echo ===================================================
echo 🛡️  正在掃描並強制終止所有背景執行的 ngrok 進程...
echo ===================================================
echo.

:: 強制殺掉所有的 ngrok.exe 進程 (/F 矩陣強制, /T 包含子進程)
taskkill /F /T /IM ngrok.exe >nul 2>&1

if %errorlevel% equ 0 (
    echo [✅ 成功] 已徹底清退所有運作中的 ngrok 進程！
    echo [💡 提示] 你的 ngrok 網址鎖定已解除，現在可以重新點擊啟動穿透了。
) else (
    echo [ℹ️ 資訊] 背景目前沒有發現任何正在執行的 ngrok 進程。
)

echo.
echo ===================================================
echo 請按任意鍵結束本視窗...
pause >nul