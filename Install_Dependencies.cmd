@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo [LLM_Setup] Creating Python virtual environment (.venv)...
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Python 3.10+ not found in PATH. Please install Python 3.10+ first.
        pause
        exit /b 1
    )
)
echo [LLM_Setup] Installing dependencies...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
echo [LLM_Setup] Done! You can now run Start_LLM_Setup.cmd
pause
