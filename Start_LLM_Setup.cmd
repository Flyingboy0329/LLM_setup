@echo off
chcp 65001 >nul
cd /d "%~dp0"
if exist "Ahpan_LLM_Setup_Tool_v1.1.5.exe" (
    start "" "Ahpan_LLM_Setup_Tool_v1.1.5.exe"
    exit /b 0
)
if not exist ".venv\Scripts\python.exe" (
    echo [LLM_Setup] First-time setup: installing dependencies into .venv ...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERROR] Python 3.10+ is required in PATH.
        pause
        exit /b 1
    )
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
)
start "" ".venv\Scripts\pythonw.exe" "gui\app_window.py"
