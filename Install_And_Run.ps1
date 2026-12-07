$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

Write-Host "[1/4] Checking Python..." -ForegroundColor Cyan
if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    Write-Error "Python 3.10+ not found. Install Python from https://www.python.org/downloads/ and check 'Add Python to PATH'."
}

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Write-Host "[2/4] Creating .venv..." -ForegroundColor Cyan
    python -m venv .venv
}

Write-Host "[3/4] Installing Python dependencies (including PyQt6, huggingface_hub, nanobot-ai, pythonnet)..." -ForegroundColor Cyan
& ".venv\Scripts\python.exe" -m pip install --upgrade pip --quiet
& ".venv\Scripts\python.exe" -m pip install -r requirements.txt

if (-not (Test-Path "llama-server.exe")) {
    Write-Host "[4/4] Downloading latest llama.cpp Windows CUDA engine from GitHub..." -ForegroundColor Cyan
    & ".venv\Scripts\python.exe" -c "from pathlib import Path; from core.llama_updater import fetch_latest_llama_cuda_release, download_and_extract_llama_release; rel = fetch_latest_llama_cuda_release('cuda-13.5-x64'); print('Downloading', rel['tag'], rel['asset_name']); download_and_extract_llama_release(rel['url'], Path('.'), progress_cb=print)"
} else {
    Write-Host "[4/4] llama-server.exe already present." -ForegroundColor Green
}

Write-Host "Launching LLM_Setup Tool..." -ForegroundColor Green
Start-Process -FilePath ".venv\Scripts\pythonw.exe" -ArgumentList "gui\app_window.py" -WorkingDirectory $PSScriptRoot
