# ⚡ Ahpan LLM_Setup Tool (v1.1.5 ARTIFACT)

> **Dual-GPU Local LLM Workstation, In-App Hugging Face Hub & Autonomous `nanobot` Agent Console**  
> Built for Windows CUDA workstations (`llama.cpp` + `Strata` + `Basalt`), combining hardware-aware VRAM + System RAM spillover planning, automatic GGUF PLE/N-gram `-ot` offloading, in-app Hugging Face repo browsing, and scheduled `nanobot` AI tasks with Taiwan-ready push channels.

---

## 📥 Direct Downloads & Releases

- 📦 **[Download Lite Zip (~1.5 MB)](https://github.com/Flyingboy0329/LLM_setup/releases/latest)** (`LLM_Setup_Lite_v1.1.5.zip`) — Lightweight source + PowerShell bootstrapper (`Install_And_Run.ps1`); lets you fetch `llama.cpp`, `Strata`, `Basalt`, and `nanobot` on demand.
- 📦 **[Download Portable All-in-One Zip (810 MB)](https://github.com/Flyingboy0329/LLM_setup/releases/latest)** (`LLM_Setup_Portable_v1.1.5.zip`) — Pre-packaged `Ahpan_LLM_Setup_Tool_v1.1.5.exe` + `llama-server.exe` (`b13041` CUDA 13.5) + 55 CUDA DLLs. No Python needed.
- 🔖 Browse all versions under **[Releases](https://github.com/Flyingboy0329/LLM_setup/releases)**.

---

## 🔗 Upstream Engines & Credits

- **llama.cpp** (GGUF Inference): https://github.com/ggml-org/llama.cpp
- **Strata** (Headless Multi-Card & Expert-Cache): https://github.com/Niko1221/Strata
- **Basalt** (NVIDIA Blackwell `sm_120+`): https://github.com/jesdga95/basalt
- **nanobot** (Scheduled Autonomous Agent): https://github.com/HKUDS/nanobot

---

## 🚀 Quick Start

### Option A: Portable Release Zip (No Python Required)
1. Download and extract **`LLM_Setup_Portable_v1.1.5.zip`** from **[Releases](https://github.com/Flyingboy0329/LLM_setup/releases/latest)**.
2. Place your `.gguf` / Strata / Basalt models in `Models/` (or download directly inside the app's **📦 模型 (HF)** tab).
3. Double-click **`Ahpan_LLM_Setup_Tool_v1.1.5.exe`** (or `Start_LLM_Setup.cmd`).

> **💡 CPU Package Temperature Note (Optional)**:  
> In-process CPU temperature telemetry uses `LibreHardwareMonitorLib.dll` (`hardware_monitor/`) + `pythonnet`. To read live CPU package temperatures on Windows, install the **PawnIO** driver and run as **Administrator**; without it, the app safely falls back to `N/A`.

### Option B: PowerShell Fresh Deploy from GitHub (Always Latest Source + Latest `llama.cpp`)
Open **PowerShell** in your target folder and run:

```powershell
# 1. Clone the repository
git clone https://github.com/Flyingboy0329/LLM_setup.git
cd LLM_setup

# 2. One-click PowerShell bootstrap (creates .venv, installs all dependencies, downloads latest llama.cpp CUDA, launches UI)
powershell -ExecutionPolicy Bypass -File .\Install_And_Run.ps1
```

Or run step-by-step in **PowerShell**:

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\python.exe -c "from pathlib import Path; from core.llama_updater import fetch_latest_llama_cuda_release, download_and_extract_llama_release; rel = fetch_latest_llama_cuda_release('cuda-13.5-x64'); download_and_extract_llama_release(rel['url'], Path('.'), progress_cb=print)"
.\.venv\Scripts\python.exe gui\app_window.py
```

---

## ⚡ What's New & Core Architecture (v1.1.5)

### 1. 🏠 Workstation Overview & 3-Tier Memory Bar
- Live GPU / CPU / RAM / Disk telemetry with a custom **3-tier memory bar (`GPU VRAM -> System RAM -> Disk`)** pinning your active model footprint.
- 4 one-click status cards (Last Model, `nanobot` Schedule, Local MCP Server `:8765`, Installed Library) + Top-3 workstation-matched recommendations with dynamic quantization dropdowns.

### 2. 📦 In-App Hugging Face Hub + 3-Engine `tokens/sec` Estimator
- **No Browser Needed**: Search Hugging Face repos and inspect full repository trees (`GGUF`, `mmproj`, `MTP`, `Strata/Pack`, `config.json`) right inside the app.
- **3-Engine Speed Capsules (`L` llama.cpp / `S` Strata / `B` Basalt)**: Estimates `tokens/sec` including **System RAM spillover** and **Basalt Blackwell-only (`sm_120+`)** filtering (`🔴 <20`, `🟡 20–50`, `🟢 ≥51 t/s`).
- **Per-File Live Progress Bars**: Concurrent background PowerShell downloads directly into your configured `Models/` folder, with `HF_TOKEN` management in **⚙️ Settings**.

### 3. ▶ Multi-Engine Execution Console (`llama.cpp` + `Strata` + `Basalt`)
- **`llama.cpp` (`b13041` CUDA 13.5+)**: Supports Qwen4 / Qwen3.5 / Gemma4, dynamic Context dropdown capped by model metadata (up to **`1M`**), **automatic GGUF PLE / N-gram tensor detection (`-ot ...=CPU`)** to pin large lookup tables in RAM while keeping trunk + experts in GPU VRAM, Compaction Proxy with CORS header rewrite, and 1-click **`🔄 檢查更新`**.
- **Strata (Headless)** & **Basalt (Blackwell)** with hardware guardrails and confirmation dialogs.

### 4. ⏰ `nanobot` Scheduled Agent & Taiwan Push Channels
- Powered by `nanobot-ai` + local OpenAI-compatible inference + live web search + MCP tools.
- Supports Daily / Weekly / Interval / Once schedules with **12-hour catch-up on startup**.
- **Taiwan-Ready Push Channels**: `Telegram` (auto Chat ID lookup), `Discord Webhook`, `LINE Messaging API`, `Slack Webhook`, `ntfy.sh`, `Bark (iPhone)`, `Email (Gmail SMTP)`, and `Custom Webhook (JSON)`.

---

## 🖥️ Hardware & Software Prerequisites

- **OS**: Windows 10 / 11 (x64)
- **GPU**: NVIDIA CUDA GPU(s) — e.g. RTX 5060 Ti (16GB) + RTX 3060 (12GB) dual-GPU setup
- **Python** (for Option B source deploy): Python 3.10+ added to `PATH`

---
*Developed by Pan Bo-Han (潘柏翰) | LLM Setup Studio*
