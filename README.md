# ⚡ AI Director Studio 2.0 (`v1.2.0`)

[![Release](https://img.shields.io/github/v/release/Flyingboy0329/LLM_setup?label=Release&color=00d2ff)](https://github.com/Flyingboy0329/LLM_setup/releases/latest)
[![Platform](https://img.shields.io/badge/Platform-Windows%2010%2F11%20x64-0078D6)](#)
[![Architecture](https://img.shields.io/badge/UI-Tauri%202.0%20%2B%20React%2019-FFC131)](#)
[![Zero Python](https://img.shields.io/badge/Portable-Zero--Python%20Embedded-2ea44f)](#)

> **專為單卡／多卡 Windows 工作站打造的次世代本地 AI 推論與自主代理指揮中心。**  
> 全面升級 **Tauri 2.0 + React 19** 原生桌面架構，內建免安裝獨立 Python 3.12 執行環境——**下載、解壓縮、雙擊 `.exe` 即可開啟，一鍵下載所有開源推論引擎與 Hugging Face 模型！**

---

## 🚀 30 秒快速開始（免裝 Python、隨點即用）

1. 前往本倉庫 **[Releases 頁面](https://github.com/Flyingboy0329/LLM_setup/releases/tag/v1.2.0)**，下載 **`AI_Director_Studio_v1.2.0_Portable.zip`**（約 30 MB，極致輕量化！）。
2. 解壓縮至任意全英文路徑資料夾（例如 `D:\AI_Director_Studio\`）。
3. 直接雙擊執行根目錄的 **`AI_Director_Studio.exe`**。
4. 進入 **⚙️ 設定 → 引擎下載中心**，依你的顯卡架構（RTX 30 / 40 / 50 系或通用 CUDA）**一鍵下載**需要的推論引擎（`llama.cpp`、`Strata`、`Basalt`、`stable-diffusion.cpp` 等）。
5. 進入 **📦 模型 (HF)** 直接在應用程式內搜尋並下載 GGUF 模型（或將既有的 `.gguf` 放入 `Models/` 資料夾），即可開跑！

> 💡 **小提示**：若要讀取即時 **CPU Package 溫度**（透過 `LibreHardwareMonitor`），請以**系統管理員身分**執行 `AI_Director_Studio.exe`。

---

## 🌟 AI Director Studio 2.0 (`v1.2.0`) 核心亮點

| 模組 | 核心功能 |
| :--- | :--- |
| 🖥️ **Tauri 2.0 賽博工控桌面** | 全新原生 Rust + React 19 介面，支援系統常駐匣、迷你監控模式與即時 CPU / RAM / 多 GPU 顯存、溫度、磁碟遙測。 |
| ⚙️ **一站式引擎下載中心** | 內建版本比對與一鍵安裝／更新：`llama.cpp` (CUDA 13.5 / 12.4)、`Strata`、`Basalt`（Blackwell / Ada / Ampere 三版本自動識別顯卡）、`Magnitude`、`stable-diffusion.cpp`、`nanobot`、`Hermes-Agent`、`OpenSky`。 |
| 📦 **內建 Hugging Face 商店與 3 引擎算力估算** | 免開瀏覽器直接預覽 Repo 檔案樹（`GGUF` / `mmproj` / `MTP`），即時試算 **llama.cpp / Strata / Basalt** 在 VRAM + System RAM 溢出下的預估 `tokens/sec`，並支援多檔案背景續傳下載。 |
| ⚡ **多卡張量切片與動態 VRAM 防呆** | 支援異構雙卡負載分配（如 RTX 5060 Ti + RTX 3060）、動態 Context 上限偵測（最高 1M）、自動 GGUF PLE/N-gram `-ot` RAM 卸載與 Compaction Proxy。 |
| 🎨 **Media Studio 影像與影片生成** | 整合 `stable-diffusion.cpp` (`sd-cli.exe`) 與 `ComfyUI` 工作流管理，一鍵出圖／生影並內建本地作品畫廊。 |
| 🎙️ **Jarvis 本地語音與視覺助理** | 支援本地語音辨識（`sherpa-onnx` SenseVoiceSmall INT8 + Silero VAD，啟用時自動下載語音模型）與多模態視覺對話。 |
| ⏰ **自主排程代理與台灣推播整合** | 整合 `nanobot` 自主定時任務，內建 Telegram、Discord Webhook、LINE Messaging API、Slack、ntfy.sh、Bark (iPhone)、Gmail SMTP 推播通知。 |
| 🤖 **Discord Bot & 手機遠端控制 PWA** | 內建雙腦路由（本地模型＋外部 API）、MCP 工具商店、手機瀏覽器遠端控制介面 (`mobile_ui`) 與 ngrok / Tailscale 遠端存取。 |

---

## 🔗 上游開源專案致謝與來源標註（Upstream Credits & Forks）

本工具為開源推論引擎與 AI Agent 生態系的桌面調度控制台，**本整合包不含任何預先下載的引擎二進位檔**，所有引擎皆由使用者於程式內直接向官方倉庫下載安裝。誠摯感謝以下優秀的開源專案與作者：

| 專案名稱 | 用途說明 | 官方原始倉庫（Upstream） | 個人備份（Fork） |
| :--- | :--- | :--- | :--- |
| **llama.cpp** | 核心 GGUF LLM / VLM 推論引擎 | [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) | [Flyingboy0329/llama.cpp](https://github.com/Flyingboy0329/llama.cpp) |
| **Strata** | 多卡專家快取 / Headless LLM 引擎 | [Niko1221/Strata](https://github.com/Niko1221/Strata) | [Flyingboy0329/Strata](https://github.com/Flyingboy0329/Strata) |
| **Basalt (Blackwell)** | NVIDIA RTX 50 系 (`sm_120+`) 推論引擎 | [jesdga95/basalt](https://github.com/jesdga95/basalt) | [Flyingboy0329/basalt](https://github.com/Flyingboy0329/basalt) |
| **Basalt-Ada** | NVIDIA RTX 40 系 (`sm_89+`) 推論引擎 | [KurrynDev13/Basalt-Ada](https://github.com/KurrynDev13/Basalt-Ada) | [Flyingboy0329/basalt](https://github.com/Flyingboy0329/basalt) |
| **Basalt-Ampere** | NVIDIA RTX 30 系 (`sm_80+`) 推論引擎 | [dunkman/Basalt-Ampere](https://github.com/dunkman/Basalt-Ampere) | [Flyingboy0329/basalt](https://github.com/Flyingboy0329/basalt) |
| **stable-diffusion.cpp** | 本地圖片與影片生成推論核心 (`sd-cli`) | [leejet/stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) | [Flyingboy0329/stable-diffusion.cpp](https://github.com/Flyingboy0329/stable-diffusion.cpp) |
| **ComfyUI** | 節點式生圖／生影工作流整合 | [Comfy-Org/ComfyUI](https://github.com/Comfy-Org/ComfyUI) | [Flyingboy0329/ComfyUI](https://github.com/Flyingboy0329/ComfyUI) |
| **nanobot** | 輕量級自主排程 AI Agent | [HKUDS/nanobot](https://github.com/HKUDS/nanobot) | [Flyingboy0329/nanobot](https://github.com/Flyingboy0329/nanobot) |
| **Hermes-Agent** | NousResearch 自主代理生態系 | [NousResearch/hermes-agent](https://github.com/NousResearch/hermes-agent) | [Flyingboy0329/hermes-agent](https://github.com/Flyingboy0329/hermes-agent) |
| **OpenSky** | OpenSky AI Agent 工具生態 | [saadkamal/opensky](https://github.com/saadkamal/opensky) | [Flyingboy0329/opensky](https://github.com/Flyingboy0329/opensky) |
| **LibreHardwareMonitor** | Windows CPU Package 溫度與硬體感測 | [LibreHardwareMonitor/LibreHardwareMonitor](https://github.com/LibreHardwareMonitor/LibreHardwareMonitor) | [Flyingboy0329/LibreHardwareMonitor](https://github.com/Flyingboy0329/LibreHardwareMonitor) |
| **sherpa-onnx** | Jarvis 本地語音辨識 (SenseVoice + Silero VAD) | [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) | [Flyingboy0329/sherpa-onnx](https://github.com/Flyingboy0329/sherpa-onnx) |
| **Magnitude** | 本機推論引擎官方 CLI 整合 | [magnitude.dev](https://magnitude.dev) | — |

---

## 📂 分支說明（Branches）

- **`v1.2.0`（預設分支）**：AI Director Studio 2.0 (`v1.2.0`) 發布主頁與最新說明。
- **`v1.1.5`**：舊版 PyQt6 原始碼歸檔分支（保留歷史版本供查閱）。

---

## 🛠️ 開發與署名

- **Developer**: Pan Bo-Han (潘柏翰) / [@Flyingboy0329](https://github.com/Flyingboy0329)
- **Stack**: Tauri 2.0 (Rust) · React 19 + TypeScript · Embedded Python 3.12 Sidecar
