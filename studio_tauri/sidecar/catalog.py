"""Standalone catalog data for AI Director Studio 2.0 (zero dependency on legacy gui/)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

try:
    import llm_setup_rust as _rust_ext  # type: ignore
except Exception:
    _rust_ext = None


CURATED_RECOMMENDATIONS: List[Dict[str, Any]] = [
    # ── 極限旗艦（雙卡 28GB / 雙卡 + RAM 卸載挑戰）────────────────────────
    {
        "name": "Qwen4-35B-A3B",
        "provider": "Alibaba",
        "tier": "極限旗艦",
        "vision": True,
        "modalities": ["👁️ 支援看圖 (VLM)", "🧠 深度思考"],
        "repo_id": "unsloth/Qwen4-35B-A3B-GGUF",
        "desc": "最新世代 MoE 旗艦（每次僅啟用 3B 專家），原生多模態看圖＋強推理，雙卡滿血主力。",
        "tags": ["極限旗艦", "MoE", "Qwen", "VLM", "推理"],
        "quants": [
            ("UD-Q3_K_XL (雙卡推薦)", "Qwen4-35B-A3B-UD-Q3_K_XL.gguf", 16.4),
            ("Q4_K_M (高畫質)", "Qwen4-35B-A3B-Q4_K_M.gguf", 21.8),
            ("Q6_K (極限+RAM)", "Qwen4-35B-A3B-Q6_K.gguf", 29.4),
        ],
    },
    {
        "name": "Llama-3.3-70B-Instruct",
        "provider": "Meta",
        "tier": "極限旗艦",
        "vision": False,
        "modalities": ["💬 純文字", "🌍 英文/通用王者"],
        "repo_id": "unsloth/Llama-3.3-70B-Instruct-GGUF",
        "desc": "Meta 70B 稠密旗艦，透過 IQ2/IQ3/IQ4 量化挑戰雙卡 + 系統 RAM 卸載的極限智慧。",
        "tags": ["極限旗艦", "Dense", "Meta"],
        "quants": [
            ("IQ2_XS (雙卡極限)", "Llama-3.3-70B-Instruct-IQ2_XS.gguf", 21.6),
            ("IQ3_XXS (雙卡+RAM)", "Llama-3.3-70B-Instruct-IQ3_XXS.gguf", 27.8),
            ("Q4_K_M (重度RAM卸載)", "Llama-3.3-70B-Instruct-Q4_K_M.gguf", 42.5),
        ],
    },
    {
        "name": "DeepSeek-R1-Distill-Qwen-32B",
        "provider": "DeepSeek",
        "tier": "極限旗艦",
        "vision": False,
        "modalities": ["💬 純文字", "🧠 深度思考"],
        "repo_id": "unsloth/DeepSeek-R1-Distill-Qwen-32B-GGUF",
        "desc": "DeepSeek R1 強化學習蒸餾 32B 稠密模型，數學推導、演算法與長思維鏈極強。",
        "tags": ["極限旗艦", "Dense", "DeepSeek", "推理"],
        "quants": [
            ("Q4_K_M (雙卡推薦)", "DeepSeek-R1-Distill-Qwen-32B-Q4_K_M.gguf", 19.8),
            ("Q6_K (極致精度)", "DeepSeek-R1-Distill-Qwen-32B-Q6_K.gguf", 26.9),
        ],
    },
    {
        "name": "Gemma-4-31B",
        "provider": "Google",
        "tier": "極限旗艦",
        "vision": True,
        "modalities": ["👁️ 支援看圖 (VLM)", "📚 長文本"],
        "repo_id": "unsloth/gemma-4-31B-it-GGUF",
        "desc": "Google Gemma 4 稠密旗艦架構，支援原生視覺理解與高精準指令遵循。",
        "tags": ["極限旗艦", "Dense", "Gemma", "VLM"],
        "quants": [
            ("UD-Q2_K_XL (輕量)", "gemma-4-31B-it-UD-Q2_K_XL.gguf", 11.2),
            ("Q4_K_M (雙卡推薦)", "gemma-4-31B-it-Q4_K_M.gguf", 18.9),
            ("Q6_K (高精)", "gemma-4-31B-it-Q6_K.gguf", 25.4),
        ],
    },
    # ── 主力甜區（雙卡 / 單卡 16GB 高速流暢）──────────────────────────────
    {
        "name": "Qwen3.8-27B",
        "provider": "Alibaba",
        "tier": "主力甜區",
        "vision": False,
        "modalities": ["💬 純文字", "🧠 深度思考", "💻 程式碼"],
        "repo_id": "unsloth/Qwen3.8-27B-GGUF",
        "desc": "HF 熱門最新 Qwen 3.8 27B 稠密模型，兼顧寫程式、繁中語感與邏輯推理。",
        "tags": ["主力甜區", "Dense", "Qwen", "推理"],
        "quants": [
            ("Q4_K_M (推薦)", "Qwen3.8-27B-Q4_K_M.gguf", 16.5),
            ("UD-Q3_K_XL (單卡16G)", "Qwen3.8-27B-UD-Q3_K_XL.gguf", 12.8),
        ],
    },
    {
        "name": "Gemma-4-26B-A4B",
        "provider": "Google",
        "tier": "主力甜區",
        "vision": True,
        "modalities": ["👁️ 支援看圖 (VLM)", "🎧 音訊多模態"],
        "repo_id": "unsloth/gemma-4-26B-A4B-it-GGUF",
        "desc": "Google MoE 稀疏架構（128 專家選 8，每次啟用 4B），看圖＋多模態速度極快。",
        "tags": ["主力甜區", "MoE", "Gemma", "VLM"],
        "quants": [
            ("UD-Q3_K_XL (推薦)", "gemma-4-26B-A4B-it-UD-Q3_K_XL.gguf", 12.1),
            ("Q4_K_M (雙卡高精)", "gemma-4-26B-A4B-it-Q4_K_M.gguf", 15.8),
            ("Q8_0 (無損)", "gemma-4-26B-A4B-it-Q8_0.gguf", 27.6),
        ],
    },
    {
        "name": "Qwen3.5-35B-A3B",
        "provider": "Alibaba",
        "tier": "主力甜區",
        "vision": True,
        "modalities": ["👁️ 支援看圖 (VLM)", "🧠 深度思考"],
        "repo_id": "unsloth/Qwen3.5-35B-A3B-GGUF",
        "desc": "MoE 稀疏架構（256 專家選 8，每次僅啟用 3B），速度破百 tok/s 的全能長青主力。",
        "tags": ["主力甜區", "MoE", "Qwen", "VLM", "推理"],
        "quants": [
            ("UD-Q2_K_XL (極速)", "Qwen3.5-35B-A3B-UD-Q2_K_XL.gguf", 12.2),
            ("Q4_K_M (推薦)", "Qwen3.5-35B-A3B-Q4_K_M.gguf", 20.2),
            ("Q8_0", "Qwen3.5-35B-A3B-Q8_0.gguf", 36.8),
        ],
    },
    {
        "name": "Mistral-Small-3.1-24B-Instruct",
        "provider": "Mistral",
        "tier": "主力甜區",
        "vision": True,
        "modalities": ["👁️ 支援看圖 (VLM)", "🛠️ 工具呼叫"],
        "repo_id": "unsloth/Mistral-Small-3.1-24B-Instruct-2503-GGUF",
        "desc": "歐洲 Mistral 24B 多模態主力，支援圖片辨識、128K 長文本與精準 Function Calling。",
        "tags": ["主力甜區", "Dense", "Mistral", "VLM"],
        "quants": [
            ("Q4_K_M (推薦)", "Mistral-Small-3.1-24B-Instruct-2503-Q4_K_M.gguf", 14.3),
            ("Q6_K", "Mistral-Small-3.1-24B-Instruct-2503-Q6_K.gguf", 19.6),
        ],
    },
    {
        "name": "Qwen3-30B-A3B-Instruct",
        "provider": "Alibaba",
        "tier": "主力甜區",
        "vision": False,
        "modalities": ["💬 純文字", "💻 程式碼"],
        "repo_id": "unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF",
        "desc": "Qwen3 MoE 稀疏架構（128 專家選 8，每次啟用 3B），無思考直出回應極快。",
        "tags": ["主力甜區", "MoE", "Qwen"],
        "quants": [
            ("Q4_K_M (推薦)", "Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf", 18.6),
            ("UD-Q2_K_XL", "Qwen3-30B-A3B-Instruct-2507-UD-Q2_K_XL.gguf", 11.4),
        ],
    },
    {
        "name": "Phi-4-14B",
        "provider": "Microsoft",
        "tier": "主力甜區",
        "vision": False,
        "modalities": ["💬 純文字", "🧠 數學/邏輯"],
        "repo_id": "unsloth/phi-4-GGUF",
        "desc": "Microsoft 高品質合成資料訓練的 14B 稠密模型，小體積卻具備越級 STEM 推理力。",
        "tags": ["主力甜區", "Dense", "Microsoft", "推理"],
        "quants": [
            ("Q4_K_M (推薦)", "phi-4-Q4_K_M.gguf", 9.0),
            ("Q8_0 (單卡無損)", "phi-4-Q8_0.gguf", 15.6),
        ],
    },
    {
        "name": "DeepSeek-R1-Distill-Qwen-14B",
        "provider": "DeepSeek",
        "tier": "主力甜區",
        "vision": False,
        "modalities": ["💬 純文字", "🧠 深度思考"],
        "repo_id": "unsloth/DeepSeek-R1-Distill-Qwen-14B-GGUF",
        "desc": "單卡 16GB 即可全速暢跑的 DeepSeek R1 推理模型，兼顧速度與深度拆解能力。",
        "tags": ["主力甜區", "Dense", "DeepSeek", "推理"],
        "quants": [
            ("Q4_K_M (推薦)", "DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf", 9.0),
            ("Q8_0", "DeepSeek-R1-Distill-Qwen-14B-Q8_0.gguf", 15.7),
        ],
    },
    {
        "name": "Qwen3-14B",
        "provider": "Alibaba",
        "tier": "主力甜區",
        "vision": False,
        "modalities": ["💬 純文字", "🛠️ Agent/MCP"],
        "repo_id": "unsloth/Qwen3-14B-GGUF",
        "desc": "Qwen3 14B 均衡稠密架構，適合日常 Agent 工具呼叫與長上下文整理。",
        "tags": ["主力甜區", "Dense", "Qwen"],
        "quants": [
            ("Q4_K_M (推薦)", "Qwen3-14B-Q4_K_M.gguf", 9.0),
            ("Q8_0", "Qwen3-14B-Q8_0.gguf", 15.7),
        ],
    },
    # ── 輕量極速小模型（低延遲 / Jarvis 語音與看圖必備）───────────────────
    {
        "name": "Qwen3-8B",
        "provider": "Alibaba",
        "tier": "輕量極速",
        "vision": False,
        "modalities": ["💬 純文字", "⚡ 語音低延遲"],
        "repo_id": "unsloth/Qwen3-8B-GGUF",
        "desc": "36 層 GQA 輕量鋼砲，僅佔 5 GB VRAM，非常適合常駐給 Jarvis 即時語音對話。",
        "tags": ["輕量極速", "Dense", "Qwen"],
        "quants": [
            ("Q4_K_M (推薦)", "Qwen3-8B-Q4_K_M.gguf", 5.0),
            ("Q8_0", "Qwen3-8B-Q8_0.gguf", 8.7),
        ],
    },
    {
        "name": "Qwen2.5-VL-7B-Instruct",
        "provider": "Alibaba",
        "tier": "輕量極速",
        "vision": True,
        "modalities": ["👁️ 支援看圖 (VLM)", "📄 OCR/截圖解析"],
        "repo_id": "unsloth/Qwen2.5-VL-7B-Instruct-GGUF",
        "desc": "經典超實用 7B 視覺模型，看螢幕截圖、讀表格、辨識鏡頭零件極準（需搭 mmproj）。",
        "tags": ["輕量極速", "Dense", "Qwen", "VLM"],
        "quants": [
            ("Q4_K_M (推薦)", "Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf", 4.7),
            ("Q8_0", "Qwen2.5-VL-7B-Instruct-Q8_0.gguf", 8.1),
        ],
    },
    {
        "name": "Gemma-3-4B-it",
        "provider": "Google",
        "tier": "輕量極速",
        "vision": True,
        "modalities": ["👁️ 支援看圖 (VLM)", "⚡ 超低顯存 2.5G"],
        "repo_id": "unsloth/gemma-3-4b-it-GGUF",
        "desc": "Google 4B 迷你多模態小鋼砲，僅佔 2.5 GB VRAM 就能看圖對話，開遊戲時也能背景常駐。",
        "tags": ["輕量極速", "Dense", "Gemma", "VLM"],
        "quants": [
            ("Q4_K_M (極速推薦)", "gemma-3-4b-it-Q4_K_M.gguf", 2.5),
            ("Q8_0", "gemma-3-4b-it-Q8_0.gguf", 4.2),
        ],
    },
]

OFFICIAL_MCP_SHOP: List[Dict[str, str]] = [
    {
        "id": "filesystem",
        "icon": "📁",
        "name": "Filesystem (官方)",
        "description": "安全讀寫指定本機資料夾、搜尋檔案與檢視目錄樹。",
        "command": "npx",
        "args": "-y @modelcontextprotocol/server-filesystem C:\\Users\\pan\\Desktop",
    },
    {
        "id": "github",
        "icon": "🐙",
        "name": "GitHub (官方)",
        "description": "檢索 GitHub Repo、Issue、Pull Request 與 Commit 紀錄。",
        "command": "npx",
        "args": "-y @modelcontextprotocol/server-github",
    },
    {
        "id": "fetch",
        "icon": "🌐",
        "name": "Fetch (官方)",
        "description": "抓取指定網頁並轉為乾淨 Markdown 供模型閱讀。",
        "command": "uvx",
        "args": "mcp-server-fetch",
    },
    {
        "id": "memory",
        "icon": "🧠",
        "name": "Memory Graph (官方)",
        "description": "跨對話持久化知識圖譜記憶，儲存實體與關聯。",
        "command": "npx",
        "args": "-y @modelcontextprotocol/server-memory",
    },
    {
        "id": "sqlite",
        "icon": "🗄️",
        "name": "SQLite (官方)",
        "description": "直接對本地 .sqlite / .db 資料庫執行查詢與分析。",
        "command": "uvx",
        "args": "mcp-server-sqlite --db-path E:\\Local DataBase\\data\\aicad_memory\\hub\\index.sqlite3",
    },
    {
        "id": "playwright",
        "icon": "🎭",
        "name": "Playwright (官方)",
        "description": "自動化瀏覽器點擊、填表、截圖與網頁端到端驗證。",
        "command": "npx",
        "args": "-y @playwright/mcp@latest",
    },
    {
        "id": "context7",
        "icon": "📚",
        "name": "Context7 Docs",
        "description": "即時查詢最新開源套件與框架官方文件與範例碼。",
        "command": "npx",
        "args": "-y @upstash/context7-mcp",
    },
    {
        "id": "local-asset-db",
        "icon": "💾",
        "name": "Local Asset DB (E槽)",
        "description": "連接 E:\\Local DataBase 語意檢索、CLIP 以圖搜圖與長期筆記。",
        "command": "E:\\Local DataBase\\.venv\\Scripts\\python.exe",
        "args": "-m localdb.cli mcp",
    },
]

BUILTIN_PAN_TOOLS: List[Dict[str, str]] = [
    {"icon": "📄", "name": "tool_read_file", "desc": "讀取本地工作區或授權路徑檔案內容"},
    {"icon": "✏️", "name": "tool_write_file", "desc": "寫入或建立專案檔案（需管理員金鑰保護）"},
    {"icon": "💻", "name": "tool_execute_command", "desc": "執行受控 PowerShell / CLI 指令"},
    {"icon": "🔍", "name": "tool_web_search", "desc": "即時搜尋網路資料與技術文件"},
    {"icon": "🌐", "name": "tool_read_webpage", "desc": "抓取並解析指定 URL 網頁內文"},
    {"icon": "📈", "name": "tool_get_stock", "desc": "查詢即時台股 / 美股報價與走勢"},
    {"icon": "📊", "name": "tool_system_telemetry", "desc": "讀取 CPU、RAM、雙 GPU VRAM 與溫度遙測"},
    {"icon": "∑", "name": "tool_symbolic_math", "desc": "SymPy 符號運算、微積分與方程式求解"},
    {"icon": "📐", "name": "tool_linear_programming", "desc": "線性規劃與最佳化資源分配求解"},
    {"icon": "🗂️", "name": "tool_list_models", "desc": "列出目前本機已安裝的模型與作用中後端"},
]


def scan_mcp_tools_folder(mcp_dir: Path) -> List[Dict[str, Any]]:
    mcp_dir = Path(mcp_dir)
    if not mcp_dir.exists():
        return []
    if _rust_ext is not None and hasattr(_rust_ext, "scan_mcp_tools"):
        try:
            raw = _rust_ext.scan_mcp_tools(str(mcp_dir))
            if isinstance(raw, list):
                return raw
        except Exception:
            pass

    items: List[Dict[str, Any]] = []
    for f in sorted(mcp_dir.iterdir(), key=lambda p: p.name.lower()):
        if not f.is_file() or f.suffix.lower() not in {".json", ".py", ".js", ".exe"}:
            continue
        name = f.stem.replace(".mcp", "")
        desc = f.name
        if f.suffix.lower() == ".json":
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                name = str(data.get("name") or name)
                desc = str(data.get("description") or data.get("desc") or f.name)
            except Exception:
                pass
        items.append({"name": name, "file": f.name, "ext": f.suffix.lower(), "desc": desc})
    return items
