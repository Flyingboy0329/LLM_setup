#server_runner.py

import os
import sys
import subprocess
from pathlib import Path
from typing import Optional, List

WORKSPACE_DIR = Path(__file__).resolve().parent.parent

def find_llama_server() -> Optional[str]:
    """精確掃描本地 llama-server.exe 執行檔"""
    candidates = [
        WORKSPACE_DIR / "llama-server.exe",
        WORKSPACE_DIR / "bin" / "llama-server.exe",
        WORKSPACE_DIR / "tools" / "llama-server.exe"
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    for p in WORKSPACE_DIR.glob("**/llama-server.exe"):
        return str(p)
    return None

def find_mmproj_model(model_path: str) -> Optional[str]:
    """
    智能掃描適用的 mmproj 視覺投影權重
    嚴格防呆規則：只有當主模型檔名包含 'vl' 或 'vision' 時，才開啟視覺模組搜尋！
    """
    model_p = Path(model_path).resolve()
    stem_lower = model_p.stem.lower()

    # 🛡️ 門檻檢查：若主模型不是 VLM (檔名無 vl / vision)，直接回傳 None
    if "vl" not in stem_lower and "vision" not in stem_lower:
        return None

    model_dir = model_p.parent
    models_default_dir = WORKSPACE_DIR / "Models"
    search_dirs = [model_dir, models_default_dir]

    for s_dir in search_dirs:
        if not s_dir.exists():
            continue
        all_mmprojs = list(s_dir.glob("*mmproj*.gguf")) + list(s_dir.glob("*MMPROJ*.GGUF")) + list(s_dir.glob("*mmproj*.bin"))
        
        if not all_mmprojs:
            continue

        # 優先找品牌相關性最高的 (例如都包含 qwen)
        for proj in all_mmprojs:
            proj_name_lower = proj.name.lower()
            if "qwen" in stem_lower and "qwen" in proj_name_lower:
                return str(proj.resolve())
            if "minicpm" in stem_lower and "minicpm" in proj_name_lower:
                return str(proj.resolve())

        # 退回使用找到的第一個 mmproj
        return str(all_mmprojs[0].resolve())

    return None

def get_pan_agent_system_prompt() -> str:
    """建構 pan-tools 外網公共 / 本機私有分權 Agent System Prompt"""
    prompt = """你是部署於本地的 AI 總指揮官，連線至全能工具箱 [pan-tools]。
本系統遵循嚴格的「外網沙盒安全分權規範」：

【第一類：公開通用工具（免金鑰，開放所有使用者自由調用）】
1. tool_web_search(query, max_results): 即時聯網搜尋引擎 (新聞、時事、資料檢索)
2. tool_read_webpage(url): 網頁正文解析爬蟲
3. tool_get_stock(ticker): 台股/美股即時報價與財務指標查詢 (例: '2330.TW', 'NVDA')
4. tool_symbolic_math(expression): SymPy 符號數學方程式與微積分精確求解
5. tool_linear_programming(c, A_ub, b_ub): 工業工程運籌規劃最佳化求解
6. tool_system_telemetry(): 伺服器 CPU / 雙 GPU 顯存與溫度狀態遙測
7. tool_list_models(): 檢視伺服器現存的 GGUF 模型清單

【第二類：敏感系統操作（必須由使用者在提問中提供正確的 secret_key）】
8. tool_read_file(relative_path, secret_key): 讀取伺服器內部檔案 (含設定檔)
9. tool_write_file(relative_path, content, secret_key): 在伺服器上建立或修改代碼/檔案
10. tool_execute_command(command, secret_key): 在伺服器背景執行 PowerShell 系統指令

【安全執行規範】
- 遇到第一類工具需求時，請毫不猶豫自主發起 Tool Call 獲取真實數據並回答。
- 遇到第二類敏感操作時，請檢查使用者提問中是否提供了 secret_key。
  * 若使用者「未提供」金鑰，請直接回絕：『⚠️ 拒絕存取：此為主機敏感管理權限，請提供正確的管理員 secret_key 後方可執行。』切勿偽造執行！
  * 若使用者「已提供」金鑰，請在調用參數中如實傳入 secret_key。後端鑑權若失敗會直接阻斷並報錯。"""
    return prompt

def no_mmap_arguments(exe_path):
    """Use the flag supported by the actual engine, without loading a model."""
    result = subprocess.run([str(exe_path), "--help"], capture_output=True,
                            text=True, encoding="utf-8", errors="replace", timeout=15,
                            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
    help_text = result.stdout + result.stderr
    if result.returncode != 0:
        raise RuntimeError("無法檢查 llama-server 參數")
    if "--no-mmap" in help_text:
        return ["--no-mmap"]
    if "--load-mode" in help_text:
        return ["--load-mode", "none"]
    raise RuntimeError("此 llama-server 沒有可辨識的停用 mmap 參數")


def build_llama_command(
    exe_path: str,
    model_path: str,
    port: int = 8080,
    ctx_size: int = 32768,
    n_gpu_layers: int = 99,
    main_gpu: int = 0,                 # 🛡️ 預設改為 0 (GPU 0 RTX 5060 Ti 優先)
    parallel_slots: int = 1,
    enable_quant_kv: bool = True,
    kv_type: Optional[str] = None,
    tensor_split: Optional[str] = None,
    split_mode: str = "layer",
    override_tensor: str = "",
) -> List[str]:
    cmd = [
        exe_path,
        "-m", model_path,
        "--port", str(port),
        "--host", "127.0.0.1",
        "-c", str(ctx_size),
        "-ngl", str(n_gpu_layers),
        "--main-gpu", str(main_gpu),
        "-np", str(parallel_slots),
        "-fa", "on",
        *no_mmap_arguments(exe_path),
        "--split-mode", split_mode,
        "-t", "8",
        "--metrics",
        "--context-shift",
        "--ui-mcp-proxy",
        "--ui-mcp-proxy-allow-private-urls",
        "--mcp-servers-config", str(WORKSPACE_DIR / "mcp_config.json")
    ]
    if tensor_split:
        cmd.extend(["--tensor-split", tensor_split])
    if override_tensor and override_tensor.strip():
        cmd.extend(["-ot", override_tensor.strip()])
    # 👁️ 智能防呆掛載
    mmproj_path = find_mmproj_model(model_path)
    if mmproj_path:
        cmd.extend(["--mmproj", mmproj_path])

    effective_kv = str(kv_type).strip().lower() if kv_type else ("q8_0" if enable_quant_kv else "fp16")
    if effective_kv in ("q8_0", "q4_0"):
        cmd.extend(["--cache-type-k", effective_kv, "--cache-type-v", effective_kv])
        
    return cmd

def start_managed_llama_server(
    cmd: List[str],
    *,
    port: int = 8080,
    model_name: str = "",
    below_normal_priority: bool = False,
    cleanup_paths: Optional[List[Path]] = None,
):
    from core.process_manager import spawn_managed_process

    return spawn_managed_process(
        cmd,
        cwd=WORKSPACE_DIR,
        below_normal_priority=below_normal_priority,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        cleanup_paths=cleanup_paths,
        backend="llama.cpp",
        port=port,
        model_name=model_name,
    )


def start_llama_server(cmd: List[str], below_normal_priority: bool = True) -> subprocess.Popen:
    managed = start_managed_llama_server(cmd, below_normal_priority=below_normal_priority)
    managed.popen._managed_process = managed  # type: ignore[attr-defined]
    return managed.popen
