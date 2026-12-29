#server_runner.py

import os
import re
import struct
import sys
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional, List

WORKSPACE_DIR = Path(__file__).resolve().parent.parent

def _llama_dir_sort_key(p: Path) -> tuple[int, str]:
    m = re.search(r"(?:^|[^a-z0-9])b(\d+)(?:$|[^0-9])", p.name.lower())
    return (int(m.group(1)) if m else -1, p.name.lower())


def find_llama_server(active_dir: Optional[str] = None) -> Optional[str]:
    """精確掃描本地 llama-server.exe 執行檔（優先 active_dir，再掃 engines/llama/* 與根目錄）"""
    candidates: List[Path] = []
    if active_dir and str(active_dir).strip():
        candidates.append(Path(str(active_dir).strip()) / "llama-server.exe")
    engines_dir = WORKSPACE_DIR / "engines" / "llama"
    if engines_dir.is_dir():
        for sub in sorted(engines_dir.iterdir(), key=_llama_dir_sort_key, reverse=True):
            if sub.is_dir():
                candidates.append(sub / "llama-server.exe")
    candidates.extend([
        WORKSPACE_DIR / "llama-server.exe",
        WORKSPACE_DIR / "bin" / "llama-server.exe",
        WORKSPACE_DIR / "tools" / "llama-server.exe",
    ])
    for c in candidates:
        if c.exists() and c.is_file():
            return str(c)
    for p in WORKSPACE_DIR.glob("**/llama-server.exe"):
        return str(p)
    return None

_MMPROJ_FAMILY_ALIASES = (
    ("qwen4", ("qwen4", "qwen-4")),
    ("qwen3.5", ("qwen3.5", "qwen3_5", "qwen3-5")),
    ("qwen3", ("qwen3",)),
    ("qwen2.5", ("qwen2.5", "qwen2_5", "qwen2-5")),
    ("qwen2", ("qwen2",)),
    ("qwen", ("qwen",)),
    ("gemma4", ("gemma-4", "gemma4")),
    ("gemma3", ("gemma-3", "gemma3")),
    ("gemma", ("gemma",)),
    ("minicpm", ("minicpm",)),
    ("internvl", ("internvl",)),
    ("pixtral", ("pixtral",)),
    ("llava", ("llava",)),
    ("mistral", ("mistral",)),
    ("llama", ("llama",)),
    ("inkling", ("inkling",)),
)


def _detect_family_tag(text: str) -> Optional[str]:
    low = (text or "").lower()
    for canonical, aliases in _MMPROJ_FAMILY_ALIASES:
        if any(a in low for a in aliases):
            return canonical
    return None


_FAMILY_SPLIT_RE = re.compile(r"^([a-z]+)(\d+(?:\.\d+)?)?$")


def _families_compatible(model_family: Optional[str], proj_family: Optional[str]) -> bool:
    """Allow exact match or generic unversioned family match (e.g. gemma4 vs gemma),
    while rejecting distinct versioned subfamilies (e.g. qwen3.5 vs qwen3, gemma4 vs gemma3)."""
    if not model_family or not proj_family:
        return True
    if model_family == proj_family:
        return True
    m1 = _FAMILY_SPLIT_RE.match(model_family)
    m2 = _FAMILY_SPLIT_RE.match(proj_family)
    if not m1 or not m2:
        return False
    base1, ver1 = m1.group(1), m1.group(2)
    base2, ver2 = m2.group(1), m2.group(2)
    if base1 != base2:
        return False
    return ver1 is None or ver2 is None


def _read_gguf_proj_meta(gguf_path: Path) -> Dict[str, Any]:
    """Fast header-only GGUF reader for architecture, name, embedding_length, and clip.vision.projection_dim."""
    out: Dict[str, Any] = {}
    try:
        if not gguf_path.is_file() or gguf_path.stat().st_size < 24:
            return out
        with open(gguf_path, "rb") as f:
            if f.read(4) != b"GGUF":
                return out
            struct.unpack("<I", f.read(4))
            _, kc = struct.unpack("<QQ", f.read(16))

            unpack_u64 = struct.Struct("<Q").unpack
            max_str_len = 16 * 1024 * 1024

            def _rstr(limit: Optional[int] = None) -> str:
                raw_n = f.read(8)
                if len(raw_n) < 8:
                    raise EOFError("truncated gguf string length")
                (n,) = unpack_u64(raw_n)
                if n > max_str_len:
                    raise ValueError(f"implausible gguf string length {n}")
                if limit is not None and n > limit:
                    data = f.read(limit)
                    f.seek(n - limit, 1)
                    return data.decode("utf-8", "replace")
                data = f.read(n)
                if len(data) < n:
                    raise EOFError("truncated gguf string data")
                return data.decode("utf-8", "replace")

            _scalar = {
                0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i",
                6: "f", 7: "?", 10: "Q", 11: "q", 12: "d",
            }
            _sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

            def _rval(vtype: int) -> Any:
                if vtype in _sizes:
                    sz = _sizes[vtype]
                    raw = f.read(sz)
                    if len(raw) < sz:
                        raise EOFError("truncated gguf scalar")
                    return struct.unpack("<" + _scalar[vtype], raw)[0]
                if vtype == 8:
                    return _rstr(limit=160)
                if vtype == 9:
                    hdr = f.read(12)
                    if len(hdr) < 12:
                        raise EOFError("truncated gguf array header")
                    et, n = struct.unpack("<IQ", hdr)
                    if n > 5_000_000:
                        raise ValueError(f"implausible gguf array count {n}")
                    if et in _sizes:
                        f.seek(n * _sizes[et], 1)
                    elif et == 8:
                        read = f.read
                        seek = f.seek
                        for _ in range(n):
                            raw_len = read(8)
                            if len(raw_len) < 8:
                                raise EOFError("truncated gguf array string")
                            (slen,) = unpack_u64(raw_len)
                            if slen > max_str_len:
                                raise ValueError(f"implausible gguf string length {slen}")
                            seek(slen, 1)
                    else:
                        for _ in range(n):
                            _rval(et)
                    return None
                raise ValueError(f"unknown gguf vtype {vtype}")

            for _ in range(min(kc, 128)):
                k = _rstr()
                raw_vt = f.read(4)
                if len(raw_vt) < 4:
                    break
                vt = struct.unpack("<I", raw_vt)[0]
                v = _rval(vt)
                if k in (
                    "general.architecture",
                    "general.name",
                    "general.basename",
                    "general.base_model.0.name",
                    "clip.vision.projection_dim",
                ) or k.endswith(".embedding_length"):
                    if k.endswith(".embedding_length") and not k.startswith("clip."):
                        out["embedding_length"] = v
                    else:
                        out[k] = v
    except Exception:
        return out
    return out


def _is_primary_model_gguf(p: Path) -> bool:
    low = p.name.lower()
    if not low.endswith(".gguf") or "mmproj" in low:
        return False
    if low.startswith(("mtp-", "mtp_", "dflash")) or "-lora.gguf" in low or "_lora.gguf" in low:
        return False
    return True


def _mmproj_is_compatible(
    model_meta: Dict[str, Any],
    proj_meta: Dict[str, Any],
    model_family: Optional[str],
    proj: Path,
) -> bool:
    model_emb = model_meta.get("embedding_length")
    proj_dim = proj_meta.get("clip.vision.projection_dim")
    if isinstance(model_emb, int) and isinstance(proj_dim, int) and model_emb > 0 and proj_dim > 0:
        if model_emb != proj_dim:
            return False

    proj_desc = " ".join(
        str(proj_meta.get(k) or "")
        for k in ("general.name", "general.basename", "general.base_model.0.name")
    )
    proj_family = _detect_family_tag(f"{proj.name} {proj_desc}")
    if model_family and proj_family and not _families_compatible(model_family, proj_family):
        return False
    return True


def find_mmproj_model(model_path: str) -> Optional[str]:
    """
    智能掃描適用的 mmproj 視覺投影權重。
    嚴格比對模型家族、檔名與 GGUF embedding_length == clip.vision.projection_dim，
    避免共用模型資料夾中錯掛不相容的泛用 mmproj-BF16.gguf 導致引擎崩潰。
    """
    model_p = Path(model_path).resolve()
    stem_lower = model_p.stem.lower()
    model_dir = model_p.parent
    models_default_dir = WORKSPACE_DIR / "Models"
    search_dirs = [model_dir, models_default_dir]

    model_meta = _read_gguf_proj_meta(model_p)
    model_desc = " ".join(
        str(model_meta.get(k) or "")
        for k in ("general.name", "general.basename", "general.base_model.0.name", "general.architecture")
    )
    matched_family = _detect_family_tag(f"{stem_lower} {model_desc}")
    model_tokens = set(re.findall(r"[a-z0-9]+", stem_lower))

    for dir_idx, s_dir in enumerate(search_dirs):
        if not s_dir.exists():
            continue
        raw_mmprojs = (
            list(s_dir.glob("*mmproj*.gguf"))
            + list(s_dir.glob("*MMPROJ*.GGUF"))
            + list(s_dir.glob("*mmproj*.bin"))
        )
        # 去重（Windows 大小寫不敏感環境避免重複列舉）
        seen_paths = set()
        all_mmprojs: List[Path] = []
        for proj in raw_mmprojs:
            key = str(proj.resolve()).lower()
            if key not in seen_paths:
                seen_paths.add(key)
                all_mmprojs.append(proj)
        if not all_mmprojs:
            continue

        # 過濾掉與目標模型明顯衝突的 mmproj（例如 n_embd != projection_dim 或跨家族）
        compat_pairs = []
        for proj in all_mmprojs:
            p_meta = _read_gguf_proj_meta(proj)
            if _mmproj_is_compatible(model_meta, p_meta, matched_family, proj):
                compat_pairs.append((proj, p_meta))
        if not compat_pairs:
            continue

        # 1. 優先匹配相同模型家族（或相容大族如 gemma4 <-> gemma），依精確度與 token 重疊度排序
        if matched_family:
            family_hits = []
            for proj, p_meta in compat_pairs:
                p_desc = " ".join(
                    str(p_meta.get(k) or "")
                    for k in ("general.name", "general.basename", "general.base_model.0.name")
                )
                p_family = _detect_family_tag(f"{proj.name} {p_desc}")
                if p_family and _families_compatible(matched_family, p_family):
                    p_tokens = set(re.findall(r"[a-z0-9]+", f"{proj.stem.lower()} {p_desc.lower()}"))
                    overlap = len(model_tokens & p_tokens)
                    exact_match = 1 if p_family == matched_family else 0
                    family_hits.append((exact_match, overlap, proj))
            if family_hits:
                family_hits.sort(key=lambda item: (-item[0], -item[1], item[2].name.lower()))
                return str(family_hits[0][2].resolve())

        # 2. 共用多模型目錄不可盲目退回泛用 mmproj-BF16.gguf；僅限「專屬單模型目錄」安全退回
        primary_models = [f for f in s_dir.glob("*.gguf") if _is_primary_model_gguf(f)]
        is_dedicated_dir = dir_idx == 0 and s_dir != models_default_dir and len(primary_models) <= 1
        if is_dedicated_dir and len(compat_pairs) == 1:
            return str(compat_pairs[0][0].resolve())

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

_NO_MMAP_CACHE: Dict[tuple[str, int, int], List[str]] = {}


def no_mmap_arguments(exe_path):
    """Use the flag supported by the actual engine, without loading a model."""
    p = Path(str(exe_path))
    cache_key: Optional[tuple[str, int, int]] = None
    try:
        if p.is_file():
            st = p.stat()
            cache_key = (str(p.resolve()), int(st.st_mtime_ns), int(st.st_size))
            cached = _NO_MMAP_CACHE.get(cache_key)
            if cached is not None:
                return list(cached)
    except OSError:
        cache_key = None

    result = subprocess.run([str(exe_path), "--help"], capture_output=True,
                            text=True, encoding="utf-8", errors="replace", timeout=15,
                            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0)
    help_text = result.stdout + result.stderr
    if result.returncode != 0:
        raise RuntimeError("無法檢查 llama-server 參數")
    if "--no-mmap" in help_text:
        args = ["--no-mmap"]
    elif "--load-mode" in help_text:
        args = ["--load-mode", "none"]
    else:
        raise RuntimeError("此 llama-server 沒有可辨識的停用 mmap 參數")
    if cache_key is not None:
        _NO_MMAP_CACHE[cache_key] = list(args)
    return list(args)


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
    draft_model: str = "",
    draft_in_ram: bool = True,
    lora_path: str = "",
    mmproj_mode: str = "auto",
    mmproj_path: str = "",
    host: str = "127.0.0.1",
) -> List[str]:
    cmd = [
        exe_path,
        "-m", model_path,
        "--port", str(port),
        "--host", str(host or "127.0.0.1"),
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
    if draft_model and draft_model.strip():
        draft_clean = draft_model.strip()
        draft_low = Path(draft_clean).name.lower()
        cmd.extend(["-md", draft_clean])
        if "dflash2" in draft_low:
            cmd.extend(["--spec-type", "draft-dflash2"])
        elif "dflash" in draft_low:
            cmd.extend(["--spec-type", "draft-dflash"])
        elif "mtp" in draft_low:
            cmd.extend(["--spec-type", "draft-mtp"])
        if draft_in_ram:
            cmd.extend(["-devd", "none", "-ngld", "0"])
        elif int(main_gpu) < 0:
            cmd.extend(["-devd", "none"])
        else:
            cmd.extend(["-devd", f"CUDA{int(main_gpu)}"])
    if lora_path and lora_path.strip():
        cmd.extend(["--lora", lora_path.strip()])
    # 👁️ 視覺模組 (--mmproj)：支援 auto / none / 手動指定路徑
    mode = str(mmproj_mode or "auto").strip().lower()
    resolved_mmproj: Optional[str] = None
    if mode == "none":
        resolved_mmproj = None
    elif mmproj_path and mmproj_path.strip():
        resolved_mmproj = mmproj_path.strip()
    elif mode == "auto":
        resolved_mmproj = find_mmproj_model(model_path)
    if resolved_mmproj:
        cmd.extend(["--mmproj", resolved_mmproj])

    raw_kv = str(kv_type).strip().lower() if kv_type else ("q8_0" if enable_quant_kv else "fp16")
    kv_map = {
        "q8_0": "q8_0",
        "int8": "q8_0",
        "fp8": "q8_0",
        "q4_0": "q4_0",
        "int4": "q4_0",
    }
    effective_kv = kv_map.get(raw_kv, "")
    if effective_kv:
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
