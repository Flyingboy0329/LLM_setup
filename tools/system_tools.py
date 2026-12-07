import os
import sys
import json
import subprocess
from pathlib import Path
from typing import Dict, Any, List, Optional

# 專案根目錄鎖定 (以 tools 資料夾上一層為準)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
CONFIG_FILE = PROJECT_ROOT / "config" / "settings.json"
STATE_FILE = PROJECT_ROOT / ".engine_state.json"

# ==========================================
# 0. 權限防禦機制 (Admin Key Authentication)
# ==========================================
def get_config_path() -> Path:
    """定位 settings.json：永遠優先使用目前專案根目錄 config/settings.json"""
    candidates = [
        PROJECT_ROOT / "config" / "settings.json",
        Path.cwd() / "config" / "settings.json",
    ]
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]

def verify_admin_key(provided_key: str) -> bool:
    """智能校驗金鑰：不區分大小寫匹配 secret_key / secretkey 等所有鍵名"""
    cfg = get_config_path()
    if not cfg.exists():
        return False
    try:
        with open(cfg, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
            # 將所有 json 鍵轉為小寫比對
            lower_dict = {str(k).lower().replace("_", ""): str(v) for k, v in data.items()}
            # 優先搜尋 secretkey
            correct_key = lower_dict.get("secretkey") or lower_dict.get("adminsecretkey") or ""
            return bool(correct_key and str(provided_key).strip() == str(correct_key).strip())
    except Exception:
        return False

# ==========================================
# 1. 系統與檔案控制 (核彈級工具 - 需金鑰鑑權)
# ==========================================
def write_local_file(file_path: str, content: str, admin_key: str) -> str:
    """寫入或覆蓋本機檔案 (受管理員金鑰保護)"""
    if not verify_admin_key(admin_key):
        return "❌ [ACCESS DENIED] 權限不足：管理員金鑰無效或未提供，禁止寫入檔案。"
    
    try:
        target = (PROJECT_ROOT / file_path).resolve()
        if not str(target).startswith(str(PROJECT_ROOT)):
            return "❌ [SECURITY ERROR] 禁止修改專案範圍外的系統檔案。"
        
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "w", encoding="utf-8-sig") as f:
            f.write(content)
        return f"✅ 檔案寫入成功：{file_path}"
    except Exception as e:
        return f"❌ 寫入失敗: {str(e)}"

def read_local_file(file_path: str, admin_key: str) -> str:
    """讀取本機檔案內容 (受管理員金鑰保護)"""
    if not verify_admin_key(admin_key):
        return "❌ [ACCESS DENIED] 權限不足：管理員金鑰無效或未提供，禁止讀取檔案。"
    
    try:
        target = (PROJECT_ROOT / file_path).resolve()
        if not target.exists():
            return f"❌ 檔案不存在: {file_path}"
        with open(target, "r", encoding="utf-8-sig", errors="replace") as f:
            return f.read()
    except Exception as e:
        return f"❌ 讀取失敗: {str(e)}"

def execute_powershell(command: str, admin_key: str) -> str:
    """在背景執行 PowerShell 指令 (受管理員金鑰保護)"""
    if not verify_admin_key(admin_key):
        return "❌ [ACCESS DENIED] 權限不足：管理員金鑰無效或未提供，禁止調用系統終端。"
    
    try:
        result = subprocess.run(
            ["powershell", "-NoProfile", "-Command", command],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=60
        )
        output = result.stdout if result.returncode == 0 else result.stderr
        return output.strip() if output else "✅ 指令執行完畢 (無輸出回傳)。"
    except subprocess.TimeoutExpired:
        return "⚠️ 指令執行逾時 (超過 60 秒已強制中斷)。"
    except Exception as e:
        return f"❌ 終端執行失敗: {str(e)}"

# ==========================================
# 2. 階梯降級聯網搜尋 (Tavily -> Bocha -> DDG)
# ==========================================
def unified_web_search(query: str, max_results: int = 3, tavily_key: str = "", bocha_key: str = "") -> str:
    """三軌降級聯網搜尋：具備 Key 走專用 AI 去噪；無 Key 自動保底 DuckDuckGo"""
    if tavily_key:
        try:
            from tavily import TavilyClient
            client = TavilyClient(api_key=tavily_key)
            res = client.get_search_context(query=query, search_depth="basic")
            return f"【Tavily AI 去噪搜尋結果】\n{res}"
        except Exception:
            pass

    if bocha_key:
        try:
            import requests
            url = "https://api.bocha.cn/v1/web-search"
            headers = {"Authorization": f"Bearer {bocha_key}", "Content-Type": "application/json"}
            payload = {"query": query, "freshness": "noLimit", "summary": True}
            res = requests.post(url, json=payload, headers=headers, timeout=8).json()
            items = res.get("data", {}).get("webPages", {}).get("value", [])
            if items:
                formatted = [f"[{i+1}] {item.get('name')}\n{item.get('snippet')}" for i, item in enumerate(items[:max_results])]
                return "【Bocha 中文搜尋結果】\n" + "\n\n".join(formatted)
        except Exception:
            pass

    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
        if results:
            formatted = [f"[{i+1}] 標題: {r['title']}\n摘要: {r['body']}\n來源: {r['href']}" for i, r in enumerate(results)]
            return "【DuckDuckGo 搜尋結果】\n" + "\n\n".join(formatted)
        return "⚠️ 未檢索到相關搜尋結果。"
    except Exception as e:
        return f"❌ 搜尋引擎呼叫失敗: {str(e)}"

# ==========================================
# 3. 網頁全文讀取 (網頁爬蟲摘要)
# ==========================================
def read_webpage_content(url: str) -> str:
    """抓取指定網頁的乾淨文本內文"""
    try:
        import requests
        from bs4 import BeautifulSoup
        resp = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
        resp.encoding = resp.apparent_encoding
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
            tag.decompose()
        text = " ".join(soup.stripped_strings)
        return text[:4000] + ("\n...(內文過長已截斷)" if len(text) > 4000 else "")
    except Exception as e:
        return f"❌ 網頁讀取失敗: {str(e)}"

# ==========================================
# 4. 金融量化與即時數據
# ==========================================
def get_stock_financials(ticker: str) -> str:
    """抓取台美股即時股價、本益比與基本面數據 (例: '2330.TW' 或 'NVDA')"""
    try:
        import yfinance as yf
        stock = yf.Ticker(ticker)
        fast_info = stock.fast_info
        info = stock.info
        res = {
            "標的代號": ticker.upper(),
            "最新價格": fast_info.last_price,
            "市值": fast_info.market_cap,
            "52週最高": fast_info.year_high,
            "52週最低": fast_info.year_low,
            "本益比 (PE)": info.get("trailingPE", "N/A"),
            "每股盈餘 (EPS)": info.get("trailingEps", "N/A"),
            "股息殖利率": info.get("dividendYield", "N/A")
        }
        return json.dumps(res, ensure_ascii=False, indent=2)
    except Exception as e:
        return f"❌ 金融數據擷取失敗: {str(e)}"

# ==========================================
# 5. 科學計算、符號數學與工工運籌求解
# ==========================================
def solve_symbolic_math(expression_str: str) -> str:
    """符號代數求解，解析方程式 (例: 'Eq(x**2 - 4, 0)')"""
    try:
        import sympy as sp
        x = sp.Symbol('x')
        eq = sp.sympify(expression_str)
        solutions = sp.solve(eq)
        return f"✅ 符號數學解析解: {solutions}"
    except Exception as e:
        return f"❌ 數學解析失敗: {str(e)}"

def solve_linear_programming(c: List[float], A_ub: List[List[float]], b_ub: List[float]) -> str:
    """工工運籌線性規劃求解器 (目標函數極小化 min c^T * x，限制條件 A_ub * x <= b_ub)"""
    try:
        from scipy.optimize import linprog
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, method="highs")
        if res.success:
            return f"✅ 線性規劃最佳解：\n目標函數最佳值: {res.fun}\n決策變數分配: {res.x.tolist()}"
        return f"⚠️ 求解無可行解或無界: {res.message}"
    except Exception as e:
        return f"❌ 線性規劃求解失敗: {str(e)}"

# ==========================================
# 6. 本機模型與硬體遙測 (唯讀)
# ==========================================
def _is_pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        import psutil  # type: ignore

        if not psutil.pid_exists(pid):
            return False
        proc = psutil.Process(pid)
        return proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE
    except Exception:
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False


def get_active_backend_endpoint(state_file: Optional[Path] = None) -> Dict[str, Any]:
    """讀取 .engine_state.json 並驗證 PID 是否存活，回傳目前作用中後端端點資訊。"""
    inactive: Dict[str, Any] = {
        "active": False,
        "backend": None,
        "port": None,
        "url": None,
        "model_name": None,
        "n_slot": None,
        "pid": None,
    }
    target = Path(state_file) if state_file is not None else STATE_FILE
    if not target.is_file():
        return inactive
    try:
        data = json.loads(target.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return inactive
    if not isinstance(data, dict):
        return inactive

    raw_pid = data.get("pid")
    if isinstance(raw_pid, bool):
        return inactive
    try:
        pid = int(raw_pid)
    except (TypeError, ValueError):
        return inactive
    if not _is_pid_alive(pid):
        return inactive

    raw_port = data.get("port")
    port: Optional[int] = None
    if not isinstance(raw_port, bool):
        try:
            cand_port = int(raw_port)
            if 1 <= cand_port <= 65535:
                port = cand_port
        except (TypeError, ValueError):
            port = None

    model_name = data.get("model_name")
    model_str = str(model_name) if isinstance(model_name, str) and model_name.strip() else None

    backend_raw = data.get("backend")
    backend = str(backend_raw).strip() if isinstance(backend_raw, str) and backend_raw.strip() else "llama.cpp"

    url_raw = data.get("url")
    if isinstance(url_raw, str) and url_raw.strip():
        url = url_raw.strip()
    elif port is not None:
        url = f"http://127.0.0.1:{port}"
    else:
        url = None

    raw_nslot = data.get("n_slot")
    n_slot = 1
    if not isinstance(raw_nslot, bool):
        try:
            parsed_slot = int(raw_nslot)
            if parsed_slot >= 1:
                n_slot = parsed_slot
        except (TypeError, ValueError):
            pass

    return {
        "active": True,
        "backend": backend,
        "port": port,
        "url": url,
        "model_name": model_str,
        "n_slot": n_slot,
        "pid": pid,
    }


def list_local_models() -> List[str]:
    """列出共用模型庫資料夾內可用的 GGUF 與 Strata 模型（維持 List[str] 相容簽名）"""
    from core.config_manager import load_settings
    from core.model_scanner import (
        resolve_models_root,
        scan_llama_models,
        scan_strata_models,
    )

    models_root = resolve_models_root(load_settings())
    names: List[str] = [p.name for p in scan_llama_models(models_root)]
    names.extend(f"[Strata] {entry['name']}" for entry in scan_strata_models(models_root))
    return names


def get_system_telemetry() -> Dict[str, Any]:
    """獲取 CPU、記憶體、GPU 與目前作用中後端即時遙測數據"""
    from core.hardware import get_nvidia_gpus
    import psutil
    return {
        "cpu_usage_pct": psutil.cpu_percent(interval=0.1),
        "ram_used_gb": round(psutil.virtual_memory().used / (1024**3), 2),
        "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "gpus": get_nvidia_gpus(),
        "active_backend": get_active_backend_endpoint(),
    }