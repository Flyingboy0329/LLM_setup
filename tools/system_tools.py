import ast
import hmac
import ipaddress
import keyword
import os
import re
import socket
import sys
import json
import subprocess
import tempfile
import time
import urllib.parse
from pathlib import Path
from typing import Dict, Any, List, Optional, Set

# 專案根目錄鎖定 (以 tools 資料夾上一層為準)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
CONFIG_FILE = PROJECT_ROOT / "config" / "settings.json"
STATE_FILE = PROJECT_ROOT / ".engine_state.json"

_MAX_LOCAL_FILE_BYTES = 2 * 1024 * 1024  # 2 MB
_MAX_WEBPAGE_BYTES = 2 * 1024 * 1024     # 2 MB
_MAX_MATH_EXPR_LEN = 500
_MATH_VAR_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9]{0,7}$")
_MATH_FORBIDDEN_NAMES = frozenset({
    "eval", "exec", "open", "compile", "input", "print", "type", "object",
    "getattr", "setattr", "delattr", "hasattr", "globals", "locals", "vars",
    "dir", "id", "chr", "ord", "bytes", "str", "dict", "list", "set", "tuple",
    "import", "lambda", "os", "sys", "subprocess", "builtins",
})


def _resolve_project_path(file_path: str) -> Optional[Path]:
    """Resolve file_path inside PROJECT_ROOT; return None if it escapes the project directory."""
    if not isinstance(file_path, str) or not file_path.strip() or "\x00" in file_path:
        return None
    root_resolved = PROJECT_ROOT.resolve()
    try:
        target = (root_resolved / file_path).resolve()
    except OSError:
        return None
    if not target.is_relative_to(root_resolved):
        return None
    return target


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
    """智能校驗金鑰：不區分大小寫匹配 secret_key / secretkey 等所有鍵名（常數時間比對）"""
    if not isinstance(provided_key, str) or not provided_key.strip():
        return False
    cfg = get_config_path()
    if not cfg.exists():
        return False
    try:
        with open(cfg, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return False
        lower_dict: Dict[str, str] = {}
        for k, v in data.items():
            if isinstance(v, str) and v.strip():
                norm_k = str(k).lower().replace("_", "")
                if norm_k not in lower_dict:
                    lower_dict[norm_k] = v.strip()
        correct_key = lower_dict.get("secretkey") or lower_dict.get("adminsecretkey") or ""
        if not correct_key:
            return False
        return hmac.compare_digest(provided_key.strip(), correct_key)
    except Exception:
        return False

# ==========================================
# 1. 系統與檔案控制 (核彈級工具 - 需金鑰鑑權)
# ==========================================
def write_local_file(file_path: str, content: str, admin_key: str) -> str:
    """寫入或覆蓋本機檔案 (受管理員金鑰保護，無 BOM 原子寫入)"""
    if not verify_admin_key(admin_key):
        return "❌ [ACCESS DENIED] 權限不足：管理員金鑰無效或未提供，禁止寫入檔案。"
    if not isinstance(content, str):
        return "❌ 寫入失敗: 內容必須為字串。"
    encoded = content.encode("utf-8")
    if len(encoded) > _MAX_LOCAL_FILE_BYTES:
        return f"❌ [SECURITY ERROR] 寫入內容過大 ({len(encoded)} bytes)，超過 2MB 上限。"

    try:
        target = _resolve_project_path(file_path)
        if target is None:
            return "❌ [SECURITY ERROR] 禁止修改專案範圍外的系統檔案。"

        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path: Optional[Path] = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=str(target.parent),
                prefix=f".{target.stem}_",
                suffix=".tmp",
                delete=False,
            ) as fh:
                fh.write(content)
                fh.flush()
                os.fsync(fh.fileno())
                tmp_path = Path(fh.name)
            last_err: Optional[OSError] = None
            for attempt in range(5):
                try:
                    os.replace(tmp_path, target)
                    tmp_path = None
                    last_err = None
                    break
                except OSError as exc:
                    last_err = exc
                    time.sleep(0.015 * (attempt + 1))
            if last_err is not None:
                raise last_err
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
        return f"✅ 檔案寫入成功：{file_path}"
    except Exception as e:
        return f"❌ 寫入失敗: {str(e)}"

def read_local_file(file_path: str, admin_key: str) -> str:
    """讀取本機檔案內容 (受管理員金鑰與專案目錄邊界保護，上限 2MB)"""
    if not verify_admin_key(admin_key):
        return "❌ [ACCESS DENIED] 權限不足：管理員金鑰無效或未提供，禁止讀取檔案。"

    try:
        target = _resolve_project_path(file_path)
        if target is None:
            return "❌ [SECURITY ERROR] 禁止讀取專案範圍外的系統檔案。"
        if not target.is_file():
            return f"❌ 檔案不存在: {file_path}"
        size = target.stat().st_size
        if size > _MAX_LOCAL_FILE_BYTES:
            return f"❌ [SECURITY ERROR] 檔案過大 ({size} bytes)，超過 2MB 讀取上限。"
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
            encoding="utf-8",
            errors="replace",
            timeout=60,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        stdout = (result.stdout or "").strip()
        stderr = (result.stderr or "").strip()
        if result.returncode == 0:
            output = stdout or stderr
            return output if output else "✅ 指令執行完畢 (無輸出回傳)。"
        parts = [f"❌ 指令執行失敗 (exit_code={result.returncode})"]
        if stderr:
            parts.append(f"[STDERR]\n{stderr}")
        if stdout:
            parts.append(f"[STDOUT]\n{stdout}")
        return "\n".join(parts)
    except subprocess.TimeoutExpired:
        return "⚠️ 指令執行逾時 (超過 60 秒已強制中斷)。"
    except Exception as e:
        return f"❌ 終端執行失敗: {str(e)}"

# ==========================================
# 2. 免 Key 多源聯網搜尋 (Google News RSS + Bing RSS + Wikipedia)
# ==========================================
def unified_web_search(query: str, max_results: int = 5, tavily_key: str = "", bocha_key: str = "") -> str:
    """免 Key 多源聯網搜尋：Google News RSS（中英自動判斷）+ Bing RSS + Wikipedia API"""
    try:
        from core.tools import free_multi_web_search
        results = free_multi_web_search(query, max_results=max_results)
        if results:
            formatted = [
                f"[{i+1}] 標題: {r['title']}\n摘要: {r['body']}\n來源: {r['href']}"
                for i, r in enumerate(results)
            ]
            return "【多源聯網搜尋結果 (Google News / Bing / Wikipedia)】\n" + "\n\n".join(formatted)
        return "⚠️ 未檢索到相關搜尋結果。"
    except Exception as e:
        return f"❌ 搜尋引擎呼叫失敗: {str(e)}"

# ==========================================
# 3. 網頁全文讀取 (網頁爬蟲摘要，含 SSRF 防護與 2MB 上限)
# ==========================================
def _is_forbidden_ip(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str.split("%", 1)[0])
    except ValueError:
        return True
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return bool(
        ip.is_loopback
        or ip.is_private
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def _validate_public_url(url: str) -> Optional[str]:
    """Validate that url uses http(s) and resolves exclusively to public routable IPs."""
    if not isinstance(url, str) or not url.strip():
        return "❌ [SECURITY ERROR] 無效的網址。"
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme.lower() not in ("http", "https"):
        return f"❌ [SECURITY ERROR] 僅允許 http/https 協定，已阻斷: {parsed.scheme}"
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return "❌ [SECURITY ERROR] 網址缺少主機名稱。"
    if host in ("localhost", "localhost.localdomain") or host.endswith((".localhost", ".local")):
        return "❌ [SECURITY ERROR] 禁止存取本機或區域網路主機 (SSRF 防護)。"
    try:
        ipaddress.ip_address(host.split("%", 1)[0])
        if _is_forbidden_ip(host):
            return "❌ [SECURITY ERROR] 禁止存取本機、私網或保留 IP 位址 (SSRF 防護)。"
        return None
    except ValueError:
        pass
    port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        return f"❌ 無法解析主機名稱 ({host}): {exc}"
    if not infos:
        return f"❌ 無法解析主機名稱 ({host})。"
    for info in infos:
        sockaddr = info[4]
        if not sockaddr or _is_forbidden_ip(str(sockaddr[0])):
            return "❌ [SECURITY ERROR] 目標網域解析至本機、私網或保留位址，已阻斷 (SSRF 防護)。"
    return None


def read_webpage_content(url: str) -> str:
    """抓取指定公開網頁的乾淨文本內文（阻斷 SSRF 並限制 2MB 上限）"""
    try:
        import requests
        from bs4 import BeautifulSoup

        current_url = str(url or "").strip()
        resp = None
        for _ in range(6):
            err = _validate_public_url(current_url)
            if err:
                return err
            resp = requests.get(
                current_url,
                timeout=10,
                headers={"User-Agent": "Mozilla/5.0"},
                allow_redirects=False,
                stream=True,
            )
            if resp.status_code in (301, 302, 303, 307, 308) and resp.headers.get("Location"):
                next_url = urllib.parse.urljoin(current_url, resp.headers["Location"])
                resp.close()
                current_url = next_url
                continue
            break
        else:
            return "❌ 網頁讀取失敗: 重導向次數過多。"

        assert resp is not None
        try:
            cl_hdr = resp.headers.get("Content-Length")
            if cl_hdr:
                try:
                    if int(cl_hdr) > _MAX_WEBPAGE_BYTES:
                        return f"❌ [SECURITY ERROR] 網頁回應過大 ({cl_hdr} bytes)，超過 2MB 上限。"
                except ValueError:
                    pass
            chunks: List[bytes] = []
            total = 0
            for chunk in resp.iter_content(chunk_size=16384):
                if not chunk:
                    continue
                total += len(chunk)
                if total > _MAX_WEBPAGE_BYTES:
                    chunks.append(chunk[: _MAX_WEBPAGE_BYTES - (total - len(chunk))])
                    break
                chunks.append(chunk)
            raw_bytes = b"".join(chunks)
            enc = resp.encoding or resp.apparent_encoding or "utf-8"
        finally:
            resp.close()

        html_text = raw_bytes.decode(enc, errors="replace")
        soup = BeautifulSoup(html_text, "html.parser")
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
def _build_safe_math_env(expression_str: str) -> tuple[Dict[str, Any], Optional[str]]:
    """Validate expression_str against a strict AST whitelist and collect safe symbol/function bindings."""
    if not isinstance(expression_str, str) or not expression_str.strip():
        return {}, "數學表示式不可為空"
    expr = expression_str.strip()
    if len(expr) > _MAX_MATH_EXPR_LEN:
        return {}, f"數學表示式過長（上限 {_MAX_MATH_EXPR_LEN} 字元）"
    if "__" in expr or ";" in expr or "\n" in expr or "\r" in expr:
        return {}, "偵測到不允許的語法或保留字元，已阻斷"

    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        return {}, f"語法錯誤: {exc.msg}"

    import sympy as sp

    allowed_funcs: Dict[str, Any] = {
        "Eq": sp.Eq,
        "sin": sp.sin,
        "cos": sp.cos,
        "tan": sp.tan,
        "cot": sp.cot,
        "sec": sp.sec,
        "csc": sp.csc,
        "asin": sp.asin,
        "acos": sp.acos,
        "atan": sp.atan,
        "sinh": sp.sinh,
        "cosh": sp.cosh,
        "tanh": sp.tanh,
        "exp": sp.exp,
        "log": sp.log,
        "ln": sp.log,
        "sqrt": sp.sqrt,
        "Abs": sp.Abs,
        "abs": sp.Abs,
        "factorial": sp.factorial,
        "diff": sp.diff,
        "integrate": sp.integrate,
        "limit": sp.limit,
        "series": sp.series,
        "simplify": sp.simplify,
        "expand": sp.expand,
        "factor": sp.factor,
        "Rational": sp.Rational,
        "Sum": sp.Sum,
        "Product": sp.Product,
        "binomial": sp.binomial,
        "gcd": sp.gcd,
        "lcm": sp.lcm,
        "floor": sp.floor,
        "ceiling": sp.ceiling,
        "Max": sp.Max,
        "Min": sp.Min,
    }
    allowed_consts: Dict[str, Any] = {
        "pi": sp.pi,
        "E": sp.E,
        "I": sp.I,
        "oo": sp.oo,
    }
    allowed_binops = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod)
    allowed_unaryops = (ast.UAdd, ast.USub)
    allowed_nodes = (
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Call,
        ast.Name,
        ast.Load,
        ast.Constant,
        ast.Tuple,
        ast.List,
        *allowed_binops,
        *allowed_unaryops,
    )

    var_names: Set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, allowed_nodes):
            return {}, f"禁止使用不安全的 AST 語法節點: {type(node).__name__}"
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float, complex)):
                return {}, "僅允許數值常數，禁止字串或其他型別"
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            # Reject nested Pow / factorial in exponent or base-of-Pow to prevent CPU/RAM DoS (e.g. 2**(2**100))
            for sub in ast.walk(node.right):
                if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Pow):
                    return {}, "禁止巢狀次方運算"
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == "factorial":
                    return {}, "禁止在次方指數中使用 factorial"
            if isinstance(node.left, ast.BinOp) and isinstance(node.left.op, ast.Pow):
                return {}, "禁止巢狀次方運算"
            # Safely bound constant-only exponents (including unary +/- and + - * / combinations)
            def _eval_const_exp(expr: ast.AST) -> Optional[float]:
                if isinstance(expr, ast.Constant) and not isinstance(expr.value, bool) and isinstance(expr.value, (int, float)):
                    return float(expr.value)
                if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.UAdd, ast.USub)):
                    inner = _eval_const_exp(expr.operand)
                    if inner is None:
                        return None
                    return inner if isinstance(expr.op, ast.UAdd) else -inner
                if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
                    lv = _eval_const_exp(expr.left)
                    rv = _eval_const_exp(expr.right)
                    if lv is None or rv is None:
                        return None
                    if isinstance(expr.op, ast.Add):
                        return lv + rv
                    if isinstance(expr.op, ast.Sub):
                        return lv - rv
                    if isinstance(expr.op, ast.Mult):
                        return lv * rv
                    if rv == 0:
                        return None
                    return lv / rv
                return None

            exp_val = _eval_const_exp(node.right)
            if exp_val is not None and abs(exp_val) > 100:
                return {}, "次方指數過大（上限 100）"
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in allowed_funcs:
                fname = node.func.id if isinstance(node.func, ast.Name) else type(node.func).__name__
                return {}, f"禁止呼叫非白名單函式: {fname}"
            if node.keywords:
                return {}, "安全數學模式不支援關鍵字參數呼叫"
            if node.func.id == "factorial" and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, (int, float)) and abs(arg0.value) > 100:
                    return {}, "factorial 引數過大（上限 100）"
        elif isinstance(node, ast.Name):
            name = node.id
            if name in allowed_funcs or name in allowed_consts:
                continue
            if (
                name.startswith("_")
                or name.lower() in _MATH_FORBIDDEN_NAMES
                or keyword.iskeyword(name)
                or not _MATH_VAR_RE.match(name)
            ):
                return {}, f"不允許的識別字名稱: {name}"
            var_names.add(name)

    local_dict: Dict[str, Any] = {**allowed_funcs, **allowed_consts}
    for v in var_names:
        local_dict[v] = sp.Symbol(v)
    if "x" not in local_dict:
        local_dict["x"] = sp.Symbol("x")
    return local_dict, None


def solve_symbolic_math(expression_str: str) -> str:
    """符號代數求解，透過 AST 白名單與安全 parse_expr 解析方程式 (例: 'Eq(x**2 - 4, 0)')"""
    try:
        import sympy as sp
        from sympy.parsing.sympy_parser import parse_expr, standard_transformations

        local_dict, err = _build_safe_math_env(expression_str)
        if err:
            return f"❌ [SECURITY ERROR] 數學解析被拒: {err}"

        safe_globals: Dict[str, Any] = {
            "__builtins__": {},
            "Symbol": sp.Symbol,
            "Integer": sp.Integer,
            "Float": sp.Float,
            "Rational": sp.Rational,
        }
        eq = parse_expr(
            expression_str.strip(),
            local_dict=local_dict,
            global_dict=safe_globals,
            transformations=standard_transformations,
            evaluate=True,
        )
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

    openai_base_raw = data.get("openai_base_url")
    if isinstance(openai_base_raw, str) and openai_base_raw.strip():
        openai_base_url = openai_base_raw.strip()
    elif url:
        openai_base_url = url if url.endswith("/v1") else f"{url.rstrip('/')}/v1"
    else:
        openai_base_url = None

    model_id_raw = data.get("model_id")
    model_id = str(model_id_raw).strip() if isinstance(model_id_raw, str) and model_id_raw.strip() else model_str

    api_key_raw = data.get("api_key")
    api_key = str(api_key_raw).strip() if isinstance(api_key_raw, str) and api_key_raw.strip() else ""

    return {
        "active": True,
        "backend": backend,
        "port": port,
        "url": url,
        "openai_base_url": openai_base_url,
        "model_name": model_str,
        "model_id": model_id,
        "api_key": api_key,
        "n_slot": n_slot,
        "pid": pid,
    }


def list_local_models() -> List[str]:
    """列出共用模型庫資料夾內可用的 GGUF、Strata 與 Magnitude 模型（維持 List[str] 相容簽名）"""
    from core.config_manager import load_settings
    from core.model_scanner import (
        resolve_models_roots,
        scan_llama_models,
        scan_strata_models,
    )
    from core.magnitude_backend import scan_magnitude_models_fast

    cfg = load_settings()
    roots = resolve_models_roots(cfg)
    names: List[str] = [p.name for p in scan_llama_models(roots)]
    names.extend(f"[Strata] {entry['name']}" for entry in scan_strata_models(roots))
    names.extend(
        f"[Magnitude] {entry['name']} ({entry['size_gb']} GB)"
        for entry in scan_magnitude_models_fast(roots)
    )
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