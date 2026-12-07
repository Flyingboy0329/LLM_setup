"""Local utility tools for LLM_setup.

This module is a library; it does not automatically register tools with MCP.
Keep API keys in config/api_keys.json, never in source code.
"""

import json
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

import requests

from core.config_manager import load_settings
from core.model_scanner import (
    resolve_models_root,
    scan_llama_models,
    scan_strata_models,
)

ROOT = Path(__file__).resolve().parent.parent
KEY_FILE = ROOT / "config" / "api_keys.json"
MODEL_DIR = ROOT / "Models"
STATE_FILE = ROOT / ".engine_state.json"


def _admin_ok(secret_key: str) -> bool:
    expected = load_settings().get("admin_secret_key", "")
    return bool(expected) and bool(secret_key) and secret_key == expected


def _safe_path(relative_path: str) -> Path:
    target = (ROOT / relative_path).resolve()
    if target != ROOT and ROOT not in target.parents:
        raise ValueError("路徑超出專案目錄。")
    return target


def _api_keys() -> dict:
    if not KEY_FILE.exists():
        return {}
    try:
        return json.loads(KEY_FILE.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return {}


def read_local_file(relative_path: str, secret_key: str = "") -> str:
    """Read a UTF-8 text file inside the project. Config files require admin key."""
    try:
        path = _safe_path(relative_path)
        if "config" in path.relative_to(ROOT).parts and not _admin_ok(secret_key):
            return "拒絕存取：讀取 config 目錄需要有效管理員金鑰。"
        if not path.is_file():
            return "錯誤：檔案不存在或不是一般檔案。"
        if path.stat().st_size > 2_000_000:
            return "拒絕讀取：檔案超過 2 MB。"
        return path.read_text(encoding="utf-8")
    except Exception as exc:
        return f"讀取失敗：{exc}"


def write_local_file(relative_path: str, content: str, secret_key: str) -> str:
    """Write a UTF-8 text file inside the project; always requires admin key."""
    if not _admin_ok(secret_key):
        return "拒絕寫入：管理員金鑰錯誤或未提供。"
    try:
        path = _safe_path(relative_path)
        if path == ROOT:
            return "拒絕寫入：目標必須是檔案。"
        if len(content) > 1_000_000:
            return "拒絕寫入：內容超過 1 MB。"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return f"寫入完成：{path.relative_to(ROOT)}"
    except Exception as exc:
        return f"寫入失敗：{exc}"


def unified_web_search(query: str, max_results: int = 5) -> dict:
    """Search using Tavily, then Bocha, then DDGS as fallback."""
    if not query.strip():
        return {"provider": None, "results": [], "error": "搜尋內容不可空白。"}

    keys = _api_keys()
    limit = max(1, min(int(max_results), 10))

    tavily_key = keys.get("tavily_api_key", "").strip()
    if tavily_key:
        try:
            from tavily import TavilyClient
            response = TavilyClient(api_key=tavily_key).search(
                query=query, max_results=limit
            )
            return {
                "provider": "tavily",
                "results": response.get("results", []),
                "error": None,
            }
        except Exception:
            pass

    bocha_key = keys.get("bocha_api_key", "").strip()
    if bocha_key:
        try:
            response = requests.post(
                "https://api.bocha.cn/v1/web-search",
                headers={
                    "Authorization": f"Bearer {bocha_key}",
                    "Content-Type": "application/json",
                },
                json={"query": query, "summary": True, "count": limit},
                timeout=20,
            )
            response.raise_for_status()
            return {
                "provider": "bocha",
                "results": response.json(),
                "error": None,
            }
        except Exception:
            pass

    try:
        from ddgs import DDGS
        results = list(DDGS().text(query, max_results=limit))
        return {"provider": "ddgs", "results": results, "error": None}
    except Exception:
        pass

    # Fallback: DuckDuckGo HTML endpoint using requests + BeautifulSoup (no extra package needed)
    try:
        from urllib.parse import parse_qs, unquote
        from bs4 import BeautifulSoup

        resp = requests.post(
            "https://html.duckduckgo.com/html/",
            data={"q": query},
            headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                "Accept-Language": "zh-TW,zh;q=0.9,en-US;q=0.8,en;q=0.7",
            },
            timeout=12,
        )
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        html_results = []
        for item in soup.select(".result")[:limit]:
            link_el = item.select_one("a.result__a")
            if not link_el:
                continue
            href = str(link_el.get("href") or "").strip()
            if "uddg=" in href:
                parsed_qs = parse_qs(urlparse(href).query)
                if "uddg" in parsed_qs and parsed_qs["uddg"]:
                    href = unquote(parsed_qs["uddg"][0])
            snippet_el = item.select_one(".result__snippet")
            html_results.append(
                {
                    "title": link_el.get_text(" ", strip=True),
                    "href": href,
                    "body": snippet_el.get_text(" ", strip=True) if snippet_el else "",
                }
            )
        return {"provider": "ddg_html", "results": html_results, "error": None}
    except Exception as exc:
        return {
            "provider": None,
            "results": [],
            "error": f"所有搜尋路徑皆失敗：{exc}",
        }


def read_webpage_content(url: str, max_chars: int = 20000) -> dict:
    """Fetch public HTTP(S) webpage text. This is not a full browser."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return {"error": "只接受有效 HTTP/HTTPS 網址。"}

    # Avoid obvious local/private network destinations.
    host = parsed.hostname.lower()
    if host in ("localhost", "127.0.0.1", "::1") or host.endswith(".local"):
        return {"error": "拒絕讀取本機或 local 網址。"}

    try:
        from bs4 import BeautifulSoup
        response = requests.get(
            url,
            timeout=15,
            headers={"User-Agent": "LLM_setup/1.0"},
        )
        response.raise_for_status()
        if len(response.content) > 5_000_000:
            return {"error": "網頁回應超過 5 MB。"}
        soup = BeautifulSoup(response.text, "html.parser")
        for node in soup(["script", "style", "noscript", "nav", "footer"]):
            node.decompose()
        text = " ".join(soup.get_text(" ", strip=True).split())
        return {
            "url": response.url,
            "title": soup.title.get_text(strip=True) if soup.title else "",
            "content": text[:max(1000, min(int(max_chars), 50000))],
        }
    except Exception as exc:
        return {"error": str(exc)}


def get_stock_financials(ticker: str, period: str = "1mo") -> dict:
    """Retrieve market data through yfinance; not guaranteed real-time."""
    try:
        import yfinance as yf
        stock = yf.Ticker(ticker.strip())
        history = stock.history(period=period)
        return {
            "ticker": ticker,
            "history": history.reset_index().tail(100).to_dict(orient="records"),
            "info": stock.get_info(),
            "note": "資料可能延遲、缺漏或受供應商限制，不構成投資建議。",
        }
    except Exception as exc:
        return {"ticker": ticker, "error": str(exc)}


def solve_optimization_linear(c, A_ub=None, b_ub=None, A_eq=None, b_eq=None,
                              bounds=None, maximize=False) -> dict:
    """Solve a linear program using scipy.optimize.linprog."""
    try:
        import numpy as np
        from scipy.optimize import linprog
        objective = np.asarray(c, dtype=float)
        result = linprog(
            -objective if maximize else objective,
            A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
            bounds=bounds, method="highs",
        )
        return {
            "success": bool(result.success),
            "status": result.message,
            "objective": float(-result.fun if maximize and result.success
                               else result.fun) if result.success else None,
            "variables": result.x.tolist() if result.success else None,
        }
    except Exception as exc:
        return {"success": False, "error": str(exc)}


def solve_symbolic_math(expression: str, variable: str = "x") -> dict:
    """Parse a symbolic expression and solve expression == 0."""
    try:
        import sympy as sp
        if len(expression) > 500:
            return {"error": "表達式過長。"}
        symbol = sp.Symbol(variable)
        expr = sp.sympify(expression, locals={variable: symbol})
        return {
            "expression": str(expr),
            "solutions": [str(x) for x in sp.solve(expr, symbol)],
        }
    except Exception as exc:
        return {"error": str(exc)}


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
    """Read .engine_state.json and report the live active backend endpoint."""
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
    if isinstance(backend_raw, str) and backend_raw.strip():
        backend = backend_raw.strip()
    else:
        backend = "llama.cpp"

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


def list_local_models() -> List[Dict[str, Any]]:
    """List GGUF and Strata models from the shared configured models root."""
    models_root = resolve_models_root(load_settings(), default_dir=MODEL_DIR)
    items: List[Dict[str, Any]] = []

    for p in scan_llama_models(models_root):
        try:
            size_gb = round(p.stat().st_size / 1024**3, 2)
        except OSError:
            size_gb = 0.0
        items.append({
            "name": p.name,
            "backend": "llama.cpp",
            "size_gb": size_gb,
            "path": str(p),
        })

    for entry in scan_strata_models(models_root):
        items.append({
            "name": entry["name"],
            "backend": "strata",
            "size_gb": entry.get("size_gb", 0.0),
            "path": entry["path"],
            "kind": entry.get("kind"),
            "launchable": entry.get("launchable", True),
        })

    return items


def get_system_telemetry() -> dict:
    """Read-only CPU/RAM/GPU telemetry plus active backend endpoint."""
    import psutil
    result = {
        "cpu_percent": psutil.cpu_percent(interval=0.5),
        "ram_percent": psutil.virtual_memory().percent,
        "gpus": [],
        "active_backend": get_active_backend_endpoint(),
    }
    try:
        import pynvml
        pynvml.nvmlInit()
        for i in range(pynvml.nvmlDeviceGetCount()):
            gpu = pynvml.nvmlDeviceGetHandleByIndex(i)
            mem = pynvml.nvmlDeviceGetMemoryInfo(gpu)
            temp = pynvml.nvmlDeviceGetTemperature(
                gpu, pynvml.NVML_TEMPERATURE_GPU
            )
            result["gpus"].append({
                "index": i,
                "name": pynvml.nvmlDeviceGetName(gpu),
                "vram_used_mb": round(mem.used / 1024**2),
                "vram_free_mb": round(mem.free / 1024**2),
                "temperature_c": temp,
            })
        pynvml.nvmlShutdown()
    except Exception as exc:
        result["gpu_error"] = str(exc)
    return result


def execute_powershell(command: str, secret_key: str, timeout: int = 20) -> dict:
    """Run a local PowerShell command only with the admin key.

    Keep this function disconnected from unauthenticated network endpoints.
    Arbitrary shell execution is powerful; only expose it through a trusted,
    authenticated local control path.
    """
    if not _admin_ok(secret_key):
        return {"ok": False, "error": "管理員金鑰驗證失敗。"}
    if not command.strip() or len(command) > 4000:
        return {"ok": False, "error": "命令為空或長度超限。"}
    try:
        completed = subprocess.run(
            ["powershell.exe", "-NoProfile", "-NonInteractive",
             "-Command", command],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=max(1, min(int(timeout), 60)),
            shell=False,
        )
        return {
            "ok": completed.returncode == 0,
            "returncode": completed.returncode,
            "stdout": completed.stdout[-12000:],
            "stderr": completed.stderr[-12000:],
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}
