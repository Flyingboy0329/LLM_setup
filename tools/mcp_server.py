import json
import os
import sys
from pathlib import Path
try:
    from mcp.server.mcpserver import MCPServer as FastMCP
    MCP_V2 = True
except ImportError:
    from mcp.server.fastmcp import FastMCP
    MCP_V2 = False

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from tools.system_tools import (
    read_local_file,
    write_local_file,
    unified_web_search,
    read_webpage_content,
    get_stock_financials,
    solve_linear_programming,
    solve_symbolic_math,
    list_local_models,
    get_system_telemetry,
    get_active_backend_endpoint,
    execute_powershell
)

mcp = FastMCP("pan-tools")

@mcp.tool()
def tool_read_file(relative_path: str, secret_key: str = "") -> str:
    """讀取本機檔案 (受 secret_key 保護)"""
    return read_local_file(relative_path, secret_key)

@mcp.tool()
def tool_write_file(relative_path: str, content: str, secret_key: str = "") -> str:
    """寫入本機檔案 (必須提供正確的 secret_key)"""
    return write_local_file(relative_path, content, secret_key)

@mcp.tool()
def tool_execute_command(command: str, secret_key: str = "") -> str:
    """執行 PowerShell 系統指令 (必須提供正確的 secret_key)"""
    return execute_powershell(command, secret_key)

@mcp.tool()
def tool_web_search(query: str, max_results: int = 5) -> str:
    """即時多軌聯網搜尋 (Tavily/Bocha/DDGS)"""
    return unified_web_search(query, max_results)

@mcp.tool()
def tool_get_stock(ticker: str) -> str:
    """查詢台股 (例: 2330.TW) 或美股即時行情與財務指標"""
    return get_stock_financials(ticker)

@mcp.tool()
def tool_system_telemetry() -> dict:
    """讀取伺服器 CPU/RAM、雙卡 RTX 顯存溫度與目前作用中後端狀態"""
    data = get_system_telemetry()
    if isinstance(data, dict) and "active_backend" not in data:
        data["active_backend"] = get_active_backend_endpoint()
    return data

@mcp.tool()
def tool_symbolic_math(expression: str) -> str:
    """SymPy 符號數學方程式與微積分求解"""
    return solve_symbolic_math(expression)

@mcp.tool()
def tool_read_webpage(url: str) -> str:
    """讀取網頁正文。"""
    return read_webpage_content(url)

@mcp.tool()
def tool_linear_programming(c: list[float], A_ub: list[list[float]], b_ub: list[float]) -> str:
    """線性規劃最小化求解。"""
    return solve_linear_programming(c, A_ub, b_ub)

@mcp.tool()
def tool_list_models() -> list[str]:
    """列出共用模型庫內的 GGUF 與 Strata 模型。"""
    return list_local_models()


def tool_active_backend() -> dict:
    """回傳目前作用中後端端點狀態（維持 10 tools 註冊合約，不另外註冊為 @mcp.tool）。"""
    return get_active_backend_endpoint()


@mcp.resource("backend://active")
def resource_active_backend() -> str:
    """MCP Resource: 目前作用中推論後端端點 (llama.cpp / Strata)。"""
    return json.dumps(get_active_backend_endpoint(), ensure_ascii=False)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--http", action="store_true")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if args.http:
        from starlette.middleware.cors import CORSMiddleware
        import uvicorn

        asgi_app = mcp.streamable_http_app()
        cors_app = CORSMiddleware(
            asgi_app,
            allow_origins=["*"],
            allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
            allow_headers=["*"],
            expose_headers=["Mcp-Session-Id"],
        )
        uvicorn.run(cors_app, host="127.0.0.1", port=args.port, log_level="info")
    else:
        mcp.run(transport="stdio")
