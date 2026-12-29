import React, { useEffect, useRef, useState } from "react";
import { Check, FolderOpen, Play, Plus, RefreshCw, Square } from "lucide-react";
import { apiGet, apiPost } from "../api/sidecar";

interface ShopItem {
  id: string;
  icon: string;
  name: string;
  description: string;
  installed: boolean;
}

interface BuiltinTool {
  icon: string;
  name: string;
  desc: string;
}

interface FolderTool {
  name?: string;
  file?: string;
  ext?: string;
  desc?: string;
}

interface McpPayload {
  mcp_dir: string;
  server_url: string;
  running: boolean;
  port: number;
  start_mode: string;
  shop: ShopItem[];
  builtin_tools: BuiltinTool[];
  folder_tools: FolderTool[];
}

function formatFolderExt(f: FolderTool): string {
  const raw = (f.ext || "").trim().replace(/^\./, "");
  if (raw) return raw.toLowerCase();
  if (f.file && f.file.includes(".")) {
    const ext = f.file.split(".").pop()?.trim();
    if (ext) return ext.toLowerCase();
  }
  return "file";
}

export const McpPage: React.FC = () => {
  const [data, setData] = useState<McpPayload | null>(null);
  const [busyToggle, setBusyToggle] = useState(false);
  const [busyMode, setBusyMode] = useState(false);
  const [installingId, setInstallingId] = useState<string | null>(null);
  const [notice, setNotice] = useState("");
  const noticeTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const showNotice = (msg: string) => {
    setNotice(msg);
    if (noticeTimerRef.current) clearTimeout(noticeTimerRef.current);
    noticeTimerRef.current = setTimeout(() => {
      setNotice("");
      noticeTimerRef.current = null;
    }, 3500);
  };

  useEffect(() => {
    return () => {
      if (noticeTimerRef.current) clearTimeout(noticeTimerRef.current);
    };
  }, []);

  const load = () => {
    apiGet<McpPayload>("/api/mcp").then((res) => {
      if (res) setData(res);
    });
  };

  useEffect(() => {
    load();
  }, []);

  const toggleMcp = async () => {
    if (busyToggle) return;
    setBusyToggle(true);
    try {
      const res = await apiPost<{ ok: boolean; error?: string; mcp?: McpPayload }>("/api/mcp/toggle", {}, 20000);
      if (res?.mcp) setData(res.mcp);
      else load();
      if (!res || res.ok === false) {
        showNotice(`❌ 切換 MCP 失敗：${res?.error || "Sidecar (:18770) 無回應"}`);
      }
    } finally {
      setBusyToggle(false);
    }
  };

  const changeMode = async (mode: string) => {
    if (busyMode) return;
    setBusyMode(true);
    try {
      const res = await apiPost<{ ok: boolean; error?: string; mcp?: McpPayload }>("/api/mcp/mode", { start_mode: mode });
      if (res?.mcp) setData(res.mcp);
      if (!res || res.ok === false) {
        showNotice(`❌ 切換啟動模式失敗：${res?.error || "Sidecar 無回應"}`);
      }
    } finally {
      setBusyMode(false);
    }
  };

  const installItem = async (id: string) => {
    if (installingId) return;
    setInstallingId(id);
    try {
      const res = await apiPost<{ ok: boolean; error?: string; mcp?: McpPayload }>("/api/mcp/install", { id });
      if (res?.mcp) setData(res.mcp);
      if (!res || res.ok === false) {
        showNotice(`❌ 安裝失敗：${res?.error || "Sidecar 無回應"}`);
      } else {
        showNotice("✅ 已加入 MCP 工具設定檔");
      }
    } finally {
      setInstallingId(null);
    }
  };

  const mcpRunning = Boolean(data?.running);
  const builtinCount = data?.builtin_tools.length ?? 0;
  const folderCount = data?.folder_tools.length ?? 0;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      {/* 1. Real MCP Server Control Card */}
      <section className="glass card">
        <div className="card-head" style={{ flexWrap: "wrap" }}>
          <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
            <h2 className="card-title">MCP SERVER + TOOLS</h2>
            <select
              className="field-select"
              disabled={busyMode}
              value={data?.start_mode || "model"}
              onChange={(e) => void changeMode(e.target.value)}
            >
              <option value="model">完整模型模式</option>
              <option value="mcp">僅 MCP Server + tools</option>
            </select>
            <span className="status-badge" style={{ color: mcpRunning ? "var(--ok)" : "var(--fg-muted)" }}>
              {mcpRunning ? `● ${data?.server_url} · ${builtinCount} tools` : `○ MCP OFFLINE (:${data?.port || 8765})`}
            </span>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            {notice && <span style={{ fontSize: 12, color: "var(--accent-2)", fontWeight: 600 }}>{notice}</span>}
            <button
              className={`pill-btn ${mcpRunning ? "" : "primary"}`}
              disabled={busyToggle}
              style={mcpRunning ? { borderColor: "var(--danger)", color: "var(--danger)" } : undefined}
              onClick={() => void toggleMcp()}
            >
              {busyToggle ? "切換中..." : mcpRunning ? <><Square size={12} /> 停止 MCP</> : <><Play size={13} /> 啟動 MCP</>}
            </button>
          </div>
        </div>
        <div className="disk-tile" style={{ fontSize: 12, color: mcpRunning ? "var(--ok)" : "var(--fg-muted)" }}>
          {builtinCount} 個已註冊工具（{mcpRunning ? "服務運行中" : "服務未啟動"}）| 搜尋、網頁正文、股價、符號數學、線性規劃、硬體遙測、模型清單、讀檔、寫檔、PowerShell（沿用管理員金鑰驗證）
        </div>
      </section>

      {/* 2. Folder Scanner */}
      <section className="glass card">
        <div className="card-head" style={{ flexWrap: "wrap" }}>
          <div>
            <h3 className="card-title" style={{ color: "var(--accent-2)" }}>📂 資料夾檔案導入偵測（Rust 即時掃描）</h3>
            <p className="card-sub">將 .json / .py / .js / .exe 放入指定資料夾即可自動偵測顯示：{data?.mcp_dir ?? "mcp_tools/"}</p>
          </div>
          <div style={{ display: "flex", gap: 8 }}>
            <button className="pill-btn" onClick={() => apiPost("/api/mcp/open_dir")}>
              <FolderOpen size={13} /> 開啟資料夾
            </button>
            <button className="pill-btn primary" onClick={load}>
              <RefreshCw size={13} /> 立即掃描
            </button>
          </div>
        </div>
      </section>

      {/* 3. Official MCP Shop (4x2 Grid) */}
      <section className="glass card">
        <h3 className="card-title">🛒 Official MCP Shop（官方與常用精選清單）</h3>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(230px, 1fr))", gap: 10 }}>
          {(data?.shop ?? []).map((item) => {
            const isInstallingThis = installingId === item.id;
            return (
              <div key={item.id} className="disk-tile" style={{ justifyContent: "space-between", gap: 8 }}>
                <div>
                  <strong style={{ fontSize: 13 }}>{item.icon} {item.name}</strong>
                  <div style={{ fontSize: 11.5, color: "var(--fg-muted)", marginTop: 4 }}>{item.description}</div>
                </div>
                <button
                  className={`pill-btn ${item.installed ? "" : "primary"}`}
                  disabled={item.installed || Boolean(installingId)}
                  style={{
                    justifyContent: "center",
                    color: item.installed ? "var(--ok)" : undefined,
                    borderColor: item.installed ? "var(--ok)" : undefined,
                  }}
                  onClick={() => !item.installed && void installItem(item.id)}
                >
                  {item.installed ? (
                    <><Check size={13} /> 已加入</>
                  ) : isInstallingThis ? (
                    "加入中..."
                  ) : (
                    <><Plus size={13} /> 安裝到資料夾</>
                  )}
                </button>
              </div>
            );
          })}
        </div>
      </section>

      {/* 4. Showcase Grid */}
      <section className="glass card">
        <h3 className="card-title">
          ✨ 已載入 MCP Tools 展示區（共 {builtinCount + folderCount} 項：內建 {builtinCount} + 資料夾 {folderCount}）
        </h3>
        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(270px, 1fr))", gap: 10 }}>
          {(data?.builtin_tools ?? []).map((t) => (
            <div key={t.name} className="disk-tile">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <strong style={{ fontSize: 13 }}>{t.icon} {t.name}</strong>
                <span className="speed-pill speed-green">內建 Core</span>
              </div>
              <span style={{ fontSize: 11.5, color: "var(--fg-muted)" }}>{t.desc}</span>
            </div>
          ))}
          {(data?.folder_tools ?? []).map((f, idx) => (
            <div key={idx} className="disk-tile">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <strong style={{ fontSize: 13 }}>🧩 {f.name || f.file}</strong>
                <span className="status-badge">資料夾 ({formatFolderExt(f)})</span>
              </div>
              <span style={{ fontSize: 11.5, color: "var(--fg-muted)" }}>{f.desc || f.file}</span>
            </div>
          ))}
        </div>
      </section>
    </div>
  );
};
