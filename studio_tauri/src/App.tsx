import React, { useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { getCurrentWindow } from "@tauri-apps/api/window";
import {
  Box,
  Clock,
  Cpu,
  Home,
  Image,
  MessageSquare,
  Mic,
  Minimize2,
  Maximize2,
  Minus,
  Moon,
  Play,
  Settings,
  Square,
  Sun,
  X,
} from "lucide-react";
import { HomePage } from "./pages/HomePage";
import { ModelsPage } from "./pages/ModelsPage";
import { RunPage, SystemTelemetry } from "./pages/RunPage";
import { MediaStudioPage } from "./pages/MediaStudioPage";
import { SchedulePage } from "./pages/SchedulePage";
import { JarvisPage } from "./pages/JarvisPage";
import { McpPage } from "./pages/McpPage";
import { SettingsPage } from "./pages/SettingsPage";
import { DcBotPage } from "./pages/DcBotPage";
import { apiGet, apiPost } from "./api/sidecar";

const FALLBACK_TELEMETRY: SystemTelemetry = {
  cpu_pct: 18,
  ram_used_gb: 14.8,
  ram_total_gb: 31.8,
  ram_pct: 46.5,
  gpus: [
    { index: 0, name: "RTX 5060 Ti", util_pct: 13, vram_used_gb: 2.2, vram_total_gb: 15.9, temp_c: 42 },
    { index: 1, name: "RTX 3060", util_pct: 4, vram_used_gb: 0.4, vram_total_gb: 12.0, temp_c: 39 },
  ],
  disks: [
    { mount: "C:", free_gb: 279, total_gb: 500, used_pct: 44 },
    { mount: "D:", free_gb: 422, total_gb: 959, used_pct: 56 },
  ],
};

export type PageId = "home" | "models" | "run" | "media" | "schedule" | "jarvis" | "dcbot" | "mcp" | "settings";

export interface LaunchTarget {
  backend: "llama" | "strata" | "magnitude" | "basalt";
  modelPath: string;
}

const NAV_ITEMS: { id: PageId; label: string; icon: React.ReactNode }[] = [
  { id: "home", label: "主頁總覽", icon: <Home size={20} /> },
  { id: "models", label: "模型中心 (HF)", icon: <Box size={20} /> },
  { id: "run", label: "推論執行", icon: <Play size={20} /> },
  { id: "media", label: "創作工坊（畫圖/影片）", icon: <Image size={20} /> },
  { id: "schedule", label: "定時任務", icon: <Clock size={20} /> },
  { id: "jarvis", label: "Nova", icon: <Mic size={20} /> },
  { id: "dcbot", label: "DC Bot", icon: <MessageSquare size={20} /> },
  { id: "mcp", label: "MCP Tools", icon: <Cpu size={20} /> },
];

export function App() {
  const isTauri = typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
  const [theme, setTheme] = useState<"spatial" | "frosted">("spatial");
  const [compact, setCompact] = useState(false);
  const [page, setPage] = useState<PageId>("run");
  const [telemetry, setTelemetry] = useState<SystemTelemetry>(FALLBACK_TELEMETRY);
  const [cpuTempC, setCpuTempC] = useState<number | null>(null);
  const [launchTarget, setLaunchTarget] = useState<LaunchTarget | null>(null);
  const [activeBackend, setActiveBackend] = useState<string | null>(null);
  const [activePort, setActivePort] = useState<number>(0);
  const [ngrokRunning, setNgrokRunning] = useState<boolean>(false);
  const [novaPendingCount, setNovaPendingCount] = useState<number>(0);
  const [dcBotOnline, setDcBotOnline] = useState<boolean>(false);
  const [engineStatuses, setEngineStatuses] = useState<Record<string, string>>({
    llama: "OFFLINE",
    strata: "OFFLINE",
    magnitude: "OFFLINE",
    basalt: "OFFLINE",
    mcp: "IDLE",
  });

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  useEffect(() => {
    const ctrl = new AbortController();
    apiGet<Record<string, any>>("/api/settings", 2, 6000, ctrl.signal).then((cfg) => {
      if (!cfg) return;
      if (cfg.spatial_theme === "frosted" || cfg.spatial_theme === "spatial") {
        setTheme(cfg.spatial_theme);
      }
      const zoomNum = Number(cfg.ui_zoom || (String(cfg.ui_scale || "100").replace("%", "") as any) / 100 || 1);
      if (zoomNum > 0.6 && zoomNum <= 1.5 && Math.abs(zoomNum - 1.0) > 0.01) {
        (document.documentElement.style as any).zoom = String(zoomNum);
      }
    });
    return () => ctrl.abort();
  }, []);

  useEffect(() => {
    let active = true;
    let timer: ReturnType<typeof setTimeout> | null = null;
    let ctrl: AbortController | null = null;

    const poll = async () => {
      if (!active) return;
      ctrl = new AbortController();
      let gotTauriTel = false;
      if (isTauri) {
        try {
          const data = await invoke<SystemTelemetry>("get_telemetry");
          if (active && data) {
            setTelemetry(data);
            gotTauriTel = true;
          }
        } catch {
          // Fallback to Sidecar /api/telemetry
        }
      }
      if (!gotTauriTel) {
        const pyTel = await apiGet<SystemTelemetry>("/api/telemetry", 0, 5000, ctrl.signal);
        if (active && pyTel && typeof pyTel.cpu_pct === "number") {
          setTelemetry(pyTel);
        }
      }
      const extra = await apiGet<{
        cpu_temp_c: number | null;
        engines: Record<string, string>;
        active_port?: number;
        active_backend?: string | null;
        ngrok?: { running?: boolean; url?: string };
      }>("/api/telemetry_extra", 0, 5000, ctrl.signal);
      if (active && extra) {
        setCpuTempC(extra.cpu_temp_c);
        if (extra.engines) setEngineStatuses(extra.engines);
        if (extra.active_backend !== undefined) setActiveBackend(extra.active_backend ?? null);
        if (typeof extra.active_port === "number") setActivePort(extra.active_port);
        if (extra.ngrok && typeof extra.ngrok.running === "boolean") {
          setNgrokRunning(extra.ngrok.running);
        }
      }
      if (active) {
        timer = setTimeout(poll, 1500);
      }
    };

    poll();
    return () => {
      active = false;
      if (timer) clearTimeout(timer);
      ctrl?.abort();
    };
  }, []);

  const toggleCompact = async () => {
    const next = !compact;
    setCompact(next);
    if (next) setPage("run");
    try {
      await invoke("set_compact_mode", { compact: next });
    } catch {
      // Browser fallback
    }
  };

  const handleWindowClose = async () => {
    try {
      await getCurrentWindow().close();
    } catch {
      window.close();
    }
  };

  const handleExecuteModel = (kind: string, path: string) => {
    const b: LaunchTarget["backend"] =
      kind === "strata" || kind === "magnitude" || kind === "basalt" ? kind : "llama";
    setLaunchTarget({ backend: b, modelPath: path });
    setPage("run");
  };

  return (
    <div onContextMenu={(e) => e.preventDefault()} style={{ height: "100%" }}>
      <div className="ambient" />

      <div className={`app-shell ${compact ? "compact" : ""}`}>
        {/* Top Floating Glass Bar (Draggable Custom Titlebar) */}
        <header className="glass top-bar" data-tauri-drag-region>
          {!compact && (
            <div className="brand" data-tauri-drag-region>
              <span className="orb-dot" data-tauri-drag-region />
              <span className="brand-title" data-tauri-drag-region>AI Director Studio</span>
              <span className="ver-pill" data-tauri-drag-region>
                {isTauri ? "v2.0 RUST · TAURI" : "v2.0 LIVE · PYTHON"}
              </span>
            </div>
          )}

          <div
            className="top-actions"
            data-tauri-drag-region
            style={{ marginLeft: compact ? 0 : "auto", width: compact ? "100%" : "auto", justifyContent: compact ? "space-between" : "flex-end" }}
          >
            <button
              className="pill-btn"
              onClick={() =>
                setTheme((prev) => {
                  const next = prev === "spatial" ? "frosted" : "spatial";
                  apiPost("/api/settings", { spatial_theme: next });
                  return next;
                })
              }
            >
              {theme === "spatial" ? <Moon size={14} /> : <Sun size={14} />}
              {theme === "spatial" ? "夜間 Spatial" : "日間 Frosted"}
            </button>

            <button className="pill-btn" onClick={toggleCompact}>
              {compact ? <Maximize2 size={14} /> : <Minimize2 size={14} />}
              {compact ? "完整控制" : "簡約視窗"}
            </button>

            {!compact && (
              <div className="top-badges">
                {(["llama", "strata", "magnitude", "basalt", "mcp"] as const).map((k) => {
                  const st = engineStatuses[k] || (k === "mcp" ? "IDLE" : "OFFLINE");
                  const isOn = st === "ONLINE";
                  return (
                    <span
                      key={k}
                      className="status-badge"
                      style={isOn ? { color: "var(--ok)", borderColor: "var(--ok)" } : undefined}
                    >
                      {k.toUpperCase()}: {st}
                    </span>
                  );
                })}
              </div>
            )}

            {isTauri && (
              <div className="win-controls">
                <button
                  className="win-btn"
                  title="最小化"
                  onClick={() => getCurrentWindow().minimize().catch(() => {})}
                >
                  <Minus size={13} />
                </button>
                {!compact && (
                  <button
                    className="win-btn"
                    title="最大化 / 還原"
                    onClick={() => getCurrentWindow().toggleMaximize().catch(() => {})}
                  >
                    <Square size={11} />
                  </button>
                )}
                <button className="win-btn close" title="關閉" onClick={handleWindowClose}>
                  <X size={13} />
                </button>
              </div>
            )}
          </div>
        </header>

        {/* Workspace */}
        <div className="workspace">
          {!compact && (
            <nav className="glass dock" aria-label="主導覽">
              {NAV_ITEMS.map((item) => {
                const showNovaBadge = item.id === "jarvis" && novaPendingCount > 0;
                const showDcBotDot =
                  item.id === "dcbot" && (engineStatuses.dc_bot === "ONLINE" || dcBotOnline);
                return (
                  <button
                    key={item.id}
                    title={
                      showNovaBadge
                        ? `${item.label}（${novaPendingCount} 件待審批）`
                        : showDcBotDot
                        ? `${item.label}（ONLINE 背景掛網中）`
                        : item.label
                    }
                    className={`dock-btn ${page === item.id ? "active" : ""}`}
                    style={{ position: "relative" }}
                    onClick={() => setPage(item.id)}
                  >
                    {item.icon}
                    {showNovaBadge && (
                      <span
                        style={{
                          position: "absolute",
                          top: 2,
                          right: 2,
                          minWidth: 16,
                          height: 16,
                          padding: "0 4px",
                          borderRadius: 999,
                          background: "#ef5350",
                          color: "#ffffff",
                          fontSize: 10,
                          fontWeight: 700,
                          lineHeight: "16px",
                          textAlign: "center",
                          boxShadow: "0 0 0 2px rgba(15, 20, 32, 0.85)",
                          pointerEvents: "none",
                        }}
                      >
                        {novaPendingCount > 99 ? "99+" : novaPendingCount}
                      </span>
                    )}
                    {showDcBotDot && (
                      <span
                        style={{
                          position: "absolute",
                          top: 6,
                          right: 6,
                          width: 9,
                          height: 9,
                          borderRadius: "50%",
                          background: "#22c55e",
                          boxShadow: "0 0 0 2px rgba(15, 20, 32, 0.85), 0 0 8px rgba(34, 197, 94, 0.9)",
                          pointerEvents: "none",
                        }}
                      />
                    )}
                  </button>
                );
              })}
              <div className="dock-spacer" />
              <button
                title="系統設定"
                className={`dock-btn ${page === "settings" ? "active" : ""}`}
                onClick={() => setPage("settings")}
              >
                <Settings size={20} />
              </button>
            </nav>
          )}

          <main className="glass-strong stage">
            {page === "home" && <HomePage onNavigate={setPage} />}
            {page === "models" && <ModelsPage onExecuteModel={handleExecuteModel} />}
            {page === "run" && (
              <RunPage
                telemetry={telemetry}
                cpuTempC={cpuTempC}
                engineStatuses={engineStatuses}
                onStatusesChange={setEngineStatuses}
                activeBackend={activeBackend}
                activePort={activePort}
                ngrokRunning={ngrokRunning}
                onNgrokRunningChange={setNgrokRunning}
                compact={compact}
                launchTarget={launchTarget}
                onConsumeLaunchTarget={() => setLaunchTarget(null)}
              />
            )}
            <div style={{ display: page === "media" ? "block" : "none" }}>
              <MediaStudioPage isVisible={page === "media"} />
            </div>
            {page === "schedule" && <SchedulePage />}
            <div style={{ display: page === "jarvis" ? "block" : "none" }}>
              <JarvisPage
                isVisible={page === "jarvis"}
                onPendingCountChange={setNovaPendingCount}
              />
            </div>
            <div style={{ display: page === "dcbot" ? "block" : "none" }}>
              <DcBotPage
                isVisible={page === "dcbot"}
                onStatusChange={setDcBotOnline}
              />
            </div>
            {page === "mcp" && <McpPage />}
            {page === "settings" && <SettingsPage />}
          </main>
        </div>

        {!compact && (
          <footer className="footer-bar">
            <span>LLM_SETUP STUDIO  |  NEURAL INGESTION &amp; AUTO-DEPLOY</span>
            <span>Developed by Pan Bo-Han (潘柏翰)</span>
          </footer>
        )}
      </div>
    </div>
  );
}

export default App;
