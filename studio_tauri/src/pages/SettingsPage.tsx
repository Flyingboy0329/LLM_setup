import React, { useCallback, useEffect, useRef, useState } from "react";
import { Copy, Download, Eye, EyeOff, FolderPlus, Globe, Play, Plus, RefreshCw, Save, Square, Star, Trash2 } from "lucide-react";
import { apiGet, apiPost } from "../api/sidecar";
import {
  fetchEnginesStatus,
  getCachedEnginesStatus,
  type EngineInfo,
  type InstallProg,
  type LlamaVersionItem,
} from "../lib/engines";

type SettingsTab = "system" | "tailscale" | "engines";

interface TailscaleInfo {
  installed: boolean;
  connected?: boolean;
  running?: boolean;
  ip: string;
  self_name?: string;
  peers?: { name: string; ip: string; online: boolean }[];
  port: number;
  token: string;
  enabled: boolean;
  url: string;
  error?: string;
}

function parsePortValue(raw: string, fallback = 8780): number {
  const n = parseInt(raw.trim(), 10);
  if (Number.isNaN(n) || n < 1 || n > 65535) return fallback;
  return n;
}

export const SettingsPage: React.FC = () => {
  const [tab, setTab] = useState<SettingsTab>("system");
  const [modelsDirs, setModelsDirs] = useState<string[]>([]);
  const [newDir, setNewDir] = useState("");
  const [selectedDir, setSelectedDir] = useState<number>(0);

  const [strataCli, setStrataCli] = useState("");
  const [basaltCli, setBasaltCli] = useState("");
  const [basaltAdaCli, setBasaltAdaCli] = useState("");
  const [basaltAmpereCli, setBasaltAmpereCli] = useState("");
  const [primaryReserve, setPrimaryReserve] = useState(1024);
  const [secondaryReserve, setSecondaryReserve] = useState(512);
  const [hfToken, setHfToken] = useState("");
  const [showToken, setShowToken] = useState(false);
  const [uiZoom, setUiZoom] = useState("1.0");
  const [autoRestart, setAutoRestart] = useState(false);
  const [allowLan, setAllowLan] = useState(false);
  const [minToTray, setMinToTray] = useState(false);
  const [savedMsg, setSavedMsg] = useState("");
  const [savedTone, setSavedTone] = useState<"ok" | "error">("ok");
  const [savingSystem, setSavingSystem] = useState(false);
  const [pickingDir, setPickingDir] = useState(false);

  // Tab 2: Tailscale
  const [ts, setTs] = useState<TailscaleInfo | null>(null);
  const [tsPortText, setTsPortText] = useState<string>("8780");
  const [busyTs, setBusyTs] = useState(false);
  // Tab 3: Engines (hydrated from cache so tab switches render instantly without flash)
  const initialEnginesCache = useRef(getCachedEnginesStatus()).current;
  const [engines, setEngines] = useState<EngineInfo[]>(() => initialEnginesCache?.engines || []);
  const [enginesError, setEnginesError] = useState("");
  const [isLoadingEngines, setIsLoadingEngines] = useState(false);
  const [enginesScanning, setEnginesScanning] = useState(() => Boolean(initialEnginesCache?.scanning));
  const [enginesStale, setEnginesStale] = useState(() => Boolean(initialEnginesCache?.stale));
  const [enginesUpdatedAt, setEnginesUpdatedAt] = useState<number | null>(
    () => initialEnginesCache?.updated_at ?? (initialEnginesCache ? initialEnginesCache.cachedAt / 1000 : null)
  );
  const [llamaVersions, setLlamaVersions] = useState<LlamaVersionItem[]>(() => initialEnginesCache?.llama_versions || []);
  const [activeLlamaDir, setActiveLlamaDir] = useState(() => initialEnginesCache?.active_llama_dir || "");
  const [instProg, setInstProg] = useState<Record<string, InstallProg>>(() => initialEnginesCache?.progress || {});

  const enginesReqSeqRef = useRef(0);
  const enginesAbortRef = useRef<AbortController | null>(null);
  const scanPollCountRef = useRef(0);

  const flashTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const flash = useCallback((msg: string, tone: "ok" | "error" = "ok") => {
    setSavedTone(tone);
    setSavedMsg(msg);
    if (flashTimerRef.current) clearTimeout(flashTimerRef.current);
    flashTimerRef.current = setTimeout(() => {
      setSavedMsg("");
      flashTimerRef.current = null;
    }, 3200);
  }, []);

  useEffect(() => {
    return () => {
      if (flashTimerRef.current) clearTimeout(flashTimerRef.current);
    };
  }, []);

  useEffect(() => {
    apiGet<Record<string, any>>("/api/settings").then((cfg) => {
      if (!cfg) return;
      if (Array.isArray(cfg.models_dirs)) setModelsDirs(cfg.models_dirs);
      if (cfg.strata_cli_path) setStrataCli(String(cfg.strata_cli_path));
      if (cfg.basalt_cli_path) setBasaltCli(String(cfg.basalt_cli_path));
      if (cfg.basalt_ada_cli_path) setBasaltAdaCli(String(cfg.basalt_ada_cli_path));
      if (cfg.basalt_ampere_cli_path) setBasaltAmpereCli(String(cfg.basalt_ampere_cli_path));
      const pri = cfg.primary_gpu_reserve_mb ?? cfg.strata_primary_reserve_mb;
      const sec = cfg.secondary_gpu_reserve_mb ?? cfg.strata_secondary_reserve_mb;
      if (pri !== undefined) setPrimaryReserve(Number(pri));
      if (sec !== undefined) setSecondaryReserve(Number(sec));
      if (cfg.hf_token) setHfToken(String(cfg.hf_token));
      if (cfg.ui_zoom !== undefined) setUiZoom(String(cfg.ui_zoom));
      setAutoRestart(Boolean(cfg.auto_restart || cfg.auto_restart_on_crash));
      setAllowLan(Boolean(cfg.lan_access || cfg.allow_lan_bind));
      setMinToTray(Boolean(cfg.minimize_to_tray));
    });
  }, []);

  const loadTailscale = useCallback(async () => {
    const res = await apiGet<TailscaleInfo>("/api/tailscale/status");
    if (res) {
      setTs(res);
      setTsPortText(String(res.port || 8780));
    }
  }, []);

  const loadEngines = useCallback(
    async (options: { retries?: number; forceRefresh?: boolean; silent?: boolean } = {}) => {
      const { retries = 1, forceRefresh = false, silent = false } = options;
      const reqId = ++enginesReqSeqRef.current;

      // Cancel any previous in-flight request only for non-silent/manual or initial fetches
      if (!silent) {
        enginesAbortRef.current?.abort();
      }
      const ctrl = new AbortController();
      if (!silent) {
        enginesAbortRef.current = ctrl;
        setIsLoadingEngines(true);
      }
      if (forceRefresh) {
        scanPollCountRef.current = 0;
      }

      const res = await fetchEnginesStatus({
        forceRefresh,
        retries,
        timeoutMs: forceRefresh ? 8000 : 6000,
        signal: ctrl.signal,
      });

      // Ignore superseded or aborted requests
      if (ctrl.signal.aborted || reqId !== enginesReqSeqRef.current) {
        if (!silent && reqId === enginesReqSeqRef.current) setIsLoadingEngines(false);
        return;
      }
      if (!silent) setIsLoadingEngines(false);

      if (!res.ok) {
        if (!res.aborted) {
          // Keep existing cached cards visible; show a clear non-destructive error banner
          setEnginesError(res.error);
        }
        return;
      }

      const snap = res.data;
      setEnginesError("");
      setEngines(snap.engines);
      setLlamaVersions(snap.llama_versions);
      setActiveLlamaDir(snap.active_llama_dir);
      setInstProg(snap.progress);
      setEnginesScanning(Boolean(snap.scanning));
      setEnginesStale(Boolean(snap.stale));
      setEnginesUpdatedAt(snap.updated_at ?? snap.cachedAt / 1000);
    },
    []
  );

  useEffect(() => {
    if (tab === "tailscale") void loadTailscale();
    if (tab === "engines") {
      scanPollCountRef.current = 0;
      void loadEngines({ retries: 1 });
      return () => {
        enginesAbortRef.current?.abort();
      };
    }
    return undefined;
  }, [tab, loadTailscale, loadEngines]);

  // Poll install progress while installing, or gently poll while backend reports background scanning
  const anyInstalling = Object.values(instProg).some((p) => p.active);
  useEffect(() => {
    if (tab !== "engines") return;
    const shouldPollScan = !anyInstalling && enginesScanning && scanPollCountRef.current < 15;
    if (!anyInstalling && !shouldPollScan) return;

    let active = true;
    let timer: ReturnType<typeof setTimeout> | null = null;
    const delayMs = anyInstalling ? 700 : 1200;

    const tick = async () => {
      if (!active) return;
      if (shouldPollScan) scanPollCountRef.current += 1;
      await loadEngines({ retries: 0, silent: true });
      if (active) {
        timer = setTimeout(tick, delayMs);
      }
    };
    timer = setTimeout(tick, delayMs);

    return () => {
      active = false;
      if (timer) clearTimeout(timer);
    };
  }, [tab, anyInstalling, enginesScanning, loadEngines]);

  const addModelDir = (raw: string) => {
    const v = raw.trim();
    if (!v) return;
    if (modelsDirs.includes(v)) {
      flash("⚠️ 該資料夾已在清單中", "error");
      return;
    }
    setModelsDirs((prev) => [...prev, v]);
    setNewDir("");
  };

  const pickDirectory = async () => {
    if (pickingDir) return;
    setPickingDir(true);
    try {
      // Backend Tk file picker allows up to 90s; give frontend 95s so user selection is never aborted early
      const res = await apiPost<{ path?: string; error?: string }>("/api/settings/pick_dir", {}, 95000);
      if (!res) {
        flash("❌ 選取資料夾逾時或 Sidecar 無回應", "error");
        return;
      }
      const p = (res.path || "").trim();
      if (p) {
        if (!modelsDirs.includes(p)) {
          setModelsDirs((prev) => [...prev, p]);
          flash(`✓ 已選擇並加入資料夾：${p}`);
        } else {
          flash("⚠️ 該資料夾已在清單中", "error");
        }
      }
    } finally {
      setPickingDir(false);
    }
  };

  const saveSystem = async () => {
    if (savingSystem) return;
    setSavingSystem(true);
    try {
      const zoomNum = Number(uiZoom) || 1.0;
      const res = await apiPost<{ ok?: boolean; error?: string }>("/api/settings", {
        models_dirs: modelsDirs,
        custom_models_dir: modelsDirs[0] || "",
        strata_cli_path: strataCli,
        basalt_cli_path: basaltCli,
        basalt_ada_cli_path: basaltAdaCli,
        basalt_ampere_cli_path: basaltAmpereCli,
        primary_gpu_reserve_mb: primaryReserve,
        secondary_gpu_reserve_mb: secondaryReserve,
        hf_token: hfToken,
        ui_zoom: zoomNum,
        auto_restart: autoRestart,
        lan_access: allowLan,
        minimize_to_tray: minToTray,
      });
      if (!res || res.ok === false) {
        flash(`❌ 儲存失敗：${res?.error || "後端 Sidecar (:18770) 無回應"}`, "error");
        return;
      }
      (document.documentElement.style as any).zoom = String(zoomNum);
      flash("✓ 已儲存設定至 config/settings.json");
    } finally {
      setSavingSystem(false);
    }
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      {/* 3 Sub-Tabs (Jarvis removed per user request) */}
      <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
        {([
          ["system", "💻 系統與路徑設定"],
          ["tailscale", "📡 Tailscale 遠端遙控"],
          ["engines", "🧩 引擎安裝中心"],
        ] as [SettingsTab, string][]).map(([id, label]) => (
          <button key={id} className={`pill-btn ${tab === id ? "primary" : ""}`} onClick={() => setTab(id)}>
            {label}
          </button>
        ))}
        {savedMsg && (
          <span
            style={{
              marginLeft: "auto",
              fontSize: 12,
              color: savedTone === "error" ? "var(--danger)" : "var(--ok)",
              fontWeight: 600,
            }}
          >
            {savedMsg}
          </span>
        )}
      </div>

      {/* Tab 1: System & Paths */}
      {tab === "system" && (
        <section className="glass card">
          <h2 className="card-title" style={{ fontSize: 16 }}>⚙ 系統設定 (Settings)</h2>

          <div className="settings-form-grid">
            <span style={{ fontSize: 12.5, color: "var(--fg-muted)", paddingTop: 6 }}>共用模型庫資料夾：</span>
            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              <div className="disk-tile" style={{ gap: 6 }}>
                {modelsDirs.map((d, idx) => (
                  <div
                    key={d}
                    onClick={() => setSelectedDir(idx)}
                    style={{
                      padding: "6px 10px",
                      borderRadius: 8,
                      cursor: "pointer",
                      fontSize: 12.5,
                      border: selectedDir === idx ? "1px solid var(--accent-1)" : "1px solid transparent",
                      background: selectedDir === idx ? "var(--glass-hover)" : "transparent",
                    }}
                  >
                    {idx === 0 ? "★ (預設) " : "📁 "}
                    {d}
                  </div>
                ))}
                {modelsDirs.length === 0 && <span className="card-sub">尚未設定資料夾</span>}
              </div>
              <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                <button className="pill-btn primary" disabled={pickingDir} onClick={() => void pickDirectory()}>
                  <FolderPlus size={13} /> {pickingDir ? "選取中..." : "瀏覽資料夾 (C:/D:/E:)"}
                </button>
                <input
                  className="field-input"
                  style={{ flex: 1, minWidth: 180 }}
                  value={newDir}
                  onChange={(e) => setNewDir(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") {
                      addModelDir(newDir);
                    }
                  }}
                  placeholder="或手動貼上路徑後按 Enter..."
                />
                <button className="pill-btn" onClick={() => addModelDir(newDir)}>
                  <Plus size={13} /> 加入
                </button>
                <button
                  className="pill-btn"
                  onClick={() => {
                    if (modelsDirs.length > 1) {
                      setModelsDirs(modelsDirs.filter((_, i) => i !== selectedDir));
                      setSelectedDir(0);
                    }
                  }}
                >
                  <Trash2 size={13} /> 移除選取
                </button>
                <button
                  className="pill-btn"
                  onClick={() => {
                    if (selectedDir > 0 && selectedDir < modelsDirs.length) {
                      const picked = modelsDirs[selectedDir];
                      setModelsDirs([picked, ...modelsDirs.filter((_, i) => i !== selectedDir)]);
                      setSelectedDir(0);
                      flash(`★ 已設為預設下載目錄：${picked}`);
                    }
                  }}
                >
                  <Star size={13} /> 設為預設下載目錄
                </button>
              </div>
            </div>

            <span style={{ fontSize: 12.5, color: "var(--fg-muted)", paddingTop: 8 }}>Strata CLI 路徑：</span>
            <input className="field-input" value={strataCli} onChange={(e) => setStrataCli(e.target.value)} />

            <span style={{ fontSize: 12.5, color: "var(--fg-muted)", paddingTop: 8 }}>Basalt (Blackwell) CLI 路徑：</span>
            <input className="field-input" value={basaltCli} onChange={(e) => setBasaltCli(e.target.value)} placeholder="留空則自動偵測 basalt/bin/basalt.exe" />

            <span style={{ fontSize: 12.5, color: "var(--fg-muted)", paddingTop: 8 }}>Basalt-Ada (RTX 40 系) CLI：</span>
            <input className="field-input" value={basaltAdaCli} onChange={(e) => setBasaltAdaCli(e.target.value)} placeholder="留空則自動偵測 engines/basalt_ada/bin/basalt.exe" />

            <span style={{ fontSize: 12.5, color: "var(--fg-muted)", paddingTop: 8 }}>Basalt-Ampere (RTX 30 系) CLI：</span>
            <input className="field-input" value={basaltAmpereCli} onChange={(e) => setBasaltAmpereCli(e.target.value)} placeholder="留空則自動偵測 engines/basalt_ampere/bin/basalt.exe" />

            <span style={{ fontSize: 12.5, color: "var(--fg-muted)", paddingTop: 8 }}>主 GPU 保留顯存 (MiB)：</span>
            <input className="field-input" type="number" value={primaryReserve} onChange={(e) => setPrimaryReserve(Number(e.target.value))} />

            <span style={{ fontSize: 12.5, color: "var(--fg-muted)", paddingTop: 8 }}>副 GPU 保留顯存 (MiB)：</span>
            <input className="field-input" type="number" value={secondaryReserve} onChange={(e) => setSecondaryReserve(Number(e.target.value))} />

            <span style={{ fontSize: 12.5, color: "var(--fg-muted)", paddingTop: 8 }}>HuggingFace Token：</span>
            <div style={{ display: "flex", gap: 8 }}>
              <input
                className="field-input"
                style={{ flex: 1 }}
                type={showToken ? "text" : "password"}
                value={hfToken}
                onChange={(e) => setHfToken(e.target.value)}
              />
              <button className="pill-btn" onClick={() => setShowToken((v) => !v)}>
                {showToken ? <EyeOff size={13} /> : <Eye size={13} />} {showToken ? "隱藏" : "顯示"}
              </button>
            </div>

            <span style={{ fontSize: 12.5, color: "var(--fg-muted)", paddingTop: 8 }}>介面縮放：</span>
            <select className="field-select" value={uiZoom} onChange={(e) => setUiZoom(e.target.value)}>
              <option value="0.85">85%</option>
              <option value="0.9">90%</option>
              <option value="1">100% (預設)</option>
              <option value="1.1">110%</option>
              <option value="1.25">125%</option>
            </select>

            <span style={{ fontSize: 12.5, color: "var(--fg-muted)", paddingTop: 4 }}>進階執行選項：</span>
            <div style={{ display: "flex", gap: 16, flexWrap: "wrap", fontSize: 12.5 }}>
              <label><input type="checkbox" checked={autoRestart} onChange={(e) => setAutoRestart(e.target.checked)} /> 🔄 引擎崩潰自動重啟</label>
              <label><input type="checkbox" checked={allowLan} onChange={(e) => setAllowLan(e.target.checked)} /> 🌐 允許區網直連 (0.0.0.0)</label>
              <label><input type="checkbox" checked={minToTray} onChange={(e) => setMinToTray(e.target.checked)} /> 📌 關閉視窗時最小化/常駐</label>
            </div>
          </div>

          <div style={{ display: "flex", justifyContent: "flex-end", marginTop: 8 }}>
            <button className="pill-btn primary" disabled={savingSystem} onClick={() => void saveSystem()}>
              <Save size={14} /> {savingSystem ? "儲存中..." : "儲存設定"}
            </button>
          </div>
        </section>
      )}

      {/* Tab 2: Tailscale Remote Control PWA */}
      {tab === "tailscale" && (
        <section className="glass card">
          <div className="card-head">
            <div>
              <h2 className="card-title" style={{ fontSize: 16 }}>📡 Tailscale 遠端遙控 App (PWA)</h2>
              <p className="card-sub" style={{ color: ts?.connected ? "var(--ok)" : "var(--warn)" }}>
                {ts
                  ? ts.connected
                    ? `● Tailscale 已連線 ｜ 本機：${ts.self_name || ""} (${ts.ip})${
                        ts.peers?.length ? ` ｜ 線上裝置：${ts.peers.map((p) => `${p.name}(${p.ip})`).join("、")}` : ""
                      }`
                    : `○ Tailscale 未就緒：${ts.error || "請確認 Tailscale 已登入連線"}`
                  : "偵測中..."}
              </p>
            </div>
            <button className="pill-btn" onClick={() => void loadTailscale()}>
              <RefreshCw size={13} /> 重新偵測 Tailscale
            </button>
          </div>

          {ts && (
            <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
              <div style={{ display: "flex", gap: 10, flexWrap: "wrap", alignItems: "center" }}>
                <label style={{ fontSize: 12, color: "var(--fg-muted)" }}>
                  遙控 Port:
                  <input
                    className="field-input"
                    style={{ width: 84, marginLeft: 8 }}
                    inputMode="numeric"
                    value={tsPortText}
                    onChange={(e) => {
                      const raw = e.target.value.replace(/[^\d]/g, "");
                      setTsPortText(raw);
                    }}
                    onBlur={() => {
                      const parsed = parsePortValue(tsPortText, ts.port || 8780);
                      setTsPortText(String(parsed));
                      setTs({ ...ts, port: parsed });
                    }}
                  />
                </label>
                <label style={{ flex: 1, minWidth: 220, fontSize: 12, color: "var(--fg-muted)", display: "flex", alignItems: "center", gap: 8 }}>
                  存取 Token:
                  <input
                    className="field-input"
                    style={{ flex: 1 }}
                    value={ts.token}
                    onChange={(e) => setTs({ ...ts, token: e.target.value })}
                  />
                </label>
                <button
                  className="pill-btn"
                  disabled={busyTs}
                  onClick={async () => {
                    setBusyTs(true);
                    try {
                      const parsedPort = parsePortValue(tsPortText, ts.port || 8780);
                      setTsPortText(String(parsedPort));
                      setTs({ ...ts, port: parsedPort });
                      const res = await apiPost<{ ok?: boolean; error?: string }>("/api/settings", {
                        remote_app_port: parsedPort,
                        remote_app_token: ts.token,
                        remote_app_enabled: ts.enabled,
                      });
                      if (!res || res.ok === false) {
                        flash(`❌ 儲存遠端設定失敗：${res?.error || "Sidecar 無回應"}`, "error");
                      } else {
                        flash("✓ 已儲存遠端設定");
                      }
                    } finally {
                      setBusyTs(false);
                    }
                  }}
                >
                  <Save size={13} /> 儲存設定
                </button>
                <button
                  className="pill-btn primary"
                  disabled={busyTs}
                  style={ts.running ? { background: "var(--danger)" } : undefined}
                  onClick={async () => {
                    setBusyTs(true);
                    try {
                      const parsedPort = parsePortValue(tsPortText, ts.port || 8780);
                      setTsPortText(String(parsedPort));
                      const saveRes = await apiPost<{ ok?: boolean }>("/api/settings", {
                        remote_app_port: parsedPort,
                        remote_app_token: ts.token,
                        remote_app_enabled: ts.enabled,
                      });
                      if (!saveRes) {
                        flash("❌ 儲存設定失敗：Sidecar 無回應", "error");
                        return;
                      }
                      const res = await apiPost<TailscaleInfo>("/api/tailscale/toggle", {}, 20000);
                      if (!res) {
                        flash("❌ 切換遠端 App 失敗：Sidecar 無回應", "error");
                        return;
                      }
                      setTs(res);
                      setTsPortText(String(res.port || parsedPort));
                      if (res.error) flash(`❌ ${res.error}`, "error");
                    } finally {
                      setBusyTs(false);
                    }
                  }}
                >
                  {busyTs ? "處理中..." : ts.running ? <><Square size={12} /> 停止遠端 App</> : <><Play size={13} /> 啟動遠端 App</>}
                </button>
              </div>

              <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
                <input className="field-input" style={{ flex: 1 }} value={ts.running ? ts.url : "尚未啟動遠端 App"} readOnly />
                <button className="pill-btn" disabled={!ts.running} onClick={() => { navigator.clipboard?.writeText(ts.url); flash("✓ 已複製遙控網址"); }}>
                  <Copy size={13} /> 複製手機遙控網址
                </button>
                <button className="pill-btn" disabled={!ts.running} onClick={() => apiPost("/api/run/open_url", { url: ts.url })}>
                  <Globe size={13} /> 預覽遙控網頁
                </button>
              </div>

              <label style={{ fontSize: 12.5 }}>
                <input
                  type="checkbox"
                  checked={ts.enabled}
                  onChange={async (e) => {
                    const checked = e.target.checked;
                    setTs({ ...ts, enabled: checked });
                    const res = await apiPost<{ ok?: boolean }>("/api/settings", { remote_app_enabled: checked });
                    if (!res) {
                      setTs((prev) => (prev ? { ...prev, enabled: !checked } : prev));
                      flash("❌ 更新自動啟動選項失敗：Sidecar 無回應", "error");
                    }
                  }}
                />{" "}
                啟動軟體時自動開啟 Tailscale 遠端遙控伺服器
              </label>
            </div>
          )}
        </section>
      )}

      {/* Tab 3: Engine Installation Center with llama version switcher + progress bars */}
      {tab === "engines" && (
        <section className="glass card">
          <div className="card-head">
            <div>
              <h2 className="card-title" style={{ fontSize: 16 }}>🧩 引擎安裝與更新中心（輕量中繼站）</h2>
              <p className="card-sub">
                偵測並一鍵安裝 / 更新本機全套引擎與執行期元件（含 Basalt Blackwell / Ada / Ampere 三分支）
                {enginesUpdatedAt ? ` · 上次更新 ${new Date(enginesUpdatedAt * 1000).toLocaleTimeString()}` : ""}
              </p>
            </div>
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              {(isLoadingEngines || enginesScanning) && (
                <span className="speed-pill speed-yellow" style={{ fontWeight: 600 }}>
                  {enginesScanning ? "背景掃描中..." : "同步中..."}
                </span>
              )}
              {!isLoadingEngines && !enginesScanning && enginesStale && !enginesError && (
                <span className="speed-pill speed-yellow" style={{ fontWeight: 600 }}>
                  快取資料
                </span>
              )}
              <button
                className="pill-btn"
                disabled={isLoadingEngines}
                onClick={() => void loadEngines({ retries: 1, forceRefresh: true })}
              >
                <RefreshCw size={13} /> {isLoadingEngines ? "偵測中..." : "重新偵測全部"}
              </button>
            </div>
          </div>

          {enginesError && (
            <div
              className="disk-tile"
              style={{
                flexDirection: "row",
                alignItems: "center",
                justifyContent: "space-between",
                gap: 10,
                border: "1px solid rgba(239, 68, 68, 0.45)",
                background: "rgba(239, 68, 68, 0.10)",
              }}
            >
              <span style={{ fontSize: 12.5, color: "var(--danger)" }}>
                ⚠️ 讀取引擎狀態失敗：{enginesError}
                {engines.length > 0 ? "（目前仍顯示上次成功掃描的資料）" : ""}
              </span>
              <button
                className="pill-btn"
                disabled={isLoadingEngines}
                onClick={() => void loadEngines({ retries: 1, forceRefresh: true })}
              >
                <RefreshCw size={13} /> 重新偵測
              </button>
            </div>
          )}

          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <span style={{ fontSize: 12.5, color: "var(--fg-muted)" }}>llama.cpp 作用中版本：</span>
            <select
              className="field-select"
              style={{ flex: 1 }}
              value={activeLlamaDir}
              onChange={async (e) => {
                const res = await apiPost<any>("/api/engines/set_llama_version", { dir: e.target.value });
                if (!res) {
                  flash("❌ 切換 llama.cpp 版本失敗：Sidecar 無回應", "error");
                  return;
                }
                if (res.active_llama_dir !== undefined) setActiveLlamaDir(res.active_llama_dir);
                void loadEngines({ retries: 0 });
              }}
            >
              {llamaVersions.map((v) => (
                <option key={v.dir} value={v.dir}>
                  {v.label}
                </option>
              ))}
              {llamaVersions.length === 0 && <option value="">尚未安裝 llama.cpp</option>}
            </select>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            {engines.map((eng) => {
              const id = eng.key || eng.id || eng.name || "";
              const p = instProg[id] || { active: false, percent: 0, label: "待命中" };
              const verText = eng.version && eng.version !== "未安裝" ? ` ${eng.version}` : "";
              return (
                <div key={id} className="disk-tile" style={{ gap: 8 }}>
                  <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 12 }}>
                    <div style={{ flex: 1, minWidth: 0 }}>
                      <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                        <strong style={{ fontSize: 14 }}>{eng.name || id}</strong>
                        <span className={eng.installed ? "speed-pill speed-green" : "speed-pill speed-yellow"}>
                          {eng.installed ? `● 已安裝${verText}` : "○ 未安裝"}
                        </span>
                      </div>
                      <div
                        style={{
                          fontSize: 11.5,
                          color: "var(--fg-muted)",
                          marginTop: 2,
                          overflow: "hidden",
                          textOverflow: "ellipsis",
                          whiteSpace: "nowrap",
                        }}
                        title={[eng.note, eng.repo, eng.path].filter(Boolean).join(" · ")}
                      >
                        {[eng.note, eng.path].filter(Boolean).join(" · ")}
                      </div>
                    </div>
                    <button
                      className="pill-btn primary"
                      disabled={p.active}
                      onClick={async () => {
                        setInstProg((prev) => ({ ...prev, [id]: { active: true, percent: 2, label: "啟動檢查中..." } }));
                        const res = await apiPost<{ ok?: boolean; error?: string }>("/api/engines/install", { engine: id });
                        if (!res || res.ok === false) {
                          const errLabel = res?.error || "無法連線至 Sidecar";
                          setInstProg((prev) => ({
                            ...prev,
                            [id]: { active: false, percent: 0, label: `失敗：${errLabel}`, error: errLabel },
                          }));
                          flash(`❌ 啟動安裝 ${eng.name || id} 失敗：${errLabel}`, "error");
                        }
                      }}
                    >
                      <Download size={13} /> {p.active ? "處理中..." : eng.installed ? "檢查更新" : "一鍵安裝"}
                    </button>
                  </div>
                  <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                    <div className="disk-bar" style={{ flex: 1, height: 8 }}>
                      <div className="disk-fill" style={{ width: `${Math.max(0, Math.min(100, p.percent))}%` }} />
                    </div>
                    <span style={{ fontSize: 11, color: p.error ? "var(--danger)" : "var(--fg-muted)", width: 170, textAlign: "right" }}>
                      {p.percent}% · {p.label}
                    </span>
                  </div>
                </div>
              );
            })}
            {engines.length === 0 && (
              <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 10, padding: "8px 0" }}>
                <p className="card-sub" style={{ margin: 0 }}>
                  {enginesError
                    ? "尚無快取的引擎狀態，請確認 Sidecar (:18770) 已啟動後重試。"
                    : isLoadingEngines
                      ? "正在讀取本機引擎狀態..."
                      : "目前尚未取得引擎清單。"}
                </p>
                {!isLoadingEngines && (
                  <button
                    className="pill-btn primary"
                    onClick={() => void loadEngines({ retries: 1, forceRefresh: true })}
                  >
                    <RefreshCw size={13} /> 重新偵測
                  </button>
                )}
              </div>
            )}
          </div>
        </section>
      )}
    </div>
  );
};
