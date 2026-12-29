import React, { useEffect, useRef, useState } from "react";
import { ArrowRight, Box, Clock, Cpu, Download, Puzzle, RefreshCw } from "lucide-react";
import { apiGet, apiPost } from "../api/sidecar";
import { EngineSpeedCapsules } from "../components/EngineSpeedCapsules";

interface QuantOption {
  label: string;
  filename: string;
  size_gb: number;
  speeds: { llama: number; strata: number; magnitude?: number; basalt: number };
}

interface RecModel {
  name: string;
  provider?: string;
  tier?: string;
  vision?: boolean;
  modalities?: string[];
  repo_id: string;
  desc: string;
  tags: string[];
  quants: QuantOption[];
}

interface OverviewData {
  headline: string;
  hardware: {
    gpus: { name?: string; vram_total_gb?: number; total_gb?: number }[];
    total_vram_gb: number;
    ram_total_gb: number;
    ram_avail_gb: number;
    cpu_name: string;
    cpu_cores: number;
    cpu_threads: number;
  };
  disk_free_gb: number;
  models_dir: string;
  last_model: string;
  active_backend: string;
  mcp_running?: boolean;
  mcp_port?: number;
  installed_counts: { total: number; llama: number; strata: number; magnitude?: number; basalt: number };
  schedule_summary: { enabled: number; total: number };
  recommendations: RecModel[];
}

interface HomePageProps {
  onNavigate: (page: "home" | "models" | "run" | "schedule" | "jarvis" | "mcp" | "settings") => void;
}

export const HomePage: React.FC<HomePageProps> = ({ onNavigate }) => {
  const [data, setData] = useState<OverviewData | null>(null);
  const [selectedQuants, setSelectedQuants] = useState<Record<string, number>>({});
  const [refreshing, setRefreshing] = useState(false);
  const [notice, setNotice] = useState("");
  const noticeTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const showNotice = (msg: string) => {
    setNotice(msg);
    if (noticeTimerRef.current) clearTimeout(noticeTimerRef.current);
    noticeTimerRef.current = setTimeout(() => {
      setNotice("");
      noticeTimerRef.current = null;
    }, 3600);
  };

  useEffect(() => {
    return () => {
      if (noticeTimerRef.current) clearTimeout(noticeTimerRef.current);
    };
  }, []);

  const load = async (forceRefresh = false) => {
    if (forceRefresh && refreshing) return;
    if (forceRefresh) setRefreshing(true);
    try {
      const url = forceRefresh ? "/api/overview?refresh=1" : "/api/overview";
      const res = await apiGet<OverviewData>(url, forceRefresh ? 1 : 2, 10000);
      if (res) {
        setData(res);
        if (forceRefresh) showNotice("✅ 已重新檢測工作站硬體與模型庫");
      } else if (forceRefresh) {
        showNotice("❌ 硬體重測失敗：Sidecar (:18770) 無回應");
      }
    } finally {
      if (forceRefresh) setRefreshing(false);
    }
  };

  useEffect(() => {
    void load(false);
  }, []);

  const triggerDownload = async (repo_id: string, filename: string) => {
    const res = await apiPost<{ ok?: boolean; error?: string }>("/api/hf/download", { repo_id, filename });
    if (!res) {
      showNotice("❌ 無法啟動下載：Sidecar (:18770) 無回應");
    } else if (res.ok === false) {
      showNotice(`❌ ${res.error || "無法啟動下載（可能已有下載進行中）"}`);
    } else {
      showNotice(`⬇ 已開始背景下載：${filename}（詳見「模型中心」）`);
    }
  };

  const hw = data?.hardware;
  const gpuSummary = hw?.gpus?.length
    ? hw.gpus
        .map((g) => `${(g.name || "GPU").replace("NVIDIA GeForce ", "")} (${Number(g.vram_total_gb ?? g.total_gb ?? 0).toFixed(1)}G)`)
        .join(" + ")
    : "偵測中...";

  const totalTier = (hw?.total_vram_gb || 24) + (hw?.ram_total_gb || 32) + (data?.disk_free_gb || 200);
  const vramPct = hw ? Math.max(18, Math.round((hw.total_vram_gb / totalTier) * 100)) : 28;
  const ramPct = hw ? Math.max(18, Math.round((hw.ram_total_gb / totalTier) * 100)) : 30;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      {/* 1. Hero Hardware Card */}
      <section className="glass card">
        <div className="home-hero-grid">
          <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
            <h2 className="card-title" style={{ fontSize: 22 }}>
              {data?.headline || "工作站資源偵測中..."}
            </h2>
            <p className="card-sub" style={{ fontSize: 13 }}>
              模型權重優先進顯示卡 VRAM，放不下的部分依序卸載到系統記憶體與硬碟；越靠左越快。
            </p>
            {/* MemoryTierBar */}
            <div style={{ display: "flex", gap: 8, height: 64 }}>
              <div
                className="disk-tile"
                style={{ flex: vramPct, borderColor: "var(--ok)", justifyContent: "center" }}
              >
                <span style={{ fontSize: 11, color: "var(--fg-muted)" }}>顯示卡 VRAM</span>
                <strong style={{ fontSize: 15, color: "var(--ok)" }}>{hw ? `${hw.total_vram_gb} GB` : "-- GB"}</strong>
              </div>
              <div
                className="disk-tile"
                style={{ flex: ramPct, borderColor: "var(--accent-1)", justifyContent: "center" }}
              >
                <span style={{ fontSize: 11, color: "var(--fg-muted)" }}>系統記憶體</span>
                <strong style={{ fontSize: 15 }}>{hw ? `${hw.ram_total_gb} GB` : "-- GB"}</strong>
              </div>
              <div className="disk-tile" style={{ flex: 30, justifyContent: "center" }}>
                <span style={{ fontSize: 11, color: "var(--fg-muted)" }}>硬碟</span>
                <strong style={{ fontSize: 15 }}>{data ? `${Math.round(data.disk_free_gb)} GB` : "-- GB"}</strong>
              </div>
            </div>
          </div>

          {/* Right Hardware Specs Table */}
          <div style={{ display: "flex", flexDirection: "column", gap: 10, fontSize: 12.5 }}>
            <div style={{ display: "flex", gap: 12 }}>
              <span style={{ width: 64, color: "var(--fg-muted)" }}>顯示卡</span>
              <strong>{gpuSummary}</strong>
            </div>
            <div style={{ display: "flex", gap: 12 }}>
              <span style={{ width: 64, color: "var(--fg-muted)" }}>處理器</span>
              <strong>
                {hw ? `${hw.cpu_name.slice(0, 34)} (${hw.cpu_cores} 核 ${hw.cpu_threads} 執行緒)` : "-"}
              </strong>
            </div>
            <div style={{ display: "flex", gap: 12 }}>
              <span style={{ width: 64, color: "var(--fg-muted)" }}>記憶體</span>
              <strong>{hw ? `${hw.ram_total_gb} GB（目前可用 ${hw.ram_avail_gb} GB）` : "-"}</strong>
            </div>
            <div style={{ display: "flex", gap: 12, alignItems: "center" }}>
              <span style={{ width: 64, color: "var(--fg-muted)" }}>模型磁碟</span>
              <strong style={{ flex: 1 }}>
                {data ? `${data.models_dir.slice(0, 2)} 剩 ${Math.round(data.disk_free_gb)} GB` : "-"}
              </strong>
              <button className="pill-btn" style={{ padding: "4px 10px" }} onClick={() => onNavigate("settings")}>
                更改
              </button>
            </div>
            <div style={{ paddingTop: 4, display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
              <button className="pill-btn" disabled={refreshing} onClick={() => void load(true)}>
                <RefreshCw size={13} /> {refreshing ? "檢測中..." : "重新檢測硬體"}
              </button>
              {notice && <span style={{ fontSize: 12, color: "var(--accent-2)", fontWeight: 600 }}>{notice}</span>}
            </div>
          </div>
        </div>
      </section>

      {/* 2. Four Quick Status Cards */}
      <div className="home-quick-grid">
        <section className="glass card">
          <h3 className="card-title" style={{ display: "flex", alignItems: "center", gap: 6 }}>
            <Cpu size={15} /> 延續上次模型
          </h3>
          <p className="card-sub">
            {data?.last_model || "尚未選擇模型"}
            <br />
            目前後端：{data?.active_backend || "llama"}
          </p>
          <button className="pill-btn" style={{ alignSelf: "flex-start" }} onClick={() => onNavigate("run")}>
            前往執行控制台
          </button>
        </section>

        <section className="glass card">
          <h3 className="card-title" style={{ display: "flex", alignItems: "center", gap: 6 }}>
            <Clock size={15} /> nanobot 定時任務
          </h3>
          <p className="card-sub">
            已啟用 {data?.schedule_summary.enabled ?? 0} / {data?.schedule_summary.total ?? 0} 個任務
            <br />
            自動執行與手機推播
          </p>
          <button className="pill-btn" style={{ alignSelf: "flex-start" }} onClick={() => onNavigate("schedule")}>
            查看排程與推播
          </button>
        </section>

        <section className="glass card">
          <h3 className="card-title" style={{ display: "flex", alignItems: "center", gap: 6 }}>
            <Puzzle size={15} /> 本地 MCP 服務
          </h3>
          <p className="card-sub">
            <span style={{ color: data?.mcp_running ? "var(--ok)" : "var(--fg-muted)", fontWeight: 700 }}>
              {data?.mcp_running ? `● 就緒 (:${data?.mcp_port || 8765})` : "○ 待命中 (:8765)"}
            </span>
            <br />
            支援檔案 / 搜尋 / 數學 / 系統工具
          </p>
          <button className="pill-btn" style={{ alignSelf: "flex-start" }} onClick={() => onNavigate("mcp")}>
            查看工具與連線
          </button>
        </section>

        <section className="glass card">
          <h3 className="card-title" style={{ display: "flex", alignItems: "center", gap: 6 }}>
            <Box size={15} /> 本機模型庫
          </h3>
          <p className="card-sub">
            共 {data?.installed_counts.total ?? 0} 個可用模型
            <br />
            GGUF {data?.installed_counts.llama ?? 0} · Strata {data?.installed_counts.strata ?? 0} · Mag {data?.installed_counts.magnitude ?? 0} · Basalt{" "}
            {data?.installed_counts.basalt ?? 0}
          </p>
          <button className="pill-btn" style={{ alignSelf: "flex-start" }} onClick={() => onNavigate("models")}>
            瀏覽已安裝模型
          </button>
        </section>
      </div>

      {/* 3. Top-3 Hardware-Matched Recommendations */}
      <section className="glass card">
        <div className="card-head">
          <h3 className="card-title">⚡ 為這台工作站推薦的主力模型</h3>
          <button className="pill-btn" onClick={() => onNavigate("models")}>
            全部模型 <ArrowRight size={13} />
          </button>
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          {(data?.recommendations ?? []).map((m) => {
            const qIdx = selectedQuants[m.name] ?? 0;
            const q = m.quants[qIdx] || m.quants[0];
            return (
              <div
                key={m.name}
                className="disk-tile"
                style={{ flexDirection: "row", alignItems: "center", justifyContent: "space-between", gap: 14, flexWrap: "wrap" }}
              >
                <div style={{ flex: 1, minWidth: 240 }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                    <strong style={{ fontSize: 14 }}>{m.name}</strong>
                    {m.provider && <span className="status-badge">{m.provider}</span>}
                    {(m.modalities || []).map((mod) => (
                      <span
                        key={mod}
                        className="status-badge"
                        style={mod.includes("看圖") ? { color: "var(--accent-2)", borderColor: "var(--accent-2)" } : undefined}
                      >
                        {mod}
                      </span>
                    ))}
                  </div>
                  <div style={{ fontSize: 12, color: "var(--fg-muted)", marginTop: 2 }}>{m.desc}</div>
                </div>

                {q && (
                  <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
                    <select
                      className="field-select"
                      value={qIdx}
                      onChange={(e) => setSelectedQuants((prev) => ({ ...prev, [m.name]: Number(e.target.value) }))}
                    >
                      {m.quants.map((opt, idx) => (
                        <option key={opt.filename} value={idx}>
                          {opt.label} · {opt.size_gb} GB
                        </option>
                      ))}
                    </select>
                    <EngineSpeedCapsules speeds={q.speeds} />
                    <button
                      className="pill-btn primary"
                      onClick={() => void triggerDownload(m.repo_id, q.filename)}
                    >
                      <Download size={13} /> 下載 {q.size_gb} GB
                    </button>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
};
