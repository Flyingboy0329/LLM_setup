import React, { useEffect, useRef, useState } from "react";
import { Copy, ExternalLink, Eye, EyeOff, Globe, Play, RefreshCw, Sliders, Square, X } from "lucide-react";
import { RingMeter, RamTank, ThermoBar } from "../components/TelemetryMeters";
import { apiGet, apiPost } from "../api/sidecar";
import {
  BASALT_VARIANT_META,
  DEFAULT_BASALT_VARIANTS,
  basaltEngineId,
  fetchBasaltVariants,
  getCachedBasaltVariant,
  isGpuCompatibleFallback,
  normalizeBasaltVariant,
  normalizeBasaltVariants,
  saveCachedBasaltVariant,
  type BasaltVariantId,
  type BasaltVariantInfo,
} from "../lib/engines";
import type { LaunchTarget } from "../App";

export interface GpuInfo {
  index: number;
  name: string;
  util_pct: number;
  vram_used_gb: number;
  vram_total_gb: number;
  temp_c: number | null;
}

export interface DiskInfo {
  mount: string;
  free_gb: number;
  total_gb: number;
  used_pct: number;
}

export interface SystemTelemetry {
  cpu_pct: number;
  ram_used_gb: number;
  ram_total_gb: number;
  ram_pct: number;
  gpus: GpuInfo[];
  disks: DiskInfo[];
}

interface ScannedModel {
  name: string;
  path: string;
  kind: string;
  size_gb: number;
}

interface AdapterFile {
  name: string;
  path: string;
  size_mb: number;
}

interface InspectInfo {
  max_ctx: number;
  max_ctx_label: string;
  recommended_ctx: number;
  context_options: { value: number; label: string }[];
  has_ple: boolean;
  ple_count: number;
  mtp_path: string;
  mtp_name: string;
  mtp_tag: string;
  mtp_size_gb: number;
  auto_mmproj: string;
  profile: Record<string, any>;
  ledger_badge: string;
  basalt_variant?: BasaltVariantId;
  basalt_variants?: unknown[];
}

interface RunPageProps {
  telemetry: SystemTelemetry;
  cpuTempC: number | null;
  engineStatuses: Record<string, string>;
  onStatusesChange: (s: Record<string, string>) => void;
  activeBackend?: string | null;
  activePort?: number;
  ngrokRunning?: boolean;
  onNgrokRunningChange?: (running: boolean) => void;
  compact: boolean;
  launchTarget?: LaunchTarget | null;
  onConsumeLaunchTarget?: () => void;
}

type BackendId = "llama" | "strata" | "magnitude" | "basalt";

function isValidBackend(v: string | null | undefined): v is BackendId {
  return v === "llama" || v === "strata" || v === "magnitude" || v === "basalt";
}

const BACKEND_META: Record<BackendId, { title: string; sub: string; tab: string; defaultPort: string }> = {
  llama: { title: "WATCH FOLDER PIPELINE", sub: "掛載自選模型倉庫 ➔", tab: "llama.cpp (GGUF)", defaultPort: "8080" },
  strata: { title: "STRATA HEADLESS CLI", sub: "共用模型庫 · 無頭併發 ➔", tab: "Strata (Headless)", defaultPort: "8095" },
  magnitude: { title: "MAGNITUDE ENGINE", sub: "NVFP4 / RAM+SSD 混合串流 ➔", tab: "Magnitude (NVFP4 / SSD)", defaultPort: "10100" },
  basalt: { title: "BASALT ENGINE", sub: "Blackwell / Ada / Ampere 三分支擇一 ➔", tab: "Basalt", defaultPort: "8080" },
};

export const RunPage: React.FC<RunPageProps> = ({
  telemetry,
  cpuTempC,
  engineStatuses,
  onStatusesChange,
  activeBackend,
  activePort,
  ngrokRunning: ngrokRunningProp,
  onNgrokRunningChange,
  compact,
  launchTarget,
  onConsumeLaunchTarget,
}) => {
  const [backend, setBackend] = useState<BackendId>(() =>
    isValidBackend(activeBackend) ? activeBackend : "llama"
  );
  const [basaltVariant, setBasaltVariant] = useState<BasaltVariantId>(() => getCachedBasaltVariant());
  const [basaltVariants, setBasaltVariants] = useState<BasaltVariantInfo[]>(DEFAULT_BASALT_VARIANTS);
  const [basaltVariantsLoaded, setBasaltVariantsLoaded] = useState(false);
  const userPickedVariantRef = useRef(false);
  const [modelsByBackend, setModelsByBackend] = useState<Record<string, ScannedModel[]>>({});
  const [modelsLoaded, setModelsLoaded] = useState(false);
  const [loras, setLoras] = useState<AdapterFile[]>([]);
  const [mmprojs, setMmprojs] = useState<AdapterFile[]>([]);
  const [selectedModel, setSelectedModel] = useState<string>("");
  const [vramLines, setVramLines] = useState<string[]>(["正在初始化 VRAM 動態試算..."]);
  const [recCtx, setRecCtx] = useState<number>(8192);
  const [inspectInfo, setInspectInfo] = useState<InspectInfo | null>(null);

  const [logs, setLogs] = useState<string[]>([]);
  const [showKey, setShowKey] = useState(false);
  const [ngrokDomain, setNgrokDomain] = useState("");
  const [ngrokRunning, setNgrokRunning] = useState(Boolean(ngrokRunningProp));
  const [adminKey, setAdminKey] = useState("");
  const [proxyEnabled, setProxyEnabled] = useState(true);
  const [ctxSize, setCtxSize] = useState("8192");
  const [port, setPort] = useState<string>(() => {
    if (isValidBackend(activeBackend) && activePort && activePort > 0) {
      return String(activePort);
    }
    return isValidBackend(activeBackend) ? BACKEND_META[activeBackend].defaultPort : "8080";
  });
  const [onlyMcpMode, setOnlyMcpMode] = useState(false);

  // Advanced Settings & Storage Modals state
  const [advOpen, setAdvOpen] = useState(false);
  const [disksModalOpen, setDisksModalOpen] = useState(false);
  const [nSlot, setNSlot] = useState(1);
  const [kvType, setKvType] = useState("q8_0");
  const [reasoning, setReasoning] = useState(false);
  const [pleOffload, setPleOffload] = useState(false);
  const [mtpEnabled, setMtpEnabled] = useState(false);
  const [mtpRam, setMtpRam] = useState(true);
  const [loraPath, setLoraPath] = useState("");
  const [mmprojMode, setMmprojMode] = useState("auto");
  const [strataOffline, setStrataOffline] = useState(false);
  const [layerSplit, setLayerSplit] = useState("auto");
  const [engineMsg, setEngineMsg] = useState("");
  const [engineMsgTone, setEngineMsgTone] = useState<"error" | "info">("error");

  const [isToggling, setIsToggling] = useState(false);
  const [isTogglingNgrok, setIsTogglingNgrok] = useState(false);
  const [isCheckingUpdate, setIsCheckingUpdate] = useState(false);

  const userPickedBackendRef = useRef(false);
  const syncedActiveRef = useRef(isValidBackend(activeBackend));
  const logPreRef = useRef<HTMLPreElement | null>(null);
  const logStickBottomRef = useRef(true);

  useEffect(() => {
    const el = logPreRef.current;
    if (!el || !logStickBottomRef.current) return;
    el.scrollTop = el.scrollHeight;
  }, [logs]);

  // Keep ngrok status in sync with App's /api/telemetry_extra poller
  useEffect(() => {
    if (typeof ngrokRunningProp === "boolean") {
      setNgrokRunning(ngrokRunningProp);
    }
  }, [ngrokRunningProp]);

  // Sync active running backend & port on mount when returning from another tab
  useEffect(() => {
    if (userPickedBackendRef.current || syncedActiveRef.current) return;
    if (isValidBackend(activeBackend)) {
      setBackend(activeBackend);
      if (activePort && activePort > 0) {
        setPort(String(activePort));
      } else {
        setPort(BACKEND_META[activeBackend].defaultPort);
      }
      syncedActiveRef.current = true;
    }
  }, [activeBackend, activePort]);

  useEffect(() => {
    const initCtrl = new AbortController();

    apiGet<Record<string, any>>("/api/settings", 2, 6000, initCtrl.signal).then((cfg) => {
      if (!cfg || initCtrl.signal.aborted) return;
      if (cfg.ngrok_domain) setNgrokDomain(String(cfg.ngrok_domain));
      if (cfg.admin_secret_key) setAdminKey(String(cfg.admin_secret_key));
      if (cfg.enable_compaction_proxy !== undefined) setProxyEnabled(Boolean(cfg.enable_compaction_proxy));
      if (cfg.llama_n_slot) setNSlot(Number(cfg.llama_n_slot));
      if (cfg.llama_kv_type) setKvType(String(cfg.llama_kv_type));
      if (cfg.llama_mmproj) setMmprojMode(String(cfg.llama_mmproj));
      if (cfg.strata_offline !== undefined) setStrataOffline(Boolean(cfg.strata_offline));
      if (cfg.strata_layer_split !== undefined) setLayerSplit(String(cfg.strata_layer_split || "auto"));
      if (cfg.llama_reasoning !== undefined) setReasoning(Boolean(cfg.llama_reasoning));
      if (cfg.llama_ple_offload !== undefined) setPleOffload(Boolean(cfg.llama_ple_offload));
      if (cfg.llama_mtp_enabled !== undefined) setMtpEnabled(Boolean(cfg.llama_mtp_enabled));
      if (cfg.llama_mtp_ram !== undefined) setMtpRam(Boolean(cfg.llama_mtp_ram));
      if (cfg.llama_lora_path !== undefined) setLoraPath(String(cfg.llama_lora_path || ""));
      if (!userPickedVariantRef.current && cfg.basalt_variant) {
        const nextVar = normalizeBasaltVariant(cfg.basalt_variant);
        setBasaltVariant(nextVar);
        saveCachedBasaltVariant(nextVar);
      }
      setOnlyMcpMode(cfg.start_mode === "mcp");
    });

    fetchBasaltVariants(initCtrl.signal).then((res) => {
      if (initCtrl.signal.aborted || !res.ok) return;
      setBasaltVariants(res.data.variants);
      setBasaltVariantsLoaded(true);
      if (!userPickedVariantRef.current) {
        setBasaltVariant(res.data.active_variant);
        saveCachedBasaltVariant(res.data.active_variant);
      }
    });

    apiGet<{ by_backend: Record<string, ScannedModel[]>; loras?: AdapterFile[]; mmprojs?: AdapterFile[] }>(
      "/api/models",
      2,
      8000,
      initCtrl.signal
    ).then((res) => {
      if (initCtrl.signal.aborted) return;
      if (res?.by_backend) {
        setModelsByBackend(res.by_backend);
        setSelectedModel((prev) => prev || res.by_backend.llama?.[0]?.path || "");
      }
      if (res?.loras) setLoras(res.loras);
      if (res?.mmprojs) setMmprojs(res.mmprojs);
      setModelsLoaded(true);
    });

    let active = true;
    let logTimer: ReturnType<typeof setTimeout> | null = null;
    let logCtrl: AbortController | null = null;

    const fetchLogs = async () => {
      if (!active) return;
      logCtrl = new AbortController();
      const res = await apiGet<{ logs: string[] }>("/api/run/logs", 0, 5000, logCtrl.signal);
      if (active && res?.logs) setLogs(res.logs);
      if (active) {
        logTimer = setTimeout(fetchLogs, 1500);
      }
    };
    void fetchLogs();

    return () => {
      active = false;
      initCtrl.abort();
      if (logTimer) clearTimeout(logTimer);
      logCtrl?.abort();
    };
  }, []);

  // Support cross-page launch target from ModelsPage
  useEffect(() => {
    if (!launchTarget) return;
    userPickedBackendRef.current = true;
    setBackend(launchTarget.backend);
    setPort(BACKEND_META[launchTarget.backend].defaultPort);
    setSelectedModel(launchTarget.modelPath);
    onConsumeLaunchTarget?.();
  }, [launchTarget, onConsumeLaunchTarget]);

  // Inspect model header (max context up to 1M, PLE, MTP/DFlash2, saved profile)
  useEffect(() => {
    const list = modelsByBackend[backend] || [];
    // Wait until /api/models finishes loading before clearing a cross-page launchTarget selectedModel
    if (!modelsLoaded && list.length === 0) {
      return;
    }
    const targetPath = list.some((m) => m.path === selectedModel) ? selectedModel : list[0]?.path || "";
    if (targetPath !== selectedModel) {
      setSelectedModel(targetPath);
      return;
    }
    if (!targetPath) {
      setInspectInfo(null);
      return;
    }

    let cancelled = false;
    const ctrl = new AbortController();
    apiPost<InspectInfo>(
      "/api/run/inspect_model",
      {
        backend,
        model_path: targetPath,
        ...(backend === "basalt" ? { basalt_variant: basaltVariant } : {}),
      },
      15000,
      ctrl.signal
    ).then((info) => {
      if (cancelled || !info) return;
      setInspectInfo(info);
      if (Array.isArray(info.basalt_variants) && info.basalt_variants.length > 0) {
        setBasaltVariants(normalizeBasaltVariants(info.basalt_variants));
        setBasaltVariantsLoaded(true);
      }
      setPleOffload(Boolean(info.has_ple && (info.profile?.ple_offload ?? true)));
      setMtpEnabled(Boolean(info.mtp_path && (info.profile?.mtp_enabled ?? true)));
      if (info.profile?.mtp_in_ram !== undefined) setMtpRam(Boolean(info.profile.mtp_in_ram));
      if (info.profile?.lora_path !== undefined) setLoraPath(String(info.profile.lora_path || ""));
      if (info.profile?.ctx_size) setCtxSize(String(info.profile.ctx_size));
      else if (info.recommended_ctx) setCtxSize(String(info.recommended_ctx));
      if (info.profile?.n_slot) setNSlot(Number(info.profile.n_slot));
      if (info.profile?.kv_type) setKvType(String(info.profile.kv_type));
      if (info.profile?.reasoning !== undefined) setReasoning(Boolean(info.profile.reasoning));
    });

    return () => {
      cancelled = true;
      ctrl.abort();
    };
  }, [backend, selectedModel, modelsByBackend, modelsLoaded, basaltVariant]);

  // Re-run 3-Tier VRAM/RAM/SSD audit
  useEffect(() => {
    const list = modelsByBackend[backend] || [];
    if (!modelsLoaded && list.length === 0) return;
    const pathToAudit = list.some((m) => m.path === selectedModel) ? selectedModel : list[0]?.path || "";

    let cancelled = false;
    const ctrl = new AbortController();
    apiPost<{ lines: string[]; recommended_ctx: number }>(
      "/api/run/vram_audit",
      {
        backend,
        model_path: pathToAudit,
        ctx_size: Number(ctxSize),
        kv_type: kvType,
        n_slot: nSlot,
        reasoning,
        ple_offload: pleOffload,
        mtp_enabled: mtpEnabled,
        mtp_ram: mtpRam,
        mmproj_mode: mmprojMode,
        ...(backend === "basalt" ? { basalt_variant: basaltVariant } : {}),
      },
      15000,
      ctrl.signal
    ).then((res) => {
      if (cancelled || !res) return;
      if (res.lines) setVramLines(res.lines);
      if (res.recommended_ctx) setRecCtx(res.recommended_ctx);
    });

    return () => {
      cancelled = true;
      ctrl.abort();
    };
  }, [backend, selectedModel, ctxSize, kvType, nSlot, reasoning, pleOffload, mtpEnabled, mtpRam, mmprojMode, modelsByBackend, modelsLoaded, basaltVariant]);

  const currentList = modelsByBackend[backend] || [];
  const meta = BACKEND_META[backend];
  const activeVariantInfo =
    basaltVariants.find((v) => v.id === basaltVariant) || DEFAULT_BASALT_VARIANTS[0];
  const activeVariantMeta = BASALT_VARIANT_META[basaltVariant];
  const isBackendOnline = (engineStatuses[backend] || "OFFLINE") === "ONLINE";
  const [switchConfirm, setSwitchConfirm] = useState<{ running: BackendId; target: BackendId } | null>(null);

  const handleSelectBasaltVariant = (next: BasaltVariantId) => {
    userPickedVariantRef.current = true;
    setBasaltVariant(next);
    saveCachedBasaltVariant(next);
    setEngineMsg("");
    void apiPost("/api/settings", { basalt_variant: next });
    if (selectedModel) {
      void apiPost("/api/run/save_profile", {
        backend: "basalt",
        model_path: selectedModel,
        basalt_variant: next,
      });
    }
  };

  const executeToggleEngine = async () => {
    if (isToggling) return;
    setEngineMsg("");
    if (backend === "basalt" && !isBackendOnline) {
      if (basaltVariantsLoaded && !activeVariantInfo.installed) {
        setEngineMsgTone("error");
        setEngineMsg(`尚未安裝 Basalt (${activeVariantInfo.label})，請至「設定 → 引擎安裝中心」安裝`);
        return;
      }
      const compatNames = activeVariantInfo.compatible_gpus.map((g) => g.name.toLowerCase());
      const hasIncompat = basaltVariantsLoaded
        ? telemetry.gpus.length > 0 && compatNames.length === 0
        : telemetry.gpus.some((g) => !isGpuCompatibleFallback(g.name, basaltVariant));
      if (
        hasIncompat &&
        !window.confirm(
          `目前選擇的分支「${activeVariantInfo.label}」需要 ${activeVariantMeta.archHint} 顯卡，確定要繼續啟動嗎？`
        )
      ) {
        return;
      }
    }
    setIsToggling(true);
    try {
      const res = await apiPost<{ ok: boolean; error?: string; active_port?: number; statuses?: Record<string, string> }>(
        "/api/run/toggle_engine",
        {
          backend,
          model_path: selectedModel,
          port: Number(port) || Number(meta.defaultPort),
          ctx_size: Number(ctxSize),
          n_slot: nSlot,
          kv_type: kvType,
          reasoning,
          layer_split: layerSplit,
          ple_offload: pleOffload,
          mtp_enabled: mtpEnabled,
          mtp_ram: mtpRam,
          lora_path: loraPath,
          mmproj_mode: mmprojMode,
          offline: strataOffline,
          enable_proxy: proxyEnabled,
          ...(backend === "basalt" ? { basalt_variant: basaltVariant } : {}),
        },
        30000
      );
      if (!res) {
        setEngineMsgTone("error");
        setEngineMsg("❌ 引擎切換逾時或 Sidecar (:18770) 無回應，請查看右側日誌");
        return;
      }
      if (res.statuses) onStatusesChange(res.statuses);
      if (res.active_port && res.active_port > 0) setPort(String(res.active_port));
      if (!res.ok) {
        setEngineMsgTone("error");
        setEngineMsg(res.error || "❌ 引擎切換失敗");
      }
    } finally {
      setIsToggling(false);
    }
  };

  const handleToggleEngine = async () => {
    if (isToggling) return;
    if (!isBackendOnline) {
      const otherRunning = (["llama", "strata", "magnitude", "basalt"] as BackendId[]).find(
        (k) => k !== backend && (engineStatuses[k] || "OFFLINE") === "ONLINE"
      );
      if (otherRunning) {
        setSwitchConfirm({ running: otherRunning, target: backend });
        return;
      }
    }
    await executeToggleEngine();
  };

  const handleToggleNgrok = async () => {
    if (isTogglingNgrok) return;
    setIsTogglingNgrok(true);
    try {
      const res = await apiPost<{ ok: boolean; running: boolean; error?: string }>(
        "/api/run/ngrok_toggle",
        {
          port: Number(port) || 8080,
          domain: ngrokDomain,
        },
        20000
      );
      if (!res) {
        setEngineMsgTone("error");
        setEngineMsg("❌ ngrok 切換逾時或 Sidecar 無回應");
        return;
      }
      const nextRunning = Boolean(res.running);
      setNgrokRunning(nextRunning);
      onNgrokRunningChange?.(nextRunning);
      if (!res.ok && res.error) {
        setEngineMsgTone("error");
        setEngineMsg(res.error);
      }
    } finally {
      setIsTogglingNgrok(false);
    }
  };

  const handleCheckEngineUpdate = async () => {
    if (isCheckingUpdate) return;
    setIsCheckingUpdate(true);
    const engineKey = backend === "basalt" ? basaltEngineId(basaltVariant) : backend;
    try {
      const res = await apiPost<{ ok?: boolean; error?: string }>("/api/engines/install", { engine: engineKey });
      if (!res || res.ok === false) {
        setEngineMsgTone("error");
        setEngineMsg(`❌ 檢查 ${engineKey} 更新失敗：${res?.error || "Sidecar 無回應"}`);
      } else {
        setEngineMsgTone("info");
        setEngineMsg(`🔄 已開始檢查／更新 ${engineKey}（進度請見「設定 → 引擎安裝中心」）`);
      }
    } finally {
      setIsCheckingUpdate(false);
    }
  };

  const ctxOptions = inspectInfo?.context_options?.length
    ? inspectInfo.context_options
    : [4096, 8192, 16384, 32768, 65536, 131072].map((v) => ({ value: v, label: `${v / 1024}K (${v})` }));

  if (compact) {
    return (
      <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
        <section className="glass card" style={{ padding: "14px 16px" }}>
          <div className="card-head">
            <div>
              <h2 className="card-title">SYSTEM CORE & MEMORY</h2>
              <p className="card-sub">中央處理器負載、溫度與實體記憶體水缸</p>
            </div>
            <span className="status-badge" style={{ color: "var(--ok)" }}>LIVE</span>
          </div>
          <div className="meters-row">
            <RingMeter title="CPU LOAD" percent={telemetry.cpu_pct} subtext={`${Math.round(telemetry.cpu_pct)}%`} />
            <ThermoBar tempC={cpuTempC} />
            <RamTank
              percent={telemetry.ram_pct}
              subtext={`${telemetry.ram_used_gb.toFixed(1)}/${telemetry.ram_total_gb.toFixed(1)}G`}
            />
          </div>
        </section>

        <section className="glass card" style={{ padding: "14px 16px" }}>
          <div className="card-head">
            <div>
              <h2 className="card-title">GPU ACCELERATION</h2>
              <p className="card-sub">硬體加速核心顯存佔用與即時溫度監控</p>
            </div>
          </div>
          <div className="meters-row">
            {telemetry.gpus.map((g) => (
              <div key={g.index} style={{ display: "flex", alignItems: "center", gap: 6 }}>
                <RingMeter
                  title={g.name}
                  percent={g.vram_total_gb > 0 ? (g.vram_used_gb / g.vram_total_gb) * 100 : g.util_pct}
                  subtext={`${g.vram_used_gb.toFixed(1)}/${g.vram_total_gb.toFixed(1)}G`}
                />
                <ThermoBar tempC={g.temp_c} />
              </div>
            ))}
          </div>
        </section>
      </div>
    );
  }

  return (
    <div className="run-root">
      <div className="run-upper">
        {/* Col 1: System Core + Storage + GPU */}
        <div className="run-col">
          <section className="glass card" style={{ padding: "14px 16px", gap: 8, flexShrink: 0 }}>
            <div className="card-head">
              <div>
                <h2 className="card-title">SYSTEM CORE & MEMORY</h2>
                <p className="card-sub">中央處理器負載、溫度與實體記憶體水缸</p>
              </div>
            </div>
            <div className="meters-row" style={{ gap: 8 }}>
              <RingMeter title="CPU LOAD" percent={telemetry.cpu_pct} subtext={`${Math.round(telemetry.cpu_pct)}%`} />
              <ThermoBar tempC={cpuTempC} />
              <RamTank
                percent={telemetry.ram_pct}
                subtext={`${telemetry.ram_used_gb.toFixed(1)}/${telemetry.ram_total_gb.toFixed(1)}G`}
              />
            </div>
          </section>

          <section className="glass card" style={{ padding: "14px 16px", gap: 10, flex: "1 1 0", minHeight: 0, overflow: "hidden" }}>
            <div className="card-head">
              <div>
                <h2 className="card-title">LOCAL STORAGE POOL</h2>
                <p className="card-sub">本地磁碟空間即時狀態</p>
              </div>
              <button className="pill-btn" style={{ padding: "3px 10px", fontSize: 11 }} onClick={() => setDisksModalOpen(true)}>
                {telemetry.disks.length > 3 ? `更多... (+${telemetry.disks.length - 3})` : "更多..."}
              </button>
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(3, minmax(0, 1fr))", gap: 8, flex: 1, minHeight: 0 }}>
              {telemetry.disks.slice(0, 3).map((d) => (
                <div key={d.mount} className="disk-tile" style={{ padding: "10px 11px", justifyContent: "space-between", gap: 6, minWidth: 0 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", fontWeight: 700, fontSize: 11.5 }}>
                    <span>磁碟 ({d.mount})</span>
                    <span style={{ color: "var(--fg-muted)" }}>{Math.round(d.used_pct)}%</span>
                  </div>
                  <div className="disk-bar" style={{ height: 7 }}>
                    <div className="disk-fill" style={{ width: `${Math.round(d.used_pct)}%` }} />
                  </div>
                  <span style={{ fontSize: 10.5, color: "var(--fg-muted)", whiteSpace: "nowrap", overflow: "hidden", textOverflow: "ellipsis" }}>
                    剩 {Math.round(d.free_gb)} / {Math.round(d.total_gb)} GB
                  </span>
                </div>
              ))}
            </div>
          </section>

          <section className="glass card" style={{ padding: "12px 16px", gap: 6, flexShrink: 0 }}>
            <div className="card-head">
              <div>
                <h2 className="card-title">GPU ACCELERATION</h2>
                <p className="card-sub">硬體加速核心顯存佔用與即時溫度監控</p>
              </div>
            </div>
            <div className="meters-row" style={{ gap: 8, flexWrap: "nowrap", overflowX: "auto" }}>
              {telemetry.gpus.length === 0 ? (
                <span className="card-sub">未偵測到 NVIDIA GPU</span>
              ) : (
                telemetry.gpus.map((g) => (
                  <div key={g.index} style={{ display: "flex", alignItems: "center", gap: 6 }}>
                    <RingMeter
                      title={g.name}
                      percent={g.vram_total_gb > 0 ? (g.vram_used_gb / g.vram_total_gb) * 100 : g.util_pct}
                      subtext={`${g.vram_used_gb.toFixed(1)}/${g.vram_total_gb.toFixed(1)}G`}
                    />
                    <ThermoBar tempC={g.temp_c} />
                  </div>
                ))
              )}
            </div>
          </section>
        </div>

        {/* Col 2: VRAM Consumption Analyzer + Network Hub */}
        <section className="glass card run-col" style={{ padding: "14px 16px" }}>
          <div className="card-head">
            <div>
              <h2 className="card-title">VRAM CONSUMPTION ANALYZER</h2>
              <p className="card-sub">模型權重、三層資源配置與 KV Cache 動態試算</p>
            </div>
            <span className="status-badge" style={{ color: isBackendOnline ? "var(--danger)" : "var(--ok)" }}>
              {isBackendOnline ? "● RUNNING" : "● AUTO AUDITING"}
            </span>
          </div>

          <pre className="log-pre" style={{ fontSize: 12, lineHeight: 1.6 }}>
            {vramLines.join("\n")}
          </pre>

          <div className="disk-tile" style={{ gap: 8 }}>
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 6 }}>
              <strong style={{ fontSize: 11.5, color: "var(--accent-2)" }}>⚡ 網路穿透與安全憑證配置 (即時自動保存)</strong>
              <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                <label style={{ display: "inline-flex", alignItems: "center", gap: 4, fontSize: 11, cursor: "pointer" }}>
                  <input
                    type="checkbox"
                    checked={proxyEnabled}
                    onChange={(e) => {
                      setProxyEnabled(e.target.checked);
                      apiPost("/api/settings", { enable_compaction_proxy: e.target.checked });
                    }}
                  />
                  🧠 AI 壓縮代理
                </label>
                <span className="status-badge" style={ngrokRunning ? { color: "var(--ok)", borderColor: "var(--ok)" } : undefined}>
                  ● ngrok {ngrokRunning ? "ONLINE" : "OFFLINE"}
                </span>
              </div>
            </div>

            <div style={{ display: "flex", gap: 6 }}>
              <button className="pill-btn" onClick={() => apiPost("/api/run/open_url", { url: `http://127.0.0.1:${port}` })}>
                <Globe size={12} /> Localhost :{port}
              </button>
              <input
                className="field-input"
                style={{ flex: 1 }}
                value={ngrokDomain}
                onChange={(e) => setNgrokDomain(e.target.value)}
                onBlur={() => apiPost("/api/settings", { ngrok_domain: ngrokDomain })}
                placeholder="輸入專屬 ngrok 網域..."
              />
              <button
                className={`pill-btn ${ngrokRunning ? "primary" : ""}`}
                disabled={isTogglingNgrok}
                onClick={() => void handleToggleNgrok()}
              >
                {isTogglingNgrok ? "切換中..." : ngrokRunning ? "停止 ngrok" : "啟動 ngrok"}
              </button>
            </div>

            <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
              <span style={{ fontSize: 11.5, color: "var(--fg-muted)" }}>🔑 管理員金鑰:</span>
              <input
                className="field-input"
                style={{ flex: 1 }}
                type={showKey ? "text" : "password"}
                value={adminKey}
                onChange={(e) => setAdminKey(e.target.value)}
                onBlur={() => apiPost("/api/settings", { admin_secret_key: adminKey })}
              />
              <button className="pill-btn" onClick={() => setShowKey((s) => !s)}>
                {showKey ? <EyeOff size={12} /> : <Eye size={12} />} {showKey ? "隱藏" : "顯示"}
              </button>
              <button className="pill-btn" onClick={() => navigator.clipboard?.writeText(adminKey)}>
                <Copy size={12} /> 複製
              </button>
            </div>
          </div>
        </section>

        {/* Col 3: Event Stream Log */}
        <section className="glass card run-col" style={{ padding: "14px 16px" }}>
          <div className="card-head">
            <div>
              <h2 className="card-title">EVENT STREAM LOG</h2>
              <p className="card-sub">神經分析節點、推論日誌與事件串流</p>
            </div>
            <span className="status-badge" style={{ color: "var(--ok)" }}>● STREAMING</span>
          </div>
          <pre
            ref={logPreRef}
            className="log-pre"
            onScroll={(e) => {
              const el = e.currentTarget;
              logStickBottomRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 48;
            }}
          >
            {logs.join("\n")}
          </pre>
        </section>
      </div>

      {/* Bottom 4-Backend Pipeline Bar */}
      <section className="glass card" style={{ padding: "12px 18px", gap: 8, flexShrink: 0 }}>
        <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
          {(Object.keys(BACKEND_META) as BackendId[]).map((id) => (
            <button
              key={id}
              className={`pill-btn ${backend === id ? "primary" : ""}`}
              style={{ padding: "5px 14px", fontSize: 12 }}
              onClick={() => {
                userPickedBackendRef.current = true;
                setBackend(id);
                if (activeBackend === id && activePort && activePort > 0) {
                  setPort(String(activePort));
                } else {
                  setPort(BACKEND_META[id].defaultPort);
                }
              }}
            >
              {BACKEND_META[id].tab}
            </button>
          ))}
          {engineMsg && (
            <span
              style={{
                marginLeft: "auto",
                fontSize: 12,
                color: engineMsgTone === "info" ? "var(--accent-2)" : "var(--danger)",
              }}
            >
              {engineMsg}
            </span>
          )}
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
          <div style={{ minWidth: 185, display: "flex", flexDirection: "column", gap: 3 }}>
            <div style={{ fontSize: 12.5, fontWeight: 700, display: "flex", alignItems: "center", gap: 6 }}>
              <span>{meta.title}</span>
              {backend === "basalt" && (
                <span
                  style={{
                    fontSize: 10.5,
                    fontWeight: 600,
                    color: activeVariantInfo.installed ? "var(--ok)" : "var(--warn)",
                  }}
                  title={
                    activeVariantInfo.installed
                      ? `${activeVariantInfo.repo}${activeVariantInfo.exe_path ? `\n${activeVariantInfo.exe_path}` : ""}`
                      : "請至設定 → 引擎安裝中心安裝此分支"
                  }
                >
                  {activeVariantInfo.installed
                    ? "● 已安裝"
                    : basaltVariantsLoaded
                      ? "○ 未安裝"
                      : "偵測中"}
                </span>
              )}
            </div>
            {backend === "basalt" ? (
              <select
                className="field-select"
                aria-label="Basalt 專用顯卡架構"
                style={{
                  fontSize: 11,
                  padding: "2px 6px",
                  height: 24,
                  color: "var(--accent-2)",
                  fontWeight: 600,
                }}
                value={basaltVariant}
                onChange={(e) => handleSelectBasaltVariant(e.target.value as BasaltVariantId)}
                title={
                  activeVariantInfo.compatible_gpus.length > 0
                    ? `相容 GPU：${activeVariantInfo.compatible_gpus.map((g) => g.name).join("、")}`
                    : `未偵測到 ${activeVariantMeta.archHint} 相容 GPU`
                }
              >
                {basaltVariants.map((v) => (
                  <option key={v.id} value={v.id}>
                    {v.installed ? "● " : "○ "}
                    {v.label}
                    {v.recommended ? " ★" : ""}
                  </option>
                ))}
              </select>
            ) : (
              <div style={{ fontSize: 11, color: "var(--accent-2)", fontWeight: 600 }}>
                {meta.sub}
              </div>
            )}
          </div>

          <select
            className="field-select"
            style={{ flex: 1, minWidth: 260 }}
            value={selectedModel}
            onChange={(e) => setSelectedModel(e.target.value)}
          >
            {currentList.length === 0 ? (
              <option value="">❌ 查無可用 {backend} 模型（請至「模型 (HF)」下載）</option>
            ) : (
              currentList.map((m) => (
                <option key={m.path} value={m.path}>
                  {m.name} {m.size_gb > 0 ? `(${m.size_gb} GB)` : ""}
                </option>
              ))
            )}
          </select>

          {backend === "magnitude" && (
            <button
              className="pill-btn"
              onClick={() => apiPost("/api/run/open_url", { url: "http://127.0.0.1:10100" })}
            >
              <ExternalLink size={13} /> 開啟 Magnitude App
            </button>
          )}

          <button className="pill-btn" disabled={isCheckingUpdate} onClick={() => void handleCheckEngineUpdate()}>
            <RefreshCw size={13} /> {isCheckingUpdate ? "檢查中..." : "檢查更新"}
          </button>

          <span className="status-badge" style={isBackendOnline ? { color: "var(--ok)", borderColor: "var(--ok)" } : undefined}>
            ● {backend.toUpperCase()} {isBackendOnline ? "ONLINE" : "OFFLINE"}
          </span>

          <button
            className="pill-btn primary"
            disabled={isToggling || (onlyMcpMode && !isBackendOnline)}
            title={onlyMcpMode ? "目前為「僅 MCP 模式」，請先至 MCP Tools 切回完整模型模式" : ""}
            style={isBackendOnline ? { background: "var(--danger)" } : undefined}
            onClick={() => void handleToggleEngine()}
          >
            {isToggling ? (
              "處理中..."
            ) : isBackendOnline ? (
              <>
                <Square size={12} /> 停止 {backend}
              </>
            ) : (
              <>
                <Play size={13} /> 啟動 {backend === "llama" ? "模型" : backend.charAt(0).toUpperCase() + backend.slice(1)}
              </>
            )}
          </button>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: 12, flexWrap: "wrap", fontSize: 12 }}>
          <label style={{ color: "var(--fg-muted)" }}>
            Context:
            <select
              className="field-select"
              style={{ marginLeft: 6 }}
              value={ctxSize}
              onChange={(e) => {
                const nextCtx = e.target.value;
                setCtxSize(nextCtx);
                if (selectedModel) {
                  void apiPost("/api/run/save_profile", {
                    backend,
                    model_path: selectedModel,
                    ctx_size: Number(nextCtx) || 8192,
                    ...(backend === "basalt" ? { basalt_variant: basaltVariant } : {}),
                  });
                }
              }}
            >
              {ctxOptions.map((o) => (
                <option key={o.value} value={String(o.value)}>
                  {o.label}
                </option>
              ))}
            </select>
          </label>
          <span style={{ color: "var(--warn)", fontWeight: 600 }}>
            推薦: {recCtx} {inspectInfo?.max_ctx_label ? `(上限 ${inspectInfo.max_ctx_label})` : ""}
            {inspectInfo?.ledger_badge ? ` ｜ ${inspectInfo.ledger_badge}` : ""}
          </span>
          <label style={{ color: "var(--fg-muted)" }}>
            Port:
            <input className="field-input" style={{ marginLeft: 6, width: 72, textAlign: "center" }} value={port} onChange={(e) => setPort(e.target.value)} />
          </label>
          <button className="pill-btn" onClick={() => setAdvOpen(true)}>
            <Sliders size={13} /> 進階設定
          </button>
          <span style={{ color: "var(--fg-muted)", fontSize: 11.5 }}>
            n-slot={nSlot} · KV={kvType}
            {reasoning ? " · 深度思考" : ""}
            {pleOffload ? " · PLE(RAM)" : ""}
            {mtpEnabled && inspectInfo?.mtp_path ? ` · ${inspectInfo.mtp_tag}(${mtpRam ? "RAM" : "GPU0"})` : ""}
            {loraPath ? " · LoRA" : ""}
            {mmprojMode === "none" ? " · mmproj=OFF" : ""}
          </span>
        </div>
      </section>

      {/* Single-Slot Engine Switch Confirmation Modal (Anti-Misclick) */}
      {switchConfirm && (
        <div className="modal-backdrop" onClick={() => !isToggling && setSwitchConfirm(null)}>
          <div className="glass-strong modal-card" style={{ maxWidth: 460 }} onClick={(e) => e.stopPropagation()}>
            <div className="card-head">
              <h3 className="card-title" style={{ fontSize: 16, color: "#ffb74d" }}>
                ⚠️ 切換部署引擎確認（單模型槽位）
              </h3>
              <button className="win-btn" disabled={isToggling} onClick={() => setSwitchConfirm(null)}>
                <X size={14} />
              </button>
            </div>
            <div style={{ fontSize: 13, lineHeight: 1.7, color: "var(--fg)" }}>
              目前已有模型正在執行中（<strong>{BACKEND_META[switchConfirm.running].tab}</strong>）。
              <br />
              為避免雙模型搶佔顯存導致 OOM，系統採「單模型槽位」運作。若繼續啟動{" "}
              <strong>{BACKEND_META[switchConfirm.target].tab}</strong>，將會先安全關閉目前執行中的引擎並釋放顯存。
            </div>
            <div style={{ display: "flex", justifyContent: "flex-end", gap: 8, marginTop: 8 }}>
              <button className="pill-btn" disabled={isToggling} onClick={() => setSwitchConfirm(null)}>
                取消（維持原模型）
              </button>
              <button
                className="pill-btn primary"
                disabled={isToggling}
                onClick={async () => {
                  setSwitchConfirm(null);
                  await executeToggleEngine();
                }}
              >
                {isToggling ? "切換中..." : "確認切換並啟動"}
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Advanced Settings Overlay Modal */}
      {advOpen && (
        <div className="modal-backdrop" onClick={() => setAdvOpen(false)}>
          <div className="glass-strong modal-card" onClick={(e) => e.stopPropagation()}>
            <div className="card-head">
              <h3 className="card-title" style={{ fontSize: 16 }}>⚙ 引擎進階設定 ({meta.tab})</h3>
              <button className="win-btn" onClick={() => setAdvOpen(false)}><X size={14} /></button>
            </div>

            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12 }}>
              <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 12 }}>
                併發槽位 (n-slot)
                <input className="field-input" type="number" min={1} max={1024} value={nSlot} onChange={(e) => setNSlot(Math.max(1, Number(e.target.value) || 1))} />
              </label>
              <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 12 }}>
                KV Cache 量化
                <select className="field-select" value={kvType} onChange={(e) => setKvType(e.target.value)}>
                  <option value="q8_0">q8_0</option>
                  <option value="fp16">fp16</option>
                  <option value="q4_0">q4_0</option>
                  <option value="int8">int8 (Strata)</option>
                  <option value="fp8">fp8 (Strata)</option>
                  <option value="k8v4">k8v4 (Strata)</option>
                </select>
              </label>
              <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 12 }}>
                LoRA 適配器 (--lora)
                <select className="field-select" value={loraPath} onChange={(e) => setLoraPath(e.target.value)}>
                  <option value="">不使用 (None)</option>
                  {loras.map((l) => (
                    <option key={l.path} value={l.path}>{l.name} ({l.size_mb} MB)</option>
                  ))}
                </select>
              </label>
              <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 12 }}>
                視覺模組 (--mmproj)
                <select className="field-select" value={mmprojMode} onChange={(e) => setMmprojMode(e.target.value)}>
                  <option value="auto">自動偵測 (Auto{inspectInfo?.auto_mmproj ? `: ${inspectInfo.auto_mmproj}` : ""})</option>
                  <option value="none">停用視覺 (None / 省顯存)</option>
                  {mmprojs.map((m) => (
                    <option key={m.path} value={m.path}>{m.name} ({m.size_mb} MB)</option>
                  ))}
                </select>
              </label>
              <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 12 }}>
                Strata 雙卡切分層 (Layer Split)
                <input className="field-input" value={layerSplit} onChange={(e) => setLayerSplit(e.target.value)} />
              </label>
              <div style={{ display: "flex", alignItems: "flex-end", gap: 8 }}>
                <button className="pill-btn" onClick={() => { setNSlot(1); setKvType("int8"); setCtxSize("32768"); setLayerSplit("auto"); }}>
                  ⚡ 單人極速
                </button>
                <button className="pill-btn" onClick={() => { setNSlot(4); setKvType("k8v4"); setCtxSize("65536"); setLayerSplit("auto"); }}>
                  🤖 多Agent並發
                </button>
              </div>
            </div>

            <div style={{ display: "flex", flexDirection: "column", gap: 8, fontSize: 12.5 }}>
              <label><input type="checkbox" checked={reasoning} onChange={(e) => setReasoning(e.target.checked)} /> 🧠 深度思考模式</label>
              <label>
                <input type="checkbox" checked={pleOffload} onChange={(e) => setPleOffload(e.target.checked)} />
                {" "}⚡ PLE / N-gram 放系統 RAM (-ot) {inspectInfo?.has_ple ? `(偵測到 ${inspectInfo.ple_count} 張量)` : "(此模型未含 PLE)"}
              </label>
              <label>
                <input type="checkbox" checked={mtpEnabled} onChange={(e) => setMtpEnabled(e.target.checked)} />
                {" "}⚡ {inspectInfo?.mtp_tag || "MTP / DFlash2"} 加速 (-md) {inspectInfo?.mtp_name ? `· ${inspectInfo.mtp_name} (${inspectInfo.mtp_size_gb} GB)` : "(未偵測到 Draft 模型)"}
              </label>
              <label>
                <input type="checkbox" checked={mtpRam} disabled={!mtpEnabled} onChange={(e) => setMtpRam(e.target.checked)} />
                {" "}Draft 放系統 RAM (-devd none -ngld 0)
              </label>
              <label><input type="checkbox" checked={strataOffline} onChange={(e) => setStrataOffline(e.target.checked)} /> Strata 離線模式 (--offline)</label>
            </div>

            <div style={{ display: "flex", justifyContent: "flex-end", gap: 8 }}>
              <button
                className="pill-btn primary"
                onClick={async () => {
                  const res = await apiPost<{ ok?: boolean }>("/api/settings", {
                    llama_n_slot: nSlot,
                    llama_kv_type: kvType,
                    llama_mmproj: mmprojMode,
                    strata_offline: strataOffline,
                    strata_layer_split: layerSplit,
                    llama_reasoning: reasoning,
                    llama_ple_offload: pleOffload,
                    llama_mtp_enabled: mtpEnabled,
                    llama_mtp_ram: mtpRam,
                    llama_lora_path: loraPath,
                    basalt_variant: basaltVariant,
                    profile_backend: backend,
                    profile_model_path: selectedModel,
                    profile_ctx_size: Number(ctxSize) || undefined,
                  });
                  if (!res) {
                    setEngineMsgTone("error");
                    setEngineMsg("❌ 儲存進階設定失敗：Sidecar 無回應");
                  }
                  setAdvOpen(false);
                }}
              >
                套用並關閉
              </button>
            </div>
          </div>
        </div>
      )}

      {/* All Storage Drives Modal ("更多...") */}
      {disksModalOpen && (
        <div className="modal-backdrop" onClick={() => setDisksModalOpen(false)}>
          <div className="glass-strong modal-card" onClick={(e) => e.stopPropagation()}>
            <div className="card-head">
              <h3 className="card-title" style={{ fontSize: 16 }}>💾 全部本地磁碟空間 ({telemetry.disks.length} 個磁碟)</h3>
              <button className="win-btn" onClick={() => setDisksModalOpen(false)}><X size={14} /></button>
            </div>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(220px, 1fr))", gap: 10 }}>
              {telemetry.disks.map((d) => (
                <div key={d.mount} className="disk-tile" style={{ padding: "12px 14px", gap: 8 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", fontWeight: 700, fontSize: 13 }}>
                    <span>磁碟 ({d.mount})</span>
                    <span style={{ color: "var(--accent-2)" }}>{Math.round(d.used_pct)}%</span>
                  </div>
                  <div className="disk-bar" style={{ height: 8 }}>
                    <div className="disk-fill" style={{ width: `${Math.round(d.used_pct)}%` }} />
                  </div>
                  <span style={{ fontSize: 12, color: "var(--fg-muted)" }}>
                    剩餘 {Math.round(d.free_gb)} GB / 總容量 {Math.round(d.total_gb)} GB
                  </span>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
