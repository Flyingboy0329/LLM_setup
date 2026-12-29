import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  Check,
  Download,
  ExternalLink,
  FolderOpen,
  Globe,
  Loader2,
  Play,
  Plus,
  RefreshCw,
  Square,
  Terminal,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import { apiGet, apiPost } from "../api/sidecar";

interface ComfyWorkflowItem {
  id: string;
  filename: string;
  name: string;
  size_kb: number;
  updated_at: number;
  is_preset: boolean;
  format: "ui_graph" | "api_prompt" | "unknown";
  node_count: number;
}

interface ComfyEncoderItem {
  id: string;
  name: string;
  filename: string;
  size_label: string;
  installed: boolean;
  path: string;
  downloading: boolean;
  progress: number;
  message: string;
  error: string;
}

interface ComfyStatusPayload {
  installed: boolean;
  root_dir: string;
  workflows_dir: string;
  url: string;
  running: boolean;
  ready: boolean;
  starting: boolean;
  managed: boolean;
  external: boolean;
  gpu_target: string;
  gpu_name: string;
  vram_free_gb: number;
  vram_total_gb: number;
  workflows: ComfyWorkflowItem[];
  encoders: ComfyEncoderItem[];
  logs: string[];
}

interface ComfyWorkspaceProps {
  isVisible: boolean;
  notify: (msg: string) => void;
}

export const ComfyWorkspace: React.FC<ComfyWorkspaceProps> = ({ isVisible, notify }) => {
  const [status, setStatus] = useState<ComfyStatusPayload | null>(null);
  const [gpuTarget, setGpuTarget] = useState<"cuda0" | "cuda1" | "auto">("cuda0");
  const [dragOver, setDragOver] = useState(false);
  const [busy, setBusy] = useState<Record<string, boolean>>({});
  const [pasteModal, setPasteModal] = useState(false);
  const [pasteName, setPasteName] = useState("");
  const [pasteContent, setPasteContent] = useState("");

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const logEndRef = useRef<HTMLDivElement | null>(null);
  const inFlightRef = useRef(false);

  const fetchStatus = useCallback(async () => {
    if (inFlightRef.current) return;
    inFlightRef.current = true;
    try {
      const data = await apiGet<ComfyStatusPayload>("/api/comfy/status", 6000);
      if (data) setStatus(data);
    } finally {
      inFlightRef.current = false;
    }
  }, []);

  useEffect(() => {
    if (!isVisible) return;
    fetchStatus();
    const ms = status?.starting || status?.encoders?.some((e) => e.downloading) ? 1500 : 3500;
    const id = window.setInterval(fetchStatus, ms);
    return () => window.clearInterval(id);
  }, [isVisible, fetchStatus, status?.starting, status?.encoders]);

  useEffect(() => {
    logEndRef.current?.scrollIntoView({ behavior: "auto" });
  }, [status?.logs?.length]);

  const withBusy = async (key: string, fn: () => Promise<void>) => {
    if (busy[key]) return;
    setBusy((p) => ({ ...p, [key]: true }));
    try {
      await fn();
    } finally {
      setBusy((p) => ({ ...p, [key]: false }));
    }
  };

  const handleStart = () =>
    withBusy("start", async () => {
      const res = await apiPost<{ ok?: boolean; error?: string; already_running?: boolean }>(
        "/api/comfy/start",
        { gpu_target: gpuTarget },
        15000
      );
      if (!res || res.ok === false) {
        notify(`❌ 啟動 ComfyUI 失敗：${res?.error || "Sidecar 無回應"}`);
      } else if (res.already_running) {
        notify("✅ ComfyUI 已在執行中 (:8188)");
      } else {
        notify("🚀 正在啟動 ComfyUI v0.50.0，就緒後點「開啟 Chrome :8188」即可！");
      }
      await fetchStatus();
    });

  const handleStop = () =>
    withBusy("stop", async () => {
      const res = await apiPost<{ ok?: boolean; error?: string }>("/api/comfy/stop", {});
      if (!res || res.ok === false) {
        notify(`❌ 停止失敗：${res?.error || "Sidecar 無回應"}`);
      } else {
        notify("⏹ 已停止 ComfyUI 服務並釋放顯存");
      }
      await fetchStatus();
    });

  const handleOpenChrome = () =>
    withBusy("openBrowser", async () => {
      const res = await apiPost<{ ok?: boolean; error?: string; browser?: string }>(
        "/api/comfy/open_browser",
        {}
      );
      if (!res || res.ok === false) {
        notify(`❌ 無法開啟瀏覽器：${res?.error || "Sidecar 無回應"}`);
      } else {
        notify(
          res.browser === "chrome"
            ? "🌐 已在 Chrome 獨立視窗開啟 ComfyUI (http://127.0.0.1:8188)"
            : "🌐 已於系統瀏覽器開啟 ComfyUI (http://127.0.0.1:8188)"
        );
      }
    });

  const importFiles = async (files: FileList | File[]) => {
    const arr = Array.from(files).filter((f) => f.name.toLowerCase().endsWith(".json"));
    if (arr.length === 0) {
      notify("⚠️ 請選擇 .json 格式的 ComfyUI 工作流檔案");
      return;
    }
    let okCount = 0;
    for (const file of arr) {
      try {
        const text = await file.text();
        const res = await apiPost<{ ok?: boolean; error?: string }>(
          "/api/comfy/workflows/import",
          { filename: file.name, content: text, overwrite: true },
          15000
        );
        if (res?.ok) {
          okCount += 1;
        } else {
          notify(`❌ 匯入 ${file.name} 失敗：${res?.error || "格式錯誤"}`);
        }
      } catch (err) {
        notify(`❌ 讀取 ${file.name} 失敗：${String(err)}`);
      }
    }
    if (okCount > 0) {
      notify(`📥 已匯入 ${okCount} 個工作流！開啟 ComfyUI 左側 Workflows 清單即可直接使用`);
      await fetchStatus();
    }
  };

  const handlePasteImport = () =>
    withBusy("pasteImport", async () => {
      const name = pasteName.trim() || `custom_workflow_${Date.now()}.json`;
      const res = await apiPost<{ ok?: boolean; error?: string }>(
        "/api/comfy/workflows/import",
        { filename: name, content: pasteContent, overwrite: true },
        15000
      );
      if (!res || res.ok === false) {
        notify(`❌ 匯入失敗：${res?.error || "JSON 格式無效"}`);
        return;
      }
      setPasteModal(false);
      setPasteName("");
      setPasteContent("");
      notify(`📥 已新增工作流：${name.endsWith(".json") ? name : `${name}.json`}`);
      await fetchStatus();
    });

  const handleDeleteWorkflow = (wf: ComfyWorkflowItem) =>
    withBusy(`del:${wf.filename}`, async () => {
      if (wf.is_preset && !window.confirm(`「${wf.name}」是預設工作流，確定要刪除嗎？`)) {
        return;
      }
      const res = await apiPost<{ ok?: boolean; error?: string }>("/api/comfy/workflows/delete", {
        filename: wf.filename,
      });
      if (res?.ok) {
        notify(`🗑️ 已刪除工作流：${wf.filename}`);
        await fetchStatus();
      } else {
        notify(`❌ 刪除失敗：${res?.error || "Sidecar 無回應"}`);
      }
    });

  const handleCopyWorkflowJson = (wf: ComfyWorkflowItem) =>
    withBusy(`copy:${wf.filename}`, async () => {
      const res = await apiGet<{ ok?: boolean; content?: string; error?: string }>(
        `/api/comfy/workflow_content?filename=${encodeURIComponent(wf.filename)}`
      );
      if (res?.ok && res.content) {
        await navigator.clipboard?.writeText(res.content);
        notify(`📋 已複製「${wf.name}」JSON（可直接貼入 Chrome ComfyUI 或 ComfyUI Desktop）`);
      } else {
        notify(`❌ 讀取失敗：${res?.error || "未知錯誤"}`);
      }
    });

  const handleDownloadEncoder = (enc: ComfyEncoderItem) =>
    withBusy(`enc:${enc.id}`, async () => {
      const res = await apiPost<{ ok?: boolean; error?: string; already_installed?: boolean }>(
        "/api/comfy/download_encoder",
        { encoder_id: enc.id },
        15000
      );
      if (!res || res.ok === false) {
        notify(`❌ 下載啟動失敗：${res?.error || "Sidecar 無回應"}`);
      } else if (res.already_installed) {
        notify(`✅ ${enc.filename} 已安裝`);
      } else {
        notify(`⬇️ 開始背景高速下載 ${enc.filename} (${enc.size_label})…`);
      }
      await fetchStatus();
    });

  const workflows = status?.workflows || [];
  const encoders = status?.encoders || [];
  const missingPrimaryEnc = encoders.find((e) => e.id === "qwen3vl_8b" && !e.installed);
  const activeDownloadingEnc = encoders.find((e) => e.downloading);

  return (
    <div
      className={`comfy-workspace ${dragOver ? "comfy-drag-active" : ""}`}
      onDragOver={(e) => {
        e.preventDefault();
        setDragOver(true);
      }}
      onDragLeave={() => setDragOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setDragOver(false);
        if (e.dataTransfer?.files?.length) {
          void importFiles(e.dataTransfer.files);
        }
      }}
    >
      <input
        ref={fileInputRef}
        type="file"
        accept=".json,application/json"
        multiple
        style={{ display: "none" }}
        onChange={(e) => {
          if (e.target.files?.length) void importFiles(e.target.files);
          e.target.value = "";
        }}
      />

      {/* Top ComfyUI Engine Control Bar */}
      <section className="glass card comfy-toolbar">
        <div className="comfy-toolbar-row">
          <div className="comfy-toolbar-left">
            <span
              className={`status-badge ${
                status?.ready
                  ? "media-engine-ok"
                  : status?.starting
                  ? "media-engine-warn"
                  : "comfy-badge-off"
              }`}
            >
              {status?.ready
                ? `● ONLINE :8188${status.gpu_name ? ` · ${status.gpu_name.replace("NVIDIA GeForce ", "")}` : ""}${
                    status.vram_total_gb > 0 ? ` (${status.vram_free_gb}/${status.vram_total_gb}G)` : ""
                  }`
                : status?.starting
                ? "⏳ ComfyUI 啟動中..."
                : "● ComfyUI OFFLINE"}
            </span>

            {!status?.ready && (
              <div className="comfy-gpu-pills">
                {(
                  [
                    ["cuda0", "RTX 5060 Ti 主卡"],
                    ["cuda1", "RTX 3060 副卡"],
                    ["auto", "自動"],
                  ] as const
                ).map(([val, label]) => (
                  <button
                    key={val}
                    type="button"
                    className={`media-chip ${gpuTarget === val ? "active" : ""}`}
                    onClick={() => setGpuTarget(val)}
                    disabled={Boolean(status?.starting)}
                  >
                    {label}
                  </button>
                ))}
              </div>
            )}

            {status?.ready ? (
              <button
                type="button"
                className="pill-btn danger"
                disabled={Boolean(busy.stop || status.external)}
                title={status.external ? "由外部啟動，請於外部關閉" : "停止 ComfyUI 釋放顯存"}
                onClick={handleStop}
              >
                <Square size={13} />
                <span>{status.external ? "外部執行中" : "停止 ComfyUI"}</span>
              </button>
            ) : (
              <button
                type="button"
                className="pill-btn comfy-start-btn"
                disabled={Boolean(busy.start || status?.starting || !status?.installed)}
                onClick={handleStart}
              >
                {busy.start || status?.starting ? (
                  <Loader2 size={13} className="media-spin" />
                ) : (
                  <Play size={13} />
                )}
                <span>{status?.starting ? "載入節點中..." : "啟動 ComfyUI"}</span>
              </button>
            )}

            {/* Chrome External Popup Pill — just like RunPage's Localhost :8080 */}
            <button
              type="button"
              className={`pill-btn ${status?.ready ? "comfy-chrome-ready" : ""}`}
              disabled={Boolean(busy.openBrowser)}
              onClick={handleOpenChrome}
              title="在外部獨立 Chrome 視窗開啟 ComfyUI (http://127.0.0.1:8188)"
            >
              <Globe size={13} />
              <span>Localhost :8188 (Chrome)</span>
              <ExternalLink size={12} />
            </button>
          </div>

          <div className="comfy-toolbar-right">
            <button
              type="button"
              className="pill-btn"
              onClick={() => apiPost("/api/comfy/open_output", {})}
              title="開啟 ComfyUI 圖片輸出資料夾"
            >
              <FolderOpen size={13} />
              <span>輸出資料夾</span>
            </button>
            <button
              type="button"
              className="pill-btn"
              onClick={() => void fetchStatus()}
              title="刷新狀態與工作流清單"
            >
              <RefreshCw size={13} />
            </button>
          </div>
        </div>

        {/* Encoder download bar (only if missing primary Qwen3-VL 8B or actively downloading) */}
        {(missingPrimaryEnc || activeDownloadingEnc) && (
          <div className="comfy-encoder-banner">
            <div className="comfy-encoder-info">
              <Download size={14} />
              <span>
                {activeDownloadingEnc
                  ? `${activeDownloadingEnc.message || `下載中：${activeDownloadingEnc.filename}`} (${activeDownloadingEnc.progress.toFixed(1)}%)`
                  : `跑 Qwen-Image 2.1 角色設定卡工作流還差 1 顆編碼器：${missingPrimaryEnc?.filename} (${missingPrimaryEnc?.size_label})`}
              </span>
            </div>
            {activeDownloadingEnc ? (
              <div className="comfy-enc-progress-wrap">
                <div
                  className="media-progress-fill"
                  style={{ width: `${Math.min(100, Math.max(0, activeDownloadingEnc.progress))}%` }}
                />
              </div>
            ) : (
              missingPrimaryEnc && (
                <button
                  type="button"
                  className="pill-btn comfy-start-btn"
                  disabled={Boolean(busy[`enc:${missingPrimaryEnc.id}`])}
                  onClick={() => handleDownloadEncoder(missingPrimaryEnc)}
                >
                  <Download size={13} />
                  <span>一鍵高速下載 ({missingPrimaryEnc.size_label})</span>
                </button>
              )
            )}
          </div>
        )}
      </section>

      {/* Main 2-Column Glass Workspace: Left = Custom Workflow Library, Right = Live Console Log */}
      <div className="comfy-split-layout">
        {/* Left: Workflow Library (Preset + Custom Drop/Import/Paste) */}
        <section className="glass card comfy-wf-panel">
          <div className="comfy-panel-head">
            <div>
              <h2 className="card-title" style={{ fontSize: 15 }}>
                📂 工作流管理庫（預設 + 自由匯入）
              </h2>
              <p className="card-sub">
                直接把外部下載的 <code>.json</code> 工作流<strong>拖曳進來</strong>、點選匯入或貼上 JSON —
                自動同步至 ComfyUI 左側 Workflows 清單，100% 相容 Chrome 畫布與 ComfyUI Desktop。
              </p>
            </div>
            <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
              <button
                type="button"
                className="pill-btn comfy-start-btn"
                onClick={() => fileInputRef.current?.click()}
              >
                <Upload size={13} />
                <span>匯入工作流 (.json)</span>
              </button>
              <button type="button" className="pill-btn" onClick={() => setPasteModal(true)}>
                <Plus size={13} />
                <span>貼上 JSON 新增</span>
              </button>
              <button
                type="button"
                className="pill-btn"
                onClick={() => apiPost("/api/comfy/workflows/open_dir", {})}
              >
                <FolderOpen size={13} />
                <span>資料夾</span>
              </button>
            </div>
          </div>

          <div className="comfy-wf-grid">
            {workflows.length === 0 ? (
              <div className="comfy-wf-empty">
                尚未偵測到工作流，請點右上角「匯入工作流 (.json)」或直接將檔案拖曳至此。
              </div>
            ) : (
              workflows.map((wf) => (
                <div key={wf.id} className="comfy-wf-card">
                  <div className="comfy-wf-card-top">
                    <span className={`comfy-wf-tag ${wf.is_preset ? "preset" : "custom"}`}>
                      {wf.is_preset ? "預設" : "自訂"}
                    </span>
                    <span className="comfy-wf-meta">
                      {wf.format === "ui_graph" ? "視覺節點" : wf.format === "api_prompt" ? "API" : "JSON"} ·{" "}
                      {wf.node_count} 節點 · {wf.size_kb} KB
                    </span>
                  </div>
                  <div className="comfy-wf-name" title={wf.filename}>
                    {wf.name}
                  </div>
                  <div className="comfy-wf-actions">
                    <button
                      type="button"
                      className="media-chip"
                      onClick={() => handleCopyWorkflowJson(wf)}
                      title="複製工作流 JSON（可直接貼上或拖入 ComfyUI）"
                    >
                      <Check size={11} /> 複製 JSON
                    </button>
                    <button
                      type="button"
                      className="media-chip danger"
                      disabled={Boolean(busy[`del:${wf.filename}`])}
                      onClick={() => handleDeleteWorkflow(wf)}
                      title="刪除此工作流"
                    >
                      <Trash2 size={11} /> 刪除
                    </button>
                  </div>
                </div>
              ))
            )}
          </div>
        </section>

        {/* Right: ComfyUI Event Stream */}
        <section className="glass card comfy-log-panel">
          <div className="comfy-panel-head" style={{ marginBottom: 8 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <Terminal size={15} />
              <h2 className="card-title" style={{ fontSize: 15, margin: 0 }}>
                ComfyUI 運行日誌
              </h2>
            </div>
            <span className="comfy-wf-meta">共用 D:\AI-Models · v0.50.0</span>
          </div>
          <pre className="comfy-log-stream">
            {(status?.logs || []).length > 0
              ? (status?.logs || []).join("\n")
              : "尚未啟動 ComfyUI。\n\n操作流程：\n1. 按上方「啟動 ComfyUI」選擇顯卡啟動引擎\n2. 狀態轉綠燈後按「Localhost :8188 (Chrome)」彈出獨立全螢幕畫布\n3. 左側 Workflows 清單就能直接點開這裡匯入的所有預設與自訂工作流！"}
            <div ref={logEndRef} />
          </pre>
        </section>
      </div>

      {/* Paste JSON Modal */}
      {pasteModal && (
        <div className="modal-backdrop" onClick={() => setPasteModal(false)}>
          <div
            className="glass-strong card"
            style={{ width: "min(680px, 92vw)", padding: 18, display: "flex", flexDirection: "column", gap: 12 }}
            onClick={(e) => e.stopPropagation()}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <h3 style={{ margin: 0, fontSize: 15 }}>➕ 貼上工作流 JSON 新增</h3>
              <button type="button" className="pill-btn" onClick={() => setPasteModal(false)}>
                <X size={14} />
              </button>
            </div>
            <input
              type="text"
              className="field-input"
              placeholder="工作流檔名（例如：我的換裝工作流.json）"
              value={pasteName}
              onChange={(e) => setPasteName(e.target.value)}
            />
            <textarea
              className="field-input"
              rows={12}
              placeholder="在此貼上從網路 / Civitai / GitHub 複製的 ComfyUI 工作流 JSON..."
              value={pasteContent}
              onChange={(e) => setPasteContent(e.target.value)}
              style={{ fontFamily: "monospace", fontSize: 12 }}
            />
            <div style={{ display: "flex", justifyContent: "flex-end", gap: 8 }}>
              <button type="button" className="pill-btn" onClick={() => setPasteModal(false)}>
                取消
              </button>
              <button
                type="button"
                className="pill-btn comfy-start-btn"
                disabled={Boolean(busy.pasteImport || !pasteContent.trim())}
                onClick={handlePasteImport}
              >
                {busy.pasteImport ? <Loader2 size={13} className="media-spin" /> : <Plus size={13} />}
                <span>儲存並加入工作流庫</span>
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
