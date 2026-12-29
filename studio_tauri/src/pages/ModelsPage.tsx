import React, { useCallback, useEffect, useRef, useState } from "react";
import { ArrowLeft, ArrowUpDown, Download, ExternalLink, FolderOpen, Search, X } from "lucide-react";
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

interface InstalledModel {
  name: string;
  path: string;
  kind: string;
  size_gb: number;
}

interface HFRepo {
  id: string;
  downloads: number;
  likes: number;
  pipeline_tag?: string;
  vision?: boolean;
  params_b?: number;
  last_modified?: string;
}

interface HFFile {
  path: string;
  size_bytes: number;
  size_gb: number;
  size_text: string;
  category: string;
  speeds: { llama: number; strata: number; magnitude?: number; basalt: number } | null;
}

interface DownloadStatus {
  active: boolean;
  repo_id: string;
  filename: string;
  percent: number;
  done_mb: number;
  total_mb: number;
  speed_mb_s: number;
  status: string;
  error: string;
}

interface ModelsPayload {
  models_dir: string;
  installed: InstalledModel[];
  recommended: RecModel[];
}

const REC_FILTERS = [
  "全部",
  "適合我的模型",
  "🔥 極限旗艦",
  "⚡ 主力甜區",
  "🚀 輕量極速",
  "👁️ 可看圖",
  "🧠 推理",
  "MoE",
  "Dense",
  "Qwen",
  "Gemma",
  "DeepSeek",
  "歐美模型",
] as const;

const HF_SORT_OPTIONS: [string, string][] = [
  ["trending_score", "排序：熱門"],
  ["likes", "排序：最受歡迎"],
  ["downloads", "排序：最多下載"],
  ["created_at", "排序：最近創建"],
  ["last_modified", "排序：最近更新"],
  ["params_desc", "排序：大多數參數"],
  ["params_asc", "排序：最少參數"],
];

const HF_SHELVES: { id: string; label: string; category: string; q: string }[] = [
  { id: "hot_gguf", label: "🔥 全站 GGUF 熱榜", category: "gguf", q: "" },
  { id: "vlm", label: "👁️ 多模態看圖 (VLM)", category: "vlm", q: "" },
  { id: "unsloth", label: "⭐ Unsloth 精選", category: "unsloth", q: "" },
  { id: "qwen", label: "⚡ Qwen 最新", category: "gguf", q: "Qwen" },
  { id: "gemma4", label: "💎 Gemma 4", category: "gguf", q: "gemma-4" },
  { id: "reasoning", label: "🧠 DeepSeek / 推理", category: "reasoning", q: "" },
  { id: "western", label: "🦙 Llama / Mistral", category: "gguf", q: "Llama" },
  { id: "mmproj", label: "🔌 mmproj / MTP", category: "all", q: "mmproj" },
  { id: "uncensored", label: "🔓 無審查 / Magnitude", category: "gguf", q: "Uncensored" },
  { id: "sd_media", label: "🎨 畫圖 / 影片與 VAE", category: "sd_media", q: "" },
  { id: "strata", label: "🟣 Strata", category: "strata", q: "" },
  { id: "basalt", label: "🌋 Basalt (Blackwell)", category: "basalt", q: "Basalt" },
];

const TREE_FILTERS = [
  ["all", "全部"],
  ["model_weight", "模型權重"],
  ["mmproj", "mmproj"],
  ["mtp", "MTP"],
  ["strata_pack", "Strata"],
  ["config", "設定檔"],
] as const;

export const ModelsPage: React.FC<{ onExecuteModel?: (kind: string, path: string) => void }> = ({
  onExecuteModel,
}) => {
  const [tab, setTab] = useState<"rec" | "installed" | "hf">("rec");
  const [recFilter, setRecFilter] = useState<string>("全部");
  const [selectedQuants, setSelectedQuants] = useState<Record<string, number>>({});
  const [data, setData] = useState<ModelsPayload | null>(null);

  // HF Browse & Search state
  const [hfQuery, setHfQuery] = useState("");
  const [hfSort, setHfSort] = useState("trending_score");
  const [hfCategory, setHfCategory] = useState("gguf");
  const [activeShelf, setActiveShelf] = useState("hot_gguf");
  const [hfToken, setHfToken] = useState("");
  const [hfRepos, setHfRepos] = useState<HFRepo[]>([]);
  const [hfLoading, setHfLoading] = useState(false);
  const [hfError, setHfError] = useState("");

  // HF Repo Tree state
  const [activeRepo, setActiveRepo] = useState<string | null>(null);
  const [repoFiles, setRepoFiles] = useState<HFFile[]>([]);
  const [treeLoading, setTreeLoading] = useState(false);
  const [treeError, setTreeError] = useState("");
  const [treeFilter, setTreeFilter] = useState<string>("all");

  // Live download state
  const [dl, setDl] = useState<DownloadStatus | null>(null);
  const [dlNotice, setDlNotice] = useState("");

  const noticeTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const prevDlActiveRef = useRef<boolean>(false);
  const lastCompletedFileRef = useRef<string>("");
  const hfReqIdRef = useRef<number>(0);
  const hfAbortRef = useRef<AbortController | null>(null);
  const treeReqIdRef = useRef<number>(0);
  const treeAbortRef = useRef<AbortController | null>(null);

  const showNotice = useCallback((msg: string, durationMs = 3500) => {
    setDlNotice(msg);
    if (noticeTimerRef.current) clearTimeout(noticeTimerRef.current);
    noticeTimerRef.current = setTimeout(() => {
      setDlNotice("");
      noticeTimerRef.current = null;
    }, durationMs);
  }, []);

  useEffect(() => {
    return () => {
      if (noticeTimerRef.current) clearTimeout(noticeTimerRef.current);
      hfAbortRef.current?.abort();
      treeAbortRef.current?.abort();
    };
  }, []);

  const loadModels = useCallback((forceRefresh = false, signal?: AbortSignal) => {
    const url = forceRefresh ? "/api/models?refresh=1" : "/api/models";
    return apiGet<ModelsPayload>(url, forceRefresh ? 1 : 2, 10000, signal).then((res) => {
      if (res && !signal?.aborted) setData(res);
    });
  }, []);

  useEffect(() => {
    let active = true;
    const initCtrl = new AbortController();
    let pollTimer: ReturnType<typeof setTimeout> | null = null;
    let pollCtrl: AbortController | null = null;

    void loadModels(false, initCtrl.signal);

    const pollDl = async () => {
      if (!active) return;
      pollCtrl = new AbortController();
      const res = await apiGet<DownloadStatus>("/api/hf/download_status", 0, 5000, pollCtrl.signal);
      if (active && res) {
        setDl(res);
        // Only reload models once on active -> done transition for a newly completed file
        const transitionedToDone =
          prevDlActiveRef.current &&
          !res.active &&
          res.status === "done" &&
          Boolean(res.filename) &&
          res.filename !== lastCompletedFileRef.current;

        if (transitionedToDone) {
          lastCompletedFileRef.current = res.filename;
          void loadModels(true);
        }
        prevDlActiveRef.current = Boolean(res.active);
      }
      if (active) {
        pollTimer = setTimeout(pollDl, res?.active ? 1000 : 3000);
      }
    };
    void pollDl();

    return () => {
      active = false;
      initCtrl.abort();
      if (pollTimer) clearTimeout(pollTimer);
      pollCtrl?.abort();
    };
  }, [loadModels]);

  const triggerDownload = async (repo_id: string, filename: string) => {
    const res = await apiPost<{ ok: boolean; error?: string }>("/api/hf/download", { repo_id, filename });
    if (!res) {
      showNotice("❌ 無法連線至 Sidecar (:18770)");
    } else if (!res.ok) {
      showNotice(`❌ ${res.error || "無法啟動下載"}`);
    } else {
      prevDlActiveRef.current = true;
      showNotice(`⬇ 已開始背景下載：${filename}`, 3000);
    }
  };

  const browseHf = async (opts?: { q?: string; sort?: string; category?: string }) => {
    const q = opts?.q !== undefined ? opts.q : hfQuery;
    const sort = opts?.sort !== undefined ? opts.sort : hfSort;
    const category = opts?.category !== undefined ? opts.category : hfCategory;

    hfAbortRef.current?.abort();
    const ctrl = new AbortController();
    hfAbortRef.current = ctrl;
    const reqId = ++hfReqIdRef.current;

    setActiveRepo(null);
    setHfQuery(q);
    setHfSort(sort);
    setHfCategory(category);
    setHfError("");
    setHfLoading(true);

    const params = new URLSearchParams({ q: q.trim(), sort, category });
    if (hfToken) params.set("token", hfToken);
    const res = await apiGet<{ repos?: HFRepo[]; error?: string }>(
      `/api/hf/search?${params.toString()}`,
      0,
      15000,
      ctrl.signal
    );
    if (reqId !== hfReqIdRef.current) return;

    if (!res) {
      setHfError("❌ 搜尋 Hugging Face 逾時或 Sidecar 無回應");
      setHfRepos([]);
    } else {
      if (res.error) setHfError(`⚠️ ${res.error}`);
      setHfRepos(Array.isArray(res.repos) ? res.repos : []);
    }
    setHfLoading(false);
  };

  const openRepoTree = async (repoId: string) => {
    treeAbortRef.current?.abort();
    const ctrl = new AbortController();
    treeAbortRef.current = ctrl;
    const reqId = ++treeReqIdRef.current;

    setTab("hf");
    setActiveRepo(repoId);
    setTreeFilter("all");
    setTreeError("");
    setTreeLoading(true);

    const params = new URLSearchParams({ repo: repoId });
    if (hfToken) params.set("token", hfToken);
    const res = await apiGet<{ files?: HFFile[]; error?: string }>(
      `/api/hf/tree?${params.toString()}`,
      0,
      15000,
      ctrl.signal
    );
    if (reqId !== treeReqIdRef.current) return;

    if (!res) {
      setTreeError("❌ 讀取倉庫檔案樹逾時或 Sidecar 無回應");
      setRepoFiles([]);
    } else {
      if (res.error) setTreeError(`⚠️ ${res.error}`);
      setRepoFiles(Array.isArray(res.files) ? res.files : []);
    }
    setTreeLoading(false);
  };

  useEffect(() => {
    if (tab === "hf" && hfRepos.length === 0 && !activeRepo && !hfLoading && !hfError) {
      void browseHf({ q: "", sort: hfSort, category: "gguf" });
    }
  }, [tab]);

  const filteredRecs = (data?.recommended ?? []).filter((m) => {
    if (recFilter === "全部") return true;
    if (recFilter === "適合我的模型") {
      const q0 = m.quants[0];
      if (!q0) return true;
      return (
        q0.speeds.llama >= 20 ||
        q0.speeds.strata >= 20 ||
        (q0.speeds.magnitude ?? 0) >= 20 ||
        q0.speeds.basalt >= 20
      );
    }
    if (recFilter === "🔥 極限旗艦") return m.tier === "極限旗艦";
    if (recFilter === "⚡ 主力甜區") return m.tier === "主力甜區";
    if (recFilter === "🚀 輕量極速") return m.tier === "輕量極速";
    if (recFilter === "👁️ 可看圖") return Boolean(m.vision);
    if (recFilter === "🧠 推理") return m.tags.includes("推理");
    if (recFilter === "歐美模型") return ["Meta", "Mistral", "Microsoft"].includes(m.provider || "");
    return m.tags.includes(recFilter);
  });

  const filteredFiles = repoFiles.filter((f) => treeFilter === "all" || f.category === treeFilter);

  return (
    <div className="bento-grid">
      <section className="glass card span-12">
        {/* Top Bar */}
        <div className="card-head" style={{ flexWrap: "wrap" }}>
          <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
            <h2 className="card-title" style={{ fontSize: 17, marginRight: 6 }}>模型中心</h2>
            <button className={`pill-btn ${tab === "rec" ? "primary" : ""}`} onClick={() => setTab("rec")}>
              推薦模型 ({data?.recommended.length ?? 0})
            </button>
            <button className={`pill-btn ${tab === "installed" ? "primary" : ""}`} onClick={() => setTab("installed")}>
              已安裝 ({data?.installed.length ?? 0})
            </button>
            <button className={`pill-btn ${tab === "hf" ? "primary" : ""}`} onClick={() => setTab("hf")}>
              Hugging Face 逛倉庫
            </button>
          </div>
          <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
            <span style={{ fontSize: 11, color: "var(--fg-muted)" }}>
              引擎推估: L=llama.cpp S=Strata M=Magnitude B=Basalt | 🔴&lt;20 🟡20-50 🟢≥51 tok/s
            </span>
            <button className="pill-btn" onClick={() => apiPost("/api/models/open_dir")}>
              <FolderOpen size={13} /> 開啟模型目錄
            </button>
          </div>
        </div>

        {/* Tab 1: Expanded Multi-Company / Multi-Modal Recommendations */}
        {tab === "rec" && (
          <>
            <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
              {REC_FILTERS.map((f) => (
                <button
                  key={f}
                  className={`pill-btn ${recFilter === f ? "primary" : ""}`}
                  style={{ padding: "5px 11px", fontSize: 11.5 }}
                  onClick={() => setRecFilter(f)}
                >
                  {f}
                </button>
              ))}
            </div>

            <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              {filteredRecs.map((m) => {
                const qIdx = selectedQuants[m.name] ?? 0;
                const q = m.quants[qIdx] || m.quants[0];
                return (
                  <div
                    key={m.name}
                    className="disk-tile"
                    style={{ flexDirection: "row", alignItems: "center", justifyContent: "space-between", gap: 12, flexWrap: "wrap" }}
                  >
                    <div style={{ flex: 1, minWidth: 260 }}>
                      <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                        <strong style={{ fontSize: 14 }}>{m.name}</strong>
                        {m.tier && (
                          <span
                            className="speed-pill"
                            style={{
                              background: "rgba(139, 92, 246, 0.16)",
                              borderColor: "rgba(139, 92, 246, 0.45)",
                              color: "var(--accent-1)",
                            }}
                          >
                            {m.tier}
                          </span>
                        )}
                        {m.provider && <span className="status-badge">{m.provider}</span>}
                        {(m.modalities || []).map((mod) => (
                          <span
                            key={mod}
                            className="status-badge"
                            style={
                              mod.includes("看圖")
                                ? { color: "var(--accent-2)", borderColor: "var(--accent-2)" }
                                : undefined
                            }
                          >
                            {mod}
                          </span>
                        ))}
                      </div>
                      <div style={{ fontSize: 12, color: "var(--fg-muted)", marginTop: 4 }}>{m.desc}</div>
                    </div>

                    {q && (
                      <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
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
                        <button className="pill-btn" onClick={() => void openRepoTree(m.repo_id)}>
                          <ExternalLink size={12} /> 倉庫
                        </button>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          </>
        )}

        {/* Tab 2: Installed */}
        {tab === "installed" && (
          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            {(data?.installed ?? []).map((m, i) => (
              <div
                key={`${m.path}-${i}`}
                className="disk-tile"
                style={{ flexDirection: "row", alignItems: "center", justifyContent: "space-between", gap: 12 }}
              >
                <div>
                  <strong style={{ fontSize: 13.5 }}>{m.name}</strong>
                  <div style={{ fontSize: 11.5, color: "var(--fg-muted)" }}>
                    {m.path} {m.size_gb > 0 ? `· ${m.size_gb} GB` : ""}
                  </div>
                </div>
                <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
                  <span className="status-badge">{m.kind.toUpperCase()}</span>
                  <button className="pill-btn primary" onClick={() => onExecuteModel?.(m.kind, m.path)}>
                    ▶ 去執行
                  </button>
                  <button className="pill-btn" onClick={() => apiPost("/api/models/open_dir", { path: m.path })}>
                    開啟所在資料夾
                  </button>
                </div>
              </div>
            ))}
            {data && data.installed.length === 0 && <p className="card-sub">目前本機目錄尚無已安裝模型。</p>}
          </div>
        )}

        {/* Tab 3: Hugging Face Discovery Browser (Browse without searching + 7 Sort Modes) */}
        {tab === "hf" && !activeRepo && (
          <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
            <div style={{ display: "flex", gap: 8, flexWrap: "wrap", alignItems: "center" }}>
              <input
                className="field-input"
                style={{ flex: 2, minWidth: 220 }}
                value={hfQuery}
                onChange={(e) => setHfQuery(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && void browseHf()}
                placeholder="留空直接逛熱門倉庫，或輸入關鍵字篩選（如 Qwen4、gemma-4、DeepSeek）..."
              />

              <div style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                <ArrowUpDown size={14} color="var(--accent-2)" />
                <select
                  className="field-select"
                  value={hfSort}
                  onChange={(e) => void browseHf({ sort: e.target.value })}
                >
                  {HF_SORT_OPTIONS.map(([val, lbl]) => (
                    <option key={val} value={val}>
                      {lbl}
                    </option>
                  ))}
                </select>
              </div>

              <input
                className="field-input"
                type="password"
                style={{ width: 150 }}
                value={hfToken}
                onChange={(e) => setHfToken(e.target.value)}
                placeholder="HF Token (選填)"
              />

              <button className="pill-btn primary" onClick={() => void browseHf()}>
                <Search size={14} /> {hfLoading ? "探索中..." : "逛倉庫 / 搜尋"}
              </button>
            </div>

            {/* Curated Browse Shelves (one-click discovery without typing) */}
            <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
              {HF_SHELVES.map((s) => (
                <button
                  key={s.id}
                  className={`pill-btn ${activeShelf === s.id ? "primary" : ""}`}
                  style={{ padding: "5px 11px", fontSize: 11.5 }}
                  onClick={() => {
                    setActiveShelf(s.id);
                    void browseHf({ q: s.q, category: s.category });
                  }}
                >
                  {s.label}
                </button>
              ))}
            </div>

            {hfError && (
              <div className="disk-tile" style={{ color: "var(--danger)", fontSize: 12 }}>
                {hfError}
              </div>
            )}

            <div style={{ display: "flex", flexDirection: "column", gap: 8, maxHeight: 440, overflowY: "auto" }}>
              {hfRepos.map((r) => (
                <div
                  key={r.id}
                  className="disk-tile"
                  onClick={() => void openRepoTree(r.id)}
                  style={{
                    flexDirection: "row",
                    alignItems: "center",
                    justifyContent: "space-between",
                    gap: 10,
                    cursor: "pointer",
                  }}
                >
                  <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                    <strong style={{ fontSize: 13 }}>{r.id}</strong>
                    {r.vision && (
                      <span className="status-badge" style={{ color: "var(--accent-2)", borderColor: "var(--accent-2)" }}>
                        👁️ 可看圖
                      </span>
                    )}
                    {r.params_b && r.params_b > 0 ? (
                      <span className="status-badge">{r.params_b}B</span>
                    ) : null}
                    <span style={{ fontSize: 11.5, color: "var(--fg-muted)" }}>
                      ⬇ {Number(r.downloads || 0).toLocaleString()} · ❤ {Number(r.likes || 0).toLocaleString()}
                      {r.last_modified ? ` · 更新 ${r.last_modified}` : ""}
                    </span>
                    {r.pipeline_tag && <span className="status-badge">[{r.pipeline_tag}]</span>}
                  </div>
                  <button
                    className="pill-btn"
                    onClick={(e) => {
                      e.stopPropagation();
                      void openRepoTree(r.id);
                    }}
                  >
                    進入完整模型倉庫 →
                  </button>
                </div>
              ))}
              {hfLoading && <p className="card-sub">正在從 Hugging Face 抓取最新模型倉庫...</p>}
              {!hfLoading && !hfError && hfRepos.length === 0 && (
                <p className="card-sub">查無符合條件的倉庫，換個分類或排序試試看。</p>
              )}
            </div>
          </div>
        )}

        {/* HF Repo Files Tree View */}
        {tab === "hf" && activeRepo && (
          <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 10, flexWrap: "wrap" }}>
              <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                <button className="pill-btn" onClick={() => setActiveRepo(null)}>
                  <ArrowLeft size={13} /> 返回逛倉庫
                </button>
                <strong style={{ fontSize: 14 }}>{activeRepo}</strong>
                <span className="status-badge">{repoFiles.length} 個檔案</span>
              </div>
              <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                {TREE_FILTERS.map(([id, lbl]) => (
                  <button
                    key={id}
                    className={`pill-btn ${treeFilter === id ? "primary" : ""}`}
                    style={{ padding: "4px 10px", fontSize: 11 }}
                    onClick={() => setTreeFilter(id)}
                  >
                    {lbl}
                  </button>
                ))}
              </div>
            </div>

            {treeError && (
              <div className="disk-tile" style={{ color: "var(--danger)", fontSize: 12 }}>
                {treeError}
              </div>
            )}

            {treeLoading ? (
              <p className="card-sub">正在讀取 Hugging Face 倉庫檔案樹...</p>
            ) : (
              <div style={{ display: "flex", flexDirection: "column", gap: 8, maxHeight: 420, overflowY: "auto" }}>
                {filteredFiles.map((f) => (
                  <div
                    key={f.path}
                    className="disk-tile"
                    style={{ flexDirection: "row", alignItems: "center", justifyContent: "space-between", gap: 10, flexWrap: "wrap" }}
                  >
                    <div style={{ flex: 1, minWidth: 220 }}>
                      <strong style={{ fontSize: 12.5 }}>{f.path}</strong>
                      <div style={{ fontSize: 11, color: "var(--fg-muted)" }}>
                        {f.size_text} · {f.category}
                      </div>
                    </div>
                    <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                      {f.speeds && <EngineSpeedCapsules speeds={f.speeds} />}
                      <button
                        className="pill-btn primary"
                        onClick={() => void triggerDownload(activeRepo, f.path)}
                      >
                        <Download size={13} /> 下載
                      </button>
                    </div>
                  </div>
                ))}
                {!treeError && filteredFiles.length === 0 && (
                  <p className="card-sub">此分類下無符合檔案。</p>
                )}
              </div>
            )}
          </div>
        )}

        {/* Live Background Download Progress Bar */}
        {dl && (dl.active || dl.status === "done" || dl.status === "error") && dl.filename && (
          <div className="disk-tile" style={{ gap: 6, borderColor: "var(--accent-1)" }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", fontSize: 12 }}>
              <strong>
                {dl.active ? "⬇ 背景下載中：" : dl.status === "done" ? "✅ 下載完成：" : "❌ 下載錯誤："}
                {dl.filename}
              </strong>
              <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                <span style={{ color: "var(--fg-muted)" }}>
                  {dl.percent.toFixed(1)}% ({dl.done_mb.toFixed(0)} / {dl.total_mb.toFixed(0)} MB · {dl.speed_mb_s.toFixed(1)} MB/s)
                </span>
                {dl.active && (
                  <button className="pill-btn" style={{ padding: "3px 10px" }} onClick={() => apiPost("/api/hf/download_cancel")}>
                    <X size={12} /> 取消
                  </button>
                )}
              </div>
            </div>
            <div className="disk-bar" style={{ height: 8 }}>
              <div className="disk-fill" style={{ width: `${Math.min(100, Math.round(dl.percent))}%` }} />
            </div>
          </div>
        )}

        <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11.5, color: "var(--fg-muted)", borderTop: "1px solid var(--glass-border)", paddingTop: 8 }}>
          <span>背景下載目標目錄：{data?.models_dir ?? "Models/"}</span>
          {dlNotice && <span style={{ color: "var(--accent-2)", fontWeight: 600 }}>{dlNotice}</span>}
        </div>
      </section>
    </div>
  );
};
