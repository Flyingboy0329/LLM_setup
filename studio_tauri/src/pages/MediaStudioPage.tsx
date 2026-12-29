import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Check,
  ChevronDown,
  ChevronUp,
  Copy,
  Film,
  FolderOpen,
  Image as ImageIcon,
  Loader2,
  Network,
  RefreshCw,
  RotateCcw,
  Sparkles,
  Square,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import { apiGet, apiPost } from "../api/sidecar";
import { ComfyWorkspace } from "../components/ComfyWorkspace";

const SIDECAR_BASE = "http://127.0.0.1:18770";

export function resolveMediaUrl(url: string): string {
  if (!url) return "";
  if (/^(https?:|data:|blob:)/i.test(url)) return url;
  return `${SIDECAR_BASE}${url.startsWith("/") ? url : `/${url}`}`;
}

interface MediaModelDefaults {
  width: number;
  height: number;
  steps: number;
  cfg_scale: number;
  fps: number;
  duration_s: number;
  offload_to_cpu: boolean;
}

interface MediaModelItem {
  id: string;
  name: string;
  kind: "image" | "video";
  size_gb: number;
  defaults: MediaModelDefaults;
  paired_files: string[];
}

interface MediaGalleryItem {
  id: string;
  kind: "image" | "video";
  filename: string;
  url: string;
  prompt: string;
  negative_prompt: string;
  model_id: string;
  model_name: string;
  width: number;
  height: number;
  steps: number;
  cfg_scale: number;
  seed: number;
  fps: number;
  duration_s: number;
  secs: number;
  created_at: string;
}

interface MediaServerStatus {
  running: boolean;
  ready: boolean;
  state: "offline" | "loading" | "ready" | "error" | string;
  port: number;
  model_id: string;
  model_name: string;
  gpu_target: string;
  offload_to_cpu: boolean;
  error?: string;
}

interface MediaStatusPayload {
  ok: boolean;
  engine: {
    installed: boolean;
    path: string;
    tag: string;
    updating: boolean;
    update_progress: number;
    update_msg: string;
  };
  server?: MediaServerStatus;
  models: MediaModelItem[];
  loras: string[];
  job: {
    running: boolean;
    id: string;
    kind: "image" | "video";
    progress_pct: number;
    status_text: string;
    started_at: number;
    logs: string[];
  };
  gallery: MediaGalleryItem[];
  gallery_dir: string;
}

interface MediaStudioPageProps {
  isVisible: boolean;
}

type AspectRatioKey = "1:1" | "3:4" | "4:3" | "9:16" | "16:9";
type ResolutionTier = "1K" | "2K";
type GpuTarget = "cuda1" | "cuda0" | "dual" | "auto";
type GalleryFilter = "all" | "image" | "video";

const IMAGE_RATIOS: AspectRatioKey[] = ["1:1", "3:4", "4:3", "9:16", "16:9"];
const VIDEO_RATIOS: AspectRatioKey[] = ["16:9", "9:16", "1:1", "4:3", "3:4"];

const IMAGE_SIZES: Record<ResolutionTier, Record<AspectRatioKey, [number, number]>> = {
  "1K": {
    "1:1": [1024, 1024],
    "3:4": [896, 1152],
    "4:3": [1152, 896],
    "9:16": [768, 1344],
    "16:9": [1344, 768],
  },
  "2K": {
    "1:1": [2048, 2048],
    "3:4": [1536, 2048],
    "4:3": [2048, 1536],
    "9:16": [1152, 2048],
    "16:9": [2048, 1152],
  },
};

const VIDEO_SIZES: Record<AspectRatioKey, [number, number]> = {
  "16:9": [832, 480],
  "9:16": [480, 832],
  "1:1": [640, 640],
  "4:3": [704, 544],
  "3:4": [544, 704],
};

function detectRatio(kind: "image" | "video", w: number, h: number): AspectRatioKey | null {
  const candidates = kind === "image" ? { ...IMAGE_SIZES["1K"], ...IMAGE_SIZES["2K"] } : VIDEO_SIZES;
  for (const [k, [cw, ch]] of Object.entries(candidates)) {
    if (cw === w && ch === h) return k as AspectRatioKey;
  }
  const r = h > 0 ? w / h : 1;
  const target: [AspectRatioKey, number][] = [
    ["1:1", 1],
    ["3:4", 0.75],
    ["4:3", 4 / 3],
    ["9:16", 9 / 16],
    ["16:9", 16 / 9],
  ];
  let best: AspectRatioKey = "1:1";
  let bestDiff = Infinity;
  for (const [k, tr] of target) {
    const diff = Math.abs(r - tr);
    if (diff < bestDiff) {
      bestDiff = diff;
      best = k;
    }
  }
  return best;
}

function readFileAsDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result || ""));
    reader.onerror = () => reject(new Error("讀取圖片失敗"));
    reader.readAsDataURL(file);
  });
}

function formatElapsed(startedAt: number): string {
  if (!startedAt) return "";
  const secs = Math.max(0, Math.floor(Date.now() / 1000 - startedAt));
  if (secs < 60) return `${secs}s`;
  const m = Math.floor(secs / 60);
  const s = secs % 60;
  return `${m}m ${s}s`;
}

const MEDIA_DRAFT_KEY = "studio_media_draft_v1";

interface MediaDraftSaved {
  mode?: "image" | "video" | "comfy";
  imagePrompt?: string;
  imageNegativePrompt?: string;
  videoPrompt?: string;
  videoNegativePrompt?: string;
  showNegPrompt?: boolean;
  gpuTarget?: GpuTarget;
  offloadToCpu?: boolean;
}

function loadMediaDraft(): MediaDraftSaved {
  try {
    const raw = window.localStorage.getItem(MEDIA_DRAFT_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object" ? parsed : {};
  } catch {
    return {};
  }
}

export const MediaStudioPage: React.FC<MediaStudioPageProps> = ({ isVisible }) => {
  const initialDraft = useRef<MediaDraftSaved>(loadMediaDraft()).current;
  const [status, setStatus] = useState<MediaStatusPayload | null>(null);
  const [offline, setOffline] = useState(false);

  const [mode, setMode] = useState<"image" | "video" | "comfy">(
    initialDraft.mode === "video" ? "video" : initialDraft.mode === "comfy" ? "comfy" : "image"
  );
  const [galleryFilter, setGalleryFilter] = useState<GalleryFilter>("all");

  // Form states per mode so switching tabs & reopening window preserves prompts cleanly
  const [imageModelId, setImageModelId] = useState("");
  const [videoModelId, setVideoModelId] = useState("");
  const [imagePrompt, setImagePrompt] = useState(initialDraft.imagePrompt || "");
  const [imageNegativePrompt, setImageNegativePrompt] = useState(initialDraft.imageNegativePrompt || "");
  const [videoPrompt, setVideoPrompt] = useState(initialDraft.videoPrompt || "");
  const [videoNegativePrompt, setVideoNegativePrompt] = useState(initialDraft.videoNegativePrompt || "");
  const [showNegPrompt, setShowNegPrompt] = useState(Boolean(initialDraft.showNegPrompt));

  const prompt = mode === "image" ? imagePrompt : videoPrompt;
  const negativePrompt = mode === "image" ? imageNegativePrompt : videoNegativePrompt;
  const setPrompt = (val: string) => {
    if (mode === "image") setImagePrompt(val);
    else setVideoPrompt(val);
  };
  const setNegativePrompt = (val: string) => {
    if (mode === "image") setImageNegativePrompt(val);
    else setVideoNegativePrompt(val);
  };

  const [gpuTarget, setGpuTarget] = useState<GpuTarget>(
    initialDraft.gpuTarget === "cuda0" || initialDraft.gpuTarget === "dual" || initialDraft.gpuTarget === "auto"
      ? initialDraft.gpuTarget
      : "cuda1"
  );
  const [offloadToCpu, setOffloadToCpu] = useState(
    typeof initialDraft.offloadToCpu === "boolean" ? initialDraft.offloadToCpu : false
  );

  useEffect(() => {
    try {
      const payload: MediaDraftSaved = {
        mode,
        imagePrompt,
        imageNegativePrompt,
        videoPrompt,
        videoNegativePrompt,
        showNegPrompt,
        gpuTarget,
        offloadToCpu,
      };
      window.localStorage.setItem(MEDIA_DRAFT_KEY, JSON.stringify(payload));
    } catch {
      // Ignore storage quota errors
    }
  }, [mode, imagePrompt, imageNegativePrompt, videoPrompt, videoNegativePrompt, showNegPrompt, gpuTarget, offloadToCpu]);

  const [imgRatio, setImgRatio] = useState<AspectRatioKey>("1:1");
  const [imgTier, setImgTier] = useState<ResolutionTier>("1K");
  const [imgWidth, setImgWidth] = useState(1024);
  const [imgHeight, setImgHeight] = useState(1024);
  const [imgSteps, setImgSteps] = useState(20);
  const [imgCfg, setImgCfg] = useState(3.5);
  const [imgCount, setImgCount] = useState(1);

  const [vidRatio, setVidRatio] = useState<AspectRatioKey>("16:9");
  const [vidWidth, setVidWidth] = useState(832);
  const [vidHeight, setVidHeight] = useState(480);
  const [vidSteps, setVidSteps] = useState(20);
  const [vidCfg, setVidCfg] = useState(5.0);
  const [vidDurationS, setVidDurationS] = useState(2);
  const [vidFps, setVidFps] = useState(16);

  const [seedInput, setSeedInput] = useState("");

  const [showLora, setShowLora] = useState(false);
  const [loraName, setLoraName] = useState("");
  const [loraStrength, setLoraStrength] = useState(0.8);

  const [showRefImg, setShowRefImg] = useState(false);
  const [initImageB64, setInitImageB64] = useState("");
  const [initImageName, setInitImageName] = useState("");
  const [endImageB64, setEndImageB64] = useState("");
  const [endImageName, setEndImageName] = useState("");

  const [showLogs, setShowLogs] = useState(false);
  const [lightboxUrl, setLightboxUrl] = useState<{ url: string; prompt?: string; meta?: string } | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [toast, setToast] = useState("");
  const [busyMap, setBusyMap] = useState<Record<string, boolean>>({});
  const [, setTick] = useState(0);

  const inFlightRef = useRef(false);
  const isVisibleRef = useRef(isVisible);
  const runningRef = useRef(false);
  const initImageModelRef = useRef(false);
  const initVideoModelRef = useRef(false);
  const busyKeysRef = useRef<Set<string>>(new Set());
  const toastTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const logsEndRef = useRef<HTMLDivElement | null>(null);
  const initInputRef = useRef<HTMLInputElement | null>(null);
  const endInputRef = useRef<HTMLInputElement | null>(null);

  isVisibleRef.current = isVisible;

  const notify = useCallback((msg: string) => {
    setToast(msg);
    if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
    toastTimerRef.current = setTimeout(() => {
      setToast("");
      toastTimerRef.current = null;
    }, 3600);
  }, []);

  useEffect(() => {
    return () => {
      if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
    };
  }, []);

  const applyModelDefaults = useCallback((model: MediaModelItem) => {
    const d = model.defaults;
    if (model.kind === "image") {
      setImageModelId(model.id);
      if (d.width > 0 && d.height > 0) {
        setImgWidth(d.width);
        setImgHeight(d.height);
        const ratio = detectRatio("image", d.width, d.height);
        if (ratio) setImgRatio(ratio);
        setImgTier(Math.max(d.width, d.height) >= 1536 ? "2K" : "1K");
      }
      if (d.steps > 0) setImgSteps(d.steps);
      if (typeof d.cfg_scale === "number") setImgCfg(d.cfg_scale);
    } else {
      setVideoModelId(model.id);
      if (d.width > 0 && d.height > 0) {
        setVidWidth(d.width);
        setVidHeight(d.height);
        const ratio = detectRatio("video", d.width, d.height);
        if (ratio) setVidRatio(ratio);
      }
      if (d.steps > 0) setVidSteps(d.steps);
      if (typeof d.cfg_scale === "number") setVidCfg(d.cfg_scale);
      if (d.fps > 0) setVidFps(d.fps);
      if (d.duration_s > 0) setVidDurationS(d.duration_s);
    }
    if (typeof d.offload_to_cpu === "boolean") {
      setOffloadToCpu(d.offload_to_cpu);
    }
  }, []);

  const fetchStatus = useCallback(async (signal?: AbortSignal) => {
    if (inFlightRef.current) return false;
    inFlightRef.current = true;
    try {
      const res = await apiGet<MediaStatusPayload>("/api/media/status", 0, 5000, signal);
      if (signal?.aborted) return false;
      if (!res) {
        setOffline(true);
        runningRef.current = false;
        return false;
      }
      setOffline(false);
      setStatus(res);
      runningRef.current = Boolean(res.job?.running || res.engine?.updating);

      if (!initImageModelRef.current) {
        const firstImg = res.models?.find((m) => m.kind === "image");
        if (firstImg) {
          applyModelDefaults(firstImg);
          initImageModelRef.current = true;
        }
      }
      if (!initVideoModelRef.current) {
        const firstVid = res.models?.find((m) => m.kind === "video");
        if (firstVid) {
          applyModelDefaults(firstVid);
          initVideoModelRef.current = true;
        }
      }
      return runningRef.current;
    } finally {
      inFlightRef.current = false;
    }
  }, [applyModelDefaults]);

  // Adaptive polling: 1.5s when active job/update, 6s idle, paused when tab hidden
  useEffect(() => {
    if (!isVisible) return;
    let active = true;
    let timer: ReturnType<typeof setTimeout> | null = null;
    let ctrl: AbortController | null = null;

    const loop = async () => {
      if (!active || !isVisibleRef.current) return;
      ctrl = new AbortController();
      const busy = await fetchStatus(ctrl.signal);
      if (active && isVisibleRef.current) {
        timer = setTimeout(loop, busy ? 1500 : 6000);
      }
    };

    void loop();
    return () => {
      active = false;
      if (timer) clearTimeout(timer);
      ctrl?.abort();
    };
  }, [isVisible, fetchStatus]);

  // Keep elapsed timer ticking while a job is running
  useEffect(() => {
    if (!isVisible || !status?.job?.running) return;
    const iv = setInterval(() => setTick((t) => t + 1), 1000);
    return () => clearInterval(iv);
  }, [isVisible, status?.job?.running]);

  useEffect(() => {
    if (showLogs && logsEndRef.current) {
      logsEndRef.current.scrollIntoView({ behavior: "smooth" });
    }
  }, [showLogs, status?.job?.logs?.length]);

  // Close lightbox on Escape
  useEffect(() => {
    if (!lightboxUrl) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setLightboxUrl(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [lightboxUrl]);

  const withBusy = async <T,>(key: string, fn: () => Promise<T>): Promise<T | undefined> => {
    if (busyKeysRef.current.has(key)) return undefined;
    busyKeysRef.current.add(key);
    setBusyMap((prev) => ({ ...prev, [key]: true }));
    try {
      return await fn();
    } finally {
      busyKeysRef.current.delete(key);
      setBusyMap((prev) => {
        const next = { ...prev };
        delete next[key];
        return next;
      });
    }
  };

  const models = status?.models || [];
  const filteredModels = useMemo(() => models.filter((m) => m.kind === mode), [models, mode]);
  const selectedModelId = mode === "image" ? imageModelId : videoModelId;
  const selectedModel = useMemo(
    () => filteredModels.find((m) => m.id === selectedModelId) || filteredModels[0] || null,
    [filteredModels, selectedModelId]
  );

  const loras = status?.loras || [];
  const engine = status?.engine;
  const job = status?.job;
  const gallery = status?.gallery || [];

  const filteredGallery = useMemo(() => {
    if (galleryFilter === "all") return gallery;
    return gallery.filter((g) => g.kind === galleryFilter);
  }, [gallery, galleryFilter]);

  const imageCount = useMemo(() => gallery.filter((g) => g.kind === "image").length, [gallery]);
  const videoCount = useMemo(() => gallery.filter((g) => g.kind === "video").length, [gallery]);

  const handleModelChange = (nextId: string) => {
    const found = filteredModels.find((m) => m.id === nextId);
    if (found) {
      applyModelDefaults(found);
      notify(`已切換模型：${found.name}（已套用預設參數）`);
    } else if (mode === "image") {
      setImageModelId(nextId);
    } else {
      setVideoModelId(nextId);
    }
  };

  const handleSelectImageRatio = (ratio: AspectRatioKey) => {
    setImgRatio(ratio);
    const [w, h] = IMAGE_SIZES[imgTier][ratio];
    setImgWidth(w);
    setImgHeight(h);
  };

  const handleSelectImageTier = (tier: ResolutionTier) => {
    setImgTier(tier);
    const [w, h] = IMAGE_SIZES[tier][imgRatio];
    setImgWidth(w);
    setImgHeight(h);
  };

  const handleSelectVideoRatio = (ratio: AspectRatioKey) => {
    setVidRatio(ratio);
    const [w, h] = VIDEO_SIZES[ratio];
    setVidWidth(w);
    setVidHeight(h);
  };

  const handlePickImage = async (
    e: React.ChangeEvent<HTMLInputElement>,
    slot: "init" | "end"
  ) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    try {
      const dataUrl = await readFileAsDataUrl(file);
      if (slot === "init") {
        setInitImageB64(dataUrl);
        setInitImageName(file.name);
      } else {
        setEndImageB64(dataUrl);
        setEndImageName(file.name);
      }
      setShowRefImg(true);
    } catch {
      notify("❌ 讀取參考圖失敗");
    }
  };

  const handleGenerate = () =>
    withBusy("generate", async () => {
      if (!prompt.trim()) {
        notify("⚠️ 請先輸入提示詞（Prompt）");
        return;
      }
      if (!selectedModel) {
        notify(`⚠️ 目前沒有可用的${mode === "image" ? "生圖" : "生片"}模型`);
        return;
      }
      const parsedSeed = seedInput.trim() === "" ? -1 : Number.parseInt(seedInput.trim(), 10);
      const safeSeed = Number.isFinite(parsedSeed) ? parsedSeed : -1;

      const payload = {
        kind: mode,
        model_id: selectedModel.id,
        prompt: prompt.trim(),
        negative_prompt: negativePrompt.trim(),
        width: mode === "image" ? imgWidth : vidWidth,
        height: mode === "image" ? imgHeight : vidHeight,
        steps: mode === "image" ? imgSteps : vidSteps,
        cfg_scale: mode === "image" ? imgCfg : vidCfg,
        seed: safeSeed,
        count: mode === "image" ? imgCount : 1,
        duration_s: mode === "video" ? vidDurationS : 0,
        fps: mode === "video" ? vidFps : 0,
        gpu_target: gpuTarget,
        offload_to_cpu: offloadToCpu,
        init_image_b64: initImageB64 || "",
        end_image_b64: mode === "video" ? endImageB64 || "" : "",
        lora_name: loraName || "",
        lora_strength: loraName ? loraStrength : 0,
      };

      const res = await apiPost<{ ok?: boolean; error?: string; message?: string }>(
        "/api/media/generate",
        payload,
        20000
      );
      if (!res || res.ok === false) {
        notify(`❌ 啟動生成失敗：${res?.error || res?.message || "Sidecar (:18770) 無回應"}`);
        return;
      }
      notify(mode === "image" ? "✨ 已送出生圖任務！" : "🎬 已送出影片生成任務！");
      setShowLogs(true);
      await fetchStatus();
    });

  const handleCancel = () =>
    withBusy("cancel", async () => {
      const res = await apiPost<{ ok?: boolean; error?: string }>("/api/media/cancel", {});
      if (res?.ok) {
        notify("🛑 已送出停止生成指令");
        await fetchStatus();
      } else {
        notify(`❌ 停止失敗：${res?.error || "Sidecar 無回應"}`);
      }
    });

  const handleUpdateEngine = () =>
    withBusy("updateEngine", async () => {
      const res = await apiPost<{ ok?: boolean; error?: string; message?: string }>(
        "/api/media/update_engine",
        {},
        20000
      );
      if (!res || res.ok === false) {
        notify(`❌ 更新引擎失敗：${res?.error || "Sidecar 無回應"}`);
        return;
      }
      notify(res.message || "🔄 已開始檢查並更新 SD.cpp 引擎...");
      await fetchStatus();
    });

  const handleDeployToggle = () =>
    withBusy("deploy", async () => {
      const srv = status?.server;
      if (srv?.running) {
        const res = await apiPost<{ ok?: boolean; error?: string }>("/api/media/undeploy", {}, 15000);
        if (!res || res.ok === false) {
          notify(`❌ 卸載失敗：${res?.error || "Sidecar 無回應"}`);
        } else {
          notify("⏹ 已卸載常駐模型並釋放顯存");
        }
        await fetchStatus();
        return;
      }
      if (!selectedModel) {
        notify("⚠️ 請先選擇要部署的模型");
        return;
      }
      const res = await apiPost<{ ok?: boolean; error?: string }>(
        "/api/media/deploy",
        {
          model_id: selectedModel.id,
          gpu_target: gpuTarget,
          offload_to_cpu: offloadToCpu,
        },
        20000
      );
      if (!res || res.ok === false) {
        notify(`❌ 部署失敗：${res?.error || "Sidecar 無回應"}`);
      } else {
        notify(`🚀 正在背景載入常駐模型：${selectedModel.name}（日誌已同步至執行頁 Event Log）`);
      }
      await fetchStatus();
    });

  const handleOpenDir = () =>
    withBusy("openDir", async () => {
      const res = await apiPost<{ ok?: boolean; error?: string }>("/api/media/open_dir", {});
      if (!res || res.ok === false) {
        notify(`❌ 無法開啟資料夾：${res?.error || "Sidecar 無回應"}`);
      }
    });

  const handleDelete = (item: MediaGalleryItem) =>
    withBusy(`del:${item.id}`, async () => {
      const res = await apiPost<{ ok?: boolean; error?: string }>("/api/media/delete", { id: item.id });
      if (res?.ok) {
        notify(`🗑️ 已刪除：${item.filename}`);
        await fetchStatus();
      } else {
        notify(`❌ 刪除失敗：${res?.error || "Sidecar 無回應"}`);
      }
    });

  const handleCopyPrompt = (item: MediaGalleryItem) => {
    navigator.clipboard?.writeText(item.prompt || "");
    setCopiedId(item.id);
    notify("📋 已複製提示詞");
    setTimeout(() => {
      setCopiedId((prev) => (prev === item.id ? null : prev));
    }, 1800);
  };

  const handleReuseParams = (item: MediaGalleryItem) => {
    setMode(item.kind);
    if (item.kind === "video") {
      setVideoPrompt(item.prompt || "");
      setVideoNegativePrompt(item.negative_prompt || "");
    } else {
      setImagePrompt(item.prompt || "");
      setImageNegativePrompt(item.negative_prompt || "");
    }
    if (item.negative_prompt) setShowNegPrompt(true);
    setSeedInput(item.seed >= 0 ? String(item.seed) : "");
    if (item.kind === "image") {
      if (item.model_id) setImageModelId(item.model_id);
      if (item.width > 0 && item.height > 0) {
        setImgWidth(item.width);
        setImgHeight(item.height);
        const r = detectRatio("image", item.width, item.height);
        if (r) setImgRatio(r);
        setImgTier(Math.max(item.width, item.height) >= 1536 ? "2K" : "1K");
      }
      if (item.steps > 0) setImgSteps(item.steps);
      if (typeof item.cfg_scale === "number") setImgCfg(item.cfg_scale);
    } else {
      if (item.model_id) setVideoModelId(item.model_id);
      if (item.width > 0 && item.height > 0) {
        setVidWidth(item.width);
        setVidHeight(item.height);
        const r = detectRatio("video", item.width, item.height);
        if (r) setVidRatio(r);
      }
      if (item.steps > 0) setVidSteps(item.steps);
      if (typeof item.cfg_scale === "number") setVidCfg(item.cfg_scale);
      if (item.fps > 0) setVidFps(item.fps);
      if (item.duration_s > 0) setVidDurationS(item.duration_s);
    }
    notify(`↩️ 已套用「${item.model_name || item.kind}」的生成參數`);
  };

  const curWidth = mode === "image" ? imgWidth : vidWidth;
  const curHeight = mode === "image" ? imgHeight : vidHeight;
  const curSteps = mode === "image" ? imgSteps : vidSteps;
  const curCfg = mode === "image" ? imgCfg : vidCfg;

  return (
    <div className="media-root">
      {/* Top Bar */}
      <section className="glass card media-topbar">
        <div className="media-topbar-left">
          <div className="media-mode-switch" role="tablist" aria-label="創作模式">
            <button
              role="tab"
              aria-selected={mode === "image"}
              className={`media-mode-btn ${mode === "image" ? "active" : ""}`}
              onClick={() => setMode("image")}
            >
              <ImageIcon size={15} />
              <span>🖼️ 畫圖</span>
            </button>
            <button
              role="tab"
              aria-selected={mode === "video"}
              className={`media-mode-btn ${mode === "video" ? "active" : ""}`}
              onClick={() => setMode("video")}
            >
              <Film size={15} />
              <span>🎬 影片</span>
            </button>
            <button
              role="tab"
              aria-selected={mode === "comfy"}
              className={`media-mode-btn ${mode === "comfy" ? "active" : ""}`}
              onClick={() => setMode("comfy")}
            >
              <Network size={15} />
              <span>🧩 ComfyUI</span>
            </button>
          </div>
          {offline && (
            <span className="speed-pill speed-red">Sidecar :18770 離線</span>
          )}
          {toast && <span className="media-toast-pill">{toast}</span>}
        </div>

        <div className="media-topbar-right">
          <span
            className={`status-badge ${engine?.installed ? "media-engine-ok" : "media-engine-warn"}`}
            title={engine?.path || ""}
          >
            SD.cpp · {engine?.installed ? engine.tag || "已安裝" : "未安裝"}
          </span>

          <button
            className="pill-btn"
            disabled={Boolean(busyMap.updateEngine || engine?.updating)}
            onClick={handleUpdateEngine}
          >
            {engine?.updating ? <Loader2 size={13} className="media-spin" /> : <RefreshCw size={13} />}
            <span>{engine?.updating ? "更新中..." : "檢查更新引擎"}</span>
          </button>

          <button className="pill-btn" disabled={Boolean(busyMap.openDir)} onClick={handleOpenDir}>
            <FolderOpen size={13} />
            <span>開啟作品資料夾</span>
          </button>
        </div>

        {engine?.updating && (
          <div className="media-update-bar">
            <div className="media-progress-head">
              <span>{engine.update_msg || "正在下載／更新 SD.cpp 引擎..."}</span>
              <span>{Math.round(engine.update_progress || 0)}%</span>
            </div>
            <div className="media-progress-track">
              <div
                className="media-progress-fill"
                style={{ width: `${Math.min(100, Math.max(0, engine.update_progress || 0))}%` }}
              />
            </div>
          </div>
        )}
      </section>

      {/* Main Body: ComfyUI 3rd Tab OR SD.cpp 2-Column Body */}
      {mode === "comfy" ? (
        <ComfyWorkspace isVisible={isVisible && mode === "comfy"} notify={notify} />
      ) : (
      <div className="media-layout">
        {/* Left Form Column */}
        <section className="glass card media-form-panel">
          <div className="card-head">
            <div>
              <h2 className="card-title" style={{ fontSize: 15 }}>
                {mode === "image" ? "✨ AI 畫圖控制台" : "🎬 AI 影片控制台"}
              </h2>
              <p className="card-sub">
                {mode === "image"
                  ? "本地 SD.cpp 推論 · 支援參考圖與 LoRA"
                  : "本地 SD.cpp 影片生成 · 支援首尾幀控制"}
              </p>
            </div>
          </div>

          {/* Model select */}
          <div className="media-field">
            <label className="media-label">模型選擇</label>
            <select
              className="field-select media-full"
              value={selectedModel?.id || ""}
              onChange={(e) => handleModelChange(e.target.value)}
              disabled={filteredModels.length === 0}
            >
              {filteredModels.length === 0 ? (
                <option value="">
                  {offline ? "等待 Sidecar 連線..." : `尚未偵測到${mode === "image" ? "畫圖" : "影片"}模型`}
                </option>
              ) : (
                filteredModels.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.name} ({m.size_gb.toFixed(1)} GB)
                  </option>
                ))
              )}
            </select>
            {selectedModel && selectedModel.paired_files?.length > 0 && (
              <div className="media-paired-note">
                已自動配對：{selectedModel.paired_files.join(" · ")}
              </div>
            )}
          </div>

          {/* GPU target + CPU offload */}
          <div className="media-field">
            <label className="media-label">顯卡配置（小模型建議單卡，大圖／影片再用雙卡分層）</label>
            <div className="media-gpu-row" style={{ flexWrap: "wrap" }}>
              {(
                [
                  ["cuda1", "RTX 3060 副卡（小模型・不卡 LLM）", "單卡直跑，不跨卡分層，且不佔主卡 5060 Ti 讓 LLM 繼續跑"],
                  ["cuda0", "RTX 5060 Ti 主卡（單卡極速）", "16GB 單卡直跑，無跨卡分層開銷，中小型模型最快"],
                  ["dual", "⚡ 雙卡分層（28GB・大圖/影片）", "跨 5060 Ti + 3060 整層切分 (layer split)，Text Encoder 放 64GB RAM，專吃 12GB~25GB 大模型"],
                  ["auto", "自動", "由引擎自動決定顯卡配置"],
                ] as const
              ).map(([val, label, tip]) => (
                <button
                  key={val}
                  type="button"
                  title={tip}
                  className={`media-chip-btn ${gpuTarget === val ? "active" : ""}`}
                  onClick={() => setGpuTarget(val)}
                >
                  {label}
                </button>
              ))}
            </div>
            {gpuTarget === "dual" && selectedModel && selectedModel.kind === "image" && selectedModel.size_gb <= 9 && (
              <div style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 11.5, color: "var(--warn)", marginTop: 2 }}>
                <span>💡 此模型僅 {selectedModel.size_gb.toFixed(1)} GB，單卡直跑會比跨卡分層更快</span>
                <button
                  type="button"
                  className="media-link-btn"
                  onClick={() => setGpuTarget("cuda1")}
                >
                  切回 3060 單卡
                </button>
              </div>
            )}
            <label className="media-checkbox-row">
              <input
                type="checkbox"
                checked={offloadToCpu}
                onChange={(e) => setOffloadToCpu(e.target.checked)}
              />
              <span>CPU 卸載省顯存（降低 OOM 風險，適合大模型 / 影片）</span>
            </label>

            {/* Resident Model Deploy Button */}
            <div style={{ display: "flex", alignItems: "center", gap: 8, marginTop: 6, flexWrap: "wrap" }}>
              <button
                type="button"
                className={status?.server?.running ? "pill-btn danger" : "pill-btn primary"}
                disabled={Boolean(busyMap.deploy) || (!status?.server?.running && !selectedModel)}
                onClick={handleDeployToggle}
                style={{ flex: "0 0 auto" }}
              >
                {status?.server?.running ? <Square size={12} /> : <Sparkles size={13} />}
                <span>
                  {busyMap.deploy
                    ? "處理中..."
                    : status?.server?.running
                      ? "卸載常駐模型"
                      : "部署模型（常駐免重載）"}
                </span>
              </button>
              <span
                className={`status-badge ${
                  status?.server?.ready
                    ? "dcbot-online-pill"
                    : status?.server?.running
                      ? "dcbot-warn-pill"
                      : ""
                }`}
                style={{ fontSize: 11, maxWidth: "100%", overflow: "hidden", textOverflow: "ellipsis" }}
                title={status?.server?.error || ""}
              >
                {status?.server?.ready
                  ? `🟢 已常駐 :${status.server.port} · ${status.server.model_name}`
                  : status?.server?.running
                    ? `🟡 載入中 :${status.server.port}...`
                    : "⚪ 未常駐（單次執行）"}
              </span>
            </div>
          </div>

          {/* Prompt + collapsible Negative Prompt */}
          <div className="media-field">
            <div className="media-label-row">
              <label className="media-label">提示詞 Prompt</label>
              <button
                type="button"
                className="media-link-btn"
                onClick={() => setShowNegPrompt((v) => !v)}
              >
                反向提示詞 {showNegPrompt ? <ChevronUp size={12} /> : <ChevronDown size={12} />}
              </button>
            </div>
            <textarea
              className="field-textarea media-textarea"
              rows={4}
              placeholder={
                mode === "image"
                  ? "描述你想生成的畫面，例如：賽博龐克台北 101 夜景，霓虹雨滴倒影，電影光影..."
                  : "描述鏡頭運動與動態細節，例如：慢速推鏡，霓虹招牌在雨夜中閃爍，車流光軌..."
              }
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
            />
            {showNegPrompt && (
              <textarea
                className="field-textarea media-textarea-sm"
                rows={2}
                placeholder="不想出現的元素（例如：blurry, low quality, deformed hands, watermark）"
                value={negativePrompt}
                onChange={(e) => setNegativePrompt(e.target.value)}
              />
            )}
          </div>

          {/* Aspect ratio & Resolution */}
          <div className="media-field">
            <div className="media-label-row">
              <label className="media-label">畫面比例與解析度</label>
              <span className="media-res-badge">
                {curWidth} × {curHeight}
              </span>
            </div>
            {mode === "image" ? (
              <div className="media-ratio-wrap">
                <div className="media-ratio-row">
                  {IMAGE_RATIOS.map((r) => (
                    <button
                      key={r}
                      type="button"
                      className={`media-chip-btn ${imgRatio === r ? "active" : ""}`}
                      onClick={() => handleSelectImageRatio(r)}
                    >
                      {r}
                    </button>
                  ))}
                </div>
                <div className="media-tier-row">
                  {(["1K", "2K"] as const).map((t) => (
                    <button
                      key={t}
                      type="button"
                      className={`media-chip-btn tier ${imgTier === t ? "active" : ""}`}
                      onClick={() => handleSelectImageTier(t)}
                    >
                      {t}
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              <div className="media-ratio-row">
                {VIDEO_RATIOS.map((r) => (
                  <button
                    key={r}
                    type="button"
                    className={`media-chip-btn ${vidRatio === r ? "active" : ""}`}
                    onClick={() => handleSelectVideoRatio(r)}
                  >
                    {r}
                  </button>
                ))}
              </div>
            )}
          </div>

          {/* Numeric Parameters */}
          <div className="media-params-grid">
            <div className="media-field-compact">
              <label className="media-label">步數 Steps</label>
              <input
                type="number"
                min={1}
                max={100}
                className="field-input media-full"
                value={curSteps}
                onChange={(e) => {
                  const v = Math.max(1, Number(e.target.value) || 1);
                  if (mode === "image") setImgSteps(v);
                  else setVidSteps(v);
                }}
              />
            </div>

            <div className="media-field-compact">
              <label className="media-label">CFG Scale</label>
              <input
                type="number"
                min={0}
                max={25}
                step={0.5}
                className="field-input media-full"
                value={curCfg}
                onChange={(e) => {
                  const v = Math.max(0, Number(e.target.value) || 0);
                  if (mode === "image") setImgCfg(v);
                  else setVidCfg(v);
                }}
              />
            </div>

            {mode === "image" ? (
              <div className="media-field-compact">
                <label className="media-label">張數 Count</label>
                <input
                  type="number"
                  min={1}
                  max={8}
                  className="field-input media-full"
                  value={imgCount}
                  onChange={(e) => setImgCount(Math.min(8, Math.max(1, Number(e.target.value) || 1)))}
                />
              </div>
            ) : (
              <>
                <div className="media-field-compact">
                  <label className="media-label">時長 (秒)</label>
                  <input
                    type="number"
                    min={1}
                    max={15}
                    step={0.5}
                    className="field-input media-full"
                    value={vidDurationS}
                    onChange={(e) =>
                      setVidDurationS(Math.min(15, Math.max(1, Number(e.target.value) || 1)))
                    }
                  />
                </div>
                <div className="media-field-compact">
                  <label className="media-label">FPS</label>
                  <input
                    type="number"
                    min={8}
                    max={30}
                    className="field-input media-full"
                    value={vidFps}
                    onChange={(e) =>
                      setVidFps(Math.min(30, Math.max(8, Number(e.target.value) || 16)))
                    }
                  />
                </div>
              </>
            )}

            <div className="media-field-compact">
              <label className="media-label">種子 Seed</label>
              <input
                type="text"
                inputMode="numeric"
                className="field-input media-full"
                placeholder="留空隨機"
                value={seedInput}
                onChange={(e) => setSeedInput(e.target.value.replace(/[^\d-]/g, ""))}
              />
            </div>
          </div>

          {/* Collapsible LoRA */}
          {loras.length > 0 && (
            <div className="media-collapse-box">
              <button
                type="button"
                className="media-collapse-head"
                onClick={() => setShowLora((v) => !v)}
              >
                <span>
                  🧩 LoRA 微調 {loraName ? `（已選：${loraName}）` : `（${loras.length} 個可用）`}
                </span>
                {showLora ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
              </button>
              {showLora && (
                <div className="media-collapse-body">
                  <select
                    className="field-select media-full"
                    value={loraName}
                    onChange={(e) => setLoraName(e.target.value)}
                  >
                    <option value="">不使用 LoRA</option>
                    {loras.map((name) => (
                      <option key={name} value={name}>
                        {name}
                      </option>
                    ))}
                  </select>
                  {loraName && (
                    <div className="media-slider-row">
                      <span>權重</span>
                      <input
                        type="range"
                        min={0}
                        max={2}
                        step={0.05}
                        value={loraStrength}
                        onChange={(e) => setLoraStrength(Number(e.target.value))}
                        style={{ flex: 1 }}
                      />
                      <span className="media-res-badge">{loraStrength.toFixed(2)}</span>
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          {/* Collapsible Reference Images */}
          <div className="media-collapse-box">
            <button
              type="button"
              className="media-collapse-head"
              onClick={() => setShowRefImg((v) => !v)}
            >
              <span>
                {mode === "image" ? "🖼️ 參考圖（圖生圖，選填）" : "🎞️ 首幀 / 尾幀參考圖（選填）"}
                {initImageB64 || (mode === "video" && endImageB64) ? " · 已上傳" : ""}
              </span>
              {showRefImg ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
            </button>
            {showRefImg && (
              <div className={`media-ref-grid ${mode === "video" ? "two" : "one"}`}>
                <input
                  ref={initInputRef}
                  type="file"
                  accept="image/*"
                  style={{ display: "none" }}
                  onChange={(e) => handlePickImage(e, "init")}
                />
                <div className="media-ref-slot">
                  <div className="media-ref-label">{mode === "image" ? "參考圖" : "首幀"}</div>
                  {initImageB64 ? (
                    <div className="media-ref-preview">
                      <img src={initImageB64} alt="參考圖預覽" />
                      <button
                        type="button"
                        className="media-ref-clear"
                        title="清除圖片"
                        onClick={() => {
                          setInitImageB64("");
                          setInitImageName("");
                        }}
                      >
                        <X size={12} />
                      </button>
                      <span className="media-ref-name">{initImageName || "init"}</span>
                    </div>
                  ) : (
                    <button
                      type="button"
                      className="media-ref-drop"
                      onClick={() => initInputRef.current?.click()}
                    >
                      <Upload size={16} />
                      <span>點選上傳圖片</span>
                    </button>
                  )}
                </div>

                {mode === "video" && (
                  <>
                    <input
                      ref={endInputRef}
                      type="file"
                      accept="image/*"
                      style={{ display: "none" }}
                      onChange={(e) => handlePickImage(e, "end")}
                    />
                    <div className="media-ref-slot">
                      <div className="media-ref-label">尾幀（選填）</div>
                      {endImageB64 ? (
                        <div className="media-ref-preview">
                          <img src={endImageB64} alt="尾幀預覽" />
                          <button
                            type="button"
                            className="media-ref-clear"
                            title="清除圖片"
                            onClick={() => {
                              setEndImageB64("");
                              setEndImageName("");
                            }}
                          >
                            <X size={12} />
                          </button>
                          <span className="media-ref-name">{endImageName || "end"}</span>
                        </div>
                      ) : (
                        <button
                          type="button"
                          className="media-ref-drop"
                          onClick={() => endInputRef.current?.click()}
                        >
                          <Upload size={16} />
                          <span>點選上傳尾幀</span>
                        </button>
                      )}
                    </div>
                  </>
                )}
              </div>
            )}
          </div>

          {/* Primary Action & Job Progress */}
          {job?.running ? (
            <div className="media-job-box">
              <div className="media-progress-head">
                <span className="media-job-title">
                  <Loader2 size={14} className="media-spin" />
                  <span>{job.status_text || (job.kind === "video" ? "正在生成影片..." : "正在生成圖片...")}</span>
                </span>
                <span className="media-job-meta">
                  {Math.round(job.progress_pct || 0)}% · {formatElapsed(job.started_at)}
                </span>
              </div>
              <div className="media-progress-track">
                <div
                  className="media-progress-fill"
                  style={{ width: `${Math.min(100, Math.max(2, job.progress_pct || 0))}%` }}
                />
              </div>
              <div className="media-job-actions">
                <button
                  type="button"
                  className="pill-btn media-stop-btn"
                  disabled={Boolean(busyMap.cancel)}
                  onClick={handleCancel}
                >
                  <Square size={13} />
                  <span>{busyMap.cancel ? "停止中..." : "停止生成"}</span>
                </button>
                <button
                  type="button"
                  className="pill-btn"
                  onClick={() => setShowLogs((v) => !v)}
                >
                  <span>{showLogs ? "隱藏日誌" : "展開即時日誌"}</span>
                  {showLogs ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
                </button>
              </div>
            </div>
          ) : (
            <button
              type="button"
              className="pill-btn primary media-generate-btn"
              disabled={Boolean(busyMap.generate || offline)}
              onClick={handleGenerate}
            >
              {busyMap.generate ? (
                <Loader2 size={16} className="media-spin" />
              ) : (
                <Sparkles size={16} />
              )}
              <span>{mode === "image" ? "✨ 生成圖片" : "🎬 生成影片"}</span>
            </button>
          )}

          {/* Expandable live engine logs */}
          {job && (job.logs?.length > 0 || showLogs) && (
            <div className="media-collapse-box">
              <button
                type="button"
                className="media-collapse-head"
                onClick={() => setShowLogs((v) => !v)}
              >
                <span>📜 即時引擎日誌（{job.logs?.length || 0} 行）</span>
                {showLogs ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
              </button>
              {showLogs && (
                <pre className="media-log-pre">
                  {job.logs?.length ? job.logs.join("\n") : "（尚無引擎日誌）"}
                  <div ref={logsEndRef} />
                </pre>
              )}
            </div>
          )}
        </section>

        {/* Right Gallery Column */}
        <section className="glass card media-gallery-panel">
          <div className="card-head" style={{ flexWrap: "wrap", gap: 10 }}>
            <div>
              <h2 className="card-title" style={{ fontSize: 15 }}>
                🖼️ 作品牆
              </h2>
              <p className="card-sub">
                {status?.gallery_dir ? `儲存於：${status.gallery_dir}` : "點擊圖片可放大檢視，影片可直接在線播放"}
              </p>
            </div>
            <div className="media-filter-row">
              {(
                [
                  ["all", `全部 (${gallery.length})`],
                  ["image", `圖片 (${imageCount})`],
                  ["video", `影片 (${videoCount})`],
                ] as const
              ).map(([id, label]) => (
                <button
                  key={id}
                  type="button"
                  className={`pill-btn ${galleryFilter === id ? "primary" : ""}`}
                  style={{ padding: "5px 12px", fontSize: 11.5 }}
                  onClick={() => setGalleryFilter(id)}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>

          {filteredGallery.length === 0 ? (
            <div className="media-empty">
              <div className="media-empty-icon">
                {galleryFilter === "video" ? <Film size={30} /> : <ImageIcon size={30} />}
              </div>
              <div className="media-empty-title">
                {offline ? "尚未連線至 Sidecar (:18770)" : "作品牆目前是空的"}
              </div>
              <div className="media-empty-sub">
                {offline
                  ? "請確認 Studio 後端已啟動，連線後會自動載入模型與歷史作品。"
                  : "在左側填寫提示詞並點擊「生成圖片 / 影片」，完成後會自動出現在這裡。"}
              </div>
            </div>
          ) : (
            <div className="media-gallery-grid">
              {filteredGallery.map((item) => {
                const fullUrl = resolveMediaUrl(item.url);
                const metaLine = [
                  item.model_name || item.model_id,
                  `${item.width}×${item.height}`,
                  item.kind === "video" ? `${item.duration_s}s @ ${item.fps}fps` : `${item.steps} steps`,
                  item.secs ? `${item.secs.toFixed(1)}s` : "",
                ]
                  .filter(Boolean)
                  .join(" · ");
                return (
                  <article key={item.id} className="media-card">
                    <div className="media-card-media">
                      {item.kind === "video" ? (
                        <video src={fullUrl} controls loop playsInline preload="metadata" />
                      ) : (
                        <button
                          type="button"
                          className="media-card-img-btn"
                          title="點一下開啟大圖燈箱"
                          onClick={() => setLightboxUrl({ url: fullUrl, prompt: item.prompt, meta: metaLine })}
                        >
                          <img src={fullUrl} alt={item.prompt || item.filename} loading="lazy" />
                        </button>
                      )}
                      <span className={`media-kind-pill ${item.kind}`}>
                        {item.kind === "video" ? "VIDEO" : "IMAGE"}
                      </span>
                    </div>

                    <div className="media-card-body">
                      <p className="media-card-prompt" title={item.prompt}>
                        {item.prompt || "（無提示詞）"}
                      </p>
                      <div className="media-card-meta">
                        <span>{metaLine}</span>
                        {item.seed >= 0 && <span>Seed {item.seed}</span>}
                      </div>
                      <div className="media-card-actions">
                        <button
                          type="button"
                          className="pill-btn media-card-btn"
                          onClick={() => handleReuseParams(item)}
                        >
                          <RotateCcw size={12} />
                          <span>複用參數</span>
                        </button>
                        <button
                          type="button"
                          className="pill-btn media-card-btn"
                          onClick={() => handleCopyPrompt(item)}
                        >
                          {copiedId === item.id ? <Check size={12} /> : <Copy size={12} />}
                          <span>{copiedId === item.id ? "已複製" : "複製提示詞"}</span>
                        </button>
                        <button
                          type="button"
                          className="pill-btn media-card-btn danger"
                          disabled={Boolean(busyMap[`del:${item.id}`])}
                          onClick={() => handleDelete(item)}
                        >
                          <Trash2 size={12} />
                          <span>刪除</span>
                        </button>
                      </div>
                    </div>
                  </article>
                );
              })}
            </div>
          )}
        </section>
      </div>
      )}

      {/* Lightbox Modal */}
      {lightboxUrl && (
        <div className="modal-backdrop" onClick={() => setLightboxUrl(null)}>
          <div className="glass-strong media-lightbox" onClick={(e) => e.stopPropagation()}>
            <button
              type="button"
              className="media-lightbox-close"
              aria-label="關閉預覽"
              onClick={() => setLightboxUrl(null)}
            >
              <X size={18} />
            </button>
            <img src={lightboxUrl.url} alt={lightboxUrl.prompt || "預覽"} />
            {(lightboxUrl.prompt || lightboxUrl.meta) && (
              <div className="media-lightbox-caption">
                {lightboxUrl.meta && <div className="media-card-meta">{lightboxUrl.meta}</div>}
                {lightboxUrl.prompt && <div style={{ fontSize: 12.5 }}>{lightboxUrl.prompt}</div>}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
