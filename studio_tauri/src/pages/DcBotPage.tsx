import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  BookOpen,
  Bot,
  Brain,
  Check,
  ChevronDown,
  ChevronUp,
  Copy,
  Download,
  ExternalLink,
  Eye,
  EyeOff,
  Globe,
  Laptop,
  Play,
  RefreshCw,
  Save,
  ShieldAlert,
  Square,
  Terminal,
  Trash2,
  Wifi,
} from "lucide-react";
import { apiGet, apiPost } from "../api/sidecar";

interface DcBotPreset {
  id: string;
  name: string;
  base_url: string;
  key_placeholder: string;
  signup_url: string;
  models: string[];
}

interface DcBotLocalEngine {
  running: boolean;
  backend: string | null;
  api_base: string;
  model_id: string;
  port: number;
}

interface DcBotMcpServerStatus {
  running: boolean;
  url: string;
}

interface DcBotMcpTool {
  id: string;
  name?: string;
  label: string;
  desc: string;
  description?: string;
  risk: "safe" | "high";
}

interface DcBotConfig {
  mode: "external" | "local" | "dual_brain";
  provider_id: string;
  base_url: string;
  model: string;
  fallback_models: string[];
  local_base_url: string;
  local_model: string;
  allowed_guild_id: string;
  temperature: number;
  max_tokens: number;
  history_limit: number;
  strip_thinking_tags: boolean;
  system_prompt: string;
  mcp_enabled?: boolean;
  mcp_url?: string;
  mcp_allowed_tools?: string[];
  mcp_admin_user_ids?: string;
  has_discord_token: boolean;
  discord_token_masked: string;
  has_api_key: boolean;
  api_key_masked: string;
  provider_keys_saved: Record<string, boolean>;
}

interface DcBotStatusPayload {
  ok: boolean;
  running: boolean;
  pid: number | null;
  bot_tag: string;
  node_available: boolean;
  node_version: string;
  deps_installed: boolean;
  installing: boolean;
  active_local_engine: DcBotLocalEngine;
  dual_brain_running: boolean;
  dual_brain_url: string;
  mcp_server?: DcBotMcpServerStatus;
  mcp_tool_catalog?: DcBotMcpTool[];
  presets: DcBotPreset[];
  config: DcBotConfig;
  logs: string[];
}

interface TestApiResponse {
  ok: boolean;
  latency_ms?: number;
  status_code?: number;
  model?: string;
  reply?: string;
  preview?: string;
  message?: string;
  error?: string;
}

interface DcBotActionResponse {
  ok?: boolean;
  error?: string;
  message?: string;
  status?: DcBotStatusPayload;
}

export interface DcBotPageProps {
  isVisible: boolean;
  onStatusChange?: (online: boolean) => void;
}

interface FormState {
  mode: "external" | "local" | "dual_brain";
  provider_id: string;
  base_url: string;
  model: string;
  fallback_models_text: string;
  local_base_url: string;
  local_model: string;
  allowed_guild_id: string;
  temperature: number;
  max_tokens: number;
  history_limit: number;
  strip_thinking_tags: boolean;
  system_prompt: string;
  mcp_enabled: boolean;
  mcp_url: string;
  mcp_allowed_tools: string[];
  mcp_admin_user_ids: string;
}

const FALLBACK_MCP_CATALOG: DcBotMcpTool[] = [
  {
    id: "tool_web_search",
    label: "聯網搜尋",
    desc: "即時多軌搜尋新聞與網路資料 (Tavily/Bocha/DDGS)",
    risk: "safe",
  },
  {
    id: "tool_read_webpage",
    label: "讀取網頁正文",
    desc: "擷取指定網址的主要文章與文字內容",
    risk: "safe",
  },
  {
    id: "tool_get_stock",
    label: "股價與財報查詢",
    desc: "台股（如 2330.TW）與美股即時報價及財務指標",
    risk: "safe",
  },
  {
    id: "tool_system_telemetry",
    label: "主機效能監控",
    desc: "讀取 CPU/RAM、GPU 顯存溫度與作用中後端狀態",
    risk: "safe",
  },
  {
    id: "tool_symbolic_math",
    label: "符號數學計算",
    desc: "SymPy 方程式、代數化簡與微積分求解",
    risk: "safe",
  },
  {
    id: "tool_linear_programming",
    label: "線性規劃求解",
    desc: "目標函數與不等式約束之最小化運算",
    risk: "safe",
  },
  {
    id: "tool_list_models",
    label: "列出本機模型",
    desc: "檢視共用模型庫內的 GGUF 與 Strata 模型",
    risk: "safe",
  },
  {
    id: "tool_active_backend",
    label: "作用中推論後端",
    desc: "查詢目前啟用的本機推論引擎端點狀態",
    risk: "safe",
  },
  {
    id: "tool_read_file",
    label: "讀取本機檔案",
    desc: "依相對路徑讀取本機工作區檔案（需管理者 ID）",
    risk: "high",
  },
  {
    id: "tool_write_file",
    label: "寫入本機檔案",
    desc: "建立或覆寫本機工作區檔案（需管理者 ID）",
    risk: "high",
  },
  {
    id: "tool_execute_command",
    label: "執行系統指令",
    desc: "執行 PowerShell 指令，具備本機高權限（需管理者 ID）",
    risk: "high",
  },
];

const DEFAULT_SAFE_MCP_TOOLS: string[] = FALLBACK_MCP_CATALOG.filter(
  (t) => t.risk === "safe"
).map((t) => t.id);

const DEFAULT_HIGH_RISK_MCP_TOOL_IDS = new Set<string>(
  FALLBACK_MCP_CATALOG.filter((t) => t.risk === "high").map((t) => t.id)
);

const DEFAULT_FORM: FormState = {
  mode: "external",
  provider_id: "nvidia",
  base_url: "https://integrate.api.nvidia.com/v1",
  model: "",
  fallback_models_text: "",
  local_base_url: "",
  local_model: "",
  allowed_guild_id: "",
  temperature: 0.7,
  max_tokens: 1024,
  history_limit: 8,
  strip_thinking_tags: true,
  system_prompt: "",
  mcp_enabled: true,
  mcp_url: "",
  mcp_allowed_tools: DEFAULT_SAFE_MCP_TOOLS,
  mcp_admin_user_ids: "",
};

const FALLBACK_PRESETS: DcBotPreset[] = [
  {
    id: "nvidia",
    name: "NVIDIA NIM",
    base_url: "https://integrate.api.nvidia.com/v1",
    key_placeholder: "nvapi-...",
    signup_url: "https://build.nvidia.com",
    models: [],
  },
  {
    id: "opencode_zen",
    name: "OpenCode Zen",
    base_url: "https://opencode.ai/zen/v1",
    key_placeholder: "sk-...",
    signup_url: "https://opencode.ai",
    models: [],
  },
  {
    id: "gemini",
    name: "Google Gemini",
    base_url: "https://generativelanguage.googleapis.com/v1beta/openai",
    key_placeholder: "AIza...",
    signup_url: "https://aistudio.google.com/apikey",
    models: [],
  },
  {
    id: "groq",
    name: "Groq",
    base_url: "https://api.groq.com/openai/v1",
    key_placeholder: "gsk_...",
    signup_url: "https://console.groq.com/keys",
    models: [],
  },
  {
    id: "openrouter",
    name: "OpenRouter",
    base_url: "https://openrouter.ai/api/v1",
    key_placeholder: "sk-or-...",
    signup_url: "https://openrouter.ai/keys",
    models: [],
  },
  {
    id: "custom",
    name: "自訂",
    base_url: "",
    key_placeholder: "sk-...",
    signup_url: "",
    models: [],
  },
];

function configToForm(cfg: DcBotConfig): FormState {
  return {
    mode: cfg.mode === "local" || cfg.mode === "dual_brain" ? cfg.mode : "external",
    provider_id: cfg.provider_id || "nvidia",
    base_url: cfg.base_url || "",
    model: cfg.model || "",
    fallback_models_text: Array.isArray(cfg.fallback_models) ? cfg.fallback_models.join(", ") : "",
    local_base_url: cfg.local_base_url || "",
    local_model: cfg.local_model || "",
    allowed_guild_id: cfg.allowed_guild_id || "",
    temperature: typeof cfg.temperature === "number" ? cfg.temperature : 0.7,
    max_tokens: typeof cfg.max_tokens === "number" ? cfg.max_tokens : 1024,
    history_limit: typeof cfg.history_limit === "number" ? cfg.history_limit : 8,
    strip_thinking_tags: cfg.strip_thinking_tags !== false,
    system_prompt: cfg.system_prompt || "",
    mcp_enabled: cfg.mcp_enabled !== false,
    mcp_url: cfg.mcp_url || "",
    mcp_allowed_tools: Array.isArray(cfg.mcp_allowed_tools)
      ? cfg.mcp_allowed_tools
      : [...DEFAULT_SAFE_MCP_TOOLS],
    mcp_admin_user_ids: cfg.mcp_admin_user_ids || "",
  };
}

function getLogLineColor(line: string): string {
  const upper = line.toUpperCase();
  if (upper.includes("[ERROR]") || upper.includes("ERROR") || upper.includes("FAIL") || line.includes("❌")) {
    return "#fca5a5";
  }
  if (upper.includes("[WARN]") || upper.includes("WARN") || upper.includes("429") || line.includes("⚠")) {
    return "#fcd34d";
  }
  if (
    upper.includes("READY") ||
    upper.includes("ONLINE") ||
    upper.includes("LOGGED IN") ||
    upper.includes("STARTED") ||
    line.includes("✅")
  ) {
    return "#86efac";
  }
  return "#e2e8f0";
}

function clamp(val: number, min: number, max: number, fallback: number): number {
  if (!Number.isFinite(val)) return fallback;
  return Math.min(max, Math.max(min, val));
}

export const DcBotPage: React.FC<DcBotPageProps> = ({ isVisible, onStatusChange }) => {
  const [status, setStatus] = useState<DcBotStatusPayload | null>(null);
  const [form, setForm] = useState<FormState>(DEFAULT_FORM);
  const [apiKeyInput, setApiKeyInput] = useState("");
  const [discordTokenInput, setDiscordTokenInput] = useState("");
  const [showApiKey, setShowApiKey] = useState(false);
  const [showDiscordToken, setShowDiscordToken] = useState(false);
  const [showLocalOverride, setShowLocalOverride] = useState(false);
  const [showHighRiskTools, setShowHighRiskTools] = useState(false);
  const [showMcpUrlOverride, setShowMcpUrlOverride] = useState(false);
  const [showGuide, setShowGuide] = useState(false);
  const [isDirty, setIsDirty] = useState(false);
  const [busyMap, setBusyMap] = useState<Record<string, boolean>>({});
  const [toast, setToast] = useState<{ text: string; kind: "info" | "ok" | "error" } | null>(null);
  const [testResult, setTestResult] = useState<{ ok: boolean; text: string } | null>(null);
  const [copiedLogs, setCopiedLogs] = useState(false);

  // Refs protect form state against background polling overwrites & double clicks
  const formInitRef = useRef(false);
  const dirtyRef = useRef(false);
  const inFlightRef = useRef(false);
  const busyKeysRef = useRef<Set<string>>(new Set());
  const isVisibleRef = useRef(isVisible);
  const onStatusChangeRef = useRef(onStatusChange);
  const toastTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const copyTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const terminalRef = useRef<HTMLDivElement | null>(null);
  const prevLogLenRef = useRef(0);
  const stickToBottomRef = useRef(true);

  onStatusChangeRef.current = onStatusChange;

  const markDirty = useCallback((next: boolean) => {
    dirtyRef.current = next;
    setIsDirty(next);
  }, []);

  const updateForm = useCallback(
    (patch: Partial<FormState>) => {
      setForm((prev) => ({ ...prev, ...patch }));
      markDirty(true);
    },
    [markDirty]
  );

  const notify = useCallback((text: string, kind: "info" | "ok" | "error" = "info") => {
    setToast({ text, kind });
    if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
    toastTimerRef.current = setTimeout(() => {
      setToast(null);
      toastTimerRef.current = null;
    }, 3600);
  }, []);

  useEffect(() => {
    return () => {
      if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
      if (copyTimerRef.current) clearTimeout(copyTimerRef.current);
    };
  }, []);

  const applyStatus = useCallback(
    (res: DcBotStatusPayload, forceHydrate = false) => {
      setStatus(res);
      onStatusChangeRef.current?.(Boolean(res.running));
      if (res.config && (forceHydrate || !formInitRef.current)) {
        if (!dirtyRef.current || forceHydrate) {
          setForm(configToForm(res.config));
          if (res.config.local_base_url || res.config.local_model) {
            setShowLocalOverride(true);
          }
          if (res.config.mcp_url) {
            setShowMcpUrlOverride(true);
          }
          const catalog =
            res.mcp_tool_catalog && res.mcp_tool_catalog.length > 0
              ? res.mcp_tool_catalog
              : FALLBACK_MCP_CATALOG;
          const highIds = new Set(
            catalog.filter((t) => t.risk === "high").map((t) => t.id)
          );
          const allowed = Array.isArray(res.config.mcp_allowed_tools)
            ? res.config.mcp_allowed_tools
            : [];
          if (
            res.config.mcp_admin_user_ids ||
            allowed.some((id) => highIds.has(id) || DEFAULT_HIGH_RISK_MCP_TOOL_IDS.has(id))
          ) {
            setShowHighRiskTools(true);
          }
          formInitRef.current = true;
          if (forceHydrate) markDirty(false);
        }
      }
    },
    [markDirty]
  );

  const refresh = useCallback(
    async (signal?: AbortSignal) => {
      if (inFlightRef.current) return;
      inFlightRef.current = true;
      try {
        const res = await apiGet<DcBotStatusPayload>("/api/dc_bot/status", 0, 5000, signal);
        if (res && !signal?.aborted) {
          applyStatus(res, false);
        }
      } finally {
        inFlightRef.current = false;
      }
    },
    [applyStatus]
  );

  useEffect(() => {
    isVisibleRef.current = isVisible;
    if (isVisible) {
      void refresh();
    }
  }, [isVisible, refresh]);

  useEffect(() => {
    let active = true;
    let timer: ReturnType<typeof setTimeout> | null = null;
    let ctrl: AbortController | null = null;

    const loop = async () => {
      if (!active) return;
      ctrl = new AbortController();
      await refresh(ctrl.signal);
      if (active) {
        const delayMs = isVisibleRef.current ? 2500 : 12000;
        timer = setTimeout(loop, delayMs);
      }
    };

    void loop();
    return () => {
      active = false;
      if (timer) clearTimeout(timer);
      ctrl?.abort();
    };
  }, [refresh]);

  const logs = status?.logs || [];

  useEffect(() => {
    const el = terminalRef.current;
    if (!el) return;
    if (logs.length !== prevLogLenRef.current) {
      prevLogLenRef.current = logs.length;
      if (stickToBottomRef.current) {
        el.scrollTop = el.scrollHeight;
      }
    }
  }, [logs.length]);

  const withBusy = useCallback(async <T,>(key: string, fn: () => Promise<T>): Promise<T | undefined> => {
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
  }, []);

  const buildConfigPayload = useCallback(() => {
    const fallbackModels = form.fallback_models_text
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean);

    const payload: Record<string, unknown> = {
      mode: form.mode,
      provider_id: form.provider_id,
      base_url: form.base_url.trim(),
      model: form.model.trim(),
      fallback_models: fallbackModels,
      local_base_url: form.local_base_url.trim(),
      local_model: form.local_model.trim(),
      allowed_guild_id: form.allowed_guild_id.trim(),
      temperature: clamp(form.temperature, 0, 2, 0.7),
      max_tokens: Math.round(clamp(form.max_tokens, 128, 8192, 1024)),
      history_limit: Math.round(clamp(form.history_limit, 0, 20, 8)),
      strip_thinking_tags: form.strip_thinking_tags,
      system_prompt: form.system_prompt,
      mcp_enabled: form.mcp_enabled,
      mcp_url: form.mcp_url.trim(),
      mcp_allowed_tools: form.mcp_allowed_tools,
      mcp_admin_user_ids: form.mcp_admin_user_ids.trim(),
    };

    if (discordTokenInput.trim()) {
      payload.discord_token = discordTokenInput.trim();
    }
    if (apiKeyInput.trim()) {
      payload.api_key = apiKeyInput.trim();
    }
    return payload;
  }, [form, discordTokenInput, apiKeyInput]);

  const saveConfigInternal = useCallback(async (): Promise<boolean> => {
    const payload = buildConfigPayload();
    const res = await apiPost<DcBotActionResponse>("/api/dc_bot/config", payload, 15000);
    if (res?.ok) {
      setDiscordTokenInput("");
      setApiKeyInput("");
      if (res.status) {
        applyStatus(res.status, true);
      } else {
        markDirty(false);
        await refresh();
      }
      return true;
    }
    notify(`儲存設定失敗：${res?.error || "後端 Sidecar (:18770) 無回應"}`, "error");
    return false;
  }, [buildConfigPayload, applyStatus, markDirty, refresh, notify]);

  const handleSave = () =>
    withBusy("save", async () => {
      const ok = await saveConfigInternal();
      if (ok) notify("已儲存 DC Bot 全部設定", "ok");
    });

  const handleClearSecret = (target: "discord_token" | "api_key") =>
    withBusy(`clear:${target}`, async () => {
      const body =
        target === "discord_token"
          ? { clear_discord_token: true }
          : { clear_api_key: true, provider_id: form.provider_id };
      const res = await apiPost<DcBotActionResponse>("/api/dc_bot/config", body, 15000);
      if (res?.ok) {
        if (target === "discord_token") setDiscordTokenInput("");
        else setApiKeyInput("");
        if (res.status) {
          applyStatus(res.status, false);
        } else {
          await refresh();
        }
        notify(target === "discord_token" ? "已清空 Discord Bot Token" : "已清空目前供應商 API Key", "ok");
      } else {
        notify(`清空失敗：${res?.error || "後端無回應"}`, "error");
      }
    });

  const handleToggle = () =>
    withBusy("toggle", async () => {
      const isRunning = Boolean(status?.running);
      if (!isRunning && dirtyRef.current) {
        notify("偵測到未儲存變更，自動儲存後啟動…", "info");
        const saved = await saveConfigInternal();
        if (!saved) return;
      }
      const action = isRunning ? "stop" : "start";
      const res = await apiPost<DcBotActionResponse>("/api/dc_bot/toggle", { action }, 30000);
      if (res?.status) {
        applyStatus(res.status, false);
      } else {
        await refresh();
      }
      if (res?.ok) {
        notify(action === "start" ? "DC Bot 已送出啟動指令" : "DC Bot 已停止", "ok");
      } else {
        notify(`${action === "start" ? "啟動" : "停止"}失敗：${res?.error || "後端無回應"}`, "error");
      }
    });

  const handleInstallDeps = () =>
    withBusy("install", async () => {
      notify("正在安裝 discord.js 依賴，請稍候…", "info");
      const res = await apiPost<DcBotActionResponse>("/api/dc_bot/install", {}, 120000);
      if (res?.status) {
        applyStatus(res.status, false);
      } else {
        await refresh();
      }
      if (res?.ok) {
        notify("discord.js 依賴安裝完成！", "ok");
      } else {
        notify(`依賴安裝失敗：${res?.error || "請查看右側即時日誌"}`, "error");
      }
    });

  const handleTestApi = () =>
    withBusy("test", async () => {
      setTestResult({ ok: true, text: "正在測試模型連線…" });
      const body: Record<string, unknown> = {
        mode: form.mode,
        provider_id: form.provider_id,
        base_url: form.base_url.trim(),
        model: form.model.trim(),
        local_base_url: form.local_base_url.trim(),
        local_model: form.local_model.trim(),
      };
      if (apiKeyInput.trim()) {
        body.api_key = apiKeyInput.trim();
      }
      const res = await apiPost<TestApiResponse>("/api/dc_bot/test_api", body, 30000);
      if (!res) {
        setTestResult({ ok: false, text: "連線測試逾時或 Sidecar (:18770) 無回應" });
        return;
      }
      if (res.ok) {
        const latencyPart = typeof res.latency_ms === "number" ? ` · ${res.latency_ms}ms` : "";
        const snippet = (res.reply || res.preview || res.message || "連線成功").replace(/\s+/g, " ").trim();
        const shortSnippet = snippet.length > 90 ? `${snippet.slice(0, 90)}…` : snippet;
        setTestResult({
          ok: true,
          text: `HTTP OK${latencyPart} · ${shortSnippet}`,
        });
      } else {
        setTestResult({
          ok: false,
          text: res.error || res.message || "連線失敗，請檢查端點、模型 ID 與 API Key",
        });
      }
    });

  const handleClearLogs = () =>
    withBusy("clear_logs", async () => {
      const res = await apiPost<DcBotActionResponse>("/api/dc_bot/clear_logs", {}, 10000);
      if (res?.status) {
        applyStatus(res.status, false);
      } else if (res?.ok) {
        setStatus((prev) => (prev ? { ...prev, logs: [] } : prev));
      } else {
        notify(`清空日誌失敗：${res?.error || "後端無回應"}`, "error");
        return;
      }
      prevLogLenRef.current = 0;
      notify("已清空即時日誌", "ok");
    });

  const handleCopyLogs = async () => {
    const text = logs.join("\n");
    if (!text) {
      notify("目前沒有日誌可複製", "info");
      return;
    }
    try {
      await navigator.clipboard.writeText(text);
      setCopiedLogs(true);
      if (copyTimerRef.current) clearTimeout(copyTimerRef.current);
      copyTimerRef.current = setTimeout(() => setCopiedLogs(false), 1800);
    } catch {
      notify("複製失敗，請手動選取複製", "error");
    }
  };

  const openExternalUrl = async (url: string) => {
    if (!url) return;
    const res = await apiPost<{ ok?: boolean }>("/api/run/open_url", { url }, 8000);
    if (!res?.ok) {
      window.open(url, "_blank", "noopener,noreferrer");
    }
  };

  const selectPreset = (preset: DcBotPreset) => {
    setForm((prev) => ({
      ...prev,
      provider_id: preset.id,
      base_url: preset.id === "custom" ? prev.base_url : preset.base_url,
      model: preset.models.length > 0 ? preset.models[0] : prev.model,
    }));
    setApiKeyInput("");
    setTestResult(null);
    markDirty(true);
  };

  const presets = status?.presets && status.presets.length > 0 ? status.presets : FALLBACK_PRESETS;
  const activePreset = presets.find((p) => p.id === form.provider_id) || presets[0];
  const rawMcpCatalog =
    status?.mcp_tool_catalog && status.mcp_tool_catalog.length > 0
      ? status.mcp_tool_catalog
      : FALLBACK_MCP_CATALOG;
  const mcpCatalog: DcBotMcpTool[] = rawMcpCatalog
    .map((t) => ({
      ...t,
      id: (t.id || t.name || "").trim(),
      desc: (t.desc || t.description || "").trim(),
    }))
    .filter((t) => Boolean(t.id));
  const safeMcpTools = mcpCatalog.filter((t) => t.risk === "safe");
  const highRiskMcpTools = mcpCatalog.filter((t) => t.risk === "high");
  const mcpAllowedSet = new Set(form.mcp_allowed_tools.filter((x) => typeof x === "string" && x.trim().length > 0));
  const safeSelectedCount = safeMcpTools.filter((t) => mcpAllowedSet.has(t.id)).length;
  const highSelectedCount = highRiskMcpTools.filter((t) => mcpAllowedSet.has(t.id)).length;
  const mcpServerRunning = Boolean(status?.mcp_server?.running);
  const mcpServerUrl = status?.mcp_server?.url || "";

  const toggleMcpTool = (toolId: string) => {
    const cleanId = (toolId || "").trim();
    if (!cleanId) return;
    setForm((prev) => {
      const next = new Set(prev.mcp_allowed_tools.filter((x) => typeof x === "string" && x.trim().length > 0));
      if (next.has(cleanId)) next.delete(cleanId);
      else next.add(cleanId);
      return { ...prev, mcp_allowed_tools: Array.from(next) };
    });
    markDirty(true);
  };

  const setAllSafeMcpTools = (enabled: boolean) => {
    const safeIds = new Set(safeMcpTools.map((t) => t.id));
    setForm((prev) => {
      const kept = prev.mcp_allowed_tools.filter((id) => !safeIds.has(id));
      const next = enabled
        ? [...kept, ...safeMcpTools.map((t) => t.id)]
        : kept;
      return { ...prev, mcp_allowed_tools: next };
    });
    markDirty(true);
  };

  const cfg = status?.config;
  const localEng = status?.active_local_engine;
  const isRunning = Boolean(status?.running);
  const nodeAvail = status?.node_available ?? false;
  const depsInstalled = status?.deps_installed ?? false;
  const isInstalling = Boolean(status?.installing || busyMap.install);
  const hasKeyForActive = Boolean(
    cfg?.provider_keys_saved?.[form.provider_id] ||
      (cfg?.provider_id === form.provider_id && cfg?.has_api_key)
  );
  const activeKeyMasked =
    cfg?.provider_id === form.provider_id && cfg?.api_key_masked ? cfg.api_key_masked : "已儲存";

  const onTerminalScroll = () => {
    const el = terminalRef.current;
    if (!el) return;
    stickToBottomRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 36;
  };

  const statusPillStyle = isRunning ? "dcbot-online-pill" : "";
  const startBlockedReason = !isRunning
    ? !nodeAvail
      ? "請先安裝 Node.js"
      : !depsInstalled
      ? "請先點擊「安裝 discord.js 依賴」"
      : undefined
    : undefined;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14, position: "relative" }}>
      {/* Toast Notification */}
      {toast && (
        <div
          className="glass"
          role="status"
          style={{
            position: "fixed",
            top: 74,
            right: 28,
            zIndex: 60,
            padding: "10px 16px",
            borderRadius: 14,
            fontSize: 12.5,
            fontWeight: 600,
            backdropFilter: "blur(16px)",
            WebkitBackdropFilter: "blur(16px)",
            color:
              toast.kind === "ok"
                ? "var(--ok)"
                : toast.kind === "error"
                ? "var(--danger)"
                : "var(--fg)",
            borderColor:
              toast.kind === "ok"
                ? "var(--ok)"
                : toast.kind === "error"
                ? "var(--danger)"
                : "var(--glass-border)",
          }}
        >
          {toast.text}
        </div>
      )}

      {/* Top Master Control Card */}
      <section className="glass card" style={{ padding: "16px 20px", gap: 12 }}>
        <div className="card-head" style={{ flexWrap: "wrap", gap: 12 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 12, minWidth: 0 }}>
            <div
              style={{
                width: 42,
                height: 42,
                borderRadius: 14,
                background: "var(--accent-grad)",
                color: "#ffffff",
                display: "flex",
                alignItems: "center",
                justifyContent: "center",
                boxShadow: "0 8px 18px rgba(99, 102, 241, 0.30)",
                flexShrink: 0,
              }}
            >
              <Bot size={22} />
            </div>
            <div style={{ minWidth: 0 }}>
              <h2 className="card-title" style={{ fontSize: 16 }}>
                DC Bot · Discord AI 機器人中樞
              </h2>
              <p className="card-sub">
                直連外部免費 API、本機推論引擎或 Nova 雙腦路由，常駐背景回應 Discord 頻道訊息
              </p>
            </div>
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
            <button
              className="pill-btn"
              title="重新整理狀態"
              onClick={() => void refresh()}
            >
              <RefreshCw size={13} /> 重新偵測
            </button>

            {!depsInstalled && status !== null && (
              <button
                className="pill-btn"
                disabled={isInstalling || !nodeAvail}
                style={{ borderColor: "var(--warn)", color: "var(--warn)" }}
                onClick={() => void handleInstallDeps()}
              >
                <Download size={13} />
                {isInstalling ? "安裝中…" : "安裝 discord.js 依賴"}
              </button>
            )}

            <button
              className={`pill-btn ${isRunning ? "" : "primary"}`}
              disabled={Boolean(busyMap.toggle) || Boolean(startBlockedReason)}
              title={startBlockedReason}
              style={
                isRunning
                  ? { borderColor: "var(--danger)", color: "var(--danger)" }
                  : undefined
              }
              onClick={() => void handleToggle()}
            >
              {isRunning ? <Square size={13} /> : <Play size={13} />}
              {busyMap.toggle
                ? isRunning
                  ? "停止中…"
                  : "啟動中…"
                : isRunning
                ? "停止 DC Bot"
                : isDirty
                ? "儲存並啟動"
                : "啟動 DC Bot"}
            </button>
          </div>
        </div>

        {/* Status Pills Strip */}
        <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
          <span
            className={`status-badge ${statusPillStyle}`}
            style={{ display: "inline-flex", alignItems: "center", gap: 6 }}
          >
            <span
              style={{
                width: 7,
                height: 7,
                borderRadius: "50%",
                background: isRunning ? "var(--ok)" : "var(--fg-muted)",
                boxShadow: isRunning ? "0 0 8px var(--ok)" : "none",
              }}
            />
            {isRunning
              ? `ONLINE${status?.bot_tag ? ` · ${status.bot_tag}` : ""}${
                  status?.pid ? ` · PID ${status.pid}` : ""
                }`
              : "OFFLINE"}
          </span>

          <span
            className={`status-badge ${
              status === null ? "" : nodeAvail ? "dcbot-online-pill" : "dcbot-danger-pill"
            }`}
          >
            {status === null
              ? "Node 偵測中…"
              : nodeAvail
              ? `Node ${status.node_version || "可用"}`
              : "未偵測到 Node.js"}
          </span>

          <span
            className={`status-badge ${
              status === null
                ? ""
                : depsInstalled
                ? "dcbot-online-pill"
                : "dcbot-warn-pill"
            }`}
          >
            {status === null
              ? "依賴檢查中…"
              : depsInstalled
              ? "discord.js 已安裝"
              : isInstalling
              ? "discord.js 安裝中…"
              : "尚未安裝 discord.js 依賴"}
          </span>

          {isDirty && (
            <span className="status-badge dcbot-warn-pill">● 有未儲存變更</span>
          )}
        </div>
      </section>

      {/* Main Two-Column Body (62% Left / 38% Right) */}
      <div className="dcbot-grid">
        {/* Left Column: Config Cards */}
        <div style={{ display: "flex", flexDirection: "column", gap: 14, minWidth: 0 }}>
          {/* Left Card 1: Model Source */}
          <section className="glass card" style={{ padding: "18px 20px", gap: 14 }}>
            <div className="card-head">
              <div>
                <h3 className="card-title">模型來源</h3>
                <p className="card-sub">選擇 DC Bot 推理使用的後端，支援外部 API、本機引擎或雙腦路由</p>
              </div>
              <span className="status-badge">
                {form.mode === "external"
                  ? "🌐 外部 API"
                  : form.mode === "local"
                  ? "💻 本機引擎"
                  : "🧠 雙腦路由"}
              </span>
            </div>

            {/* 3-Way Segmented Control */}
            <div className="dcbot-seg" role="tablist" aria-label="模型來源">
              {(
                [
                  { id: "external", label: "外部免費 API", icon: <Globe size={14} /> },
                  { id: "local", label: "本機執行中引擎", icon: <Laptop size={14} /> },
                  { id: "dual_brain", label: "Nova 雙腦路由", icon: <Brain size={14} /> },
                ] as const
              ).map((item) => (
                <button
                  key={item.id}
                  type="button"
                  role="tab"
                  aria-selected={form.mode === item.id}
                  className={`dcbot-seg-btn ${form.mode === item.id ? "active" : ""}`}
                  onClick={() => {
                    updateForm({ mode: item.id });
                    setTestResult(null);
                  }}
                >
                  {item.icon}
                  <span>{item.label}</span>
                </button>
              ))}
            </div>

            {/* External API Panel */}
            {form.mode === "external" && (
              <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
                <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                  {presets.map((p) => {
                    const hasSaved = Boolean(
                      cfg?.provider_keys_saved?.[p.id] ||
                        (cfg?.provider_id === p.id && cfg?.has_api_key)
                    );
                    const active = form.provider_id === p.id;
                    return (
                      <button
                        key={p.id}
                        type="button"
                        className={`pill-btn ${active ? "primary" : ""}`}
                        style={{ padding: "5px 11px", fontSize: 11.5 }}
                        onClick={() => selectPreset(p)}
                      >
                        {hasSaved && <span className="dcbot-key-dot" title="已儲存 API Key" />}
                        {p.name}
                      </button>
                    );
                  })}
                </div>

                <div className="dcbot-two-col">
                  <label style={{ display: "flex", flexDirection: "column", gap: 5, fontSize: 12 }}>
                    <span style={{ color: "var(--fg-muted)", fontWeight: 600 }}>Base URL</span>
                    <input
                      className="field-input"
                      placeholder="https://.../v1"
                      value={form.base_url}
                      onChange={(e) => updateForm({ base_url: e.target.value })}
                    />
                  </label>

                  <label style={{ display: "flex", flexDirection: "column", gap: 5, fontSize: 12 }}>
                    <span style={{ color: "var(--fg-muted)", fontWeight: 600 }}>API Key</span>
                    <div className="dcbot-input-wrap">
                      <input
                        className="field-input"
                        type={showApiKey ? "text" : "password"}
                        autoComplete="off"
                        placeholder={
                          hasKeyForActive
                            ? "已儲存（留空維持不變，或輸入新 Key 覆寫）"
                            : activePreset?.key_placeholder || "貼上 API Key"
                        }
                        value={apiKeyInput}
                        onChange={(e) => {
                          setApiKeyInput(e.target.value);
                          markDirty(true);
                        }}
                      />
                      <button
                        type="button"
                        className="dcbot-eye-btn"
                        aria-label={showApiKey ? "隱藏 API Key" : "顯示 API Key"}
                        onClick={() => setShowApiKey((v) => !v)}
                      >
                        {showApiKey ? <EyeOff size={14} /> : <Eye size={14} />}
                      </button>
                    </div>
                  </label>
                </div>

                {/* Key status row */}
                <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                  {hasKeyForActive ? (
                    <>
                      <span className="status-badge dcbot-online-pill">
                        ✅ 已儲存 ({activeKeyMasked})
                      </span>
                      <button
                        type="button"
                        className="pill-btn"
                        style={{ padding: "4px 10px", fontSize: 11 }}
                        disabled={Boolean(busyMap["clear:api_key"])}
                        onClick={() => void handleClearSecret("api_key")}
                      >
                        <Trash2 size={11} /> 清空 Key
                      </button>
                    </>
                  ) : (
                    <span className="status-badge dcbot-warn-pill">
                      {activePreset?.name || form.provider_id} 尚未儲存 API Key
                    </span>
                  )}

                  {activePreset?.signup_url && (
                    <button
                      type="button"
                      className="pill-btn"
                      style={{ padding: "4px 10px", fontSize: 11, marginLeft: "auto" }}
                      onClick={() => void openExternalUrl(activePreset.signup_url)}
                    >
                      <ExternalLink size={11} /> 取得免費 Key
                    </button>
                  )}
                </div>

                {/* Model dropdown + manual input */}
                <div className="dcbot-two-col">
                  <label style={{ display: "flex", flexDirection: "column", gap: 5, fontSize: 12 }}>
                    <span style={{ color: "var(--fg-muted)", fontWeight: 600 }}>主力模型（預設清單）</span>
                    <select
                      className="field-select"
                      value={(activePreset?.models || []).includes(form.model) ? form.model : "__custom__"}
                      onChange={(e) => {
                        if (e.target.value !== "__custom__") {
                          updateForm({ model: e.target.value });
                        }
                      }}
                    >
                      {(activePreset?.models || []).map((m) => (
                        <option key={m} value={m}>
                          {m}
                        </option>
                      ))}
                      <option value="__custom__">（手動輸入右側模型 ID）</option>
                    </select>
                  </label>

                  <label style={{ display: "flex", flexDirection: "column", gap: 5, fontSize: 12 }}>
                    <span style={{ color: "var(--fg-muted)", fontWeight: 600 }}>主力模型 ID（可自由輸入）</span>
                    <input
                      className="field-input"
                      placeholder="例如 meta/llama-3.3-70b-instruct"
                      value={form.model}
                      onChange={(e) => updateForm({ model: e.target.value })}
                    />
                  </label>
                </div>

                <label style={{ display: "flex", flexDirection: "column", gap: 5, fontSize: 12 }}>
                  <span style={{ color: "var(--fg-muted)", fontWeight: 600 }}>
                    備援模型 Fallback（逗號分隔，主力失敗或 429 限流時自動切換）
                  </span>
                  <input
                    className="field-input"
                    placeholder="model-b, model-c"
                    value={form.fallback_models_text}
                    onChange={(e) => updateForm({ fallback_models_text: e.target.value })}
                  />
                </label>
              </div>
            )}

            {/* Local Engine Panel */}
            {form.mode === "local" && (
              <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                <div
                  className="dcbot-subtle-box"
                  style={{
                    borderColor: localEng?.running ? "var(--ok)" : "var(--warn)",
                    display: "flex",
                    flexDirection: "column",
                    gap: 6,
                  }}
                >
                  <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
                    <strong style={{ fontSize: 13, color: localEng?.running ? "var(--ok)" : "var(--warn)" }}>
                      {localEng?.running
                        ? `✅ 已偵測到 ${localEng.backend || "本機引擎"} 執行中，將自動直連免填 Key`
                        : "⚠️ 尚未偵測到執行中的本機推論引擎"}
                    </strong>
                    <span className={`status-badge ${localEng?.running ? "dcbot-online-pill" : "dcbot-warn-pill"}`}>
                      {localEng?.running ? `PORT ${localEng.port}` : "OFFLINE"}
                    </span>
                  </div>
                  {localEng?.running ? (
                    <div style={{ fontSize: 12, color: "var(--fg-muted)", lineHeight: 1.6 }}>
                      端點：<code>{localEng.api_base || "-"}</code>
                      <br />
                      作用模型：<code>{localEng.model_id || "auto"}</code>
                    </div>
                  ) : (
                    <div style={{ fontSize: 12, color: "var(--fg-muted)", lineHeight: 1.55 }}>
                      請先到左側「推論執行」分頁啟動 llama / strata / magnitude / basalt 任一引擎，或展開下方欄位手動指定 OpenAI 相容本機端點。
                    </div>
                  )}
                </div>

                <button
                  type="button"
                  className="pill-btn"
                  style={{ alignSelf: "flex-start", fontSize: 11.5 }}
                  onClick={() => setShowLocalOverride((v) => !v)}
                >
                  {showLocalOverride ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
                  自訂本機端點覆寫（選填）
                </button>

                {showLocalOverride && (
                  <div className="dcbot-two-col">
                    <label style={{ display: "flex", flexDirection: "column", gap: 5, fontSize: 12 }}>
                      <span style={{ color: "var(--fg-muted)", fontWeight: 600 }}>local_base_url</span>
                      <input
                        className="field-input"
                        placeholder="留空自動偵測，例如 http://127.0.0.1:8080/v1"
                        value={form.local_base_url}
                        onChange={(e) => updateForm({ local_base_url: e.target.value })}
                      />
                    </label>
                    <label style={{ display: "flex", flexDirection: "column", gap: 5, fontSize: 12 }}>
                      <span style={{ color: "var(--fg-muted)", fontWeight: 600 }}>local_model</span>
                      <input
                        className="field-input"
                        placeholder="留空自動讀取載入模型"
                        value={form.local_model}
                        onChange={(e) => updateForm({ local_model: e.target.value })}
                      />
                    </label>
                  </div>
                )}
              </div>
            )}

            {/* Dual Brain Panel */}
            {form.mode === "dual_brain" && (
              <div
                className="dcbot-subtle-box"
                style={{
                  borderColor: status?.dual_brain_running ? "var(--ok)" : "var(--glass-border)",
                  display: "flex",
                  flexDirection: "column",
                  gap: 8,
                }}
              >
                <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
                  <strong style={{ fontSize: 13 }}>
                    Nova 雙腦路由端點：<code>{status?.dual_brain_url || "http://127.0.0.1:18780/v1"}</code>
                  </strong>
                  <span
                    className={`status-badge ${
                      status?.dual_brain_running ? "dcbot-online-pill" : "dcbot-warn-pill"
                    }`}
                  >
                    {status?.dual_brain_running ? "ONLINE" : "OFFLINE"}
                  </span>
                </div>
                <div style={{ fontSize: 12, color: "var(--fg-muted)", lineHeight: 1.6 }}>
                  日常對話優先走外部免費 API 省顯卡資源；當偵測到拒答或 API 限流時，自動無縫切換至本機無審查模型繼續回答。
                  {!status?.dual_brain_running && "（請確認 Nova 分頁中的雙腦路由已啟動）"}
                </div>
              </div>
            )}

            {/* Connection Test Bar */}
            <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap", paddingTop: 2 }}>
              <button
                type="button"
                className="pill-btn"
                disabled={Boolean(busyMap.test)}
                onClick={() => void handleTestApi()}
              >
                <Wifi size={13} />
                {busyMap.test ? "測試中…" : "測試模型連線"}
              </button>
              <span style={{ fontSize: 11.5, color: "var(--fg-muted)" }}>
                將優先使用目前畫面參數實測
              </span>
            </div>

            {testResult && (
              <div
                className="dcbot-subtle-box"
                style={{
                  fontSize: 12,
                  lineHeight: 1.5,
                  color: testResult.ok ? "var(--ok)" : "var(--danger)",
                  borderColor: testResult.ok ? "var(--ok)" : "var(--danger)",
                  background: testResult.ok ? "rgba(34, 197, 94, 0.10)" : "rgba(239, 68, 68, 0.10)",
                  wordBreak: "break-word",
                }}
              >
                {testResult.text}
              </div>
            )}
          </section>

          {/* Left Card 2: System MCP Tool Integration */}
          <section className="glass card" style={{ padding: "18px 20px", gap: 14 }}>
            <div className="card-head" style={{ flexWrap: "wrap", gap: 10 }}>
              <div style={{ minWidth: 0 }}>
                <h3 className="card-title">🔌 系統 MCP 工具串接</h3>
                <p className="card-sub">
                  控制 Discord Bot 可透過 Studio 內建 MCP Server 呼叫的工具白名單
                </p>
              </div>
              <span
                className={`status-badge ${mcpServerRunning ? "dcbot-online-pill" : ""}`}
                title={
                  mcpServerRunning
                    ? mcpServerUrl || "內建 MCP Server 運行中"
                    : "啟動 DC Bot 時將自動喚起內建 MCP Server"
                }
              >
                {mcpServerRunning ? "🟢 系統 MCP ONLINE" : "⚪ 待機中（啟動 Bot 時自動喚起）"}
              </span>
            </div>

            {/* Master Enable Switch */}
            <label className={`dcbot-mcp-switch-row ${form.mcp_enabled ? "enabled" : ""}`}>
              <input
                type="checkbox"
                checked={form.mcp_enabled}
                onChange={(e) => updateForm({ mcp_enabled: e.target.checked })}
                style={{
                  position: "absolute",
                  opacity: 0,
                  width: 1,
                  height: 1,
                  pointerEvents: "none",
                }}
              />
              <div style={{ minWidth: 0 }}>
                <div style={{ fontSize: 13, fontWeight: 700, color: "var(--fg)" }}>
                  啟用系統 MCP 工具
                </div>
                <div style={{ fontSize: 11.5, color: "var(--fg-muted)", marginTop: 2, lineHeight: 1.45 }}>
                  開啟後 Bot 可在 Discord 聯網查新聞、讀網頁、查股價、算數學、看主機狀態。
                </div>
              </div>
              <span
                aria-hidden="true"
                className={`dcbot-mcp-toggle ${form.mcp_enabled ? "on" : ""}`}
              />
            </label>

            {/* Whitelist Section (expanded only when mcp_enabled is true) */}
            {form.mcp_enabled && (
              <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
                {/* Safe Tools Group */}
                <div style={{ display: "flex", flexDirection: "column", gap: 9 }}>
                  <div
                    style={{
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "space-between",
                      gap: 8,
                      flexWrap: "wrap",
                    }}
                  >
                    <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                      <span style={{ fontSize: 12.5, fontWeight: 700, color: "var(--fg)" }}>
                        🟢 安全查詢工具（開放給伺服器成員 <code>@</code> 使用）
                      </span>
                      <span
                        className={`status-badge ${safeSelectedCount > 0 ? "dcbot-online-pill" : ""}`}
                        style={{ padding: "2px 8px", fontSize: 10.5 }}
                      >
                        {safeSelectedCount}/{safeMcpTools.length}
                      </span>
                    </div>

                    <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                      <button
                        type="button"
                        className="pill-btn"
                        style={{ padding: "4px 10px", fontSize: 11 }}
                        onClick={() => setAllSafeMcpTools(true)}
                      >
                        全選安全工具
                      </button>
                      <button
                        type="button"
                        className="pill-btn"
                        style={{ padding: "4px 10px", fontSize: 11 }}
                        onClick={() => setAllSafeMcpTools(false)}
                      >
                        全不選
                      </button>
                    </div>
                  </div>

                  <div className="dcbot-mcp-grid">
                    {safeMcpTools.map((tool) => {
                      const active = mcpAllowedSet.has(tool.id);
                      return (
                        <button
                          key={tool.id}
                          type="button"
                          aria-pressed={active}
                          title={tool.id}
                          className={`dcbot-mcp-chip ${active ? "safe-active" : ""}`}
                          onClick={() => toggleMcpTool(tool.id)}
                        >
                          <span className="dcbot-mcp-check" aria-hidden="true">
                            {active && <Check size={12} strokeWidth={3} />}
                          </span>
                          <span style={{ minWidth: 0 }}>
                            <div className="dcbot-mcp-chip-title">{tool.label}</div>
                            <div className="dcbot-mcp-chip-desc">{tool.desc}</div>
                          </span>
                        </button>
                      );
                    })}
                  </div>
                </div>

                {/* High-Risk Tools Group (collapsible warning box) */}
                <div className="dcbot-mcp-danger-box">
                  <button
                    type="button"
                    className="dcbot-mcp-danger-head"
                    aria-expanded={showHighRiskTools}
                    onClick={() => setShowHighRiskTools((v) => !v)}
                  >
                    <span style={{ display: "inline-flex", alignItems: "center", gap: 7, flexWrap: "wrap" }}>
                      <ShieldAlert size={15} color="var(--danger)" />
                      <span>🔴 本機高風險工具（檔案讀寫／系統指令，預設全關）</span>
                      <span
                        className={`status-badge ${highSelectedCount > 0 ? "dcbot-danger-pill" : ""}`}
                        style={{ padding: "1px 8px", fontSize: 10.5 }}
                      >
                        {highSelectedCount > 0
                          ? `已開啟 ${highSelectedCount}/${highRiskMcpTools.length}`
                          : `0/${highRiskMcpTools.length}`}
                      </span>
                    </span>
                    {showHighRiskTools ? <ChevronUp size={15} /> : <ChevronDown size={15} />}
                  </button>

                  {showHighRiskTools && (
                    <div className="dcbot-mcp-danger-body">
                      <div className="dcbot-mcp-danger-note">
                        高風險工具強制要求下方填入管理者 Discord User ID，未填或非本人將一律拒絕執行（防 Discord Prompt Injection）。
                      </div>

                      <div className="dcbot-mcp-grid">
                        {highRiskMcpTools.map((tool) => {
                          const active = mcpAllowedSet.has(tool.id);
                          return (
                            <button
                              key={tool.id}
                              type="button"
                              aria-pressed={active}
                              title={tool.id}
                              className={`dcbot-mcp-chip ${active ? "high-active" : ""}`}
                              onClick={() => toggleMcpTool(tool.id)}
                            >
                              <span className="dcbot-mcp-check" aria-hidden="true">
                                {active && <Check size={12} strokeWidth={3} />}
                              </span>
                              <span style={{ minWidth: 0 }}>
                                <div className="dcbot-mcp-chip-title">{tool.label}</div>
                                <div className="dcbot-mcp-chip-desc">{tool.desc}</div>
                              </span>
                            </button>
                          );
                        })}
                      </div>

                      <label style={{ display: "flex", flexDirection: "column", gap: 5, fontSize: 12 }}>
                        <span style={{ color: "var(--fg)", fontWeight: 600 }}>
                          管理者 Discord User ID
                        </span>
                        <input
                          className="field-input"
                          placeholder="選填，多個請以逗號分隔（開啟 Discord 開發者模式右鍵複製 ID）"
                          value={form.mcp_admin_user_ids}
                          onChange={(e) => updateForm({ mcp_admin_user_ids: e.target.value })}
                        />
                      </label>

                      {highSelectedCount > 0 && !form.mcp_admin_user_ids.trim() && (
                        <div className="status-badge dcbot-warn-pill" style={{ whiteSpace: "normal", borderRadius: 10 }}>
                          ⚠ 已勾選高風險工具但尚未填寫管理者 Discord User ID，執行時將一律拒絕
                        </div>
                      )}
                    </div>
                  )}
                </div>

                {/* Advanced Collapsible: Custom MCP URL */}
                <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                  <button
                    type="button"
                    className="pill-btn"
                    style={{ alignSelf: "flex-start", fontSize: 11.5 }}
                    onClick={() => setShowMcpUrlOverride((v) => !v)}
                  >
                    {showMcpUrlOverride ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
                    自訂 MCP 端點 URL（進階選填）
                  </button>

                  {showMcpUrlOverride && (
                    <label style={{ display: "flex", flexDirection: "column", gap: 5, fontSize: 12 }}>
                      <span style={{ color: "var(--fg-muted)", fontWeight: 600 }}>
                        自訂 MCP 端點 URL（留空＝自動抓本機 Studio MCP Server）
                      </span>
                      <input
                        className="field-input"
                        placeholder="例如 http://127.0.0.1:8765/mcp"
                        value={form.mcp_url}
                        onChange={(e) => updateForm({ mcp_url: e.target.value })}
                      />
                    </label>
                  )}
                </div>

                {/* Reminder */}
                <div className="dcbot-mcp-reminder">
                  {isRunning
                    ? "💡 修改 MCP 工具勾選並點擊下方「儲存全部設定」後，請重新啟動 DC Bot 即套用新工具清單。"
                    : "💡 修改 MCP 工具勾選後，直接點擊下方「儲存全部設定」或上方「儲存並啟動」即可套用。"}
                </div>
              </div>
            )}
          </section>

          {/* Left Card 3: Discord Credentials & Chat Settings */}
          <section className="glass card" style={{ padding: "18px 20px", gap: 14 }}>
            <div className="card-head">
              <div>
                <h3 className="card-title">Discord Bot 憑證與對話設定</h3>
                <p className="card-sub">憑證預設全空由你自行填入，寫入後僅以遮罩方式顯示</p>
              </div>
            </div>

            {/* Discord Token */}
            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              <label style={{ display: "flex", flexDirection: "column", gap: 5, fontSize: 12 }}>
                <span style={{ color: "var(--fg-muted)", fontWeight: 600 }}>Discord Bot Token</span>
                <div className="dcbot-input-wrap">
                  <input
                    className="field-input"
                    type={showDiscordToken ? "text" : "password"}
                    autoComplete="off"
                    placeholder={
                      cfg?.has_discord_token
                        ? "已儲存（留空維持不變，或貼上新 Token 覆寫）"
                        : "貼上 Discord Developer Portal 取得的 Bot Token"
                    }
                    value={discordTokenInput}
                    onChange={(e) => {
                      setDiscordTokenInput(e.target.value);
                      markDirty(true);
                    }}
                  />
                  <button
                    type="button"
                    className="dcbot-eye-btn"
                    aria-label={showDiscordToken ? "隱藏 Bot Token" : "顯示 Bot Token"}
                    onClick={() => setShowDiscordToken((v) => !v)}
                  >
                    {showDiscordToken ? <EyeOff size={14} /> : <Eye size={14} />}
                  </button>
                </div>
              </label>

              <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                {cfg?.has_discord_token ? (
                  <>
                    <span className="status-badge dcbot-online-pill">
                      ✅ 已儲存 ({cfg.discord_token_masked || "••••••••"})
                    </span>
                    <button
                      type="button"
                      className="pill-btn"
                      style={{ padding: "4px 10px", fontSize: 11 }}
                      disabled={Boolean(busyMap["clear:discord_token"])}
                      onClick={() => void handleClearSecret("discord_token")}
                    >
                      <Trash2 size={11} /> 清空 Token
                    </button>
                  </>
                ) : (
                  <span className="status-badge dcbot-warn-pill">尚未設定 Bot Token</span>
                )}
              </div>
            </div>

            {/* Allowed Guild ID */}
            <label style={{ display: "flex", flexDirection: "column", gap: 5, fontSize: 12 }}>
              <span style={{ color: "var(--fg-muted)", fontWeight: 600 }}>
                允許伺服器 ID (Guild ID)
                <span style={{ fontWeight: 400, marginLeft: 6 }}>留空＝所有邀請的伺服器皆可使用</span>
              </span>
              <input
                className="field-input"
                placeholder="例如 123456789012345678"
                value={form.allowed_guild_id}
                onChange={(e) => updateForm({ allowed_guild_id: e.target.value })}
              />
            </label>

            {/* 3-Column Numeric Parameters */}
            <div className="dcbot-params-row">
              <label style={{ display: "flex", flexDirection: "column", gap: 5, fontSize: 12 }}>
                <span style={{ color: "var(--fg-muted)", fontWeight: 600 }}>頻道記憶輪數 (0-20)</span>
                <input
                  className="field-input"
                  type="number"
                  min={0}
                  max={20}
                  step={1}
                  value={form.history_limit}
                  onChange={(e) =>
                    updateForm({ history_limit: Number(e.target.value) })
                  }
                />
              </label>

              <label style={{ display: "flex", flexDirection: "column", gap: 5, fontSize: 12 }}>
                <span style={{ color: "var(--fg-muted)", fontWeight: 600 }}>Temperature (0-2)</span>
                <input
                  className="field-input"
                  type="number"
                  min={0}
                  max={2}
                  step={0.1}
                  value={form.temperature}
                  onChange={(e) =>
                    updateForm({ temperature: Number(e.target.value) })
                  }
                />
              </label>

              <label style={{ display: "flex", flexDirection: "column", gap: 5, fontSize: 12 }}>
                <span style={{ color: "var(--fg-muted)", fontWeight: 600 }}>Max Tokens (128-8192)</span>
                <input
                  className="field-input"
                  type="number"
                  min={128}
                  max={8192}
                  step={64}
                  value={form.max_tokens}
                  onChange={(e) =>
                    updateForm({ max_tokens: Number(e.target.value) })
                  }
                />
              </label>
            </div>

            <label style={{ fontSize: 12.5, display: "flex", alignItems: "center", gap: 8, cursor: "pointer" }}>
              <input
                type="checkbox"
                checked={form.strip_thinking_tags}
                onChange={(e) => updateForm({ strip_thinking_tags: e.target.checked })}
              />
              <span>
                自動過濾 <code>&lt;think&gt;</code> 推理標籤（避免把模型內心獨白貼進 Discord 頻道）
              </span>
            </label>

            {/* System Prompt */}
            <label style={{ display: "flex", flexDirection: "column", gap: 5, fontSize: 12 }}>
              <span style={{ color: "var(--fg-muted)", fontWeight: 600 }}>系統提示詞 (System Prompt)</span>
              <textarea
                className="field-textarea"
                rows={4}
                style={{ resize: "vertical", lineHeight: 1.55 }}
                placeholder="設定 DC Bot 的角色定位、語氣與回答原則…"
                value={form.system_prompt}
                onChange={(e) => updateForm({ system_prompt: e.target.value })}
              />
            </label>

            {/* Save Footer Row */}
            <div
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                gap: 10,
                flexWrap: "wrap",
                paddingTop: 4,
              }}
            >
              <button
                type="button"
                className="pill-btn primary"
                disabled={Boolean(busyMap.save)}
                onClick={() => void handleSave()}
              >
                <Save size={13} />
                {busyMap.save ? "儲存中…" : "儲存全部設定"}
              </button>

              {isDirty ? (
                <span className="status-badge dcbot-warn-pill">● 有未儲存變更</span>
              ) : (
                <span style={{ fontSize: 12, color: "var(--fg-muted)" }}>所有欄位皆與後端同步</span>
              )}
            </div>

            {/* Collapsible Beginner Tutorial */}
            <div className="dcbot-subtle-box" style={{ padding: 0, overflow: "hidden" }}>
              <button
                type="button"
                onClick={() => setShowGuide((v) => !v)}
                style={{
                  width: "100%",
                  appearance: "none",
                  border: "none",
                  background: "transparent",
                  color: "var(--fg)",
                  padding: "11px 14px",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  cursor: "pointer",
                  fontFamily: "inherit",
                  fontSize: 12.5,
                  fontWeight: 600,
                }}
              >
                <span style={{ display: "inline-flex", alignItems: "center", gap: 7 }}>
                  <BookOpen size={14} color="var(--accent-2)" />
                  新手設定教學（3 步驟拿到 Bot Token）
                </span>
                {showGuide ? <ChevronUp size={15} /> : <ChevronDown size={15} />}
              </button>

              {showGuide && (
                <div
                  style={{
                    padding: "0 14px 14px",
                    borderTop: "1px solid var(--glass-border)",
                    fontSize: 12,
                    color: "var(--fg-muted)",
                    lineHeight: 1.7,
                  }}
                >
                  <ol style={{ margin: "10px 0 10px", paddingLeft: 18, display: "flex", flexDirection: "column", gap: 6 }}>
                    <li>
                      前往 <strong style={{ color: "var(--fg)" }}>Discord Developer Portal</strong> 點擊{" "}
                      <code>New Application</code> 建立應用程式，進入左側 <strong style={{ color: "var(--fg)" }}>Bot</strong>{" "}
                      頁面產生並複製 Bot Token（貼回上方欄位）。
                    </li>
                    <li>
                      在同一頁往下找到 <strong style={{ color: "var(--fg)" }}>Privileged Gateway Intents</strong>，務必開啟{" "}
                      <strong style={{ color: "var(--warn)" }}>MESSAGE CONTENT INTENT</strong> 並按下 Save Changes，否則機器人讀不到聊天訊息內容。
                    </li>
                    <li>
                      前往 <strong style={{ color: "var(--fg)" }}>OAuth2 → URL Generator</strong>，Scopes 勾選{" "}
                      <code>bot</code>，下方 Permissions 勾選 <code>View Channels</code>、<code>Send Messages</code>、
                      <code>Read Message History</code>，複製網址到瀏覽器邀請進你的伺服器。
                    </li>
                  </ol>
                  <button
                    type="button"
                    className="pill-btn"
                    style={{ fontSize: 11.5, padding: "5px 12px" }}
                    onClick={() => void openExternalUrl("https://discord.com/developers/applications")}
                  >
                    <ExternalLink size={12} /> 開啟 Discord Developer Portal
                  </button>
                </div>
              )}
            </div>
          </section>
        </div>

        {/* Right Column: Live Log Stream */}
        <section className="glass card dcbot-log-panel" style={{ padding: "16px 18px", gap: 10 }}>
          <div className="card-head">
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <Terminal size={16} color="var(--accent-2)" />
              <h3 className="card-title">即時事件日誌</h3>
              <span className="status-badge" style={{ padding: "2px 8px", fontSize: 10.5 }}>
                {logs.length} 行
              </span>
            </div>

            <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
              <button
                type="button"
                className="pill-btn"
                style={{ padding: "4px 10px", fontSize: 11 }}
                onClick={() => void handleCopyLogs()}
              >
                {copiedLogs ? <Check size={12} /> : <Copy size={12} />}
                {copiedLogs ? "已複製" : "複製"}
              </button>
              <button
                type="button"
                className="pill-btn"
                style={{ padding: "4px 10px", fontSize: 11 }}
                disabled={Boolean(busyMap.clear_logs)}
                onClick={() => void handleClearLogs()}
              >
                <Trash2 size={12} /> 清空
              </button>
            </div>
          </div>

          <div
            ref={terminalRef}
            onScroll={onTerminalScroll}
            className="dcbot-terminal"
            aria-label="DC Bot 即時事件日誌"
          >
            {logs.length === 0 ? (
              <div style={{ color: "#94a3b8", fontStyle: "italic" }}>
                尚未收到事件日誌。啟動 DC Bot 或測試模型連線後，即時訊息將顯示在此處…
              </div>
            ) : (
              logs.map((line, idx) => (
                <div
                  key={`${idx}-${line.slice(0, 24)}`}
                  style={{
                    color: getLogLineColor(line),
                    whiteSpace: "pre-wrap",
                    overflowWrap: "anywhere",
                  }}
                >
                  {line}
                </div>
              ))
            )}
          </div>
        </section>
      </div>
    </div>
  );
};

export default DcBotPage;
