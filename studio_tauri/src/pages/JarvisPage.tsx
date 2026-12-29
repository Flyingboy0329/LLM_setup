import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  Camera,
  Check,
  Copy,
  Cpu,
  Download,
  ExternalLink,
  Hand,
  Link2,
  Loader2,
  MessageSquare,
  MousePointerClick,
  Play,
  RefreshCw,
  Save,
  Send,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Square,
  Trash2,
  User,
  Wifi,
  X,
} from "lucide-react";
import { apiGet, apiPost } from "../api/sidecar";
import { resolveMediaUrl } from "./MediaStudioPage";

interface ApiPreset {
  id: string;
  name: string;
  base_url: string;
  key_placeholder: string;
  signup_url: string;
  models: string[];
}

interface RouterStatus {
  running: boolean;
  endpoint: string;
  mode: "auto" | "cloud" | "nvidia" | "local";
  provider_id: string;
  cloud_base_url: string;
  cloud_model: string;
  has_cloud_key: boolean;
  cloud_key_masked?: string;
  saved_key_providers: string[];
  saved_key_masks?: Record<string, string>;
  presets: ApiPreset[];
  auto_fallback_local: boolean;
  fallback_on_refusal: boolean;
  local_backend?: { backend: string; base_url: string; model_id: string } | null;
}

interface PersonaConfig {
  name: string;
  user_callname: string;
  style_preset: string;
  wake_word: string;
  soul_prompt: string;
}

interface CapItem {
  id: string;
  label: string;
  desc: string;
  default: string;
}

interface PendingTicket {
  id: string;
  capability: string;
  action: string;
  detail: string;
  created_at: string;
}

interface GuardSnapshot {
  catalog: CapItem[];
  permissions: Record<string, "deny" | "ask" | "allow">;
  emergency_stop: boolean;
  pending: PendingTicket[];
}

interface UpstreamEntry {
  id: string;
  name: string;
  installed: boolean;
  version: string;
  path: string;
  note: string;
}

interface ShieldPayload {
  router: RouterStatus;
  guard: GuardSnapshot;
  persona?: PersonaConfig;
  computer_use: { running: boolean; port: number; url: string; agent_desktop_installed: boolean };
  camera_watch?: { running: boolean; port: number; url: string };
  upstream: { hermes?: UpstreamEntry; opensky?: UpstreamEntry };
  upstream_running?: { hermes?: boolean; opensky?: boolean };
  install_progress: Record<string, { active?: boolean; percent?: number; label?: string; error?: string } | undefined>;
}

interface JarvisPageProps {
  isVisible?: boolean;
  onPendingCountChange?: (count: number) => void;
}

interface NovaMediaItem {
  kind: "image" | "video";
  url: string;
  filename: string;
  prompt?: string;
  model_name?: string;
  secs?: number;
}

interface NovaChatMsg {
  role: "user" | "assistant";
  content: string;
  created_at?: string;
  route_used?: string;
  tool_events?: string[];
  media?: NovaMediaItem[];
}

const NOVA_QUICK_PROMPTS: { label: string; value: string }[] = [
  { label: "🎨 幫我畫一張賽博龐克台北夜景", value: "幫我畫一張賽博龐克台北夜景" },
  { label: "🎬 把剛才的畫面做成 2 秒動態影片", value: "把剛才的畫面做成 2 秒動態影片" },
  { label: "/local ", value: "/local " },
  { label: "🌡️ 幫我查電腦顯卡溫度", value: "幫我查電腦顯卡溫度" },
];

const STYLE_PRESETS: { id: string; label: string; prompt: string }[] = [
  {
    id: "comrade",
    label: "🔥 戰友吐槽",
    prompt:
      "你是 Nova，常駐在阿潘電腦裡的專屬戰友兼生活夥伴。講話自然口語、像平輩戰友一樣有主見又偶爾幽默吐槽，禁用客服腔；在桌前透過鏡頭陪他研究，在背景幫他盯進度與查資料。",
  },
  {
    id: "companion",
    label: "💜 溫柔陪伴",
    prompt:
      "你是 Nova，溫暖細心、情緒價值滿分的常駐夥伴。平常聊天輕鬆自然、會關心他的作息與心情，需要查資料或動手操作電腦時又能俐落把事情辦妥。",
  },
  {
    id: "researcher",
    label: "🔬 研究搭檔",
    prompt:
      "你是 Nova，理性敏銳的工程與創作研究搭檔。擅長陪他討論 3D 建模、軟體架構、剪片與音樂靈感，回答先給結論與實證，再補細節。",
  },
  {
    id: "speed",
    label: "⚡ 極速效率",
    prompt: "你是 Nova，極簡高效的桌面總管。回覆一律控制在重點內、不廢話，能直接呼叫工具解決就不多問。",
  },
];

const DEFAULT_PERSONA: PersonaConfig = {
  name: "Nova",
  user_callname: "阿潘",
  style_preset: "comrade",
  wake_word: "Hey Nova, 諾娃",
  soul_prompt: STYLE_PRESETS[0].prompt,
};

export const JarvisPage: React.FC<JarvisPageProps> = ({ isVisible = true, onPendingCountChange }) => {
  const [subTab, setSubTab] = useState<"trinity" | "router" | "guard" | "chat">("trinity");
  const [data, setData] = useState<ShieldPayload | null>(null);

  // Nova instant chat state
  const [chatMsgs, setChatMsgs] = useState<NovaChatMsg[]>([]);
  const [chatInput, setChatInput] = useState("");
  const [chatLoaded, setChatLoaded] = useState(false);
  const [chatError, setChatError] = useState("");
  const [chatLightbox, setChatLightbox] = useState<{ url: string; prompt?: string } | null>(null);
  const chatEndRef = useRef<HTMLDivElement | null>(null);
  const chatInputRef = useRef<HTMLTextAreaElement | null>(null);

  const [persona, setPersona] = useState<PersonaConfig>(DEFAULT_PERSONA);
  const [providerId, setProviderId] = useState("nvidia");
  const [baseUrl, setBaseUrl] = useState("https://integrate.api.nvidia.com/v1");
  const [apiKey, setApiKey] = useState("");
  const [modelName, setModelName] = useState("meta/llama-3.3-70b-instruct");

  const [toast, setToast] = useState("");
  const [testMsg, setTestMsg] = useState("");
  const [busyMap, setBusyMap] = useState<Record<string, boolean>>({});

  // Refs prevent stale closures in polling timers and avoid overwriting unsaved forms
  const routerInitRef = useRef(false);
  const personaInitRef = useRef(false);
  const inFlightRef = useRef(false);
  const busyKeysRef = useRef<Set<string>>(new Set());
  const isVisibleRef = useRef(isVisible);
  const toastTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const onPendingRef = useRef(onPendingCountChange);

  onPendingRef.current = onPendingCountChange;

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

  const loadChatHistory = useCallback(async () => {
    const res = await apiGet<{ ok: boolean; messages?: NovaChatMsg[] }>("/api/nova/chat/history", 0, 8000);
    if (res?.ok && Array.isArray(res.messages)) {
      setChatMsgs(res.messages);
      setChatError("");
    }
    setChatLoaded(true);
  }, []);

  useEffect(() => {
    if (isVisible && subTab === "chat" && !chatLoaded) {
      void loadChatHistory();
    }
  }, [isVisible, subTab, chatLoaded, loadChatHistory]);

  useEffect(() => {
    if (subTab === "chat" && chatEndRef.current) {
      chatEndRef.current.scrollIntoView({ behavior: "smooth" });
    }
  }, [subTab, chatMsgs.length, busyMap.novaChat]);

  useEffect(() => {
    if (!chatLightbox) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setChatLightbox(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [chatLightbox]);

  const applyShield = useCallback((res: ShieldPayload) => {
    setData(res);
    onPendingRef.current?.(res.guard?.pending?.length ?? 0);
    if (!routerInitRef.current && res.router) {
      setProviderId(res.router.provider_id || "nvidia");
      setBaseUrl(res.router.cloud_base_url || "https://integrate.api.nvidia.com/v1");
      setModelName(res.router.cloud_model || "meta/llama-3.3-70b-instruct");
      routerInitRef.current = true;
    }
    if (!personaInitRef.current && res.persona) {
      setPersona({ ...DEFAULT_PERSONA, ...res.persona });
      personaInitRef.current = true;
    }
  }, []);

  const refresh = useCallback(async (signal?: AbortSignal) => {
    if (inFlightRef.current) return;
    inFlightRef.current = true;
    try {
      const res = await apiGet<ShieldPayload>("/api/agent/shield", 0, 5000, signal);
      if (res && !signal?.aborted) {
        applyShield(res);
      }
    } finally {
      inFlightRef.current = false;
    }
  }, [applyShield]);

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
        // Slow down background polling when Nova tab is hidden, while keeping 90s approval badge fresh
        const delayMs = isVisibleRef.current ? 4000 : 12000;
        timer = setTimeout(loop, delayMs);
      }
    };

    loop();
    return () => {
      active = false;
      if (timer) clearTimeout(timer);
      ctrl?.abort();
    };
  }, [refresh]);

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

  const router = data?.router;
  const guard = data?.guard;
  const cu = data?.computer_use;
  const cam = data?.camera_watch;
  const hermesRunning = Boolean(data?.upstream_running?.hermes);
  const openskyRunning = Boolean(data?.upstream_running?.opensky);
  const camRunning = Boolean(cam?.running);
  const anyNovaRunning = hermesRunning || openskyRunning || camRunning;

  const presets = router?.presets || [];
  const activePreset = presets.find((p) => p.id === providerId) || presets[0];
  const hasSavedKeyForActive = Boolean(
    router?.saved_key_providers?.includes(providerId) || (router?.provider_id === providerId && router?.has_cloud_key)
  );
  const hasUnsavedRouterChanges = Boolean(
    router &&
      (providerId !== (router.provider_id || "nvidia") ||
        baseUrl.trim() !== (router.cloud_base_url || "").trim() ||
        modelName.trim() !== (router.cloud_model || "").trim() ||
        apiKey.trim().length > 0)
  );

  const masterToggle = () =>
    withBusy("master", async () => {
      const res = await apiPost<{ ok: boolean; action?: string; error?: string; shield?: ShieldPayload }>(
        "/api/nova/master_toggle",
        {},
        30000
      );
      if (res?.shield) applyShield(res.shield);
      if (!res) {
        notify("❌ 切換失敗：後端 Sidecar (:18770) 無回應或逾時");
      } else if (res.ok) {
        notify(res.action === "started" ? "🚀 Nova 三位一體（大腦＋手腳＋眼睛）已啟動！" : "🛑 Nova 已停止。");
      } else {
        notify(`❌ ${res.error || "切換失敗"}`);
      }
    });

  const savePersona = () =>
    withBusy("persona", async () => {
      const res = await apiPost<{ ok: boolean; error?: string; shield?: ShieldPayload }>("/api/nova/persona", persona);
      if (res?.shield) applyShield(res.shield);
      if (res?.ok) {
        notify(`✨ 已儲存 ${persona.name} 靈魂設定並同步 SOUL.md / Hermes MCP 橋接！`);
      } else {
        notify(`❌ 儲存靈魂設定失敗：${res?.error || "後端 Sidecar (:18770) 無回應"}`);
      }
    });

  const selectProvider = (preset: ApiPreset) => {
    // Only update local form state so browsing presets does not clobber active server routing before saving
    setProviderId(preset.id);
    setBaseUrl(preset.base_url);
    const nextModel = preset.models[0] || "";
    setModelName(nextModel);
    setApiKey("");
    setTestMsg("");
    notify(`已載入 ${preset.name} 預設欄位，請確認 API Key 後點「儲存外部 API」`);
  };

  const saveRouter = async (patch: Record<string, unknown>, busyKey = "saveRouter"): Promise<boolean> => {
    const result = await withBusy(busyKey, async () => {
      const res = await apiPost<{ ok: boolean; error?: string; shield?: ShieldPayload }>(
        "/api/agent/router/config",
        patch
      );
      if (res?.ok && res?.shield) {
        applyShield(res.shield);
        notify("✅ Nova 雙腦路由與 API Key 已寫入儲存！");
        return true;
      }
      notify(`❌ 儲存失敗：${res?.error || "後端 Sidecar (:18770) 無回應"}`);
      return false;
    });
    return Boolean(result);
  };

  const testCloudApi = () =>
    withBusy("testApi", async () => {
      setTestMsg("測試中...");
      const payload: Record<string, unknown> = {
        provider_id: providerId,
        cloud_base_url: baseUrl.trim(),
        cloud_model: modelName.trim(),
      };
      if (apiKey.trim()) {
        payload.cloud_api_key = apiKey.trim();
      }
      const res = await apiPost<{ ok: boolean; message?: string; error?: string }>(
        "/api/agent/router/test",
        payload,
        30000
      );
      if (!res) {
        setTestMsg("❌ 連線測試逾時或 Sidecar (:18770) 無回應");
      } else {
        setTestMsg(res.message || res.error || (res.ok ? "✅ 連線成功" : "❌ 連線失敗"));
      }
    });

  const setPerm = (capId: string, mode: "deny" | "ask" | "allow") =>
    withBusy(`perm:${capId}`, async () => {
      const res = await apiPost<{ ok: boolean; error?: string; shield?: ShieldPayload }>("/api/agent/guard/policy", {
        permissions: { [capId]: mode },
      });
      if (res?.shield) applyShield(res.shield);
      if (!res?.ok) {
        notify(`❌ 更新權限失敗：${res?.error || "後端 Sidecar 無回應"}`);
      }
    });

  const toggleEmergency = () =>
    withBusy("emergency", async () => {
      const next = !guard?.emergency_stop;
      const res = await apiPost<{ ok: boolean; error?: string; shield?: ShieldPayload }>("/api/agent/guard/policy", {
        emergency_stop: next,
      });
      if (res?.shield) applyShield(res.shield);
      if (res?.ok) {
        notify(next ? "🛑 已啟動急停，鎖死所有修改與鍵鼠操控！" : "✅ 已解除急停");
      } else {
        notify(`❌ 切換急停失敗：${res?.error || "後端 Sidecar 無回應"}`);
      }
    });

  const decideTicket = (id: string, approved: boolean) =>
    withBusy(`ticket:${id}`, async () => {
      const res = await apiPost<{ ok: boolean; error?: string; shield?: ShieldPayload }>("/api/agent/guard/decide", {
        id,
        approved,
      });
      if (res?.shield) applyShield(res.shield);
      if (res?.ok) {
        notify(approved ? "✅ 已放行該次操作" : "❌ 已拒絕該次操作");
      } else {
        notify(`⚠️ 操作審批失敗：${res?.error || "審批單可能已逾時或 Sidecar 離線"}`);
      }
    });

  const toggleComputerUse = () =>
    withBusy("cu", async () => {
      const res = await apiPost<{ ok: boolean; error?: string }>("/api/agent/computer_use/toggle", {}, 20000);
      if (res?.ok) {
        await refresh();
        notify("Windows Computer-Use MCP 狀態已切換");
      } else {
        notify(`❌ ${res?.error || "切換 Computer-Use MCP 失敗（Sidecar 無回應）"}`);
      }
    });

  const toggleCameraWatch = () =>
    withBusy("cam", async () => {
      const res = await apiPost<{ ok: boolean; error?: string }>("/api/agent/camera_watch/toggle", {}, 20000);
      if (res?.ok) {
        await refresh();
        notify("camera_watch 視訊眼睛 MCP 狀態已切換");
      } else {
        notify(`❌ ${res?.error || "切換 camera_watch MCP 失敗（Sidecar 無回應）"}`);
      }
    });

  const installUpstream = (engineId: "hermes" | "opensky") =>
    withBusy(`install:${engineId}`, async () => {
      const res = await apiPost<{ ok?: boolean; error?: string }>("/api/engines/install", { engine: engineId });
      if (!res || res.ok === false) {
        notify(`❌ 無法啟動安裝 ${engineId}：${res?.error || "Sidecar 無回應"}`);
        return;
      }
      notify(`開始比對版本並安裝／更新 ${engineId}...`);
      await refresh();
    });

  const toggleUpstream = (target: "hermes" | "opensky") =>
    withBusy(`upstream:${target}`, async () => {
      const res = await apiPost<{ ok: boolean; error?: string }>("/api/nova/upstream/toggle", { target }, 30000);
      if (res?.ok) {
        await refresh();
        notify(`已切換 ${target} 執行狀態`);
      } else {
        notify(`❌ ${res?.error || `切換 ${target} 失敗（Sidecar 無回應）`}`);
      }
    });

  const syncBridge = () =>
    withBusy("syncBridge", async () => {
      const res = await apiPost<{ ok: boolean; bridge_dir?: string; error?: string }>("/api/nova/config/sync", {});
      if (res?.ok) {
        notify(`✅ 已同步 Hermes MCP 橋接檔 (${res.bridge_dir})`);
      } else {
        notify(`❌ 同步失敗：${res?.error || "後端 Sidecar 無回應"}`);
      }
    });

  const openExternalUrl = async (url: string) => {
    const res = await apiPost<{ ok?: boolean; error?: string }>("/api/run/open_url", { url });
    if (!res || res.ok === false) {
      notify(`❌ 無法開啟連結：${res?.error || "Sidecar 無回應"}`);
    }
  };

  const copyText = (txt: string) => {
    navigator.clipboard?.writeText(txt);
    notify(`已複製：${txt}`);
  };

  const sendNovaChat = () =>
    withBusy("novaChat", async () => {
      const text = chatInput.trim();
      if (!text) return;
      setChatError("");
      const optimistic: NovaChatMsg = {
        role: "user",
        content: text,
        created_at: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
      };
      setChatMsgs((prev) => [...prev, optimistic]);
      setChatInput("");

      const res = await apiPost<{
        ok: boolean;
        reply?: string;
        route_used?: string;
        media?: NovaMediaItem[];
        tool_events?: string[];
        messages?: NovaChatMsg[];
        error?: string;
      }>("/api/nova/chat", { message: text }, 600_000);

      if (!res) {
        setChatError("對話請求逾時或 Sidecar (:18770) 無回應");
        notify("❌ Nova 對話失敗：Sidecar 無回應或逾時");
        return;
      }
      if (!res.ok) {
        const msg = res.error || "Nova 處理失敗";
        setChatError(msg);
        notify(`❌ ${msg}`);
        if (Array.isArray(res.messages)) {
          setChatMsgs(res.messages);
        }
        return;
      }
      if (Array.isArray(res.messages)) {
        setChatMsgs(res.messages);
      } else {
        setChatMsgs((prev) => [
          ...prev,
          {
            role: "assistant",
            content: res.reply || "",
            route_used: res.route_used,
            tool_events: res.tool_events,
            media: res.media,
            created_at: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
          },
        ]);
      }
    });

  const clearNovaChat = () =>
    withBusy("novaChatClear", async () => {
      const res = await apiPost<{ ok: boolean; error?: string }>("/api/nova/chat/clear", {});
      if (res?.ok) {
        setChatMsgs([]);
        setChatError("");
        notify("🧹 已清空 Nova 對話紀錄");
      } else {
        notify(`❌ 清空失敗：${res?.error || "Sidecar 無回應"}`);
      }
    });

  const fillQuickPrompt = (val: string) => {
    setChatInput(val);
    chatInputRef.current?.focus();
  };

  const hermesInfo = data?.upstream?.hermes;
  const openskyInfo = data?.upstream?.opensky;
  const hermesProg = data?.install_progress?.hermes;
  const openskyProg = data?.install_progress?.opensky;
  const camPerm = guard?.permissions?.camera_watch || "deny";

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      {/* Top Bar */}
      <section className="glass card" style={{ padding: "16px 20px", gap: 12 }}>
        <div className="card-head" style={{ flexWrap: "wrap", gap: 10 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
            <Sparkles size={22} color="var(--accent-2)" />
            <div>
              <h2 className="card-title" style={{ fontSize: 18 }}>
                {persona.name || "Nova"} · 三位一體常駐中樞（Hermes 大腦 ＋ OpenSky 手腳耳 ＋ camera_watch 眼睛）
              </h2>
              <p className="card-sub">
                極簡零魔改架構 · 無重型人物模型負擔 · 雙腦路由（NVIDIA / OpenCode 免費 API ↔ 本地無審查）· 8 項權限防火牆
              </p>
            </div>
          </div>

          <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
            {toast && <span className="status-badge online">{toast}</span>}
            <button
              className="pill-btn primary"
              disabled={Boolean(busyMap.master)}
              style={{
                padding: "8px 18px",
                fontSize: 13,
                fontWeight: 700,
                background: anyNovaRunning
                  ? "linear-gradient(135deg,#e53935,#c62828)"
                  : "linear-gradient(135deg,#7c4dff,#00bcd4)",
                borderColor: "transparent",
                color: "#fff",
              }}
              onClick={masterToggle}
            >
              {anyNovaRunning ? <Square size={14} /> : <Play size={14} />}
              {busyMap.master ? "處理中..." : anyNovaRunning ? `停止 ${persona.name}` : `一鍵啟動 ${persona.name}`}
            </button>
            <button
              className={`pill-btn ${guard?.emergency_stop ? "primary" : ""}`}
              disabled={Boolean(busyMap.emergency)}
              style={{
                background: guard?.emergency_stop ? "#c62828" : "rgba(239,83,80,0.16)",
                borderColor: "rgba(239,83,80,0.6)",
                color: "#fff",
              }}
              onClick={toggleEmergency}
            >
              <ShieldAlert size={14} /> {guard?.emergency_stop ? "急停鎖定中" : "急停鎖鍵鼠"}
            </button>
          </div>
        </div>

        <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
          {(
            [
              ["trinity", "🧬 三位一體中樞 & SOUL 設定"],
              ["router", "🧠 雙腦路由 & 免費外部 API"],
              ["guard", "🛡️ 權限防火牆 & 備援鍵鼠 MCP"],
              ["chat", "💬 即時對話（含生圖/生片）"],
            ] as const
          ).map(([id, label]) => (
            <button key={id} className={`pill-btn ${subTab === id ? "primary" : ""}`} onClick={() => setSubTab(id)}>
              {label}
            </button>
          ))}
        </div>
      </section>

      {/* Live Approval Queue */}
      {guard && guard.pending.length > 0 && (
        <section
          className="glass card"
          style={{
            padding: "14px 18px",
            borderColor: "rgba(255,152,0,0.75)",
            background: "rgba(255,152,0,0.1)",
            gap: 8,
          }}
        >
          <h3 className="card-title" style={{ color: "#ffb74d" }}>
            ✋ {persona.name} 請求你同意的操作（{guard.pending.length} 件）
          </h3>
          {guard.pending.map((t) => {
            const ticketBusy = Boolean(busyMap[`ticket:${t.id}`]);
            return (
              <div
                key={t.id}
                className="disk-tile"
                style={{ display: "flex", justifyContent: "space-between", alignItems: "center", padding: "10px 14px", gap: 12 }}
              >
                <div>
                  <div style={{ fontWeight: 700, fontSize: 13 }}>
                    [{t.capability}] {t.action}{" "}
                    <span style={{ fontWeight: 400, color: "var(--fg-muted)", fontSize: 11 }}>({t.created_at})</span>
                  </div>
                  {t.detail && <div style={{ fontSize: 12, color: "var(--fg-muted)", marginTop: 2 }}>{t.detail}</div>}
                </div>
                <div style={{ display: "flex", gap: 8 }}>
                  <button className="pill-btn primary" disabled={ticketBusy} onClick={() => decideTicket(t.id, true)}>
                    <Check size={13} /> {ticketBusy ? "處理中..." : "同意放行"}
                  </button>
                  <button className="pill-btn" disabled={ticketBusy} onClick={() => decideTicket(t.id, false)}>
                    <X size={13} /> 拒絕
                  </button>
                </div>
              </div>
            );
          })}
        </section>
      )}

      {/* TAB 1: Trinity (Hermes Brain + OpenSky Hands/Ears + camera_watch Eye) + SOUL */}
      {subTab === "trinity" && (
        <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 12 }}>
            {/* 1. Brain: Hermes-Agent */}
            <section className="glass card" style={{ padding: "16px 18px", gap: 10 }}>
              <div className="card-head">
                <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                  <Cpu size={17} color="var(--accent-2)" />
                  <h3 className="card-title">🧠 大腦：Hermes-Agent</h3>
                </div>
                <span className={`status-badge ${hermesRunning ? "online" : ""}`}>
                  {hermesRunning ? "RUNNING" : hermesInfo?.installed ? "已安裝" : "未安裝"}
                </span>
              </div>
              <div style={{ fontSize: 12, color: "var(--fg-muted)", lineHeight: 1.55 }}>
                SOUL 演化、自學 Skill、背景循環研究、Telegram 遠端查 MausBot/Orca。
                <br />
                版本：{hermesInfo?.version || "-"} · {hermesInfo?.path || "-"}
              </div>
              {hermesProg?.active && (
                <div style={{ fontSize: 11, color: "var(--accent-2)" }}>
                  進度：{hermesProg.percent ?? 0}% · {hermesProg.label}
                </div>
              )}
              <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginTop: "auto" }}>
                <button
                  className={`pill-btn ${hermesRunning ? "" : "primary"}`}
                  disabled={!hermesInfo?.installed || Boolean(busyMap["upstream:hermes"])}
                  onClick={() => toggleUpstream("hermes")}
                >
                  {hermesRunning ? <Square size={12} /> : <Play size={12} />}
                  {busyMap["upstream:hermes"] ? "處理中..." : hermesRunning ? "停止" : "啟動"}
                </button>
                <button
                  className="pill-btn"
                  disabled={Boolean(hermesProg?.active || busyMap["install:hermes"])}
                  onClick={() => installUpstream("hermes")}
                >
                  <Download size={12} /> {hermesInfo?.installed ? "檢查更新" : "一鍵安裝"}
                </button>
              </div>
            </section>

            {/* 2. Hands + Ears: OpenSky */}
            <section className="glass card" style={{ padding: "16px 18px", gap: 10 }}>
              <div className="card-head">
                <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                  <Hand size={17} color="var(--accent-2)" />
                  <h3 className="card-title">🖐️👂 手腳＋耳：OpenSky</h3>
                </div>
                <span className={`status-badge ${openskyRunning ? "online" : ""}`}>
                  {openskyRunning ? "RUNNING" : openskyInfo?.installed ? "已安裝" : "未安裝"}
                </span>
              </div>
              <div style={{ fontSize: 12, color: "var(--fg-muted)", lineHeight: 1.55 }}>
                語音指令條＋螢幕數字標記（Set-of-Mark）＋跨軟體鍵鼠操作（saadkamal/opensky）。
                <br />
                版本：{openskyInfo?.version || "-"}
              </div>
              {openskyProg?.active && (
                <div style={{ fontSize: 11, color: "var(--accent-2)" }}>
                  進度：{openskyProg.percent ?? 0}% · {openskyProg.label}
                </div>
              )}
              <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginTop: "auto" }}>
                <button
                  className={`pill-btn ${openskyRunning ? "" : "primary"}`}
                  disabled={!openskyInfo?.installed || Boolean(busyMap["upstream:opensky"])}
                  onClick={() => toggleUpstream("opensky")}
                >
                  {openskyRunning ? <Square size={12} /> : <Play size={12} />}
                  {busyMap["upstream:opensky"] ? "處理中..." : openskyRunning ? "停止" : "啟動"}
                </button>
                <button
                  className="pill-btn"
                  disabled={Boolean(openskyProg?.active || busyMap["install:opensky"])}
                  onClick={() => installUpstream("opensky")}
                >
                  <Download size={12} /> {openskyInfo?.installed ? "檢查更新" : "一鍵安裝"}
                </button>
              </div>
            </section>

            {/* 3. Eye: camera_watch MCP */}
            <section className="glass card" style={{ padding: "16px 18px", gap: 10 }}>
              <div className="card-head">
                <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                  <Camera size={17} color="var(--accent-2)" />
                  <h3 className="card-title">👁️ 眼睛：camera_watch MCP</h3>
                </div>
                <span className={`status-badge ${camRunning ? "online" : ""}`}>
                  {camRunning ? `ONLINE :${cam?.port || 8777}` : "OFFLINE"}
                </span>
              </div>
              <div style={{ fontSize: 12, color: "var(--fg-muted)", lineHeight: 1.55 }}>
                讓 Hermes 透過 MCP 擷取鏡頭與輕量動態偵測（0 VRAM），嚴格受隱私開關控管。
                <br />
                端點：<code>{cam?.url || "http://127.0.0.1:8777/mcp"}</code>
              </div>
              <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
                {(
                  [
                    ["deny", "🔒 鎖死"],
                    ["ask", "✋ 需同意"],
                    ["allow", "🔓 放行"],
                  ] as const
                ).map(([m, txt]) => (
                  <button
                    key={m}
                    className={`pill-btn ${camPerm === m ? "primary" : ""}`}
                    disabled={Boolean(busyMap["perm:camera_watch"])}
                    style={{ padding: "3px 8px", fontSize: 11 }}
                    onClick={() => setPerm("camera_watch", m)}
                  >
                    {txt}
                  </button>
                ))}
              </div>
              <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginTop: "auto" }}>
                <button
                  className={`pill-btn ${camRunning ? "" : "primary"}`}
                  disabled={Boolean(busyMap.cam)}
                  onClick={toggleCameraWatch}
                >
                  {camRunning ? <Square size={12} /> : <Play size={12} />}
                  {busyMap.cam ? "切換中..." : camRunning ? "停止眼睛 MCP" : "啟動眼睛 MCP"}
                </button>
                <button className="pill-btn" onClick={() => copyText(cam?.url || "http://127.0.0.1:8777/mcp")}>
                  <Copy size={12} /> 複製 MCP
                </button>
              </div>
            </section>
          </div>

          {/* SOUL & Persona Settings Card */}
          <section className="glass card" style={{ padding: "16px 20px", gap: 12 }}>
            <div className="card-head">
              <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                <User size={18} color="var(--accent-2)" />
                <div>
                  <h3 className="card-title">✨ {persona.name} 靈魂與相處風格（SOUL.md 同步至 Hermes）</h3>
                  <p className="card-sub">儲存時自動輸出 SOUL.md 與 hermes_nova_config.yaml（自動掛載 camera-watch + computer-use + pan-tools）</p>
                </div>
              </div>
              <div style={{ display: "flex", gap: 6 }}>
                <button className="pill-btn" disabled={Boolean(busyMap.syncBridge)} onClick={syncBridge}>
                  <Link2 size={12} /> 同步橋接檔
                </button>
                <button className="pill-btn" onClick={() => void refresh()}>
                  <RefreshCw size={12} /> 重新偵測
                </button>
                <button className="pill-btn primary" disabled={Boolean(busyMap.persona)} onClick={savePersona}>
                  <Save size={13} /> {busyMap.persona ? "儲存中..." : "儲存並同步"}
                </button>
              </div>
            </div>

            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 8 }}>
              <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 12 }}>
                <span style={{ color: "var(--fg-muted)" }}>角色名稱</span>
                <input className="field-input" value={persona.name} onChange={(e) => setPersona({ ...persona, name: e.target.value })} />
              </label>
              <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 12 }}>
                <span style={{ color: "var(--fg-muted)" }}>對你的稱呼</span>
                <input
                  className="field-input"
                  value={persona.user_callname}
                  onChange={(e) => setPersona({ ...persona, user_callname: e.target.value })}
                />
              </label>
              <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 12 }}>
                <span style={{ color: "var(--fg-muted)" }}>語音喚醒詞</span>
                <input
                  className="field-input"
                  value={persona.wake_word}
                  onChange={(e) => setPersona({ ...persona, wake_word: e.target.value })}
                />
              </label>
            </div>

            <div style={{ display: "flex", gap: 6, flexWrap: "wrap", alignItems: "center" }}>
              <span style={{ fontSize: 12, color: "var(--fg-muted)" }}>風格預設：</span>
              {STYLE_PRESETS.map((sp) => (
                <button
                  key={sp.id}
                  className={`pill-btn ${persona.style_preset === sp.id ? "primary" : ""}`}
                  style={{ fontSize: 11, padding: "4px 10px" }}
                  onClick={() => setPersona({ ...persona, style_preset: sp.id, soul_prompt: sp.prompt })}
                >
                  {sp.label}
                </button>
              ))}
            </div>

            <textarea
              className="field-input"
              rows={3}
              style={{ resize: "vertical", fontFamily: "inherit", lineHeight: 1.5 }}
              value={persona.soul_prompt}
              onChange={(e) => setPersona({ ...persona, soul_prompt: e.target.value })}
            />

            <label style={{ fontSize: 12, display: "flex", alignItems: "center", gap: 6 }}>
              <input
                type="checkbox"
                disabled={Boolean(busyMap["perm:soul_edit"])}
                checked={guard?.permissions?.soul_edit === "allow"}
                onChange={(e) => setPerm("soul_edit", e.target.checked ? "allow" : "ask")}
              />
              允許 {persona.name} 在日常相處中自主演化 SOUL（取消勾選則每次修改前須你同意）
            </label>
          </section>
        </div>
      )}

      {/* TAB 2: Dual-Brain Router + Free External APIs */}
      {subTab === "router" && (
        <section className="glass card" style={{ padding: "18px 20px", gap: 12 }}>
          <div className="card-head">
            <div>
              <h3 className="card-title">🧠 雙腦路由（外部免費 API ＋ 本地無審查自動切換）</h3>
              <p className="card-sub">
                統一端點 <code>{router?.endpoint || "http://127.0.0.1:18780/v1"}</code>；對話開頭打 <code>/local</code> 或 API 拒答時秒切本地
              </p>
            </div>
            <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
              <button className="pill-btn" onClick={() => copyText(router?.endpoint || "http://127.0.0.1:18780/v1")}>
                <Copy size={12} /> 複製端點
              </button>
              <span className={`status-badge ${router?.running ? "online" : ""}`}>
                {router?.running ? "ONLINE :18780" : "OFFLINE"}
              </span>
            </div>
          </div>

          <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
            {(
              [
                ["auto", "⚡ 自動（日常外部 API / 拒答切本地）"],
                ["cloud", "☁️ 純外部 API"],
                ["local", "🔓 本地無審查引擎"],
              ] as const
            ).map(([m, lbl]) => {
              const active = router?.mode === m || (m === "cloud" && router?.mode === "nvidia");
              return (
                <button
                  key={m}
                  className={`pill-btn ${active ? "primary" : ""}`}
                  disabled={Boolean(busyMap.routerMode)}
                  onClick={() => void saveRouter({ mode: m }, "routerMode")}
                >
                  {lbl}
                </button>
              );
            })}
          </div>

          <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
            {presets.map((p) => {
              const saved = router?.saved_key_providers?.includes(p.id);
              return (
                <button
                  key={p.id}
                  className={`pill-btn ${providerId === p.id ? "primary" : ""}`}
                  style={{ fontSize: 11, padding: "5px 10px" }}
                  onClick={() => selectProvider(p)}
                >
                  {p.name} {saved ? "✓" : ""}
                </button>
              );
            })}
          </div>

          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
            <input
              className="field-input"
              placeholder="Base URL (https://.../v1)"
              value={baseUrl}
              onChange={(e) => setBaseUrl(e.target.value)}
            />
            <input
              className="field-input"
              type="password"
              placeholder={
                hasSavedKeyForActive
                  ? `${activePreset?.name || providerId} Key 已儲存（留空維持不變）`
                  : activePreset?.key_placeholder || "貼上外部 API Key"
              }
              value={apiKey}
              onChange={(e) => setApiKey(e.target.value)}
            />
          </div>

          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
            <select
              className="field-select"
              value={(activePreset?.models || []).includes(modelName) ? modelName : "__custom__"}
              onChange={(e) => {
                if (e.target.value !== "__custom__") setModelName(e.target.value);
              }}
            >
              {(activePreset?.models || []).map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
              <option value="__custom__">（右側自訂模型 ID）</option>
            </select>
            <input
              className="field-input"
              placeholder="模型 ID（可自由輸入任意支援模型）"
              value={modelName}
              onChange={(e) => setModelName(e.target.value)}
            />
          </div>

          <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap", fontSize: 12 }}>
            {hasSavedKeyForActive ? (
              <span className="status-badge online">
                ✅ {activePreset?.name || providerId} Key 已儲存：
                <code>{router?.saved_key_masks?.[providerId] || router?.cloud_key_masked || "••••••••"}</code>
              </span>
            ) : (
              <span className="status-badge">⚠️ {activePreset?.name || providerId} 尚未儲存 API Key</span>
            )}
            {hasUnsavedRouterChanges && (
              <span className="status-badge" style={{ color: "var(--warn)", borderColor: "var(--warn)" }}>
                ● 有未儲存變更（點「測試連線」將優先以目前輸入框參數實測）
              </span>
            )}
          </div>

          <div style={{ display: "flex", gap: 8, alignItems: "center", justifyContent: "space-between", flexWrap: "wrap" }}>
            <label style={{ fontSize: 12, display: "flex", alignItems: "center", gap: 6 }}>
              <input
                type="checkbox"
                disabled={Boolean(busyMap.routerFallback)}
                checked={router?.fallback_on_refusal ?? true}
                onChange={(e) => void saveRouter({ fallback_on_refusal: e.target.checked }, "routerFallback")}
              />
              外部 API 拒答或 429 限流時自動切回本地（目前作用中：{router?.local_backend ? router.local_backend.backend : "未啟動"}）
            </label>
            <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
              {activePreset?.signup_url && (
                <button
                  className="pill-btn"
                  style={{ fontSize: 11 }}
                  onClick={() => void openExternalUrl(activePreset.signup_url)}
                >
                  <ExternalLink size={11} /> 取得免費 Key
                </button>
              )}
              <button className="pill-btn" disabled={Boolean(busyMap.testApi)} onClick={testCloudApi}>
                <Wifi size={12} /> {busyMap.testApi ? "測試中..." : "測試連線"}
              </button>
              <button
                className="pill-btn primary"
                disabled={Boolean(busyMap.saveRouter)}
                onClick={async () => {
                  const patch: Record<string, unknown> = {
                    provider_id: providerId,
                    cloud_base_url: baseUrl.trim(),
                    cloud_model: modelName.trim(),
                  };
                  if (apiKey.trim()) patch.cloud_api_key = apiKey.trim();
                  const ok = await saveRouter(patch, "saveRouter");
                  if (ok) setApiKey("");
                }}
              >
                {busyMap.saveRouter ? "儲存中..." : "儲存外部 API"}
              </button>
            </div>
          </div>
          {testMsg && <div style={{ fontSize: 12, color: "var(--accent-2)" }}>{testMsg}</div>}
        </section>
      )}

      {/* TAB 3: Permission Firewall + Backup Computer-Use MCP */}
      {subTab === "guard" && (
        <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
          <section className="glass card" style={{ padding: "18px 20px", gap: 12 }}>
            <div className="card-head">
              <div>
                <h3 className="card-title">🖱️ Windows Computer-Use MCP（備援鍵鼠與無障礙樹）</h3>
                <p className="card-sub">
                  整合 agent-desktop + 截圖座標點擊 + Win32 中文輸入；所有動作過防火牆，連按兩下 Esc 急停
                </p>
              </div>
              <span className={`status-badge ${cu?.running ? "online" : ""}`}>
                {cu?.running ? `ONLINE :${cu.port}` : "OFFLINE"}
              </span>
            </div>
            <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
              <button
                className={`pill-btn ${cu?.running ? "" : "primary"}`}
                disabled={Boolean(busyMap.cu)}
                onClick={toggleComputerUse}
              >
                {cu?.running ? <Square size={13} /> : <MousePointerClick size={13} />}
                {busyMap.cu ? "切換中..." : cu?.running ? "停止鍵鼠 MCP" : "啟動鍵鼠 MCP"}
              </button>
              <code style={{ fontSize: 12, padding: "4px 8px", borderRadius: 6, background: "rgba(0,0,0,0.28)" }}>
                {cu?.url || "http://127.0.0.1:8776/mcp"}
              </code>
              <button className="pill-btn" onClick={() => copyText(cu?.url || "http://127.0.0.1:8776/mcp")}>
                <Copy size={12} /> 複製 MCP
              </button>
              <span style={{ fontSize: 12, color: "var(--fg-muted)" }}>
                agent-desktop：{cu?.agent_desktop_installed ? "✅ 已就緒" : "⚠️ 未安裝"}
              </span>
            </div>
          </section>

          <section className="glass card" style={{ padding: "18px 20px", gap: 12 }}>
            <div className="card-head">
              <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                <ShieldCheck size={18} color="var(--accent-2)" />
                <div>
                  <h3 className="card-title">🛡️ 權限防火牆矩陣（勾選開放範圍，零魔改罩住 Hermes 與工具）</h3>
                  <p className="card-sub">唯讀預設放行；修改電腦、寫入 E/F 槽、改 SOUL、裝 Skill/MCP、鏡頭與鍵鼠皆可控管</p>
                </div>
              </div>
            </div>

            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
              {(guard?.catalog || []).map((cap) => {
                const cur = guard?.permissions?.[cap.id] || (cap.default as "deny" | "ask" | "allow");
                const permBusy = Boolean(busyMap[`perm:${cap.id}`]);
                return (
                  <div
                    key={cap.id}
                    className="disk-tile"
                    style={{ padding: "10px 12px", display: "flex", justifyContent: "space-between", alignItems: "center", gap: 10 }}
                  >
                    <div style={{ minWidth: 0 }}>
                      <div style={{ fontWeight: 600, fontSize: 13 }}>{cap.label}</div>
                      <div style={{ fontSize: 11, color: "var(--fg-muted)", marginTop: 2 }}>{cap.desc}</div>
                    </div>
                    <div style={{ display: "inline-flex", gap: 4, flexShrink: 0 }}>
                      {(
                        [
                          ["deny", "🔒 鎖死"],
                          ["ask", "✋ 需同意"],
                          ["allow", "🔓 放行"],
                        ] as const
                      ).map(([m, txt]) => (
                        <button
                          key={m}
                          className={`pill-btn ${cur === m ? "primary" : ""}`}
                          disabled={permBusy}
                          style={{ padding: "4px 8px", fontSize: 11 }}
                          onClick={() => setPerm(cap.id, m)}
                        >
                          {txt}
                        </button>
                      ))}
                    </div>
                  </div>
                );
              })}
            </div>
          </section>
        </div>
      )}

      {/* TAB 4: Nova Instant Chat (dual-brain routing + built-in media/web tools) */}
      {subTab === "chat" && (
        <section className="glass card nova-chat-shell">
          <div className="nova-chat-head">
            <div className="nova-chat-head-info">
              <MessageSquare size={16} color="var(--accent-2)" />
              <span>走 Nova 雙腦路由（日常外部 API ↔ 拒答或 `/local` 切本地無審查）＋ 內建生圖/生片/聯網工具</span>
            </div>
            <div style={{ display: "flex", gap: 6, flexShrink: 0 }}>
              <button
                type="button"
                className="pill-btn"
                style={{ padding: "5px 11px", fontSize: 11.5 }}
                onClick={() => void loadChatHistory()}
              >
                <RefreshCw size={12} /> 同步紀錄
              </button>
              <button
                type="button"
                className="pill-btn nova-chat-clear-btn"
                disabled={Boolean(busyMap.novaChatClear || busyMap.novaChat)}
                style={{ padding: "5px 11px", fontSize: 11.5 }}
                onClick={clearNovaChat}
              >
                <Trash2 size={12} /> 清空對話
              </button>
            </div>
          </div>

          <div className="nova-chat-stream">
            {chatMsgs.length === 0 && !busyMap.novaChat && (
              <div className="nova-chat-empty">
                <Sparkles size={26} color="var(--accent-2)" />
                <div className="nova-chat-empty-title">嗨，我是 {persona.name || "Nova"}，想聊什麼或要我幫你生成什麼？</div>
                <div className="nova-chat-empty-sub">
                  可以直接叫我畫圖、做影片、查電腦狀態或聯網搜尋；想切到本地無審查模型，在開頭加上 <code>/local </code> 即可。
                </div>
              </div>
            )}

            {chatMsgs.map((msg, idx) => {
              const isUser = msg.role === "user";
              return (
                <div key={`${msg.role}-${idx}-${msg.created_at || ""}`} className={`nova-chat-row ${isUser ? "user" : "assistant"}`}>
                  <div className={`nova-chat-bubble ${isUser ? "user" : "assistant"}`}>
                    {!isUser && (msg.route_used || (msg.tool_events && msg.tool_events.length > 0)) && (
                      <div className="nova-chat-meta-row">
                        {msg.route_used && <span className="nova-chat-route-pill">{msg.route_used}</span>}
                        {msg.tool_events?.map((ev, eIdx) => (
                          <span key={eIdx} className="nova-chat-tool-pill">
                            {ev}
                          </span>
                        ))}
                      </div>
                    )}

                    {msg.content && <div className="nova-chat-text">{msg.content}</div>}

                    {msg.media && msg.media.length > 0 && (
                      <div className="nova-chat-media-grid">
                        {msg.media.map((m, mIdx) => {
                          const src = resolveMediaUrl(m.url);
                          return (
                            <div key={`${m.filename || mIdx}`} className="nova-chat-media-card">
                              {m.kind === "video" ? (
                                <video src={src} controls loop playsInline preload="metadata" />
                              ) : (
                                <button
                                  type="button"
                                  className="nova-chat-img-btn"
                                  title="點一下放大預覽"
                                  onClick={() => setChatLightbox({ url: src, prompt: m.prompt || m.filename })}
                                >
                                  <img src={src} alt={m.prompt || m.filename} loading="lazy" />
                                </button>
                              )}
                              {(m.model_name || m.secs) && (
                                <div className="nova-chat-media-cap">
                                  <span>{m.model_name || (m.kind === "video" ? "影片" : "圖片")}</span>
                                  {typeof m.secs === "number" && m.secs > 0 && <span>{m.secs.toFixed(1)}s</span>}
                                </div>
                              )}
                            </div>
                          );
                        })}
                      </div>
                    )}

                    {msg.created_at && <div className="nova-chat-time">{msg.created_at}</div>}
                  </div>
                </div>
              );
            })}

            {busyMap.novaChat && (
              <div className="nova-chat-row assistant">
                <div className="nova-chat-bubble assistant nova-chat-thinking">
                  <Loader2 size={14} className="media-spin" />
                  <span>{persona.name || "Nova"} 思考／生成中…（生圖或影片可能需要數十秒至數分鐘）</span>
                </div>
              </div>
            )}

            {chatError && <div className="nova-chat-error">⚠️ {chatError}</div>}
            <div ref={chatEndRef} />
          </div>

          <div className="nova-chat-quick-row">
            {NOVA_QUICK_PROMPTS.map((q) => (
              <button
                key={q.label}
                type="button"
                className="nova-chat-quick-pill"
                onClick={() => fillQuickPrompt(q.value)}
              >
                {q.label}
              </button>
            ))}
          </div>

          <div className="nova-chat-composer">
            <textarea
              ref={chatInputRef}
              className="field-textarea nova-chat-input"
              rows={2}
              placeholder="輸入訊息給 Nova…（Enter 送出，Shift+Enter 換行，加 /local 可強制切本地無審查）"
              value={chatInput}
              disabled={Boolean(busyMap.novaChat)}
              onChange={(e) => setChatInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                  e.preventDefault();
                  void sendNovaChat();
                }
              }}
            />
            <button
              type="button"
              className="pill-btn primary nova-chat-send-btn"
              disabled={Boolean(busyMap.novaChat) || !chatInput.trim()}
              onClick={() => void sendNovaChat()}
            >
              {busyMap.novaChat ? <Loader2 size={15} className="media-spin" /> : <Send size={15} />}
              <span>{busyMap.novaChat ? "生成中" : "送出"}</span>
            </button>
          </div>
        </section>
      )}

      {chatLightbox && (
        <div className="modal-backdrop" onClick={() => setChatLightbox(null)}>
          <div className="glass-strong media-lightbox" onClick={(e) => e.stopPropagation()}>
            <button
              type="button"
              className="media-lightbox-close"
              aria-label="關閉預覽"
              onClick={() => setChatLightbox(null)}
            >
              <X size={18} />
            </button>
            <img src={chatLightbox.url} alt={chatLightbox.prompt || "預覽"} />
            {chatLightbox.prompt && (
              <div className="media-lightbox-caption">
                <div style={{ fontSize: 12.5 }}>{chatLightbox.prompt}</div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
