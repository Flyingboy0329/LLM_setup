import React, { useEffect, useRef, useState } from "react";
import { ArrowLeft, Bell, Edit2, Play, Plus, Search, Send, Trash2, X } from "lucide-react";
import { apiGet, apiPost } from "../api/sidecar";

interface ModelOption {
  engine: string;
  label: string;
  value: string;
  reason?: string;
}

interface Channel {
  id?: string;
  name: string;
  type: string;
  config?: Record<string, string>;
}

interface InstalledModel {
  name: string;
  path: string;
  kind: string;
  size_gb: number;
}

interface TaskResult {
  timestamp?: string;
  time?: string;
  ok?: boolean;
  output?: string;
  content?: string;
  text?: string;
}

interface ScheduleTask {
  id?: string;
  name: string;
  prompt: string;
  enabled: boolean;
  schedule_type?: string;
  time_str?: string;
  time?: string;
  weekday?: number;
  interval_minutes?: number;
  model_mode?: string;
  custom_api_base?: string;
  custom_api_key?: string;
  custom_api_model?: string;
  allow_web?: boolean;
  allow_mcp?: boolean;
  auto_start_local?: boolean;
  auto_stop_after?: boolean;
  save_result?: boolean;
  notify_on_fail?: boolean;
  channel_ids?: string[];
  last_status?: string;
  results?: TaskResult[];
}

const WEEKDAYS = ["週一", "週二", "週三", "週四", "週五", "週六", "週日"] as const;

function getTaskTimeStr(t: ScheduleTask): string {
  return (t.time_str || t.time || "08:30").trim() || "08:30";
}

function formatScheduleBadge(t: ScheduleTask): string {
  const stype = t.schedule_type || "daily";
  if (stype === "interval") {
    const mins = Math.max(1, Number(t.interval_minutes) || 60);
    return `每隔 ${mins} 分鐘`;
  }
  const ts = getTaskTimeStr(t);
  if (stype === "weekly") {
    const wd = ((Number(t.weekday) || 0) % 7 + 7) % 7;
    return `每${WEEKDAYS[wd]} ${ts}`;
  }
  if (stype === "once") {
    return `僅一次 ${ts}`;
  }
  return `每天 ${ts}`;
}

const CHANNEL_TYPES: [string, string][] = [
  ["telegram", "[即時通訊]  Telegram"],
  ["discord", "[即時通訊]  Discord Webhook"],
  ["line", "[即時通訊]  LINE Messaging API"],
  ["slack", "[即時通訊]  Slack Webhook"],
  ["ntfy", "[手機推播]  ntfy.sh (Android / iOS)"],
  ["bark", "[手機推播]  Bark (iPhone 通知)"],
  ["email", "[長文信箱]  Email (Gmail SMTP)"],
  ["webhook", "[開發擴充]  自定義 Webhook (JSON)"],
];

const CHANNEL_FIELDS: Record<string, { key: string; label: string; placeholder: string; password?: boolean; tgLookup?: boolean }[]> = {
  telegram: [
    { key: "bot_token", label: "Bot Token", placeholder: "123456789:AAE..." },
    { key: "chat_id", label: "Chat ID", placeholder: "例如：5491878274", tgLookup: true },
    { key: "api_base", label: "API 地址（選填）", placeholder: "預設 https://api.telegram.org" },
  ],
  discord: [
    { key: "webhook_url", label: "Discord Webhook URL", placeholder: "https://discord.com/api/webhooks/..." },
  ],
  line: [
    { key: "channel_token", label: "Channel Access Token", placeholder: "貼上 LINE Messaging API Long-lived Token", password: true },
    { key: "user_id", label: "目標 User ID / Group ID", placeholder: "Uxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx" },
  ],
  slack: [
    { key: "webhook_url", label: "Slack Incoming Webhook URL", placeholder: "https://hooks.slack.com/services/..." },
  ],
  ntfy: [
    { key: "server_url", label: "Server URL", placeholder: "https://ntfy.sh" },
    { key: "topic", label: "Topic 名稱", placeholder: "例如：ahpan-ai-daily-alerts" },
  ],
  bark: [
    { key: "bark_url", label: "Bark 推播網址", placeholder: "https://api.day.app/你的Key/" },
  ],
  email: [
    { key: "smtp_host", label: "SMTP 主機", placeholder: "smtp.gmail.com" },
    { key: "smtp_port", label: "SMTP Port", placeholder: "465" },
    { key: "sender_email", label: "寄件信箱", placeholder: "yourname@gmail.com" },
    { key: "app_password", label: "應用程式密碼 (App Password)", placeholder: "16 碼應用程式密碼", password: true },
    { key: "recipient_email", label: "收件信箱", placeholder: "留空則寄給自己" },
  ],
  webhook: [
    { key: "webhook_url", label: "Webhook URL", placeholder: "https://your-endpoint.example.com/hook" },
    { key: "auth_header", label: "Authorization Header（選填）", placeholder: "Bearer xxx", password: true },
  ],
};

const PRESETS = [
  { label: "每日 AI 新聞", name: "每日 AI 科技晨報", prompt: "搜尋過去 24 小時最重要的 AI 與開源模型動態，整理成 5 點重點摘要。", time_str: "08:30" },
  { label: "天氣與穿衣", name: "每日天氣與穿衣建議", prompt: "查詢今日台北天氣預報與降雨機率，給出簡短穿衣與帶傘建議。", time_str: "07:30" },
  { label: "匯率 / 金價", name: "每日匯率與金價追蹤", prompt: "查詢今日美元/台幣匯率與國際金價走勢，簡要分析。", time_str: "09:00" },
  { label: "每週總結提醒", name: "每週工作回顧提醒", prompt: "提醒我整理本週研發進度與下週優先事項。", time_str: "18:00" },
];

export const SchedulePage: React.FC = () => {
  const [tasks, setTasks] = useState<ScheduleTask[]>([]);
  const [channels, setChannels] = useState<Channel[]>([]);
  const [installedModels, setInstalledModels] = useState<InstalledModel[]>([]);
  const [modelOptions, setModelOptions] = useState<ModelOption[]>([]);
  const [editing, setEditing] = useState<ScheduleTask | null>(null);
  const [intervalText, setIntervalText] = useState<string>("60");
  const [viewingResults, setViewingResults] = useState<ScheduleTask | null>(null);
  const [channelsModalOpen, setChannelsModalOpen] = useState(false);
  const [editingChannel, setEditingChannel] = useState<Channel | null>(null);
  const [toast, setToast] = useState("");
  const [savingTask, setSavingTask] = useState(false);
  const [runningTaskId, setRunningTaskId] = useState<string | null>(null);
  const [testingChannel, setTestingChannel] = useState(false);

  const toastTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const showToast = (msg: string) => {
    setToast(msg);
    if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
    toastTimerRef.current = setTimeout(() => {
      setToast("");
      toastTimerRef.current = null;
    }, 3800);
  };

  useEffect(() => {
    return () => {
      if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
    };
  }, []);

  const loadSchedule = async () => {
    const res = await apiGet<{ tasks: ScheduleTask[]; channels: Channel[]; model_options?: ModelOption[] }>("/api/schedule");
    if (!res) return null;
    setTasks(res.tasks || []);
    setChannels(res.channels || []);
    if (Array.isArray(res.model_options)) setModelOptions(res.model_options);
    return res;
  };

  useEffect(() => {
    void loadSchedule();
    apiGet<{ installed: InstalledModel[] }>("/api/models").then((res) => {
      if (res?.installed) setInstalledModels(res.installed);
    });
  }, []);

  const openNew = () => {
    setIntervalText("60");
    setEditing({
      name: "",
      prompt: "",
      enabled: true,
      schedule_type: "daily",
      time_str: "08:30",
      weekday: 0,
      interval_minutes: 60,
      model_mode: "active_local",
      allow_web: true,
      allow_mcp: true,
      auto_start_local: true,
      auto_stop_after: true,
      save_result: true,
      notify_on_fail: true,
      channel_ids: channels.length && channels[0].id ? [channels[0].id] : [],
    });
  };

  const openEdit = (t: ScheduleTask) => {
    const mins = Math.max(1, Number(t.interval_minutes) || 60);
    setIntervalText(String(mins));
    setEditing({
      ...t,
      schedule_type: t.schedule_type || "daily",
      time_str: getTaskTimeStr(t),
      weekday: ((Number(t.weekday) || 0) % 7 + 7) % 7,
      interval_minutes: mins,
    });
  };

  const saveTask = async (shouldRunNow = false) => {
    if (!editing || savingTask) return;
    setSavingTask(true);
    try {
      const normalizedTime = (editing.time_str || editing.time || "08:30").trim() || "08:30";
      const normalizedInterval = Math.max(1, parseInt(intervalText, 10) || editing.interval_minutes || 60);
      const normalizedWeekday = ((Number(editing.weekday) || 0) % 7 + 7) % 7;
      const payload: ScheduleTask = {
        ...editing,
        time_str: normalizedTime,
        time: normalizedTime,
        weekday: normalizedWeekday,
        interval_minutes: normalizedInterval,
      };

      const res = await apiPost<{
        ok: boolean;
        id?: string;
        error?: string;
        store?: { tasks: ScheduleTask[]; channels: Channel[] };
      }>("/api/schedule/save", payload);

      if (!res?.ok || !res.store) {
        showToast(`❌ 儲存任務失敗：${res?.error || "後端 Sidecar (:18770) 無回應"}`);
        return;
      }

      setTasks(res.store.tasks || []);
      setChannels(res.store.channels || []);

      if (shouldRunNow) {
        const targetId = res.id || editing.id || res.store.tasks[res.store.tasks.length - 1]?.id;
        if (targetId) {
          const runRes = await apiPost<{ ok: boolean; error?: string }>("/api/schedule/run_now", { id: targetId });
          if (runRes?.ok) {
            showToast(`▶ 已儲存並觸發背景執行：${payload.name || targetId}`);
          } else {
            showToast(`⚠ 任務已儲存，但立即執行失敗：${runRes?.error || "可能有其他排程執行中"}`);
          }
        }
      } else {
        showToast(`✓ 已儲存定時任務：${payload.name || "未命名任務"}`);
      }
      setEditing(null);
    } finally {
      setSavingTask(false);
    }
  };

  const toggleTask = async (id: string, enabled: boolean) => {
    const res = await apiPost<{ ok: boolean; error?: string; store?: { tasks: ScheduleTask[] } }>("/api/schedule/toggle", {
      id,
      enabled,
    });
    if (res?.ok && res.store) {
      setTasks(res.store.tasks || []);
    } else {
      showToast(`❌ 切換狀態失敗：${res?.error || "Sidecar 無回應"}`);
    }
  };

  const deleteTask = async (id: string) => {
    const res = await apiPost<{ ok: boolean; error?: string; store?: { tasks: ScheduleTask[] } }>("/api/schedule/delete", {
      id,
    });
    if (res?.ok && res.store) {
      setTasks(res.store.tasks || []);
    } else {
      showToast(`❌ 刪除任務失敗：${res?.error || "Sidecar 無回應"}`);
    }
  };

  const runNow = async (task: ScheduleTask) => {
    if (!task.id || runningTaskId === task.id) return;
    setRunningTaskId(task.id);
    try {
      const res = await apiPost<{ ok: boolean; error?: string }>("/api/schedule/run_now", { id: task.id });
      if (res?.ok) {
        showToast(`▶ 已送出背景執行：${task.name}（可至「執行」日誌或稍後點「檢視結果」查看）`);
      } else {
        showToast(`⚠ 無法啟動執行：${res?.error || "可能已有排程任務正在執行或 Sidecar 無回應"}`);
      }
    } finally {
      setRunningTaskId(null);
    }
  };

  const openResults = async (task: ScheduleTask) => {
    // Re-fetch latest schedule store before displaying results so recent background runs appear immediately
    const fresh = await loadSchedule();
    const updated = fresh?.tasks?.find((t) => t.id === task.id) || task;
    setViewingResults(updated);
  };

  const saveChannel = async () => {
    if (!editingChannel) return;
    const payload = {
      ...editingChannel,
      name: editingChannel.name.trim() || `${editingChannel.type} 渠道`,
      config: editingChannel.config || {},
    };
    const res = await apiPost<{ ok: boolean; error?: string; store?: { channels: Channel[] } }>(
      "/api/schedule/channels/save",
      payload
    );
    if (res?.ok && res.store) {
      setChannels(res.store.channels || []);
      setEditingChannel(null);
      showToast("✓ 已儲存推送渠道");
    } else {
      showToast(`❌ 儲存推送渠道失敗：${res?.error || "Sidecar 無回應"}`);
    }
  };

  const deleteChannel = async (id?: string) => {
    if (!id) return;
    const res = await apiPost<{ ok: boolean; error?: string; store?: { channels: Channel[] } }>(
      "/api/schedule/channels/delete",
      { id }
    );
    if (res?.ok && res.store) {
      setChannels(res.store.channels || []);
    } else {
      showToast(`❌ 刪除渠道失敗：${res?.error || "Sidecar 無回應"}`);
    }
  };

  const testChannel = async (ch: Channel) => {
    if (testingChannel) return;
    setTestingChannel(true);
    try {
      const res = await apiPost<{ ok: boolean; message?: string }>("/api/schedule/channels/test", ch, 30000);
      showToast(res?.ok ? `✅ 測試推播成功：${ch.name || ch.type}` : `❌ 推播失敗：${res?.message || "請檢查設定或網路連線"}`);
    } finally {
      setTestingChannel(false);
    }
  };

  const lookupTelegramChatId = async () => {
    if (!editingChannel) return;
    const cfg = editingChannel.config || {};
    const res = await apiPost<{ ok: boolean; chat_id: string; message: string }>(
      "/api/schedule/channels/tg_lookup",
      {
        bot_token: cfg.bot_token || "",
        api_base: cfg.api_base || "",
      },
      20000
    );
    if (res?.ok && res.chat_id) {
      setEditingChannel({
        ...editingChannel,
        config: { ...cfg, chat_id: res.chat_id },
      });
      showToast(`✅ 查詢成功：Chat ID = ${res.chat_id}`);
    } else {
      showToast(`⚠ ${res?.message || "查詢失敗，請先傳送一則訊息給 Bot 後再試"}`);
    }
  };

  if (editing) {
    const chIds = editing.channel_ids || [];
    const stype = editing.schedule_type || "daily";
    return (
      <div className="bento-grid">
        <section className="glass card span-12">
          <div className="card-head">
            <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
              <button className="pill-btn" onClick={() => setEditing(null)}>
                <ArrowLeft size={13} /> 返回
              </button>
              <h2 className="card-title" style={{ fontSize: 17 }}>
                {editing.id ? "編輯定時任務" : "新建定時任務"}
              </h2>
            </div>
          </div>

          {toast && <div className="disk-tile" style={{ color: "var(--accent-2)", fontSize: 12 }}>{toast}</div>}

          <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
            {PRESETS.map((p) => (
              <button
                key={p.label}
                className="pill-btn"
                onClick={() => setEditing({ ...editing, name: p.name, prompt: p.prompt, time_str: p.time_str })}
              >
                {p.label}
              </button>
            ))}
          </div>

          <label style={{ display: "flex", flexDirection: "column", gap: 6, fontSize: 12 }}>
            任務名稱
            <input
              className="field-input"
              value={editing.name}
              onChange={(e) => setEditing({ ...editing, name: e.target.value })}
            />
          </label>

          <label style={{ display: "flex", flexDirection: "column", gap: 6, fontSize: 12 }}>
            讓模型做什麼 (Prompt)
            <textarea
              className="field-textarea"
              rows={5}
              value={editing.prompt}
              onChange={(e) => setEditing({ ...editing, prompt: e.target.value })}
            />
          </label>

          <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
            <span style={{ fontSize: 12, color: "var(--fg-muted)" }}>什麼時候執行：</span>
            {([
              ["daily", "每天"],
              ["weekly", "每週"],
              ["interval", "每隔一段時間"],
              ["once", "僅一次"],
            ] as const).map(([val, lbl]) => (
              <button
                key={val}
                className={`pill-btn ${stype === val ? "primary" : ""}`}
                onClick={() => setEditing({ ...editing, schedule_type: val })}
              >
                {lbl}
              </button>
            ))}

            {stype === "weekly" && (
              <select
                className="field-select"
                value={editing.weekday ?? 0}
                onChange={(e) => setEditing({ ...editing, weekday: Number(e.target.value) })}
              >
                {WEEKDAYS.map((lbl, idx) => (
                  <option key={idx} value={idx}>
                    {lbl}
                  </option>
                ))}
              </select>
            )}

            {stype === "interval" ? (
              <label style={{ display: "inline-flex", alignItems: "center", gap: 6, fontSize: 12, color: "var(--fg-muted)" }}>
                每
                <input
                  className="field-input"
                  type="number"
                  min={1}
                  max={10080}
                  style={{ width: 84, textAlign: "center" }}
                  value={intervalText}
                  onChange={(e) => {
                    setIntervalText(e.target.value);
                    const parsed = parseInt(e.target.value, 10);
                    if (!Number.isNaN(parsed) && parsed >= 1) {
                      setEditing({ ...editing, interval_minutes: parsed });
                    }
                  }}
                  onBlur={() => {
                    const parsed = Math.max(1, parseInt(intervalText, 10) || 60);
                    setIntervalText(String(parsed));
                    setEditing({ ...editing, interval_minutes: parsed });
                  }}
                />
                分鐘執行一次
              </label>
            ) : (
              <input
                className="field-input"
                style={{ width: 96, textAlign: "center" }}
                placeholder="HH:MM"
                value={editing.time_str ?? editing.time ?? "08:30"}
                onChange={(e) => setEditing({ ...editing, time_str: e.target.value })}
              />
            )}
          </div>

          {/* Model Selector matching original PyQt6 */}
          <label style={{ display: "flex", flexDirection: "column", gap: 6, fontSize: 12 }}>
            用哪個模型
            <select
              className="field-select"
              value={editing.model_mode || "active_local"}
              onChange={(e) => setEditing({ ...editing, model_mode: e.target.value })}
            >
              <option value="active_local">跟目前執行的本地模型一樣 (Localhost API)</option>
              <option value="custom_api">使用自訂 OpenAI 相容 API (不佔顯示卡)</option>
              {modelOptions.length > 0
                ? modelOptions.map((opt) => (
                    <option key={opt.value} value={opt.value} title={opt.reason || ""}>
                      {opt.label}
                    </option>
                  ))
                : installedModels.map((m) => {
                    const drive = m.path && m.path.length >= 2 && m.path[1] === ":" ? `[${m.path.slice(0, 2)}] ` : "";
                    const engineLabel = m.kind === "llama" ? "llama.cpp" : m.kind;
                    return (
                      <option key={m.path} value={`auto:${m.kind}:${m.path}`}>
                        [自動指派 {engineLabel}] {drive}
                        {m.name} ({m.size_gb.toFixed(1)} GB)
                      </option>
                    );
                  })}
            </select>
          </label>

          {editing.model_mode === "custom_api" && (
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 8 }}>
              <input
                className="field-input"
                placeholder="API Base URL (如 https://api.openai.com/v1)"
                value={editing.custom_api_base || ""}
                onChange={(e) => setEditing({ ...editing, custom_api_base: e.target.value })}
              />
              <input
                className="field-input"
                type="password"
                placeholder="API Key"
                value={editing.custom_api_key || ""}
                onChange={(e) => setEditing({ ...editing, custom_api_key: e.target.value })}
              />
              <input
                className="field-input"
                placeholder="Model Name (如 gpt-4o-mini)"
                value={editing.custom_api_model || ""}
                onChange={(e) => setEditing({ ...editing, custom_api_model: e.target.value })}
              />
            </div>
          )}

          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8, fontSize: 12.5 }}>
            <label><input type="checkbox" checked={editing.allow_web ?? true} onChange={(e) => setEditing({ ...editing, allow_web: e.target.checked })} /> 允許聯網搜尋、讀取網頁</label>
            <label><input type="checkbox" checked={editing.allow_mcp ?? true} onChange={(e) => setEditing({ ...editing, allow_mcp: e.target.checked })} /> 允許使用 MCP 工具</label>
            <label><input type="checkbox" checked={editing.auto_start_local ?? true} onChange={(e) => setEditing({ ...editing, auto_start_local: e.target.checked })} /> 本地模型沒執行時自動啟動</label>
            <label><input type="checkbox" checked={editing.auto_stop_after ?? true} onChange={(e) => setEditing({ ...editing, auto_stop_after: e.target.checked })} /> 自動啟動的模型跑完後關閉</label>
            <label><input type="checkbox" checked={editing.save_result ?? true} onChange={(e) => setEditing({ ...editing, save_result: e.target.checked })} /> 結果同時儲存到任務結果紀錄</label>
            <label><input type="checkbox" checked={editing.notify_on_fail ?? true} onChange={(e) => setEditing({ ...editing, notify_on_fail: e.target.checked })} /> 失敗時也推送通知</label>
          </div>

          <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
            <span style={{ fontSize: 12, color: "var(--fg-muted)" }}>推送到：</span>
            {channels.map((c) => {
              const cid = c.id || "";
              const active = chIds.includes(cid);
              return (
                <button
                  key={cid}
                  className={`pill-btn ${active ? "primary" : ""}`}
                  onClick={() =>
                    setEditing({
                      ...editing,
                      channel_ids: active ? chIds.filter((x) => x !== cid) : [...chIds, cid],
                    })
                  }
                >
                  {c.name}
                </button>
              );
            })}
            <button className="pill-btn" onClick={() => setChannelsModalOpen(true)}>管理推送渠道</button>
          </div>

          <div style={{ display: "flex", justifyContent: "flex-end", gap: 8, marginTop: 6 }}>
            <button className="pill-btn" disabled={savingTask} onClick={() => setEditing(null)}>取消</button>
            <button className="pill-btn" disabled={savingTask} onClick={() => void saveTask(true)}>
              {savingTask ? "儲存中..." : "儲存並立即執行一次"}
            </button>
            <button className="pill-btn primary" disabled={savingTask} onClick={() => void saveTask(false)}>
              {savingTask ? "儲存中..." : "儲存"}
            </button>
          </div>
        </section>
      </div>
    );
  }

  return (
    <div className="bento-grid">
      <section className="glass card span-12">
        <div className="card-head">
          <div>
            <h2 className="card-title" style={{ fontSize: 18 }}>
              ⏰ 定時任務 <span style={{ fontSize: 12, color: "var(--ok)", fontWeight: 500 }}>[nanobot Agent 核心已就緒]</span>
            </h2>
            <p className="card-sub">
              到時間自動讓模型完成任務，結果推送到手機。軟體開啟期間自動執行；錯過任務開啟後 12 小時內補跑一次。
            </p>
          </div>
          <div style={{ display: "flex", gap: 8 }}>
            <button className="pill-btn" onClick={() => setChannelsModalOpen(true)}>
              <Bell size={13} /> 推送渠道 ({channels.length})
            </button>
            <button className="pill-btn primary" onClick={openNew}>
              <Plus size={13} /> 新建任務
            </button>
          </div>
        </div>

        {toast && <div className="disk-tile" style={{ color: "var(--accent-2)", fontSize: 12 }}>{toast}</div>}

        <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          {tasks.map((t) => {
            const chNames = (t.channel_ids || [])
              .map((cid) => channels.find((c) => c.id === cid)?.name)
              .filter(Boolean)
              .join(", ");
            return (
              <div key={t.id} className="disk-tile" style={{ gap: 8 }}>
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                    <strong style={{ fontSize: 14 }}>{t.name || "未命名任務"}</strong>
                    <span className="status-badge" style={{ color: "var(--accent-2)" }}>
                      {formatScheduleBadge(t)}
                    </span>
                  </div>
                  <button
                    className="pill-btn"
                    style={{
                      color: t.enabled !== false ? "var(--ok)" : "var(--fg-muted)",
                      borderColor: t.enabled !== false ? "var(--ok)" : "var(--glass-border)",
                    }}
                    onClick={() => t.id && void toggleTask(t.id, !(t.enabled !== false))}
                  >
                    {t.enabled !== false ? "● 啟用中" : "○ 已暫停"}
                  </button>
                </div>

                <div style={{ fontSize: 12, color: "var(--fg-muted)" }}>{(t.prompt || "").slice(0, 140)}</div>
                <div style={{ fontSize: 11.5, color: "var(--fg-muted)" }}>
                  推送到 {chNames || "僅儲存在本機"} · {t.last_status || "尚未執行"}
                </div>

                <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                  <button
                    className="pill-btn primary"
                    disabled={Boolean(t.id && runningTaskId === t.id)}
                    onClick={() => void runNow(t)}
                  >
                    <Play size={12} /> {t.id && runningTaskId === t.id ? "送出中..." : "立即執行"}
                  </button>
                  <button className="pill-btn" onClick={() => openEdit(t)}>
                    <Edit2 size={12} /> 編輯
                  </button>
                  <button className="pill-btn" onClick={() => void openResults(t)}>
                    檢視結果 ({(t.results || []).length})
                  </button>
                  <button className="pill-btn" onClick={() => t.id && void deleteTask(t.id)}>
                    <Trash2 size={12} /> 刪除
                  </button>
                </div>
              </div>
            );
          })}
          {tasks.length === 0 && <p className="card-sub">目前尚無定時 AI Agent 任務，點右上角「新建任務」開始設定。</p>}
        </div>
      </section>

      {/* Task Results Viewer Modal */}
      {viewingResults && (
        <div className="modal-backdrop" onClick={() => setViewingResults(null)}>
          <div className="glass-strong modal-card" style={{ width: "min(780px, 100%)" }} onClick={(e) => e.stopPropagation()}>
            <div className="card-head">
              <h3 className="card-title">📋 任務執行紀錄：{viewingResults.name}</h3>
              <button className="win-btn" onClick={() => setViewingResults(null)}><X size={14} /></button>
            </div>
            <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              {(viewingResults.results || []).length === 0 && <p className="card-sub">尚無歷史執行結果。</p>}
              {(viewingResults.results || []).map((r, i) => (
                <div key={i} className="disk-tile" style={{ gap: 6 }}>
                  <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12 }}>
                    <strong>{r.timestamp || r.time || `紀錄 #${i + 1}`}</strong>
                    <span className={r.ok === false ? "speed-pill speed-red" : "speed-pill speed-green"}>
                      {r.ok === false ? "失敗" : "成功"}
                    </span>
                  </div>
                  <pre style={{ margin: 0, whiteSpace: "pre-wrap", fontSize: 12, lineHeight: 1.55, maxHeight: 220, overflowY: "auto" }}>
                    {r.output || r.content || r.text || JSON.stringify(r)}
                  </pre>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* Push Channels Manager Modal (All 8 Channel Types) */}
      {channelsModalOpen && (
        <div className="modal-backdrop" onClick={() => { setChannelsModalOpen(false); setEditingChannel(null); }}>
          <div className="glass-strong modal-card" onClick={(e) => e.stopPropagation()}>
            <div className="card-head">
              <h3 className="card-title">
                {editingChannel ? (editingChannel.id ? "編輯推送渠道" : "新增推送渠道") : `🔔 推送渠道管理 (${channels.length})`}
              </h3>
              <div style={{ display: "flex", gap: 8 }}>
                {!editingChannel && (
                  <button
                    className="pill-btn primary"
                    onClick={() => setEditingChannel({ name: "", type: "telegram", config: {} })}
                  >
                    <Plus size={13} /> 新增渠道
                  </button>
                )}
                <button className="win-btn" onClick={() => { setChannelsModalOpen(false); setEditingChannel(null); }}>
                  <X size={14} />
                </button>
              </div>
            </div>

            {editingChannel ? (
              <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
                <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 12 }}>
                  推送方式
                  <select
                    className="field-select"
                    value={editingChannel.type}
                    onChange={(e) => setEditingChannel({ ...editingChannel, type: e.target.value, config: {} })}
                  >
                    {CHANNEL_TYPES.map(([val, lbl]) => (
                      <option key={val} value={val}>{lbl}</option>
                    ))}
                  </select>
                </label>

                <label style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 12 }}>
                  渠道顯示名稱
                  <input
                    className="field-input"
                    placeholder="例如：我的 Telegram Bot"
                    value={editingChannel.name}
                    onChange={(e) => setEditingChannel({ ...editingChannel, name: e.target.value })}
                  />
                </label>

                {(CHANNEL_FIELDS[editingChannel.type] || []).map((f) => {
                  const cfg = editingChannel.config || {};
                  return (
                    <label key={f.key} style={{ display: "flex", flexDirection: "column", gap: 4, fontSize: 12 }}>
                      {f.label}
                      <div style={{ display: "flex", gap: 8 }}>
                        <input
                          className="field-input"
                          style={{ flex: 1 }}
                          type={f.password ? "password" : "text"}
                          placeholder={f.placeholder}
                          value={cfg[f.key] || ""}
                          onChange={(e) =>
                            setEditingChannel({
                              ...editingChannel,
                              config: { ...cfg, [f.key]: e.target.value },
                            })
                          }
                        />
                        {f.tgLookup && (
                          <button className="pill-btn" onClick={() => void lookupTelegramChatId()}>
                            <Search size={12} /> 查詢
                          </button>
                        )}
                      </div>
                    </label>
                  );
                })}

                <div style={{ display: "flex", justifyContent: "flex-end", gap: 8, marginTop: 6 }}>
                  <button className="pill-btn" onClick={() => setEditingChannel(null)}>返回</button>
                  <button className="pill-btn" disabled={testingChannel} onClick={() => void testChannel(editingChannel)}>
                    <Send size={12} /> {testingChannel ? "測試中..." : "發一條測試訊息"}
                  </button>
                  <button className="pill-btn primary" onClick={() => void saveChannel()}>儲存</button>
                </div>
              </div>
            ) : (
              <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                {channels.map((c) => (
                  <div
                    key={c.id}
                    className="disk-tile"
                    style={{ flexDirection: "row", alignItems: "center", justifyContent: "space-between" }}
                  >
                    <div>
                      <strong style={{ fontSize: 13 }}>{c.name}</strong>
                      <div style={{ fontSize: 11.5, color: "var(--fg-muted)" }}>
                        {CHANNEL_TYPES.find(([k]) => k === c.type)?.[1] || c.type}
                      </div>
                    </div>
                    <div style={{ display: "flex", gap: 6 }}>
                      <button className="pill-btn" disabled={testingChannel} onClick={() => void testChannel(c)}>
                        <Send size={12} /> 測試
                      </button>
                      <button className="pill-btn" onClick={() => setEditingChannel({ ...c, config: { ...(c.config || {}) } })}>
                        編輯
                      </button>
                      <button className="pill-btn" onClick={() => void deleteChannel(c.id)}>
                        <Trash2 size={12} />
                      </button>
                    </div>
                  </div>
                ))}
                {channels.length === 0 && <p className="card-sub">尚未建立任何推送渠道。</p>}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
};
