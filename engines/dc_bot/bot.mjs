import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Client, GatewayIntentBits, Partials } from "discord.js";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const CONFIG_PATH = process.env.DC_BOT_CONFIG_PATH
  ? path.resolve(process.env.DC_BOT_CONFIG_PATH)
  : path.resolve(__dirname, "../../config/dc_bot.json");
const ENGINE_STATE_PATH_OVERRIDE = process.env.DC_BOT_ENGINE_STATE_PATH
  ? path.resolve(process.env.DC_BOT_ENGINE_STATE_PATH)
  : "";
const DEFAULT_RUNTIME_STATE_PATH = path.resolve(__dirname, "../../runtime/.engine_state.json");
const DEFAULT_ROOT_STATE_PATH = path.resolve(__dirname, "../../.engine_state.json");
const DEFAULT_DUAL_BRAIN_URL = "http://127.0.0.1:18780/v1";
const MAX_DISCORD_LEN = 1950;
const REQUEST_TIMEOUT_MS = 120_000;
const MCP_REQUEST_TIMEOUT_MS = 45_000;
const MCP_PROTOCOL_VERSION = "2025-03-26";
const MCP_TOOLS_CACHE_TTL_MS = 60_000;
const MAX_TOOL_ROUNDS = 5;
const MAX_TOOL_RESULT_CHARS = 8000;

export const DEFAULT_SAFE_MCP_TOOLS = [
  "tool_web_search",
  "tool_read_webpage",
  "tool_get_stock",
  "tool_symbolic_math",
  "tool_linear_programming",
  "tool_system_telemetry",
  "tool_list_models",
  "tool_active_backend",
];

export const HIGH_RISK_TOOLS = new Set([
  "tool_read_file",
  "tool_write_file",
  "tool_execute_command",
]);

function readJsonFile(filePath) {
  const raw = fs.readFileSync(filePath, "utf8").replace(/^\uFEFF/, "");
  return JSON.parse(raw);
}

function normalizeBaseUrl(raw, { ensureV1 = false } = {}) {
  const trimmed = String(raw || "").trim().replace(/\/+$/, "");
  if (!trimmed) return "";
  if (ensureV1 && !/\/v1$/i.test(trimmed)) {
    return `${trimmed}/v1`;
  }
  return trimmed;
}

function isPidAlive(pid) {
  const n = Number(pid);
  if (!Number.isInteger(n) || n <= 0) return true;
  try {
    process.kill(n, 0);
    return true;
  } catch (err) {
    return err?.code === "EPERM";
  }
}

function normalizeMode(raw) {
  const m = String(raw || "external").trim().toLowerCase();
  if (m === "local" || m === "dual_brain" || m === "external") return m;
  return "external";
}

function normalizeFallbackModels(raw) {
  if (Array.isArray(raw)) {
    return raw.map((x) => String(x || "").trim()).filter(Boolean);
  }
  if (typeof raw === "string") {
    return raw
      .split(/[\r\n,]+/)
      .map((x) => x.trim())
      .filter(Boolean);
  }
  return [];
}

export function normalizeAllowedTools(raw) {
  if (raw === undefined || raw === null) {
    return [...DEFAULT_SAFE_MCP_TOOLS];
  }
  let items = [];
  if (Array.isArray(raw)) {
    items = raw.filter((x) => typeof x === "string").map((x) => x.trim());
  } else if (typeof raw === "string") {
    items = raw.split(/[\r\n,]+/).map((x) => x.trim());
  }
  const seen = new Set();
  const out = [];
  for (const item of items) {
    if (item && !seen.has(item)) {
      seen.add(item);
      out.push(item);
    }
  }
  return out;
}

export function parseAdminUserIds(raw) {
  let items = [];
  if (Array.isArray(raw)) {
    items = raw.map((x) => String(x ?? "").trim());
  } else {
    items = String(raw ?? "")
      .split(/[\r\n,;\s]+/)
      .map((x) => x.trim());
  }
  return new Set(items.filter(Boolean));
}

function loadConfig() {
  if (!fs.existsSync(CONFIG_PATH)) {
    throw new Error(`找不到 DC Bot 設定檔：${CONFIG_PATH}`);
  }
  const cfg = readJsonFile(CONFIG_PATH);

  const discordToken = String(cfg.discord_token ?? cfg.discordToken ?? "").trim();
  if (!discordToken) {
    throw new Error("尚未設定 Discord Bot Token，請先在 Studio 面板填入並儲存。");
  }

  const mode = normalizeMode(cfg.mode);
  const providerId = String(cfg.provider_id ?? cfg.providerId ?? "nvidia").trim().toLowerCase();
  const baseUrl = normalizeBaseUrl(cfg.base_url ?? cfg.baseUrl ?? "https://integrate.api.nvidia.com/v1");
  const apiKey = String(cfg.api_key ?? cfg.apiKey ?? "").trim();
  const model = String(cfg.model ?? "").trim();
  const fallbackModels = normalizeFallbackModels(cfg.fallback_models ?? cfg.fallbackModels);

  const localBaseUrl = normalizeBaseUrl(cfg.local_base_url ?? cfg.localBaseUrl ?? "", { ensureV1: false });
  const localModel = String(cfg.local_model ?? cfg.localModel ?? "").trim();
  const localApiKey = String(cfg.local_api_key ?? cfg.localApiKey ?? "").trim();

  const dualBrainUrl = normalizeBaseUrl(
    cfg.dual_brain_url ?? cfg.dualBrainUrl ?? DEFAULT_DUAL_BRAIN_URL,
  );

  if (mode === "external") {
    if (!baseUrl) {
      throw new Error("外部 API 模式缺少 base_url 設定。");
    }
    if (!model) {
      throw new Error("外部 API 模式缺少 model 設定。");
    }
    if (providerId !== "custom" && !apiKey) {
      throw new Error("外部 API 模式尚未填入 API Key。");
    }
  }

  const rawTemp = Number(cfg.temperature);
  const rawMaxTokens = Number(cfg.max_tokens ?? cfg.maxTokens);
  const rawHistoryLimit = Number(cfg.history_limit ?? cfg.historyLimit);

  const mcpEnabled = (cfg.mcp_enabled ?? cfg.mcpEnabled) !== false;
  const envMcpUrl =
    process.env.DC_BOT_MCP_URL !== undefined
      ? String(process.env.DC_BOT_MCP_URL).trim()
      : undefined;
  const rawMcpUrl =
    envMcpUrl !== undefined && envMcpUrl !== ""
      ? envMcpUrl
      : String(cfg.mcp_url ?? cfg.mcpUrl ?? "").trim();
  const mcpUrl = mcpEnabled ? normalizeBaseUrl(rawMcpUrl) : "";
  const mcpAllowedTools = normalizeAllowedTools(cfg.mcp_allowed_tools ?? cfg.mcpAllowedTools);
  const mcpAdminUserIds = parseAdminUserIds(cfg.mcp_admin_user_ids ?? cfg.mcpAdminUserIds);

  return {
    discordToken,
    allowedGuildId: String(cfg.allowed_guild_id ?? cfg.allowedGuildId ?? "").trim(),
    mode,
    providerId,
    baseUrl,
    apiKey,
    model,
    fallbackModels,
    localBaseUrl,
    localModel,
    localApiKey,
    dualBrainUrl: dualBrainUrl || DEFAULT_DUAL_BRAIN_URL,
    temperature: Number.isFinite(rawTemp) ? Math.min(2, Math.max(0, rawTemp)) : 0.7,
    maxTokens: Number.isFinite(rawMaxTokens) && rawMaxTokens > 0 ? Math.floor(rawMaxTokens) : 2048,
    historyLimit: Number.isFinite(rawHistoryLimit) && rawHistoryLimit >= 0 ? Math.floor(rawHistoryLimit) : 6,
    stripThinkingTags: (cfg.strip_thinking_tags ?? cfg.stripThinkingTags) !== false,
    systemPrompt:
      String(cfg.system_prompt ?? cfg.systemPrompt ?? "").trim() ||
      "你是 Discord 伺服器裡的 AI 助理，請用自然、友善、簡潔的繁體中文回答問題。",
    mcpEnabled,
    mcpUrl,
    mcpAllowedTools,
    mcpAdminUserIds,
  };
}

function readActiveLocalEngine() {
  const candidates = ENGINE_STATE_PATH_OVERRIDE
    ? [ENGINE_STATE_PATH_OVERRIDE]
    : [DEFAULT_RUNTIME_STATE_PATH, DEFAULT_ROOT_STATE_PATH];

  for (const statePath of candidates) {
    if (!fs.existsSync(statePath)) continue;
    try {
      const data = readJsonFile(statePath);
      if (!data || typeof data !== "object") continue;
      if (data.pid !== undefined && data.pid !== null && !isPidAlive(data.pid)) {
        continue;
      }

      let apiBase = normalizeBaseUrl(data.openai_base_url || data.api_base || "");
      const port = Number(data.port);
      if (!apiBase && Number.isInteger(port) && port >= 1 && port <= 65535) {
        apiBase = `http://127.0.0.1:${port}/v1`;
      }
      if (!apiBase && data.url) {
        apiBase = normalizeBaseUrl(data.url, { ensureV1: true });
      }
      if (!apiBase) continue;

      return {
        backend: String(data.backend || "local"),
        apiBase,
        modelId: String(data.model_id || data.model_name || "").trim(),
        apiKey: String(data.api_key || "").trim(),
      };
    } catch (err) {
      console.warn(`⚠️ 讀取本地引擎狀態失敗 (${statePath})：${err?.message || err}`);
    }
  }
  return null;
}

// ---------- Zero-dependency MCP Streamable HTTP Client ----------

export function parseMcpResponseText(contentType, rawText) {
  const text = String(rawText || "");
  if (!text.trim()) return null;

  const ct = String(contentType || "").toLowerCase();
  const looksLikeSse =
    ct.includes("text/event-stream") ||
    /^\s*(?:event|data|id|retry):/m.test(text);

  if (!looksLikeSse) {
    return JSON.parse(text);
  }

  const lines = text.split(/\r?\n/);
  let dataLines = [];
  const parsedEvents = [];

  const flushEvent = () => {
    if (dataLines.length === 0) return;
    const payload = dataLines.join("\n").trim();
    dataLines = [];
    if (!payload || payload === "[DONE]") return;
    try {
      parsedEvents.push(JSON.parse(payload));
    } catch {
      // Ignore non-JSON SSE keepalive/payload chunks
    }
  };

  for (const line of lines) {
    if (line === "") {
      flushEvent();
      continue;
    }
    if (line.startsWith(":")) continue;
    if (line.startsWith("data:")) {
      const value = line.slice(5);
      dataLines.push(value.startsWith(" ") ? value.slice(1) : value);
    }
  }
  flushEvent();

  if (parsedEvents.length === 0) {
    throw new Error(`無法從 MCP SSE 回應解析 JSON：${text.slice(0, 200)}`);
  }

  // Prefer the last JSON-RPC message containing result or error
  for (let i = parsedEvents.length - 1; i >= 0; i--) {
    const evt = parsedEvents[i];
    if (evt && typeof evt === "object" && ("result" in evt || "error" in evt)) {
      return evt;
    }
  }
  return parsedEvents[parsedEvents.length - 1];
}

function normalizeInputSchema(schema) {
  if (schema && typeof schema === "object" && !Array.isArray(schema)) {
    if (!schema.type) {
      return { type: "object", properties: {}, ...schema };
    }
    return schema;
  }
  return { type: "object", properties: {} };
}

function truncateToolText(text, maxChars = MAX_TOOL_RESULT_CHARS) {
  const s = String(text ?? "");
  if (s.length <= maxChars) return s;
  return `${s.slice(0, maxChars)}\n...[輸出已截斷，原長度 ${s.length} 字元]`;
}

function formatMcpToolResult(result) {
  if (!result || typeof result !== "object") {
    return truncateToolText(String(result ?? ""));
  }
  const parts = [];
  if (Array.isArray(result.content)) {
    for (const item of result.content) {
      if (item && typeof item === "object" && item.type === "text" && typeof item.text === "string") {
        parts.push(item.text);
      } else {
        try {
          parts.push(JSON.stringify(item));
        } catch {
          parts.push(String(item));
        }
      }
    }
  }
  let text = parts.join("\n").trim();
  if (!text && result.structuredContent !== undefined) {
    try {
      text = JSON.stringify(result.structuredContent, null, 2);
    } catch {
      text = String(result.structuredContent);
    }
  }
  if (!text) {
    text = "（工具未回傳文字內容）";
  }
  if (result.isError) {
    text = `Error: ${text}`;
  }
  return truncateToolText(text);
}

function isSessionExpiredError(err) {
  const msg = String(err?.message || err || "").toLowerCase();
  return msg.includes("session") && (msg.includes("not found") || msg.includes("expired") || msg.includes("invalid") || msg.includes("missing"));
}

export function createMcpClient({
  url,
  allowedTools = DEFAULT_SAFE_MCP_TOOLS,
  adminUserIds = new Set(),
  timeoutMs = MCP_REQUEST_TIMEOUT_MS,
  cacheTtlMs = MCP_TOOLS_CACHE_TTL_MS,
} = {}) {
  const endpoint = normalizeBaseUrl(url);
  const allowedSet = new Set(normalizeAllowedTools(allowedTools));
  const adminSet = adminUserIds instanceof Set ? adminUserIds : parseAdminUserIds(adminUserIds);

  let sessionId = "";
  let initialized = false;
  let initPromise = null;
  let reqSeq = 1;
  let cachedTools = null;
  let cachedAt = 0;

  function isEnabled() {
    return Boolean(endpoint);
  }

  function isHighRiskAuthorized(authorId) {
    if (adminSet.size === 0) return false;
    const id = String(authorId ?? "").trim();
    return Boolean(id) && adminSet.has(id);
  }

  function buildHeaders() {
    const headers = {
      "Content-Type": "application/json",
      Accept: "application/json, text/event-stream",
    };
    if (sessionId) {
      headers["mcp-session-id"] = sessionId;
    }
    return headers;
  }

  async function postJsonRpc(payload, { expectBody = true } = {}) {
    if (!endpoint) {
      throw new Error("未設定 MCP Server URL");
    }
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), timeoutMs);
    try {
      const res = await fetch(endpoint, {
        method: "POST",
        headers: buildHeaders(),
        body: JSON.stringify(payload),
        signal: controller.signal,
      });

      const returnedSession = res.headers.get("mcp-session-id");
      if (returnedSession) {
        sessionId = returnedSession;
      }

      const contentType = res.headers.get("content-type") || "";
      const rawText = await res.text();

      if (!res.ok) {
        const err = new Error(`MCP HTTP ${res.status}: ${rawText.slice(0, 300)}`);
        err.status = res.status;
        throw err;
      }

      if (!expectBody || res.status === 202 || !rawText.trim()) {
        return null;
      }

      const data = parseMcpResponseText(contentType, rawText);
      if (data && data.error) {
        const code = data.error.code !== undefined ? ` (${data.error.code})` : "";
        const err = new Error(`MCP RPC Error${code}: ${data.error.message || JSON.stringify(data.error)}`);
        err.rpcCode = data.error.code;
        throw err;
      }
      return data;
    } finally {
      clearTimeout(timer);
    }
  }

  async function mcpInitialize() {
    if (initPromise) return initPromise;
    initPromise = (async () => {
      sessionId = "";
      initialized = false;
      cachedTools = null;
      cachedAt = 0;

      const initRes = await postJsonRpc({
        jsonrpc: "2.0",
        id: reqSeq++,
        method: "initialize",
        params: {
          protocolVersion: MCP_PROTOCOL_VERSION,
          capabilities: {},
          clientInfo: {
            name: "llm-setup-dc-bot",
            version: "1.0.0",
          },
        },
      });

      // Notify server that client initialization completed
      try {
        await postJsonRpc(
          {
            jsonrpc: "2.0",
            method: "notifications/initialized",
          },
          { expectBody: false },
        );
      } catch (notifyErr) {
        console.warn(`⚠️ [MCP] notifications/initialized 警告：${notifyErr?.message || notifyErr}`);
      }

      initialized = true;
      return initRes?.result || {};
    })();

    try {
      return await initPromise;
    } finally {
      initPromise = null;
    }
  }

  async function sendWithSessionRetry(method, params = {}) {
    if (!initialized) {
      await mcpInitialize();
    }
    const callOnce = () =>
      postJsonRpc({
        jsonrpc: "2.0",
        id: reqSeq++,
        method,
        params,
      });

    try {
      return await callOnce();
    } catch (err) {
      const shouldRetry = err?.status === 400 || err?.status === 404 || isSessionExpiredError(err);
      if (!shouldRetry) throw err;
      console.warn(`⚠️ [MCP] Session 失效 (${err?.message || err})，正在重新連線並重試一次...`);
      await mcpInitialize();
      return await callOnce();
    }
  }

  async function mcpListTools({ force = false } = {}) {
    if (!isEnabled()) return [];
    if (!force && cachedTools && Date.now() - cachedAt < cacheTtlMs) {
      return cachedTools;
    }

    const res = await sendWithSessionRetry("tools/list", {});
    const rawTools = Array.isArray(res?.result?.tools) ? res.result.tools : [];
    const converted = rawTools
      .filter((t) => t && typeof t.name === "string" && allowedSet.has(t.name))
      .map((t) => ({
        type: "function",
        function: {
          name: t.name,
          description: String(t.description || ""),
          parameters: normalizeInputSchema(t.inputSchema),
        },
      }));

    cachedTools = converted;
    cachedAt = Date.now();
    return converted;
  }

  async function getToolsForUser(authorId) {
    const tools = await mcpListTools();
    const canUseHighRisk = isHighRiskAuthorized(authorId);
    return tools.filter((t) => {
      const name = t?.function?.name || "";
      if (!allowedSet.has(name)) return false;
      if (HIGH_RISK_TOOLS.has(name) && !canUseHighRisk) return false;
      return true;
    });
  }

  async function mcpCallTool(name, args = {}, { authorId = "" } = {}) {
    const toolName = String(name || "").trim();
    if (!toolName || !allowedSet.has(toolName)) {
      throw new Error(`⛔ 安全攔截：工具「${toolName || "unknown"}」不在允許白名單內。`);
    }
    if (HIGH_RISK_TOOLS.has(toolName) && !isHighRiskAuthorized(authorId)) {
      throw new Error(`⛔ 安全攔截：高風險工具「${toolName}」僅限 mcp_admin_user_ids 管理者呼叫。`);
    }
    const safeArgs = args && typeof args === "object" && !Array.isArray(args) ? args : {};
    const res = await sendWithSessionRetry("tools/call", {
      name: toolName,
      arguments: safeArgs,
    });
    return {
      text: formatMcpToolResult(res?.result),
      isError: Boolean(res?.result?.isError),
      raw: res?.result,
    };
  }

  async function probe() {
    if (!isEnabled()) {
      return { enabled: false, connected: false, toolCount: 0, error: "" };
    }
    try {
      await mcpInitialize();
      const tools = await mcpListTools({ force: true });
      const safeCount = tools.filter((t) => !HIGH_RISK_TOOLS.has(t.function.name)).length;
      const highAllowed = tools.length - safeCount;
      return {
        enabled: true,
        connected: true,
        toolCount: adminSet.size > 0 ? tools.length : safeCount,
        totalAllowedFound: tools.length,
        highRiskCount: highAllowed,
        sessionId,
        error: "",
      };
    } catch (err) {
      return {
        enabled: true,
        connected: false,
        toolCount: 0,
        error: String(err?.message || err),
      };
    }
  }

  return {
    endpoint,
    get sessionId() {
      return sessionId;
    },
    isEnabled,
    isHighRiskAuthorized,
    mcpInitialize,
    mcpListTools,
    getToolsForUser,
    mcpCallTool,
    probe,
  };
}

function getTaiwanDateString() {
  try {
    return new Intl.DateTimeFormat("en-CA", {
      timeZone: "Asia/Taipei",
      year: "numeric",
      month: "2-digit",
      day: "2-digit",
    }).format(new Date());
  } catch {
    return new Date().toISOString().slice(0, 10);
  }
}

function buildToolAugmentedMessages(messages, tools) {
  const cloned = messages.map((m) => ({ ...m }));
  if (!Array.isArray(tools) || tools.length === 0) {
    return cloned;
  }
  const names = tools.map((t) => t?.function?.name).filter(Boolean);
  const addon = [
    `今日日期（台灣時間）：${getTaiwanDateString()}`,
    `你已掛載以下即時 MCP 工具：[${names.join(", ")}]。遇到需要即時新聞、網頁、股價、數學、主機狀態或用戶詢問你有哪些工具時，請直接呼叫對應工具並根據工具結果回覆，不可聲稱無法連網。`,
  ].join("\n");

  const sysIdx = cloned.findIndex((m) => m.role === "system");
  if (sysIdx >= 0) {
    cloned[sysIdx] = {
      ...cloned[sysIdx],
      content: `${String(cloned[sysIdx].content || "").trim()}\n\n${addon}`,
    };
  } else {
    cloned.unshift({ role: "system", content: addon });
  }
  return cloned;
}

function extractMessageText(content) {
  if (typeof content === "string") return content;
  if (Array.isArray(content)) {
    return content
      .map((part) => (typeof part === "string" ? part : part?.text || ""))
      .join("");
  }
  return "";
}

function isToolsUnsupportedError(status, errMsg) {
  if (status !== 400 && status !== 422) return false;
  return /(tool|function|tool_choice|tools)/i.test(String(errMsg || ""));
}

function previewArgs(argsObj) {
  try {
    const s = JSON.stringify(argsObj ?? {});
    return s.length > 120 ? `${s.slice(0, 117)}...` : s;
  } catch {
    return "{}";
  }
}

function cleanReply(text, stripThinkingTags = true) {
  let out = String(text || "");
  if (stripThinkingTags) {
    out = out.replace(/<think>[\s\S]*?<\/think>/gi, "").trim();
  }
  return out.trim();
}

function splitMessage(text, maxLen = MAX_DISCORD_LEN) {
  const clean = String(text || "").trim();
  if (!clean) return ["（模型沒有回傳內容）"];
  const chunks = [];
  let remaining = clean;
  while (remaining.length > maxLen) {
    let idx = remaining.lastIndexOf("\n", maxLen);
    if (idx < maxLen * 0.5) idx = maxLen;
    chunks.push(remaining.slice(0, idx).trim());
    remaining = remaining.slice(idx).trim();
  }
  if (remaining) chunks.push(remaining);
  return chunks;
}

async function fetchCompletionOnce({ baseUrl, apiKey, model, messages, tools, temperature, maxTokens }) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
  try {
    const headers = { "Content-Type": "application/json" };
    if (apiKey) {
      headers.Authorization = `Bearer ${apiKey}`;
    }

    const body = {
      model,
      messages,
      temperature,
      max_tokens: maxTokens,
      stream: false,
    };
    if (Array.isArray(tools) && tools.length > 0) {
      body.tools = tools;
      body.tool_choice = "auto";
    }

    const res = await fetch(`${baseUrl}/chat/completions`, {
      method: "POST",
      headers,
      body: JSON.stringify(body),
      signal: controller.signal,
    });

    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const msg = data?.error?.message || data?.detail || `HTTP ${res.status}`;
      const err = new Error(`[${model}] ${msg}`);
      err.status = res.status;
      err.rawMessage = msg;
      throw err;
    }

    return data;
  } finally {
    clearTimeout(timeout);
  }
}

export async function requestSingleModel({
  baseUrl,
  apiKey,
  model,
  messages,
  temperature = 0.7,
  maxTokens = 2048,
  stripThinkingTags = true,
  mcpClient = null,
  authorId = "",
}) {
  let availableTools = [];
  if (mcpClient && mcpClient.isEnabled()) {
    try {
      availableTools = await mcpClient.getToolsForUser(authorId);
    } catch (err) {
      console.warn(`⚠️ [MCP] 取得工具清單失敗，本輪降級為純對話：${err?.message || err}`);
      availableTools = [];
    }
  }

  let toolsEnabled = availableTools.length > 0;
  let workingMessages = toolsEnabled
    ? buildToolAugmentedMessages(messages, availableTools)
    : messages.map((m) => ({ ...m }));

  let retriedWithoutTools = false;

  for (let round = 0; round <= MAX_TOOL_ROUNDS; round++) {
    const useToolsThisRound = toolsEnabled && round < MAX_TOOL_ROUNDS;
    let data;
    try {
      data = await fetchCompletionOnce({
        baseUrl,
        apiKey,
        model,
        messages: workingMessages,
        tools: useToolsThisRound ? availableTools : undefined,
        temperature,
        maxTokens,
      });
    } catch (err) {
      if (
        useToolsThisRound &&
        !retriedWithoutTools &&
        isToolsUnsupportedError(err?.status, err?.rawMessage || err?.message)
      ) {
        retriedWithoutTools = true;
        toolsEnabled = false;
        workingMessages = messages.map((m) => ({ ...m }));
        console.warn(`⚠️ [${model}] 模型/供應商不支援 tool calling，自動移除 tools 降級重試：${err?.message || err}`);
        round -= 1;
        continue;
      }
      throw err;
    }

    const msg = data?.choices?.[0]?.message || {};
    const toolCalls = Array.isArray(msg.tool_calls) ? msg.tool_calls : [];

    if (!useToolsThisRound || toolCalls.length === 0) {
      const rawContent = extractMessageText(msg.content);
      const reply = cleanReply(rawContent, stripThinkingTags);
      if (!reply) throw new Error(`[${model}] API 回傳空白內容`);
      return reply;
    }

    workingMessages.push({
      role: "assistant",
      content: msg.content ?? "",
      tool_calls: toolCalls,
    });

    for (let i = 0; i < toolCalls.length; i++) {
      const tc = toolCalls[i];
      const toolName = String(tc?.function?.name || "").trim();
      const toolCallId = tc?.id || `${toolName || "tool"}_${round}_${i}`;
      let parsedArgs = {};
      let argParseError = "";
      const rawArgs = tc?.function?.arguments;
      if (typeof rawArgs === "string" && rawArgs.trim()) {
        try {
          parsedArgs = JSON.parse(rawArgs);
        } catch (parseErr) {
          argParseError = `參數 JSON 解析失敗：${parseErr?.message || parseErr}`;
        }
      } else if (rawArgs && typeof rawArgs === "object") {
        parsedArgs = rawArgs;
      }

      const t0 = Date.now();
      let toolContent = "";
      let ok = false;
      if (argParseError) {
        toolContent = `Error: ${argParseError}`;
        console.warn(`🔧 [MCP] 呼叫 ${toolName}(<invalid json>) -> ERR (${Date.now() - t0}ms): ${argParseError}`);
      } else {
        try {
          const result = await mcpClient.mcpCallTool(toolName, parsedArgs, { authorId });
          toolContent = result.text;
          ok = !result.isError;
          console.log(`🔧 [MCP] 呼叫 ${toolName}(${previewArgs(parsedArgs)}) -> ${ok ? "OK" : "ERR"} (${Date.now() - t0}ms)`);
        } catch (toolErr) {
          const errMsg = String(toolErr?.message || toolErr);
          toolContent = `Error: ${errMsg}`;
          console.warn(`🔧 [MCP] 呼叫 ${toolName}(${previewArgs(parsedArgs)}) -> ERR (${Date.now() - t0}ms): ${errMsg}`);
        }
      }

      workingMessages.push({
        role: "tool",
        tool_call_id: toolCallId,
        content: toolContent,
      });
    }
  }

  throw new Error(`[${model}] 工具呼叫超過最大輪數 (${MAX_TOOL_ROUNDS})`);
}

function startBot() {
  const config = loadConfig();
  const mcpClient = config.mcpUrl
    ? createMcpClient({
        url: config.mcpUrl,
        allowedTools: config.mcpAllowedTools,
        adminUserIds: config.mcpAdminUserIds,
      })
    : null;

  // Per-channel short-term conversation memory
  const channelHistories = new Map();

  function getHistory(channelId) {
    if (!channelHistories.has(channelId)) channelHistories.set(channelId, []);
    return channelHistories.get(channelId);
  }

  function pushHistory(channelId, role, content) {
    if (config.historyLimit <= 0) return;
    const hist = getHistory(channelId);
    hist.push({ role, content });
    const maxEntries = config.historyLimit * 2;
    while (hist.length > maxEntries) hist.shift();
  }

  function resolveRequestTargets() {
    if (config.mode === "local") {
      const live = readActiveLocalEngine();
      if (live) {
        return [
          {
            label: `local:${live.backend}`,
            baseUrl: live.apiBase,
            apiKey: live.apiKey || config.localApiKey,
            model: live.modelId || config.localModel || "local-model",
          },
        ];
      }
      if (!config.localBaseUrl) {
        throw new Error("本地模式目前沒有偵測到執行中的引擎，也沒有設定備用 local_base_url。");
      }
      return [
        {
          label: "local:fallback",
          baseUrl: config.localBaseUrl,
          apiKey: config.localApiKey,
          model: config.localModel || "local-model",
        },
      ];
    }

    if (config.mode === "dual_brain") {
      return [
        {
          label: "dual_brain",
          baseUrl: config.dualBrainUrl,
          apiKey: "",
          model: "dual-brain-auto",
        },
      ];
    }

    const seen = new Set();
    const models = [];
    for (const m of [config.model, ...config.fallbackModels]) {
      if (m && !seen.has(m)) {
        seen.add(m);
        models.push(m);
      }
    }
    return models.map((model) => ({
      label: `external:${config.providerId}`,
      baseUrl: config.baseUrl,
      apiKey: config.apiKey,
      model,
    }));
  }

  async function callAiApi(channelId, authorName, authorId, userText) {
    const history = config.historyLimit > 0 ? getHistory(channelId) : [];
    const messages = [
      { role: "system", content: config.systemPrompt },
      ...history,
      { role: "user", content: `[${authorName}]: ${userText}` },
    ];

    const targets = resolveRequestTargets();
    let lastErr = null;

    for (const target of targets) {
      try {
        const reply = await requestSingleModel({
          baseUrl: target.baseUrl,
          apiKey: target.apiKey,
          model: target.model,
          messages,
          temperature: config.temperature,
          maxTokens: config.maxTokens,
          stripThinkingTags: config.stripThinkingTags,
          mcpClient,
          authorId,
        });
        pushHistory(channelId, "user", `[${authorName}]: ${userText}`);
        pushHistory(channelId, "assistant", reply);
        return { reply, model: target.model, label: target.label };
      } catch (err) {
        lastErr = err;
        if (targets.length > 1) {
          console.warn(`⚠️ 模型失敗，嘗試備援：${err?.message || err}`);
        }
      }
    }

    throw lastErr || new Error("所有模型皆呼叫失敗");
  }

  const client = new Client({
    intents: [
      GatewayIntentBits.Guilds,
      GatewayIntentBits.GuildMessages,
      GatewayIntentBits.MessageContent,
    ],
    partials: [Partials.Channel],
  });

  let shuttingDown = false;
  async function gracefulShutdown(signal) {
    if (shuttingDown) return;
    shuttingDown = true;
    console.log(`🛑 收到 ${signal}，正在關閉 Discord Bot...`);
    try {
      await client.destroy();
    } catch {
      // ignore destroy errors during exit
    }
    process.exit(0);
  }

  process.on("SIGINT", () => void gracefulShutdown("SIGINT"));
  process.on("SIGTERM", () => void gracefulShutdown("SIGTERM"));
  process.on("unhandledRejection", (reason) => {
    console.error("❌ 未處理的非同步錯誤：", reason?.message || reason);
  });

  client.once("clientReady", async () => {
    console.log("========================================");
    console.log(`✅ 機器人已上線：${client.user.tag}`);
    console.log(`⚙️  運行模式：${config.mode}`);
    console.log(`🛡️  允許伺服器：${config.allowedGuildId || "（未限制）"}`);
    if (config.mode === "external") {
      console.log(`🧠 使用模型：${config.model}`);
      console.log(`🌐 API 端點：${config.baseUrl}`);
    } else if (config.mode === "dual_brain") {
      console.log(`🧠 使用模型：dual-brain-auto`);
      console.log(`🌐 雙腦端點：${config.dualBrainUrl}`);
    } else {
      const live = readActiveLocalEngine();
      console.log(`🧠 本地模型：${live?.modelId || config.localModel || "（動態偵測）"}`);
      console.log(`🌐 本地端點：${live?.apiBase || config.localBaseUrl || "（動態偵測）"}`);
    }

    if (!config.mcpEnabled) {
      console.log("🧩 MCP 工具：未啟用");
    } else if (!mcpClient) {
      console.log("🧩 MCP 工具：離線降級（未提供 MCP Server URL）");
    } else {
      const status = await mcpClient.probe();
      if (status.connected) {
        console.log(`🧩 MCP 工具：已連線 (${status.toolCount} 個工具可用)`);
      } else {
        console.log(`🧩 MCP 工具：離線降級（${status.error || "無法連線"}）`);
      }
    }
    console.log("========================================");
  });

  client.on("messageCreate", async (message) => {
    try {
      // 1. Ignore bots & webhooks
      if (message.author.bot || message.webhookId) return;

      // 2. Guild whitelist
      if (config.allowedGuildId && message.guildId !== config.allowedGuildId) return;

      // 3. Trigger only when @mentioned
      if (!message.mentions.users.has(client.user.id)) return;

      const mentionRegex = new RegExp(`<@!?${client.user.id}>`, "g");
      const userText = message.content.replace(mentionRegex, "").trim();

      if (!userText) {
        await message.reply({
          content: "有事找我嗎？直接標註我加上你的問題就行！",
          allowedMentions: { repliedUser: true, parse: [] },
        });
        return;
      }

      const authorName = message.member?.displayName || message.author.username;
      const authorId = String(message.author?.id || "");
      console.log(`[#${message.channel?.name || message.channelId}] ${authorName}: ${userText}`);

      await message.react("⏳").catch(() => {});
      await message.channel.sendTyping().catch(() => {});
      const typingInterval = setInterval(() => {
        message.channel.sendTyping().catch(() => {});
      }, 8000);

      try {
        const { reply, model } = await callAiApi(message.channelId, authorName, authorId, userText);
        clearInterval(typingInterval);
        console.log(`💬 已回覆 (${model})，長度 ${reply.length} 字`);

        const chunks = splitMessage(reply);
        await message.reply({
          content: chunks[0],
          allowedMentions: { repliedUser: true, parse: [] },
        });
        for (let i = 1; i < chunks.length; i++) {
          await message.channel.send({
            content: chunks[i],
            allowedMentions: { parse: [] },
          });
        }

        await message.reactions.cache.get("⏳")?.users.remove(client.user.id).catch(() => {});
        await message.react("✅").catch(() => {});
      } catch (err) {
        clearInterval(typingInterval);
        console.error("❌ 回覆失敗：", err?.message || err);
        await message.reactions.cache.get("⏳")?.users.remove(client.user.id).catch(() => {});
        await message.react("❌").catch(() => {});
        await message
          .reply({
            content: `⚠️ 回覆失敗：\`${String(err?.message || err).slice(0, 300)}\``,
            allowedMentions: { repliedUser: true, parse: [] },
          })
          .catch(() => {});
      }
    } catch (err) {
      console.error("❌ 處理訊息時發生錯誤：", err?.message || err);
    }
  });

  client.on("error", (err) => console.error("❌ Discord Client 錯誤：", err?.message || err));

  client.login(config.discordToken).catch((err) => {
    console.error("❌ Discord 登入失敗：", err?.message || err);
    process.exit(1);
  });
}

const isDirectRun =
  Boolean(process.argv[1]) && path.resolve(process.argv[1]) === __filename;

if (isDirectRun) {
  startBot();
}
