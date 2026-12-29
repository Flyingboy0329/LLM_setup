import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { Client, GatewayIntentBits, Partials } from "discord.js";
import { BUILTIN_OPENAI_TOOLS, runBuiltinTool } from "./builtin_tools.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const CONFIG_PATH = process.env.DC_BOT_CONFIG_PATH || path.join(__dirname, "config.json");
const MAX_DISCORD_LEN = 1950;
const MAX_TOOL_ROUNDS = 5;

function loadConfig() {
  if (!fs.existsSync(CONFIG_PATH)) {
    throw new Error(`找不到設定檔：${CONFIG_PATH}`);
  }
  const raw = fs.readFileSync(CONFIG_PATH, "utf8").replace(/^\uFEFF/, "");
  const cfg = JSON.parse(raw);

  const discordToken = String(cfg.discord_token || cfg.discordToken || "").trim();
  if (!discordToken) {
    throw new Error("config.json 缺少 discord_token！");
  }

  const baseUrl = String(cfg.base_url || cfg.baseUrl || "https://integrate.api.nvidia.com/v1")
    .trim()
    .replace(/\/+$/, "");
  const apiKey = String(cfg.api_key || cfg.nvidiaApiKey || "").trim();
  const model = String(cfg.model || "nvidia/nemotron-3.5-super-vl-120b-a12b").trim();
  const fallbackModels = Array.isArray(cfg.fallback_models || cfg.fallbackModels)
    ? (cfg.fallback_models || cfg.fallbackModels).map((x) => String(x || "").trim()).filter(Boolean)
    : [];

  return {
    discordToken,
    baseUrl,
    apiKey,
    model,
    fallbackModels,
    allowedGuildId: String(cfg.allowed_guild_id || cfg.allowedGuildId || "").trim(),
    temperature: typeof cfg.temperature === "number" ? cfg.temperature : 0.7,
    maxTokens: typeof cfg.max_tokens === "number" ? cfg.max_tokens : typeof cfg.maxTokens === "number" ? cfg.maxTokens : 2048,
    historyLimit: typeof cfg.history_limit === "number" ? cfg.history_limit : typeof cfg.historyLimit === "number" ? cfg.historyLimit : 6,
    stripThinkingTags: (cfg.strip_thinking_tags ?? cfg.stripThinkingTags) !== false,
    toolsEnabled: cfg.mobile_tools_enabled !== false,
    systemPrompt:
      String(cfg.system_prompt || cfg.systemPrompt || "").trim() ||
      "你是 Discord 伺服器裡的 AI 助理，請一律使用台灣繁體中文，用自然、友善、簡潔的語氣回答問題，格式適合 Discord 閱讀。",
  };
}

const config = loadConfig();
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

function cleanReply(text) {
  let out = String(text || "");
  if (config.stripThinkingTags) {
    out = out.replace(/<think>[\s\S]*?<\/think>/gi, "").trim();
  }
  return out.trim();
}

function splitMessage(text, maxLen = MAX_DISCORD_LEN) {
  const clean = (text || "").trim();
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

function taipeiToday() {
  try {
    return new Intl.DateTimeFormat("sv-SE", {
      timeZone: "Asia/Taipei",
      year: "numeric",
      month: "2-digit",
      day: "2-digit",
    }).format(new Date());
  } catch {
    return new Date().toISOString().slice(0, 10);
  }
}

function buildSystemPrompt() {
  if (!config.toolsEnabled) return config.systemPrompt;
  const names = BUILTIN_OPENAI_TOOLS.map((t) => t.function.name).join("、");
  return (
    `${config.systemPrompt}\n\n` +
    `[系統環境資訊] 今天台灣日期：${taipeiToday()}。你執行於獨立掛機的 Galaxy A8+ 手機節點，並已掛載以下即時工具：${names}。` +
    `當用戶詢問近期新聞、即時股價、網頁內容、數學計算、手機狀態或問你有哪些工具時，請直接呼叫對應工具並根據工具實測結果回覆，不可聲稱無法連網。`
  );
}

async function fetchChatCompletion(model, messages, tools) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 120_000);
  try {
    const body = {
      model,
      messages,
      temperature: config.temperature,
      max_tokens: config.maxTokens,
      stream: false,
    };
    if (tools && tools.length > 0) {
      body.tools = tools;
      body.tool_choice = "auto";
    }
    const headers = { "Content-Type": "application/json" };
    if (config.apiKey) headers.Authorization = `Bearer ${config.apiKey}`;

    const res = await fetch(`${config.baseUrl}/chat/completions`, {
      method: "POST",
      headers,
      body: JSON.stringify(body),
      signal: ctrl.signal,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const msg = data?.error?.message || data?.detail || `HTTP ${res.status}`;
      const err = new Error(`[${model}] ${msg}`);
      err.status = res.status;
      throw err;
    }
    return data;
  } finally {
    clearTimeout(timer);
  }
}

async function requestSingleModel(model, initialMessages) {
  const messages = initialMessages.map((m) => ({ ...m }));
  let tools = config.toolsEnabled ? BUILTIN_OPENAI_TOOLS : [];

  for (let round = 0; round <= MAX_TOOL_ROUNDS; round++) {
    let data;
    try {
      data = await fetchChatCompletion(model, messages, tools);
    } catch (err) {
      const msgLower = String(err?.message || "").toLowerCase();
      if (
        tools.length > 0 &&
        (err?.status === 400 || err?.status === 422) &&
        /tool|function|choice|unsupported/.test(msgLower)
      ) {
        console.warn(`⚠️ [${model}] 不支援 tool calling，降級純對話重試：${err.message}`);
        tools = [];
        data = await fetchChatCompletion(model, messages, []);
      } else {
        throw err;
      }
    }

    const choice = data?.choices?.[0]?.message;
    if (!choice) throw new Error(`[${model}] API 回傳格式異常`);

    const toolCalls = Array.isArray(choice.tool_calls) ? choice.tool_calls : [];
    if (toolCalls.length === 0 || round === MAX_TOOL_ROUNDS) {
      const reply = cleanReply(choice.content || "");
      if (!reply) throw new Error(`[${model}] API 回傳空白內容`);
      return reply;
    }

    messages.push({
      role: "assistant",
      content: choice.content || "",
      tool_calls: toolCalls,
    });

    for (const tc of toolCalls) {
      const fnName = tc?.function?.name || "";
      let parsedArgs = {};
      try {
        parsedArgs = tc?.function?.arguments ? JSON.parse(tc.function.arguments) : {};
      } catch {
        parsedArgs = {};
      }
      const t0 = Date.now();
      let output = "";
      try {
        output = String(await runBuiltinTool(fnName, parsedArgs));
        console.log(`🔧 [工具] ${fnName}(${JSON.stringify(parsedArgs).slice(0, 80)}) -> OK (${Date.now() - t0}ms)`);
      } catch (toolErr) {
        output = `❌ 工具執行失敗：${toolErr?.message || toolErr}`;
        console.warn(`⚠️ [工具] ${fnName} -> ERR (${Date.now() - t0}ms): ${toolErr?.message || toolErr}`);
      }
      messages.push({
        role: "tool",
        tool_call_id: tc.id || `call_${Date.now()}`,
        content: output,
      });
    }
  }
  throw new Error(`[${model}] 超過工具呼叫上限`);
}

async function callApiWithFallback(channelId, authorName, userText) {
  const history = config.historyLimit > 0 ? getHistory(channelId) : [];
  const messages = [
    { role: "system", content: buildSystemPrompt() },
    ...history,
    { role: "user", content: `[${authorName}]: ${userText}` },
  ];

  const modelsToTry = [config.model, ...config.fallbackModels].filter(Boolean);
  let lastErr = null;
  for (const model of modelsToTry) {
    try {
      const reply = await requestSingleModel(model, messages);
      pushHistory(channelId, "user", `[${authorName}]: ${userText}`);
      pushHistory(channelId, "assistant", reply);
      return reply;
    } catch (err) {
      lastErr = err;
      console.warn(`⚠️ 模型失敗，嘗試備援：${err.message}`);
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

client.once("clientReady", () => {
  console.log("========================================");
  console.log(`✅ [Mobile Node] 機器人已上線：${client.user.tag}`);
  console.log(`🛡️  允許伺服器：${config.allowedGuildId || "（未限制）"}`);
  console.log(`🧠 主力模型：${config.model}`);
  console.log(`🌐 API 端點：${config.baseUrl}`);
  console.log(`🧩 內建工具：${config.toolsEnabled ? `${BUILTIN_OPENAI_TOOLS.length} 個可用 (聯網/網頁/股價/數學/手機狀態)` : "停用"}`);
  console.log("========================================");
});

client.on("messageCreate", async (message) => {
  try {
    if (message.author.bot || message.webhookId) return;
    if (config.allowedGuildId && message.guildId !== config.allowedGuildId) return;
    if (!message.mentions.users.has(client.user.id)) return;

    const mentionRegex = new RegExp(`<@!?${client.user.id}>`, "g");
    const userText = message.content.replace(mentionRegex, "").trim();
    if (!userText) {
      await message.reply({
        content: "有事找我嗎？直接標註我加上你的問題就行！（目前由 Galaxy A8+ 24/7 省電節點待命中 📱）",
        allowedMentions: { repliedUser: true, parse: [] },
      });
      return;
    }

    const authorName = message.member?.displayName || message.author.username;
    console.log(`[#${message.channel?.name || message.channelId}] ${authorName}: ${userText}`);

    await message.react("⏳").catch(() => {});
    await message.channel.sendTyping().catch(() => {});
    const typingInterval = setInterval(() => {
      message.channel.sendTyping().catch(() => {});
    }, 8000);

    try {
      const reply = await callApiWithFallback(message.channelId, authorName, userText);
      clearInterval(typingInterval);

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
      console.error("❌ 回覆失敗：", err);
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
    console.error("❌ 處理訊息時發生錯誤：", err);
  }
});

client.on("error", (err) => console.error("❌ Discord Client 錯誤：", err));

function shutdown(sig) {
  console.log(`\n🛑 收到 ${sig}，正在安全登出 Discord...`);
  try {
    client.destroy();
  } catch {
    // ignore
  }
  process.exit(0);
}
process.on("SIGINT", () => shutdown("SIGINT"));
process.on("SIGTERM", () => shutdown("SIGTERM"));

client.login(config.discordToken);
