import os from "node:os";
import fs from "node:fs";

const MAX_TOOL_OUTPUT = 7500;
const USER_AGENT =
  "Mozilla/5.0 (Linux; Android 9; SM-A730F) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Mobile Safari/537.36";

function truncate(text, max = MAX_TOOL_OUTPUT) {
  const s = String(text || "");
  if (s.length <= max) return s;
  return `${s.slice(0, max)}\n…（已截斷，原長 ${s.length} 字）`;
}

function decodeHtmlEntities(str) {
  return String(str || "")
    .replace(/&amp;/g, "&")
    .replace(/&lt;/g, "<")
    .replace(/&gt;/g, ">")
    .replace(/&quot;/g, '"')
    .replace(/&#39;/g, "'")
    .replace(/&#x27;/g, "'")
    .replace(/&nbsp;/g, " ")
    .replace(/&#(\d+);/g, (_, n) => {
      const code = Number(n);
      return Number.isFinite(code) ? String.fromCharCode(code) : "";
    });
}

function stripHtmlToText(html) {
  let s = String(html || "");
  s = s.replace(/<script[\s\S]*?<\/script>/gi, " ");
  s = s.replace(/<style[\s\S]*?<\/style>/gi, " ");
  s = s.replace(/<noscript[\s\S]*?<\/noscript>/gi, " ");
  s = s.replace(/<(br|\/p|\/div|\/li|\/h[1-6]|\/tr)\b[^>]*>/gi, "\n");
  s = s.replace(/<[^>]+>/g, " ");
  s = decodeHtmlEntities(s);
  s = s.replace(/[ \t\r]+/g, " ");
  s = s.replace(/\n{3,}/g, "\n\n");
  return s.trim();
}

function isBlockedHost(hostname) {
  const h = String(hostname || "").trim().toLowerCase().replace(/^\[|\]$/g, "");
  if (!h) return true;
  if (h === "localhost" || h.endsWith(".local") || h.endsWith(".internal")) return true;
  if (h === "::1" || h === "::" || h.startsWith("fe80:") || h.startsWith("fc") || h.startsWith("fd")) return true;
  if (/^\d+\.\d+\.\d+\.\d+$/.test(h)) {
    const parts = h.split(".").map(Number);
    if (parts.some((n) => n < 0 || n > 255)) return true;
    const [a, b] = parts;
    if (a === 0 || a === 10 || a === 127) return true;
    if (a === 169 && b === 254) return true;
    if (a === 172 && b >= 16 && b <= 31) return true;
    if (a === 192 && b === 168) return true;
    if (a === 100 && b >= 64 && b <= 127) return true;
  }
  if (/^(0x[0-9a-f]+|\d+)$/i.test(h)) return true;
  return false;
}

async function fetchWithTimeout(url, options = {}, timeoutMs = 15000) {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  try {
    return await fetch(url, { ...options, signal: ctrl.signal });
  } finally {
    clearTimeout(timer);
  }
}

function extractXmlTag(xml, tag) {
  const re = new RegExp(`<${tag}(?:\\s[^>]*)?>([\\s\\S]*?)<\\/${tag}>`, "i");
  const m = String(xml || "").match(re);
  if (!m) return "";
  let val = m[1].trim();
  if (val.startsWith("<![CDATA[") && val.endsWith("]]>")) {
    val = val.slice(9, -3);
  }
  return stripHtmlToText(decodeHtmlEntities(val));
}

function parseRssItems(xml, sourceName, maxCount) {
  const items = [];
  const itemRe = /<item\b[^>]*>([\s\S]*?)<\/item>/gi;
  let m;
  while ((m = itemRe.exec(String(xml || ""))) && items.length < maxCount) {
    const block = m[1];
    const title = extractXmlTag(block, "title");
    const link = extractXmlTag(block, "link");
    const desc = extractXmlTag(block, "description");
    const pubDate = extractXmlTag(block, "pubDate");
    const publisher = extractXmlTag(block, "source");
    if (!title || !link) continue;
    items.push({
      source: publisher ? `${sourceName} · ${publisher}` : sourceName,
      title,
      url: link,
      snippet: desc && desc !== title ? desc : "",
      date: pubDate,
    });
  }
  return items;
}

async function searchGoogleNewsRss(q, isCjk, maxCount) {
  const locale = isCjk ? "hl=zh-TW&gl=TW&ceid=TW:zh-Hant" : "hl=en-US&gl=US&ceid=US:en";
  const url = `https://news.google.com/rss/search?q=${encodeURIComponent(q)}&${locale}`;
  const res = await fetchWithTimeout(
    url,
    {
      headers: {
        "User-Agent": USER_AGENT,
        "Accept-Language": isCjk ? "zh-TW,zh;q=0.9,en;q=0.8" : "en-US,en;q=0.9",
      },
    },
    10000
  );
  if (!res.ok) return [];
  const xml = await res.text();
  return parseRssItems(xml, "Google News", maxCount);
}

async function searchBingRss(q, isCjk, maxCount) {
  const lang = isCjk ? "&setlang=zh-Hant&cc=TW" : "&setlang=en-US&cc=US";
  const url = `https://www.bing.com/search?format=rss&q=${encodeURIComponent(q)}${lang}`;
  const res = await fetchWithTimeout(
    url,
    {
      headers: {
        "User-Agent": USER_AGENT,
        "Accept-Language": isCjk ? "zh-TW,zh;q=0.9,en;q=0.8" : "en-US,en;q=0.9",
      },
    },
    10000
  );
  if (!res.ok) return [];
  const xml = await res.text();
  const qLower = q.toLowerCase();
  const raw = parseRssItems(xml, "Bing", maxCount + 3);
  return raw
    .filter((item) => {
      const t = item.title.toLowerCase().trim();
      const u = item.url.toLowerCase();
      if (!qLower.includes("google") && (t === "google" || /https?:\/\/(www\.)?google\.[^/]+\/(index\.html)?$/i.test(u))) {
        return false;
      }
      return true;
    })
    .slice(0, maxCount);
}

async function searchWikipediaApi(q, isCjk, maxCount) {
  const lang = isCjk ? "zh" : "en";
  const url = `https://${lang}.wikipedia.org/w/api.php?action=query&list=search&srsearch=${encodeURIComponent(q)}&srlimit=${maxCount}&utf8=&format=json`;
  const res = await fetchWithTimeout(
    url,
    {
      headers: {
        "User-Agent": "GalaxyA8Bot/1.0 (https://github.com)",
        Accept: "application/json",
      },
    },
    10000
  );
  if (!res.ok) return [];
  const data = await res.json();
  const list = data?.query?.search || [];
  return list.slice(0, maxCount).map((row) => ({
    source: `Wikipedia (${lang})`,
    title: String(row.title || "").trim(),
    url: `https://${lang}.wikipedia.org/wiki/${encodeURIComponent(String(row.title || "").replace(/ /g, "_"))}`,
    snippet: stripHtmlToText(row.snippet || ""),
    date: "",
  }));
}

async function toolWebSearch({ query, max_results = 5 }) {
  const q = String(query || "").trim();
  if (!q) return "❌ 請提供搜尋關鍵字 query。";
  const limit = Math.min(8, Math.max(1, Number(max_results) || 5));
  const isCjk = /[\u4e00-\u9fff]/.test(q);

  const [gnewsRes, bingRes, wikiRes] = await Promise.allSettled([
    searchGoogleNewsRss(q, isCjk, limit),
    searchBingRss(q, isCjk, limit),
    searchWikipediaApi(q, isCjk, Math.min(3, limit)),
  ]);

  const gnews = gnewsRes.status === "fulfilled" ? gnewsRes.value : [];
  const bing = bingRes.status === "fulfilled" ? bingRes.value : [];
  const wiki = wikiRes.status === "fulfilled" ? wikiRes.value : [];

  const merged = [];
  const seen = new Set();
  const pushUnique = (item) => {
    if (!item || !item.title || merged.length >= limit) return;
    const key = item.title.toLowerCase().replace(/\s+/g, " ").slice(0, 80);
    if (seen.has(key)) return;
    seen.add(key);
    merged.push(item);
  };

  // Balanced priority: Google News (fresh/reviews) -> Bing (general web) -> Wikipedia (facts) -> backfill
  const newsQuota = Math.max(2, Math.ceil(limit * 0.6));
  const bingQuota = Math.max(1, Math.floor(limit * 0.3));
  const wikiQuota = limit >= 4 ? 1 : 0;

  for (const item of gnews.slice(0, newsQuota)) pushUnique(item);
  for (const item of bing.slice(0, bingQuota)) pushUnique(item);
  for (const item of wiki.slice(0, wikiQuota)) pushUnique(item);
  for (const item of [...gnews, ...bing, ...wiki]) pushUnique(item);

  if (merged.length === 0) {
    return `找不到與「${q}」相關的搜尋結果，建議換更簡短的關鍵字重試。`;
  }

  return truncate(
    merged
      .map((r, i) => {
        const meta = r.date ? `[${r.source} | ${r.date}]` : `[${r.source}]`;
        return `${i + 1}. ${r.title} ${meta}\n   URL: ${r.url}${r.snippet ? `\n   摘要: ${r.snippet}` : ""}`;
      })
      .join("\n\n")
  );
}

async function toolReadWebpage({ url }) {
  const rawUrl = String(url || "").trim();
  let parsed;
  try {
    parsed = new URL(rawUrl);
  } catch {
    return "❌ 無效的網址格式。";
  }
  if (!["http:", "https:"].includes(parsed.protocol)) {
    return "❌ 僅支援 http/https 網址。";
  }
  if (isBlockedHost(parsed.hostname)) {
    return "⛔ 安全攔截：禁止存取本機或內網位址。";
  }

  const res = await fetchWithTimeout(
    parsed.toString(),
    {
      headers: {
        "User-Agent": USER_AGENT,
        Accept: "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.8",
      },
      redirect: "follow",
    },
    15000
  );
  if (!res.ok) throw new Error(`網頁讀取失敗 HTTP ${res.status}`);
  const finalUrl = res.url || parsed.toString();
  try {
    const finalParsed = new URL(finalUrl);
    if (isBlockedHost(finalParsed.hostname)) {
      return "⛔ 安全攔截：重導向目標為本機或內網位址。";
    }
  } catch {
    return "❌ 重導向目標網址無效。";
  }

  const text = await res.text();
  const clean = stripHtmlToText(text);
  return truncate(`來源：${finalUrl}\n\n${clean}`, 6000);
}

async function toolGetStock({ ticker }) {
  const sym = String(ticker || "").trim().toUpperCase();
  if (!sym || !/^[A-Z0-9.\-^=]{1,20}$/.test(sym)) {
    return "❌ 請提供正確的股票代碼（例如 NVDA、AAPL、2330.TW、^GSPC）。";
  }
  const url = `https://query1.finance.yahoo.com/v8/finance/chart/${encodeURIComponent(sym)}?interval=1d&range=5d`;
  const res = await fetchWithTimeout(url, { headers: { "User-Agent": USER_AGENT } }, 12000);
  if (!res.ok) throw new Error(`Yahoo Finance HTTP ${res.status}`);
  const data = await res.json();
  const meta = data?.chart?.result?.[0]?.meta;
  if (!meta) return `❌ 查無「${sym}」的報價資料（台股請加上 .TW，例如 2330.TW）。`;

  const price = meta.regularMarketPrice;
  const prev = meta.chartPreviousClose ?? meta.previousClose;
  const diff = typeof price === "number" && typeof prev === "number" ? price - prev : null;
  const pct = diff !== null && prev ? (diff / prev) * 100 : null;
  const sign = diff !== null && diff >= 0 ? "+" : "";
  const timeStr = meta.regularMarketTime
    ? new Date(meta.regularMarketTime * 1000).toLocaleString("zh-TW", { timeZone: "Asia/Taipei" })
    : "未知";

  return [
    `📈 ${meta.longName || meta.shortName || sym} (${meta.symbol || sym})`,
    `現價：${price} ${meta.currency || ""}`,
    diff !== null ? `漲跌：${sign}${diff.toFixed(2)} (${sign}${pct.toFixed(2)}%)` : "",
    meta.regularMarketDayHigh != null ? `今日區間：${meta.regularMarketDayLow} ~ ${meta.regularMarketDayHigh}` : "",
    `報價時間（台北）：${timeStr}`,
  ]
    .filter(Boolean)
    .join("\n");
}

// Safe recursive-descent math evaluator (zero eval, DoS-guarded)
function safeMathEval(expr) {
  const s = String(expr || "").trim();
  if (!s || s.length > 200) throw new Error("算式空白或過長（上限 200 字）");

  const tokens = [];
  let i = 0;
  while (i < s.length) {
    const ch = s[i];
    if (/\s/.test(ch)) {
      i++;
      continue;
    }
    if (/[0-9.]/.test(ch)) {
      let num = "";
      while (i < s.length && /[0-9.]/.test(s[i])) num += s[i++];
      const val = Number(num);
      if (!Number.isFinite(val)) throw new Error(`無效數值：${num}`);
      tokens.push({ t: "num", v: val });
      continue;
    }
    if (/[a-zA-Z_]/.test(ch)) {
      let id = "";
      while (i < s.length && /[a-zA-Z0-9_]/.test(s[i])) id += s[i++];
      tokens.push({ t: "id", v: id.toLowerCase() });
      continue;
    }
    if (ch === "*" && s[i + 1] === "*") {
      tokens.push({ t: "op", v: "^" });
      i += 2;
      continue;
    }
    if ("+-*/^%(),".includes(ch)) {
      tokens.push({ t: ch === "(" || ch === ")" || ch === "," ? ch : "op", v: ch });
      i++;
      continue;
    }
    throw new Error(`不支援的字元：${ch}`);
  }

  let pos = 0;
  const peek = () => tokens[pos];
  const eat = () => tokens[pos++];

  const FUNCS = {
    sqrt: Math.sqrt,
    abs: Math.abs,
    sin: Math.sin,
    cos: Math.cos,
    tan: Math.tan,
    log: Math.log10,
    ln: Math.log,
    exp: Math.exp,
    floor: Math.floor,
    ceil: Math.ceil,
    round: Math.round,
    min: Math.min,
    max: Math.max,
    pow: (a, b) => {
      if (Math.abs(b) > 100) throw new Error("次方上限為 100");
      return Math.pow(a, b);
    },
  };
  const CONSTS = { pi: Math.PI, e: Math.E };

  function parseExpr() {
    let left = parseTerm();
    while (peek()?.t === "op" && (peek().v === "+" || peek().v === "-")) {
      const op = eat().v;
      const right = parseTerm();
      left = op === "+" ? left + right : left - right;
    }
    return left;
  }

  function parseTerm() {
    let left = parsePow();
    while (peek()?.t === "op" && ["*", "/", "%"].includes(peek().v)) {
      const op = eat().v;
      const right = parsePow();
      if (op === "*") left *= right;
      else if (op === "/") {
        if (right === 0) throw new Error("除以零");
        left /= right;
      } else {
        if (right === 0) throw new Error("取餘數除以零");
        left %= right;
      }
    }
    return left;
  }

  function parsePow() {
    let base = parseUnary();
    if (peek()?.t === "op" && peek().v === "^") {
      eat();
      const exp = parseUnary();
      if (Math.abs(exp) > 100) throw new Error("次方上限為 100");
      base = Math.pow(base, exp);
    }
    return base;
  }

  function parseUnary() {
    if (peek()?.t === "op" && (peek().v === "+" || peek().v === "-")) {
      const op = eat().v;
      const val = parseUnary();
      return op === "-" ? -val : val;
    }
    return parsePrimary();
  }

  function parsePrimary() {
    const tok = peek();
    if (!tok) throw new Error("算式不完整");
    if (tok.t === "num") {
      eat();
      return tok.v;
    }
    if (tok.t === "id") {
      eat();
      if (tok.v in CONSTS && peek()?.t !== "(") return CONSTS[tok.v];
      if (tok.v in FUNCS && peek()?.t === "(") {
        eat();
        const args = [];
        if (peek()?.t !== ")") {
          args.push(parseExpr());
          while (peek()?.t === ",") {
            eat();
            args.push(parseExpr());
          }
        }
        if (eat()?.t !== ")") throw new Error("缺少右括號 )");
        const r = FUNCS[tok.v](...args);
        if (!Number.isFinite(r)) throw new Error("計算結果溢出或無效");
        return r;
      }
      throw new Error(`不支援的識別字或函式：${tok.v}`);
    }
    if (tok.t === "(") {
      eat();
      const val = parseExpr();
      if (eat()?.t !== ")") throw new Error("缺少右括號 )");
      return val;
    }
    throw new Error(`非預期符號：${tok.v}`);
  }

  const res = parseExpr();
  if (pos < tokens.length) throw new Error("算式尾部有多餘符號");
  if (!Number.isFinite(res)) throw new Error("計算結果溢出");
  return res;
}

async function toolMathEval({ expression }) {
  const result = safeMathEval(expression);
  return `✅ 計算結果：${expression} = ${result}`;
}

async function toolPhoneStatus() {
  const mem = process.memoryUsage();
  let battery = "未知";
  try {
    const cap = fs.readFileSync("/sys/class/power_supply/battery/capacity", "utf8").trim();
    const st = fs.readFileSync("/sys/class/power_supply/battery/status", "utf8").trim();
    battery = `${cap}% (${st})`;
  } catch {
    // non-Android or restricted sysfs
  }
  const uptimeMin = Math.floor(process.uptime() / 60);
  return JSON.stringify(
    {
      host: "Samsung Galaxy A8+ (Termux Mobile Node)",
      platform: `${os.platform()}/${os.arch()}`,
      node_version: process.version,
      bot_uptime_minutes: uptimeMin,
      bot_rss_mb: Number((mem.rss / 1024 / 1024).toFixed(1)),
      system_free_ram_mb: Number((os.freemem() / 1024 / 1024).toFixed(0)),
      system_total_ram_mb: Number((os.totalmem() / 1024 / 1024).toFixed(0)),
      battery,
    },
    null,
    2
  );
}

export const BUILTIN_OPENAI_TOOLS = [
  {
    type: "function",
    function: {
      name: "tool_web_search",
      description: "使用 DuckDuckGo 即時搜尋最新新聞、科技資訊與網頁資料。",
      parameters: {
        type: "object",
        properties: {
          query: { type: "string", description: "搜尋關鍵字" },
          max_results: { type: "integer", description: "回傳筆數（1-8，預設 5）" },
        },
        required: ["query"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "tool_read_webpage",
      description: "讀取指定 http/https 網址的內文純文字內容，用來深入查看新聞或文章。",
      parameters: {
        type: "object",
        properties: {
          url: { type: "string", description: "要讀取的完整網址" },
        },
        required: ["url"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "tool_get_stock",
      description: "查詢即時美股或台股報價（例如 NVDA、AAPL、2330.TW、0050.TW）。",
      parameters: {
        type: "object",
        properties: {
          ticker: { type: "string", description: "股票代碼（台股加 .TW）" },
        },
        required: ["ticker"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "tool_math_eval",
      description: "安全精確計算數學算式（支援加減乘除、次方、sqrt/sin/cos/log/ln/pi/e）。",
      parameters: {
        type: "object",
        properties: {
          expression: { type: "string", description: "數學算式，例如 (125 * 48) / 3.5" },
        },
        required: ["expression"],
      },
    },
  },
  {
    type: "function",
    function: {
      name: "tool_phone_status",
      description: "查詢掛機中的 Galaxy A8+ 手機執行時間、記憶體與電量狀態。",
      parameters: {
        type: "object",
        properties: {},
      },
    },
  },
];

const HANDLERS = {
  tool_web_search: toolWebSearch,
  tool_read_webpage: toolReadWebpage,
  tool_get_stock: toolGetStock,
  tool_math_eval: toolMathEval,
  tool_phone_status: toolPhoneStatus,
};

export async function runBuiltinTool(name, args) {
  const fn = HANDLERS[name];
  if (!fn) throw new Error(`未知內建工具：${name}`);
  return await fn(args && typeof args === "object" ? args : {});
}
