export const SIDECAR_BASE = "http://127.0.0.1:18770";

export type BasaltVariantId = "blackwell" | "ada" | "ampere";
export type BasaltEngineId = "basalt" | "basalt_ada" | "basalt_ampere";

export interface BasaltCompatibleGpu {
  index: number;
  name: string;
  total_mb?: number;
  total_gb?: number;
  compute_cap?: number;
}

export interface BasaltVariantInfo {
  id: BasaltVariantId;
  label: string;
  repo: string;
  engine_id: BasaltEngineId;
  cli_setting_key: string;
  installed: boolean;
  exe_path: string;
  version: string;
  compatible_gpus: BasaltCompatibleGpu[];
  recommended?: boolean;
}

export interface BasaltVariantsResponse {
  ok?: boolean;
  active_variant?: string;
  variants?: unknown[];
}

export interface EngineInfo {
  key?: string;
  id?: string;
  name?: string;
  installed?: boolean;
  version?: string;
  path?: string;
  note?: string;
  repo?: string;
}

export interface LlamaVersionItem {
  id: string;
  label: string;
  dir: string;
  exe: string;
}

export interface InstallProg {
  active: boolean;
  percent: number;
  label: string;
  error?: string;
}

export interface EnginesStatusSnapshot {
  engines: EngineInfo[];
  llama_versions: LlamaVersionItem[];
  active_llama_dir: string;
  progress: Record<string, InstallProg>;
  scanning?: boolean;
  stale?: boolean;
  updated_at?: number;
  cachedAt: number;
}

export const DEFAULT_BASALT_VARIANTS: BasaltVariantInfo[] = [
  {
    id: "blackwell",
    label: "Blackwell (RTX 50 系・原版)",
    repo: "jesdga95/basalt",
    engine_id: "basalt",
    cli_setting_key: "basalt_cli_path",
    installed: false,
    exe_path: "",
    version: "",
    compatible_gpus: [],
  },
  {
    id: "ada",
    label: "Ada (RTX 40 系)",
    repo: "KurrynDev13/Basalt-Ada",
    engine_id: "basalt_ada",
    cli_setting_key: "basalt_ada_cli_path",
    installed: false,
    exe_path: "",
    version: "",
    compatible_gpus: [],
  },
  {
    id: "ampere",
    label: "Ampere (RTX 30 系)",
    repo: "dunkman/Basalt-Ampere",
    engine_id: "basalt_ampere",
    cli_setting_key: "basalt_ampere_cli_path",
    installed: false,
    exe_path: "",
    version: "",
    compatible_gpus: [],
  },
];

export const BASALT_VARIANT_META: Record<
  BasaltVariantId,
  { shortLabel: string; archHint: string; engineId: BasaltEngineId; label: string }
> = {
  blackwell: {
    shortLabel: "Blackwell",
    archHint: "Blackwell (sm_120+)",
    engineId: "basalt",
    label: "Blackwell (RTX 50 系・原版)",
  },
  ada: {
    shortLabel: "Ada",
    archHint: "Ada Lovelace (sm_89+)",
    engineId: "basalt_ada",
    label: "Ada (RTX 40 系)",
  },
  ampere: {
    shortLabel: "Ampere",
    archHint: "Ampere (sm_80+)",
    engineId: "basalt_ampere",
    label: "Ampere (RTX 30 系)",
  },
};

export function normalizeBasaltVariant(raw: unknown): BasaltVariantId {
  const s = String(raw || "").trim().toLowerCase();
  if (s === "ada" || s === "basalt_ada") return "ada";
  if (s === "ampere" || s === "basalt_ampere") return "ampere";
  return "blackwell";
}

export function basaltEngineId(variant: BasaltVariantId): BasaltEngineId {
  return BASALT_VARIANT_META[variant].engineId;
}

export function isGpuCompatibleFallback(gpuName: string, variant: BasaltVariantId): boolean {
  if (variant === "blackwell") {
    return /\bRTX\s*50\d\d\b|Blackwell|RTX\s*PRO\s*\d{4}/i.test(gpuName);
  }
  if (variant === "ada") {
    return /\bRTX\s*40\d\d\b|L40S?|L4\b|Ada/i.test(gpuName);
  }
  return /\bRTX\s*30\d\d\b|A100|A10\b|A40\b|A[456]000|Ampere/i.test(gpuName);
}

function normalizeCompatibleGpus(raw: unknown): BasaltCompatibleGpu[] {
  if (!Array.isArray(raw)) return [];
  return raw
    .map((item, idx) => {
      if (typeof item === "string") {
        return { index: idx, name: item };
      }
      if (item && typeof item === "object") {
        const obj = item as Record<string, unknown>;
        return {
          index: Number(obj.index ?? idx),
          name: String(obj.name || `GPU ${idx}`),
          total_mb: obj.total_mb !== undefined ? Number(obj.total_mb) : undefined,
          total_gb: obj.total_gb !== undefined ? Number(obj.total_gb) : undefined,
          compute_cap: obj.compute_cap !== undefined ? Number(obj.compute_cap) : undefined,
        };
      }
      return null;
    })
    .filter((g): g is BasaltCompatibleGpu => g !== null);
}

export function normalizeBasaltVariants(raw: unknown): BasaltVariantInfo[] {
  if (!Array.isArray(raw) || raw.length === 0) return DEFAULT_BASALT_VARIANTS;
  const byId = new Map<BasaltVariantId, BasaltVariantInfo>();
  for (const item of raw) {
    if (!item || typeof item !== "object") continue;
    const obj = item as Record<string, unknown>;
    const id = normalizeBasaltVariant(obj.id);
    const fallback = DEFAULT_BASALT_VARIANTS.find((v) => v.id === id)!;
    byId.set(id, {
      id,
      label: String(obj.label || fallback.label),
      repo: String(obj.repo || fallback.repo),
      engine_id: (obj.engine_id ? String(obj.engine_id) : fallback.engine_id) as BasaltEngineId,
      cli_setting_key: String(obj.cli_setting_key || fallback.cli_setting_key),
      installed: Boolean(obj.installed),
      exe_path: String(obj.exe_path || ""),
      version: String(obj.version || ""),
      compatible_gpus: normalizeCompatibleGpus(obj.compatible_gpus),
      recommended: Boolean(obj.recommended),
    });
  }
  return DEFAULT_BASALT_VARIANTS.map((def) => byId.get(def.id) || def);
}

export function normalizeEnginesList(raw: unknown): EngineInfo[] {
  if (Array.isArray(raw)) {
    return raw
      .filter((item): item is Record<string, unknown> => Boolean(item && typeof item === "object"))
      .map((v) => {
        const key = String(v.key || v.id || v.name || "");
        return {
          key,
          id: String(v.id || key),
          name: String(v.name || key),
          installed: Boolean(v.installed),
          version: v.version ? String(v.version) : "",
          path: v.path ? String(v.path) : "",
          note: v.note ? String(v.note) : "",
          repo: v.repo ? String(v.repo) : "",
        };
      });
  }
  if (raw && typeof raw === "object") {
    return Object.entries(raw as Record<string, unknown>).map(([k, val]) => {
      const v = val && typeof val === "object" ? (val as Record<string, unknown>) : {};
      return {
        key: k,
        id: String(v.id || k),
        name: String(v.name || k),
        installed: Boolean(v.installed),
        version: v.version ? String(v.version) : "",
        path: v.path ? String(v.path) : "",
        note: v.note ? String(v.note) : "",
        repo: v.repo ? String(v.repo) : "",
      };
    });
  }
  return [];
}

const ENGINES_CACHE_KEY = "studio_engines_status_cache_v1";
const VARIANT_CACHE_KEY = "studio_basalt_variant_v1";

let memEnginesCache: EnginesStatusSnapshot | null = null;
let memVariantCache: BasaltVariantId | null = null;

export function getCachedEnginesStatus(): EnginesStatusSnapshot | null {
  if (memEnginesCache) return memEnginesCache;
  try {
    const raw = window.localStorage.getItem(ENGINES_CACHE_KEY);
    if (!raw) return null;
    const parsed = JSON.parse(raw) as EnginesStatusSnapshot;
    if (!parsed || !Array.isArray(parsed.engines) || parsed.engines.length === 0) return null;
    memEnginesCache = {
      ...parsed,
      llama_versions: Array.isArray(parsed.llama_versions) ? parsed.llama_versions : [],
      active_llama_dir: parsed.active_llama_dir || "",
      progress: parsed.progress && typeof parsed.progress === "object" ? parsed.progress : {},
      cachedAt: Number(parsed.cachedAt) || Date.now(),
    };
    return memEnginesCache;
  } catch {
    return null;
  }
}

export function saveCachedEnginesStatus(snap: EnginesStatusSnapshot): void {
  memEnginesCache = snap;
  try {
    window.localStorage.setItem(ENGINES_CACHE_KEY, JSON.stringify(snap));
  } catch {
    // Ignore storage quota or private mode failures
  }
}

export function getCachedBasaltVariant(): BasaltVariantId {
  if (memVariantCache) return memVariantCache;
  try {
    const raw = window.localStorage.getItem(VARIANT_CACHE_KEY);
    const v = normalizeBasaltVariant(raw);
    memVariantCache = v;
    return v;
  } catch {
    return "blackwell";
  }
}

export function saveCachedBasaltVariant(variant: BasaltVariantId): void {
  memVariantCache = variant;
  try {
    window.localStorage.setItem(VARIANT_CACHE_KEY, variant);
  } catch {
    // Ignore storage errors
  }
}

export type FetchResult<T> =
  | { ok: true; data: T }
  | { ok: false; error: string; aborted?: boolean; status?: number };

async function fetchJsonWithRetry<T>(
  path: string,
  options: { retries?: number; timeoutMs?: number; signal?: AbortSignal } = {}
): Promise<FetchResult<T>> {
  const retries = options.retries ?? 1;
  const timeoutMs = options.timeoutMs ?? 6000;
  const externalSignal = options.signal;

  let lastError = "無法連線至 Sidecar (:18770)";
  let lastStatus: number | undefined;

  for (let attempt = 0; attempt <= retries; attempt++) {
    if (externalSignal?.aborted) {
      return { ok: false, error: "已取消", aborted: true };
    }

    const ctrl = new AbortController();
    let timedOut = false;
    const timer = setTimeout(() => {
      timedOut = true;
      ctrl.abort();
    }, timeoutMs);
    const onExternalAbort = () => ctrl.abort();
    if (externalSignal) {
      externalSignal.addEventListener("abort", onExternalAbort, { once: true });
    }

    try {
      const res = await fetch(`${SIDECAR_BASE}${path}`, {
        signal: ctrl.signal,
        cache: "no-store",
      });
      clearTimeout(timer);
      if (externalSignal) externalSignal.removeEventListener("abort", onExternalAbort);

      if (!res.ok) {
        lastStatus = res.status;
        let detail = "";
        try {
          const text = await res.text();
          if (text) {
            try {
              const parsed = JSON.parse(text) as { error?: string; detail?: string };
              detail = parsed.error || parsed.detail || "";
            } catch {
              detail = text.slice(0, 120);
            }
          }
        } catch {
          // Ignore body read error
        }
        lastError = `HTTP ${res.status}${detail ? `：${detail}` : ""}`;
        // Retry on transient 5xx responses
        if (res.status >= 500 && attempt < retries) {
          await new Promise((r) => setTimeout(r, 300));
          continue;
        }
        return { ok: false, error: lastError, status: res.status };
      }

      const data = (await res.json()) as T;
      return { ok: true, data };
    } catch (err) {
      clearTimeout(timer);
      if (externalSignal) externalSignal.removeEventListener("abort", onExternalAbort);

      if (externalSignal?.aborted) {
        return { ok: false, error: "已取消", aborted: true };
      }
      if (timedOut) {
        lastError = `請求逾時 (${Math.round(timeoutMs / 1000)}s)，Sidecar 回應過慢`;
      } else {
        const msg = err instanceof Error ? err.message : String(err);
        lastError = msg.includes("fetch") || msg.includes("Failed")
          ? "無法連線至 Sidecar (:18770)"
          : `讀取失敗：${msg}`;
      }
      if (attempt < retries) {
        await new Promise((r) => setTimeout(r, 300));
        continue;
      }
    }
  }

  return { ok: false, error: lastError, status: lastStatus };
}

export async function fetchEnginesStatus(options: {
  forceRefresh?: boolean;
  retries?: number;
  timeoutMs?: number;
  signal?: AbortSignal;
} = {}): Promise<FetchResult<EnginesStatusSnapshot>> {
  const path = options.forceRefresh ? "/api/engines/status?refresh=1" : "/api/engines/status";
  const result = await fetchJsonWithRetry<Record<string, unknown>>(path, {
    retries: options.retries ?? 1,
    timeoutMs: options.timeoutMs ?? (options.forceRefresh ? 8000 : 6000),
    signal: options.signal,
  });

  if (!result.ok) return result;

  const payload = result.data;
  const engines = normalizeEnginesList(payload?.engines);
  if (engines.length === 0) {
    return {
      ok: false,
      error: "Sidecar 回傳空的引擎清單，請點擊「重新偵測」重試。",
    };
  }

  const prev = getCachedEnginesStatus();
  const snap: EnginesStatusSnapshot = {
    engines,
    llama_versions: Array.isArray(payload.llama_versions)
      ? (payload.llama_versions as LlamaVersionItem[])
      : prev?.llama_versions || [],
    active_llama_dir:
      payload.active_llama_dir !== undefined
        ? String(payload.active_llama_dir || "")
        : prev?.active_llama_dir || "",
    progress:
      payload.progress && typeof payload.progress === "object"
        ? (payload.progress as Record<string, InstallProg>)
        : {},
    scanning: Boolean(payload.scanning),
    stale: Boolean(payload.stale),
    updated_at: typeof payload.updated_at === "number" ? payload.updated_at : undefined,
    cachedAt: Date.now(),
  };

  saveCachedEnginesStatus(snap);
  return { ok: true, data: snap };
}

export async function fetchBasaltVariants(
  signal?: AbortSignal
): Promise<FetchResult<{ active_variant: BasaltVariantId; variants: BasaltVariantInfo[] }>> {
  const result = await fetchJsonWithRetry<BasaltVariantsResponse>("/api/basalt/variants", {
    retries: 1,
    timeoutMs: 6000,
    signal,
  });
  if (!result.ok) return result;

  const active = normalizeBasaltVariant(result.data.active_variant);
  const variants = normalizeBasaltVariants(result.data.variants);
  return { ok: true, data: { active_variant: active, variants } };
}
