const SIDECAR_BASE = "http://127.0.0.1:18770";

function createRequestSignal(timeoutMs: number, externalSignal?: AbortSignal): {
  signal: AbortSignal;
  cleanup: () => void;
} {
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), timeoutMs);
  const onExternalAbort = () => ctrl.abort();

  if (externalSignal) {
    if (externalSignal.aborted) {
      ctrl.abort();
    } else {
      externalSignal.addEventListener("abort", onExternalAbort, { once: true });
    }
  }

  return {
    signal: ctrl.signal,
    cleanup: () => {
      clearTimeout(timer);
      if (externalSignal) {
        externalSignal.removeEventListener("abort", onExternalAbort);
      }
    },
  };
}

export async function apiGet<T>(
  path: string,
  retries = 2,
  timeoutMs = 6000,
  externalSignal?: AbortSignal
): Promise<T | null> {
  for (let attempt = 0; attempt <= retries; attempt++) {
    if (externalSignal?.aborted) return null;
    const { signal, cleanup } = createRequestSignal(timeoutMs, externalSignal);
    try {
      const res = await fetch(`${SIDECAR_BASE}${path}`, { signal });
      cleanup();
      if (!res.ok) return null;
      return (await res.json()) as T;
    } catch {
      cleanup();
      if (externalSignal?.aborted || attempt === retries) return null;
      await new Promise((r) => setTimeout(r, 200));
    }
  }
  return null;
}

export async function apiPost<T>(
  path: string,
  body: unknown = {},
  timeoutMs = 15000,
  externalSignal?: AbortSignal
): Promise<T | null> {
  if (externalSignal?.aborted) return null;
  const { signal, cleanup } = createRequestSignal(timeoutMs, externalSignal);
  try {
    const res = await fetch(`${SIDECAR_BASE}${path}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
    });
    cleanup();
    if (!res.ok) return null;
    return (await res.json()) as T;
  } catch {
    cleanup();
    return null;
  }
}
