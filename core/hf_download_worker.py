from __future__ import annotations

import os
import sys
import time

from huggingface_hub import hf_hub_download
from tqdm.auto import tqdm as _BaseTqdm


class _GuiTqdm(_BaseTqdm):
    def __init__(self, *args, **kwargs):
        kwargs["disable"] = False
        super().__init__(*args, **kwargs)
        self._last_emit = 0.0
        self._t0 = time.monotonic()

    def display(self, msg=None, pos=None):
        return None

    def update(self, n=1):
        super().update(n)
        now = time.monotonic()
        if self.total and (now - self._last_emit >= 0.25 or self.n >= self.total):
            self._last_emit = now
            dt = max(0.05, now - self._t0)
            pct = min(100.0, (self.n / self.total) * 100.0)
            done_mb = self.n / 1048576.0
            tot_mb = self.total / 1048576.0
            spd = done_mb / dt
            print(f"PROGRESS:{pct:.1f}:{done_mb:.1f}:{tot_mb:.1f}:{spd:.1f}", flush=True)


def main() -> int:
    repo = os.environ["HF_DL_REPO"]
    dest = os.environ["HF_DL_DEST"]
    tok = os.environ.get("HF_TOKEN") or None
    files = [f for f in os.environ["HF_DL_FILES"].split("\n") if f.strip()]
    for fn in files:
        print(f"DOWNLOADING: {fn}", flush=True)
        out = hf_hub_download(
            repo_id=repo,
            filename=fn,
            local_dir=dest,
            token=tok,
            tqdm_class=_GuiTqdm,
        )
        print(f"SAVED: {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
