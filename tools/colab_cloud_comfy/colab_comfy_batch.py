#!/usr/bin/env python3
"""Colab Cloud ComfyUI Headless Batch Runner (Designed for AGY + google-colab-cli).

Runs directly on a Google Colab GPU VM (T4 / L4 / G4 / A100 / H100):
1. Installs or reuses ComfyUI + ComfyUI-GGUF under /content/ComfyUI (fast skip if already present).
2. Downloads required model files (Hugging Face Hub with optional hf_transfer / cache).
3. Starts headless ComfyUI on 127.0.0.1:8188 inside the Colab VM.
4. Executes one or more ComfyUI API workflow JSON jobs (supporting __REF_IMAGE__, __PROMPT__,
   __NEGATIVE__, __PREFIX__ placeholders — directly compatible with our 8-card Character Sheet Kit!).
5. Bundles all rendered images/videos into /content/colab_outputs.zip (and optionally copies to
   mounted Google Drive /content/drive/MyDrive/AGY_Colab_Outputs/<job_id>/ if Drive is mounted).
6. Shuts down headless ComfyUI cleanly in a finally block.

Usage on Colab (via WSL2 `colab exec` or `colab run`):
    python3 colab_comfy_batch.py --workflow /content/workflow_api.json \\
        --jobs /content/jobs.json \\
        --models-manifest /content/models.json \\
        --ref-image /content/reference.png \\
        --out-zip /content/colab_outputs.zip
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

COMFY_DIR = Path("/content/ComfyUI")
COMFY_URL = "http://127.0.0.1:8188"


def run_cmd(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"[colab-comfy] $ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def ensure_comfyui() -> None:
    if not (COMFY_DIR / "main.py").exists():
        print("[colab-comfy] Cloning ComfyUI...", flush=True)
        run_cmd(["git", "clone", "--depth", "1", "https://github.com/comfyanonymous/ComfyUI.git", str(COMFY_DIR)])
        run_cmd([sys.executable, "-m", "pip", "install", "-q", "-r", str(COMFY_DIR / "requirements.txt")])
    else:
        print("[colab-comfy] Reusing existing /content/ComfyUI", flush=True)

    gguf_dir = COMFY_DIR / "custom_nodes" / "ComfyUI-GGUF"
    if not gguf_dir.exists():
        print("[colab-comfy] Installing ComfyUI-GGUF...", flush=True)
        run_cmd(["git", "clone", "--depth", "1", "https://github.com/city96/ComfyUI-GGUF.git", str(gguf_dir)])
        run_cmd([sys.executable, "-m", "pip", "install", "-q", "-r", str(gguf_dir / "requirements.txt")])
        # Patch qwen_image21 architecture whitelist if absent upstream
        loader_py = gguf_dir / "loader.py"
        if loader_py.exists():
            txt = loader_py.read_text(encoding="utf-8", errors="replace")
            if '"qwen_image21"' not in txt and '"qwen_image"}' in txt:
                loader_py.write_text(
                    txt.replace('"qwen_image"}', '"qwen_image", "qwen_image21"}', 1),
                    encoding="utf-8",
                )
                print("[colab-comfy] Patched ComfyUI-GGUF for qwen_image21", flush=True)


def download_models(manifest_path: Path | None) -> None:
    """Download models listed in JSON manifest:
    [{"url": "https://...", "subdir": "diffusion_models", "filename": "model.gguf"}]
    Automatically reuses Google Drive cache at /content/drive/MyDrive/AI_Models_Cache if mounted.
    """
    if not manifest_path or not manifest_path.exists():
        return
    items = json.loads(manifest_path.read_text(encoding="utf-8"))
    drive_cache = Path("/content/drive/MyDrive/AI_Models_Cache")
    has_drive = drive_cache.parent.exists()

    for entry in items:
        subdir = str(entry.get("subdir", "checkpoints")).strip("/")
        filename = str(entry["filename"])
        url = str(entry["url"])
        dest = COMFY_DIR / "models" / subdir / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and dest.stat().st_size > 1024 * 1024:
            print(f"[colab-comfy] Model cached locally: {dest.name}", flush=True)
            continue
        if has_drive:
            cached = drive_cache / subdir / filename
            if cached.exists() and cached.stat().st_size > 1024 * 1024:
                print(f"[colab-comfy] Symlinking from Google Drive cache: {cached}", flush=True)
                os.symlink(cached, dest)
                continue
        print(f"[colab-comfy] Downloading {filename} ...", flush=True)
        run_cmd(["curl", "-fL", "--retry", "3", "-o", str(dest), url])


def start_comfy_server() -> subprocess.Popen:
    cmd = [
        sys.executable,
        str(COMFY_DIR / "main.py"),
        "--listen",
        "127.0.0.1",
        "--port",
        "8188",
        "--disable-auto-launch",
    ]
    proc = subprocess.Popen(cmd, cwd=str(COMFY_DIR), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for _ in range(90):
        try:
            with urllib.request.urlopen(f"{COMFY_URL}/system_stats", timeout=1.5) as r:
                if r.status == 200:
                    stats = json.loads(r.read().decode("utf-8"))
                    devs = stats.get("devices") or []
                    gpu_name = devs[0].get("name", "GPU") if devs else "CPU"
                    print(f"[colab-comfy] ComfyUI READY on {gpu_name}", flush=True)
                    return proc
        except Exception:
            if proc.poll() is not None:
                out = proc.stdout.read() if proc.stdout else ""
                raise RuntimeError(f"ComfyUI exited early ({proc.returncode}):\n{out[-1500:]}")
            time.sleep(1.5)
    proc.terminate()
    raise TimeoutError("ComfyUI failed to start within 135 seconds")


def upload_ref_image(ref_path: Path | None) -> str:
    if not ref_path or not ref_path.exists():
        return ""
    dest = COMFY_DIR / "input" / ref_path.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ref_path, dest)
    return ref_path.name


def patch_workflow(wf: dict, replacements: dict[str, str], seed: int | None = None) -> dict:
    raw = json.dumps(wf, ensure_ascii=False)
    for k, v in replacements.items():
        raw = raw.replace(k, json.dumps(v, ensure_ascii=False)[1:-1])
    patched = json.loads(raw)
    if seed is not None:
        for node in patched.values():
            if isinstance(node, dict) and isinstance(node.get("inputs"), dict):
                if "seed" in node["inputs"] and isinstance(node["inputs"]["seed"], int):
                    node["inputs"]["seed"] = int(seed)
    return patched


def queue_and_wait(prompt_graph: dict, timeout_s: int = 900) -> list[Path]:
    payload = json.dumps({"prompt": prompt_graph}).encode("utf-8")
    req = urllib.request.Request(
        f"{COMFY_URL}/prompt",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        prompt_id = json.loads(r.read().decode("utf-8"))["prompt_id"]

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        with urllib.request.urlopen(f"{COMFY_URL}/history/{prompt_id}", timeout=15) as r:
            hist = json.loads(r.read().decode("utf-8"))
        if prompt_id in hist:
            entry = hist[prompt_id]
            status = entry.get("status", {})
            if status.get("status_str") == "error":
                raise RuntimeError(f"ComfyUI job failed: {status}")
            saved: list[Path] = []
            for node_out in (entry.get("outputs") or {}).values():
                for key in ("images", "gifs", "videos"):
                    for f in node_out.get(key) or []:
                        sub = f.get("subfolder") or ""
                        p = COMFY_DIR / "output" / sub / f["filename"]
                        if p.exists():
                            saved.append(p)
            return saved
        time.sleep(2.0)
    raise TimeoutError(f"Job {prompt_id} timed out after {timeout_s}s")


def main() -> int:
    ap = argparse.ArgumentParser(description="Headless ComfyUI Batch Runner for Google Colab")
    ap.add_argument("--workflow", required=True, help="Path to ComfyUI API-format workflow JSON")
    ap.add_argument("--jobs", help="Optional JSON array of jobs: [{prefix, prompt, negative, seed}]")
    ap.add_argument("--prompt", default="", help="Single-job prompt if --jobs is omitted")
    ap.add_argument("--negative", default="", help="Single-job negative prompt")
    ap.add_argument("--prefix", default="colab_out", help="Output filename prefix")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ref-image", default="", help="Optional reference image path")
    ap.add_argument("--models-manifest", default="", help="Optional JSON model download manifest")
    ap.add_argument("--out-zip", default="/content/colab_outputs.zip", help="Output ZIP archive path")
    ap.add_argument("--drive-subdir", default="", help="Optional Drive archive subfolder name if Drive mounted")
    args = ap.parse_args()

    wf_template = json.loads(Path(args.workflow).read_text(encoding="utf-8"))
    if args.jobs and Path(args.jobs).exists():
        jobs = json.loads(Path(args.jobs).read_text(encoding="utf-8"))
    else:
        jobs = [{"prefix": args.prefix, "prompt": args.prompt, "negative": args.negative, "seed": args.seed}]

    ensure_comfyui()
    download_models(Path(args.models_manifest) if args.models_manifest else None)
    ref_name = upload_ref_image(Path(args.ref_image) if args.ref_image else None)

    proc = start_comfy_server()
    all_outputs: list[Path] = []
    try:
        for idx, job in enumerate(jobs, start=1):
            prefix = str(job.get("prefix") or f"shot_{idx:03d}")
            prompt_text = str(job.get("prompt") or "")
            neg_text = str(job.get("negative") or "")
            seed = int(job.get("seed", args.seed + idx))
            print(f"[colab-comfy] Running job {idx}/{len(jobs)}: {prefix} (seed={seed})", flush=True)
            patched = patch_workflow(
                wf_template,
                {
                    "__REF_IMAGE__": ref_name,
                    "__PROMPT__": prompt_text,
                    "__NEGATIVE__": neg_text,
                    "__PREFIX__": prefix,
                },
                seed=seed,
            )
            files = queue_and_wait(patched)
            all_outputs.extend(files)
            print(f"[colab-comfy] Completed {prefix}: {[f.name for f in files]}", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()

    out_zip = Path(args.out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in all_outputs:
            zf.write(f, arcname=f.name)
    print(f"[colab-comfy] Packaged {len(all_outputs)} files -> {out_zip}", flush=True)

    # Optional Google Drive archive if mounted
    drive_root = Path("/content/drive/MyDrive/AGY_Colab_Outputs")
    if drive_root.parent.exists():
        job_dir = drive_root / (args.drive_subdir or time.strftime("job_%Y%m%d_%H%M%S"))
        job_dir.mkdir(parents=True, exist_ok=True)
        for f in all_outputs:
            shutil.copy2(f, job_dir / f.name)
        print(f"[colab-comfy] Archived to Google Drive -> {job_dir}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
