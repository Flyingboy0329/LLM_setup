"""Batch Character Sheet Runner for ComfyUI HTTP API (:8188).

Takes a character profile.json + a ComfyUI API-format workflow JSON, uploads the
reference photo(s) to ComfyUI, queues all shots defined in shot_specs.json (with
resume support so existing shots are skipped), downloads every generated image,
and runs compose_cards.py to assemble the 8 editorial Traditional Chinese cards.
"""
from __future__ import annotations

import argparse
import copy
import json
import mimetypes
import random
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from tools.character_sheet_kit.compose_cards import SHOT_SPECS_PATH, compose_all_cards


def _http_json(url: str, payload: Optional[Dict[str, Any]] = None, timeout: int = 30) -> Any:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def upload_image(comfy_url: str, image_path: Path) -> str:
    """Upload a local reference image to ComfyUI /upload/image and return its server filename."""
    boundary = f"----StudioBoundary{uuid.uuid4().hex}"
    mime = mimetypes.guess_type(str(image_path))[0] or "image/png"
    raw = image_path.read_bytes()
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="image"; filename="{image_path.name}"\r\n'
        f"Content-Type: {mime}\r\n\r\n"
    ).encode("utf-8") + raw + f"\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\ntrue\r\n--{boundary}--\r\n".encode("utf-8")

    req = urllib.request.Request(
        f"{comfy_url.rstrip('/')}/upload/image",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    return str(res.get("name") or image_path.name)


def patch_workflow(
    workflow: Dict[str, Any],
    *,
    positive: str,
    negative: str,
    width: int,
    height: int,
    seed: int,
    ref_image_name: str,
    filename_prefix: str,
) -> Dict[str, Any]:
    """Patch standard placeholders or tagged nodes in an API-format ComfyUI workflow JSON."""
    wf = copy.deepcopy(workflow)
    for node_id, node in wf.items():
        if not isinstance(node, dict):
            continue
        cls = str(node.get("class_type") or "")
        meta = node.get("_meta") if isinstance(node.get("_meta"), dict) else {}
        title = str(meta.get("title") or "").lower()
        inputs = node.get("inputs")
        if not isinstance(inputs, dict):
            continue

        # 1. Explicit placeholder substitution across any string input
        for k, v in list(inputs.items()):
            if isinstance(v, str):
                if "{{POSITIVE}}" in v:
                    inputs[k] = v.replace("{{POSITIVE}}", positive)
                elif "{{NEGATIVE}}" in v:
                    inputs[k] = v.replace("{{NEGATIVE}}", negative)
                elif "{{REF_IMAGE}}" in v:
                    inputs[k] = v.replace("{{REF_IMAGE}}", ref_image_name)
                elif "{{PREFIX}}" in v:
                    inputs[k] = v.replace("{{PREFIX}}", filename_prefix)

        # 2. Smart heuristic fallback for standard ComfyUI nodes
        if cls == "LoadImage" and ref_image_name and ("ref" in title or "character" in title or inputs.get("image") == "{{REF_IMAGE}}"):
            inputs["image"] = ref_image_name
        elif cls in ("EmptyLatentImage", "EmptySD3LatentImage", "EmptyFlux2LatentImage", "EmptyQwenImageLayeredLatentImage"):
            if "width" in inputs:
                inputs["width"] = int(width)
            if "height" in inputs:
                inputs["height"] = int(height)
        elif cls in ("KSampler", "KSamplerAdvanced", "SamplerCustomAdvanced"):
            if "seed" in inputs:
                inputs["seed"] = int(seed)
            if "noise_seed" in inputs:
                inputs["noise_seed"] = int(seed)
        elif cls == "RandomNoise" and "noise_seed" in inputs:
            inputs["noise_seed"] = int(seed)
        elif cls == "SaveImage" and "filename_prefix" in inputs:
            inputs["filename_prefix"] = filename_prefix
    return wf


def queue_and_wait(comfy_url: str, workflow: Dict[str, Any], out_path: Path, timeout_s: int = 420) -> Path:
    base = comfy_url.rstrip("/")
    client_id = uuid.uuid4().hex
    res = _http_json(f"{base}/prompt", {"prompt": workflow, "client_id": client_id})
    prompt_id = str(res.get("prompt_id") or "")
    if not prompt_id:
        raise RuntimeError(f"ComfyUI 拒絕排程：{res}")

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        hist = _http_json(f"{base}/history/{prompt_id}")
        entry = hist.get(prompt_id)
        if entry:
            status = entry.get("status") or {}
            if status.get("status_str") == "error":
                raise RuntimeError(f"ComfyUI 執行失敗：{status}")
            outputs = entry.get("outputs") or {}
            for _nid, node_out in outputs.items():
                imgs = node_out.get("images") or []
                if imgs:
                    img = imgs[0]
                    qs = urllib.parse.urlencode({
                        "filename": img["filename"],
                        "subfolder": img.get("subfolder", ""),
                        "type": img.get("type", "output"),
                    })
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    with urllib.request.urlopen(f"{base}/view?{qs}", timeout=30) as r:
                        out_path.write_bytes(r.read())
                    return out_path
            if status.get("completed"):
                raise RuntimeError("ComfyUI 任務已完成但沒有 SaveImage 輸出")
        time.sleep(1.0)
    raise TimeoutError(f"等待 ComfyUI 產圖逾時 ({timeout_s}s)")


def run_batch(
    *,
    comfy_url: str,
    profile_path: Path,
    workflow_path: Path,
    work_dir: Path,
    groups: Optional[List[str]] = None,
    resume: bool = True,
    base_seed: int = 0,
) -> None:
    profile = json.loads(profile_path.read_text(encoding="utf-8-sig"))
    specs = json.loads(SHOT_SPECS_PATH.read_text(encoding="utf-8-sig"))
    workflow = json.loads(workflow_path.read_text(encoding="utf-8-sig"))

    # Verify ComfyUI is reachable
    _http_json(f"{comfy_url.rstrip('/')}/system_stats", timeout=6)

    ref_photo = Path(str(profile.get("reference_photo") or "").strip())
    if not ref_photo.is_file():
        raise FileNotFoundError(f"找不到角色範例照片：{ref_photo}")
    server_ref = upload_image(comfy_url, ref_photo)
    print(f"📤 已上傳範例照片至 ComfyUI：{server_ref}", flush=True)

    shots_dir = work_dir / "shots"
    cards_dir = work_dir / "cards"
    shots_dir.mkdir(parents=True, exist_ok=True)

    char_desc = str(profile.get("character_prompt_en") or "")
    base_outfit = str(profile.get("base_outfit_en") or "")
    base_hair = str(profile.get("base_hair_en") or "")
    neg = str(specs.get("negative_prompt") or "")

    selected_groups = groups or list(specs["groups"].keys())
    todo: List[Dict[str, Any]] = []
    seen_ids: set[str] = set()
    for gname in selected_groups:
        grp = specs["groups"].get(gname)
        if not grp:
            continue
        gw = int(grp.get("width") or 768)
        gh = int(grp.get("height") or 1024)
        for s in grp.get("shots") or []:
            sid = s["id"]
            if s.get("reuse") or sid in seen_ids:
                continue
            seen_ids.add(sid)
            todo.append({
                "id": sid,
                "label": s["label"],
                "width": int(s.get("width") or gw),
                "height": int(s.get("height") or gh),
                "prompt": s["prompt"].format(character=char_desc, base_outfit=base_outfit, base_hair=base_hair),
            })

    # Optional 3 representative items for Card 1
    if not groups or "master" in selected_groups:
        for idx, it in enumerate((profile.get("representative_items") or [])[:3], start=1):
            sid = f"item_0{idx}"
            if sid not in seen_ids and it.get("prompt"):
                seen_ids.add(sid)
                todo.append({"id": sid, "label": it.get("label", sid), "width": 768, "height": 576, "prompt": str(it["prompt"])})

    total = len(todo)
    for i, item in enumerate(todo, start=1):
        out_png = shots_dir / f"{item['id']}.png"
        if resume and out_png.is_file() and out_png.stat().st_size > 1024:
            print(f"⏭ [{i}/{total}] 已存在略過：{item['id']} ({item['label']})", flush=True)
            continue
        seed = (base_seed + i * 137) if base_seed > 0 else random.randint(1, 2_147_483_647)
        t0 = time.monotonic()
        print(f"🎨 [{i}/{total}] 生成中：{item['id']} ({item['label']}, {item['width']}x{item['height']})...", flush=True)
        patched = patch_workflow(
            workflow,
            positive=item["prompt"],
            negative=neg,
            width=item["width"],
            height=item["height"],
            seed=seed,
            ref_image_name=server_ref,
            filename_prefix=f"char_sheet/{item['id']}",
        )
        queue_and_wait(comfy_url, patched, out_png)
        print(f"✅ [{i}/{total}] 完成：{out_png.name} ({time.monotonic() - t0:.1f}s)", flush=True)

    print("🗂️ 開始自動排版 8 張繁體人物設定卡組...", flush=True)
    compose_all_cards(profile_path, shots_dir, cards_dir)
    print(f"🎉 全套完成！請查看：{cards_dir}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    ap.add_argument("--profile", required=True)
    ap.add_argument("--workflow", required=True)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--groups", default="", help="逗號分隔，例如 master,angles_10；留空跑全部")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    grp_list = [g.strip() for g in args.groups.split(",") if g.strip()] or None
    run_batch(
        comfy_url=args.comfy_url,
        profile_path=Path(args.profile),
        workflow_path=Path(args.workflow),
        work_dir=Path(args.workdir),
        groups=grp_list,
        resume=not args.no_resume,
        base_seed=args.seed,
    )
