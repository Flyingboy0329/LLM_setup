"""On-demand camera capture (DJI Pocket 4 / UVC) and camera enumeration for Ahpan Jarvis."""

from __future__ import annotations

import base64
from datetime import datetime
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
import uuid


def get_vision_capabilities() -> Dict[str, Any]:
    """Check whether OpenCV (cv2) is available."""
    try:
        import cv2  # type: ignore
        return {"opencv": True, "version": getattr(cv2, "__version__", "unknown")}
    except ImportError:
        return {"opencv": False, "version": None}


def list_camera_devices() -> List[Dict[str, Any]]:
    """Enumerate available camera devices with friendly OS names via QtMultimedia."""
    devices: List[Dict[str, Any]] = []
    try:
        from PyQt6.QtMultimedia import QMediaDevices

        for idx, cam in enumerate(QMediaDevices.videoInputs()):
            cam_id = bytes(cam.id()).hex()
            devices.append({
                "index": idx,
                "id": cam_id,
                "name": str(cam.description() or f"Camera {idx}"),
                "is_default": bool(cam.isDefault()),
            })
    except Exception:
        pass
    return devices


def resolve_camera_index(camera_id: str = "", camera_name: str = "", fallback_index: int = 0) -> int:
    """Resolve friendly camera name or device ID to OpenCV integer index without silent wrong-camera fallback."""
    cams = list_camera_devices()
    clean_id = (camera_id or "").strip()
    if clean_id:
        for c in cams:
            if c["id"] == clean_id:
                return int(c["index"])
        raise ValueError(f"找不到指定的攝影機 ID：{clean_id}")
    clean_name = (camera_name or "").strip()
    if clean_name:
        low = clean_name.lower()
        for c in cams:
            if low in c["name"].lower():
                return int(c["index"])
        raise ValueError(f"找不到符合名稱的攝影機：{clean_name}")
    if isinstance(fallback_index, bool):
        raise ValueError(f"無效的攝影機索引：{fallback_index}")
    try:
        idx = int(fallback_index)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"無效的攝影機索引：{fallback_index}") from exc
    if idx < 0:
        raise ValueError(f"攝影機索引不可為負數：{idx}")
    return idx


def should_trigger_vision(user_text: str, keywords: Iterable[str]) -> bool:
    """Return True when the user's message asks Jarvis to inspect the camera view."""
    if not user_text:
        return False
    low = user_text.lower()
    return any(str(kw).lower() in low for kw in keywords if str(kw).strip())


def capture_camera_frame(
    *,
    camera_index: int = 0,
    capture_size: Tuple[int, int] = (1280, 720),
    save_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Grab a single frame from UVC camera (e.g. DJI Pocket 4) and encode as JPEG base64."""
    if isinstance(camera_index, bool):
        return {"ok": False, "error": f"無效的攝影機索引 (index={camera_index})。"}
    try:
        cam_idx = int(camera_index)
    except (TypeError, ValueError):
        return {"ok": False, "error": f"無效的攝影機索引 (index={camera_index})。"}
    if cam_idx < 0:
        return {"ok": False, "error": f"攝影機索引不可為負數 (index={cam_idx})。"}

    try:
        import cv2  # type: ignore
    except ImportError:
        return {
            "ok": False,
            "error": "尚未安裝 opencv-python，無法擷取鏡頭畫面（請執行 pip install opencv-python）。",
        }

    backend = getattr(cv2, "CAP_DSHOW", 0) if os.name == "nt" else 0
    cap = cv2.VideoCapture(cam_idx, backend) if backend else cv2.VideoCapture(cam_idx)
    if not cap or not cap.isOpened():
        if cap:
            cap.release()
        cap = cv2.VideoCapture(cam_idx)
    if not cap or not cap.isOpened():
        if cap:
            cap.release()
        return {
            "ok": False,
            "error": f"無法開啟攝影機 (index={cam_idx})，請確認 DJI Pocket 4 已切換至 Webcam/UVC 模式。",
        }

    try:
        w, h = int(capture_size[0]), int(capture_size[1])
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
        frame = None
        for _ in range(4):
            ok, cand = cap.read()
            if ok and cand is not None:
                frame = cand
        if frame is None:
            return {"ok": False, "error": "攝影機已連接但無法讀取有效影像幀。"}

        if frame.shape[1] != w or frame.shape[0] != h:
            frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)

        ok_enc, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok_enc:
            return {"ok": False, "error": "影像編碼 JPEG 失敗。"}

        jpg_bytes = bytes(buf)
        b64 = base64.b64encode(jpg_bytes).decode("ascii")

        saved_path = None
        if save_dir is not None:
            out_dir = Path(save_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            fname = f"capture_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}_{uuid.uuid4().hex[:6]}.jpg"
            target = out_dir / fname
            target.write_bytes(jpg_bytes)
            saved_path = str(target)

        return {
            "ok": True,
            "width": int(frame.shape[1]),
            "height": int(frame.shape[0]),
            "base64_jpeg": b64,
            "saved_path": saved_path,
        }
    finally:
        cap.release()
