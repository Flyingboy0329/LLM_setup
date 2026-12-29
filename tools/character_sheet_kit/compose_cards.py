"""Compose 8 editorial Traditional Chinese character-sheet cards from batch-generated images.

Uses Windows built-in Microsoft Edge headless (--screenshot) so typography,
rounded frames, borders, badges, and Traditional Chinese glyphs render razor-sharp
at print resolution — matching the 8 magazine-style reference cards.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional


KIT_DIR = Path(__file__).resolve().parent
SHOT_SPECS_PATH = KIT_DIR / "shot_specs.json"


def _find_browser() -> Optional[str]:
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    return shutil.which("msedge") or shutil.which("chrome")


def _img_uri(shots_dir: Path, shot_id: str) -> str:
    for ext in (".png", ".jpg", ".jpeg", ".webp"):
        p = shots_dir / f"{shot_id}{ext}"
        if p.is_file():
            return p.resolve().as_uri()
    return ""


def _esc(val: Any) -> str:
    return html.escape(str(val or ""), quote=True)


def _base_css() -> str:
    return """
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      background: #FAF6F0;
      color: #2B2623;
      font-family: "Microsoft JhengHei", "PingFang TC", "Noto Sans TC", sans-serif;
      -webkit-font-smoothing: antialiased;
    }
    .page {
      width: 100%;
      min-height: 100%;
      padding: 44px 48px 40px;
      background: linear-gradient(180deg, #FCF9F4 0%, #F7F1E7 100%);
      position: relative;
    }
    .title-wrap {
      text-align: center;
      margin-bottom: 26px;
    }
    .main-title {
      font-family: "PMingLiU", "Noto Serif TC", "Microsoft JhengHei", serif;
      font-size: 52px;
      font-weight: 700;
      letter-spacing: 3px;
      color: #2A2420;
    }
    .sub-title {
      margin-top: 8px;
      font-size: 21px;
      color: #6B625A;
      letter-spacing: 2px;
    }
    .cell-card {
      background: #FFFFFF;
      border: 1.5px solid #E6DCCE;
      border-radius: 16px;
      overflow: hidden;
      display: flex;
      flex-direction: column;
      box-shadow: 0 4px 14px rgba(55, 42, 28, 0.05);
    }
    .cell-img {
      width: 100%;
      flex: 1;
      object-fit: cover;
      object-position: center top;
      background: #F3EFE8;
      display: block;
    }
    .cell-placeholder {
      width: 100%;
      flex: 1;
      background: repeating-linear-gradient(45deg, #F3EEE6, #F3EEE6 12px, #ECE5DA 12px, #ECE5DA 24px);
      display: flex;
      align-items: center;
      justify-content: center;
      color: #8C7F70;
      font-size: 16px;
      text-align: center;
      padding: 12px;
    }
    .cell-label {
      text-align: center;
      padding: 11px 8px;
      font-size: 18px;
      font-weight: 600;
      color: #352F2B;
      background: #FDFBF7;
      border-top: 1px solid #EFE7DB;
    }
    .pill-top {
      text-align: center;
      padding: 8px 10px;
      font-size: 17px;
      font-weight: 700;
      color: #352F2B;
      background: #F6F0E6;
      border-bottom: 1px solid #E8DEC9;
    }
    """


def _render_img_or_ph(uri: str, label: str, height_px: int, fit: str = "cover") -> str:
    if uri:
        return f'<img class="cell-img" src="{uri}" style="height:{height_px}px;object-fit:{fit};" />'
    return f'<div class="cell-placeholder" style="height:{height_px}px;">待生成<br/>{_esc(label)}</div>'


def _html_card_01_profile(profile: Dict[str, Any], shots_dir: Path) -> tuple[str, int, int]:
    w, h = 1440, 1920
    half_uri = _img_uri(shots_dir, "master_half") or _img_uri(shots_dir, "angle_01_front")
    head_uri = _img_uri(shots_dir, "master_closeup") or _img_uri(shots_dir, "face_01_front")

    views = [
        ("angle_01_front", "正面"),
        ("angle_02_left_front_45", "半側"),
        ("angle_03_left_side", "側面"),
        ("angle_05_back", "背面"),
    ]
    exps = [
        ("exp_02", "微笑"),
        ("exp_01", "沉靜"),
        ("exp_16", "思考"),
    ]
    items = profile.get("representative_items") or []
    palette = profile.get("palette") or ["#F7EFE8", "#E9B9AD", "#C7988C", "#6E5249", "#241E1C"]
    traits = profile.get("appearance_traits") or []
    tags = profile.get("tags") or []

    info_rows = [
        ("姓名", profile.get("name")),
        ("年齡", profile.get("age")),
        ("身高", profile.get("height")),
        ("生日", profile.get("birthday")),
        ("星座", profile.get("zodiac")),
        ("職業", profile.get("occupation")),
        ("性格", profile.get("personality")),
        ("喜歡", profile.get("likes")),
    ]
    info_html = "".join(
        f'<tr><td style="width:88px;color:#7A6F64;padding:4px 0;">{_esc(k)}</td>'
        f'<td style="color:#2B2521;font-weight:500;padding:4px 0;">{_esc(v)}</td></tr>'
        for k, v in info_rows
    )
    traits_html = "".join(f"<li style='margin:6px 0;'>• {_esc(t)}</li>" for t in traits)
    swatches_html = "".join(
        f'<span style="display:inline-block;width:30px;height:30px;border-radius:6px;background:{_esc(c)};border:1px solid #DDD2C3;"></span>'
        for c in palette[:8]
    )
    views_html = "".join(
        f'<div class="cell-card" style="flex:1;">{_render_img_or_ph(_img_uri(shots_dir, sid), lbl, 390, "contain")}</div>'
        for sid, lbl in views
    )
    exps_html = "".join(
        f'<div class="cell-card" style="flex:1;">{_render_img_or_ph(_img_uri(shots_dir, sid), lbl, 185)}<div class="cell-label" style="font-size:15px;padding:6px;">{_esc(lbl)}</div></div>'
        for sid, lbl in exps
    )
    rep_html = "".join(
        f'<div class="cell-card" style="flex:1;">{_render_img_or_ph(_img_uri(shots_dir, f"item_0{i+1}"), it.get("label","元素"), 115)}<div class="cell-label" style="font-size:14px;padding:5px;">{_esc(it.get("label",""))}</div></div>'
        for i, it in enumerate(items[:3])
    )
    tags_html = "".join(
        f'<div style="flex:1;text-align:center;background:#F7F1E7;border:1px solid #E3D7C5;border-radius:12px;padding:12px 6px;font-size:15px;font-weight:600;color:#4B423A;">{_esc(tg)}</div>'
        for tg in tags[:4]
    )

    doc = f"""<!doctype html><html><head><meta charset="utf-8"><style>{_base_css()}
    .frame {{ border: 2px solid #D7C8B2; border-radius: 10px; padding: 30px; min-height: {h - 84}px; display:flex; flex-direction:column; gap:24px; background:#FCF9F4; }}
    .box {{ background:#FFFFFF; border:1px solid #E5DAC8; border-radius:14px; padding:20px 24px; }}
    .sec-h {{ font-size:21px; font-weight:700; color:#3A312A; margin-bottom:10px; padding-bottom:6px; border-bottom:1px solid #EFE6D8; }}
    </style></head><body><div class="page"><div class="frame">
      <div style="display:grid; grid-template-columns: 540px 1fr; gap:28px;">
        <div style="position:relative; display:flex; flex-direction:column; gap:14px;">
          <div class="cell-card" style="height:820px;">{_render_img_or_ph(half_uri, "主視覺半身像", 820)}</div>
          <div style="text-align:center;">
            <div style="font-family:Georgia,serif;font-style:italic;font-size:44px;color:#5B4E42;">{_esc(profile.get("english_name"))}</div>
            <div style="font-size:26px;letter-spacing:8px;color:#352E28;margin-top:4px;">— {_esc(profile.get("name"))} —</div>
          </div>
        </div>
        <div style="display:flex; flex-direction:column; gap:18px;">
          <div style="text-align:center; padding-top:4px;">
            <div class="main-title" style="font-size:62px;">角色設定卡</div>
            <div style="font-size:17px; letter-spacing:6px; color:#8A7D6D; margin-top:4px;">— CHARACTER PROFILE —</div>
          </div>
          <div class="box" style="display:grid; grid-template-columns: 1fr 220px; gap:18px; align-items:center;">
            <div>
              <div class="sec-h">基本資訊</div>
              <table style="width:100%; font-size:17px; border-collapse:collapse;">{info_html}</table>
            </div>
            <div class="cell-card" style="border-radius:50%; width:210px; height:210px; margin:auto;">
              {_render_img_or_ph(head_uri, "頭像", 210)}
            </div>
          </div>
          <div style="display:grid; grid-template-columns: 1fr 1fr; gap:18px; flex:1;">
            <div class="box">
              <div class="sec-h">人物簡介</div>
              <p style="font-size:17px; line-height:1.85; color:#3F3832;">{_esc(profile.get("bio"))}</p>
            </div>
            <div class="box" style="display:flex; flex-direction:column; justify-content:space-between;">
              <div>
                <div class="sec-h">外貌特徵</div>
                <ul style="list-style:none; font-size:17px; line-height:1.65; color:#3F3832;">{traits_html}</ul>
              </div>
              <div style="display:flex; gap:8px; flex-wrap:wrap; margin-top:12px;">{swatches_html}</div>
            </div>
          </div>
        </div>
      </div>

      <div style="display:grid; grid-template-columns: 1.25fr 1fr; gap:24px; flex:1;">
        <div class="box" style="display:flex; flex-direction:column;">
          <div class="sec-h">形象展示（四向基準視圖）</div>
          <div style="display:flex; gap:12px; flex:1; align-items:stretch;">{views_html}</div>
        </div>
        <div style="display:flex; flex-direction:column; gap:16px;">
          <div class="box">
            <div class="sec-h">表情設定</div>
            <div style="display:flex; gap:12px;">{exps_html}</div>
          </div>
          <div class="box">
            <div class="sec-h">代表元素</div>
            <div style="display:flex; gap:12px;">{rep_html}</div>
          </div>
          <div class="box">
            <div class="sec-h">角色標籤</div>
            <div style="display:flex; gap:10px;">{tags_html}</div>
          </div>
        </div>
      </div>

      <div style="text-align:center; font-family:'PMingLiU',serif; font-size:26px; color:#5A4F44; letter-spacing:3px; padding-top:4px;">
        {_esc(profile.get("quote_footer"))}
      </div>
    </div></div></body></html>"""
    return doc, w, h


def _html_card_02_master(profile: Dict[str, Any], shots_dir: Path) -> tuple[str, int, int]:
    w, h = 1600, 1200
    closeup = _img_uri(shots_dir, "master_closeup") or _img_uri(shots_dir, "face_01_front")
    front = _img_uri(shots_dir, "angle_01_front")
    side = _img_uri(shots_dir, "angle_03_left_side")
    back = _img_uri(shots_dir, "angle_05_back")
    doc = f"""<!doctype html><html><head><meta charset="utf-8"><style>{_base_css()}
    body, .page {{ background:#FFFFFF; }}
    </style></head><body><div class="page" style="padding:36px;background:#FFFFFF;">
      <div style="display:grid; grid-template-columns: 580px 1fr 1fr 1fr; gap:20px; align-items:end; height:{h - 72}px;">
        <div class="cell-card" style="height:820px;align-self:center;border:none;box-shadow:none;">
          {_render_img_or_ph(closeup, "正臉特寫", 820)}
        </div>
        <div class="cell-card" style="height:1060px;border:none;box-shadow:none;">
          {_render_img_or_ph(front, "正面全身", 1060, "contain")}
        </div>
        <div class="cell-card" style="height:1060px;border:none;box-shadow:none;">
          {_render_img_or_ph(side, "側面全身", 1060, "contain")}
        </div>
        <div class="cell-card" style="height:1060px;border:none;box-shadow:none;">
          {_render_img_or_ph(back, "背面全身", 1060, "contain")}
        </div>
      </div>
    </div></body></html>"""
    return doc, w, h


def _html_grid_card(
    title: str,
    subtitle: str,
    shots: List[Dict[str, Any]],
    shots_dir: Path,
    cols: int,
    img_h: int,
    pill_on_top: bool = False,
    width: int = 1600,
) -> tuple[str, int, int]:
    rows = (len(shots) + cols - 1) // cols
    height = 220 + rows * (img_h + 68)
    cards = []
    for s in shots:
        uri = _img_uri(shots_dir, s["id"])
        lbl = _esc(s["label"])
        if pill_on_top:
            cards.append(f'<div class="cell-card"><div class="pill-top">{lbl}</div>{_render_img_or_ph(uri, s["label"], img_h)}</div>')
        else:
            cards.append(f'<div class="cell-card">{_render_img_or_ph(uri, s["label"], img_h)}<div class="cell-label">{lbl}</div></div>')
    doc = f"""<!doctype html><html><head><meta charset="utf-8"><style>{_base_css()}</style></head>
    <body><div class="page">
      <div class="title-wrap">
        <div class="main-title">{_esc(title)}</div>
        {f'<div class="sub-title">{_esc(subtitle)}</div>' if subtitle else ''}
      </div>
      <div style="display:grid; grid-template-columns: repeat({cols}, 1fr); gap:18px;">
        {''.join(cards)}
      </div>
    </div></body></html>"""
    return doc, width, height


def _html_card_07_facial(profile: Dict[str, Any], shots_dir: Path) -> tuple[str, int, int]:
    w, h = 1500, 1980
    top5 = [
        ("face_01_front", "① 正臉"),
        ("face_02_left45", "② 左前45°"),
        ("face_03_right45", "③ 右前45°"),
        ("face_04_left90", "④ 左側臉"),
        ("face_05_right90", "⑤ 右側臉"),
    ]
    top5_html = "".join(
        f'<div class="cell-card"><div class="pill-top">{lbl}</div>{_render_img_or_ph(_img_uri(shots_dir, sid), lbl, 330)}</div>'
        for sid, lbl in top5
    )
    doc = f"""<!doctype html><html><head><meta charset="utf-8"><style>{_base_css()}</style></head>
    <body><div class="page">
      <div class="title-wrap"><div class="main-title">人物資訊卡・五官細節卡</div></div>
      <div style="display:grid; grid-template-columns: repeat(5, 1fr); gap:14px; margin-bottom:24px;">{top5_html}</div>
      <div style="display:grid; grid-template-columns: 1fr 1fr; gap:18px; margin-bottom:24px;">
        <div class="cell-card"><div class="pill-top">⑥ 眼睛特寫</div>{_render_img_or_ph(_img_uri(shots_dir, "detail_06_eyes"), "眼睛特寫", 320)}</div>
        <div class="cell-card"><div class="pill-top">⑦ 眉眼特寫</div>{_render_img_or_ph(_img_uri(shots_dir, "detail_07_brow_eye"), "眉眼特寫", 320)}</div>
      </div>
      <div style="display:grid; grid-template-columns: 1fr 1fr; gap:18px; margin-bottom:24px;">
        <div class="cell-card"><div class="pill-top">⑧ 鼻部特寫</div>{_render_img_or_ph(_img_uri(shots_dir, "detail_08_nose"), "鼻部特寫", 300)}</div>
        <div class="cell-card"><div class="pill-top">⑨ 唇部特寫</div>{_render_img_or_ph(_img_uri(shots_dir, "detail_09_lips"), "唇部特寫", 300)}</div>
      </div>
      <div class="cell-card" style="margin-bottom:24px;">
        <div class="pill-top">⑩ 髮際線與耳部特寫</div>
        {_render_img_or_ph(_img_uri(shots_dir, "detail_10_ear_hairline"), "髮際線與耳部特寫", 300)}
      </div>
      <div style="background:#FFFFFF;border:1px solid #E3D7C5;border-radius:12px;padding:16px 24px;display:flex;justify-content:space-between;font-size:17px;color:#4B423A;">
        <span>• 角色：{_esc(profile.get("name"))}</span>
        <span>• 皮膚與光影：自然柔和、五官協調一致</span>
        <span>• 特徵標籤：{" / ".join(_esc(t) for t in (profile.get("tags") or [])[:4])}</span>
      </div>
    </div></body></html>"""
    return doc, w, h


def render_html_to_png(browser: str, html_str: str, out_png: Path, width: int, height: int) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".html", encoding="utf-8", delete=False) as tf:
        tf.write(html_str)
        html_path = Path(tf.name)
    try:
        cmd = [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            f"--window-size={width},{height}",
            f"--screenshot={out_png.resolve()}",
            html_path.resolve().as_uri(),
        ]
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=30,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if res.returncode != 0 or not out_png.is_file():
            raise RuntimeError(f"Edge 截圖失敗 (code={res.returncode}): {res.stderr[:240]}")
    finally:
        try:
            html_path.unlink()
        except OSError:
            pass


def compose_all_cards(profile_path: Path, shots_dir: Path, out_dir: Path) -> List[Path]:
    browser = _find_browser()
    if not browser:
        raise RuntimeError("找不到 Microsoft Edge 或 Google Chrome，無法執行高清排版輸出。")

    profile = json.loads(profile_path.read_text(encoding="utf-8-sig"))
    specs = json.loads(SHOT_SPECS_PATH.read_text(encoding="utf-8-sig"))
    groups = specs["groups"]
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs: List[tuple[str, tuple[str, int, int]]] = [
        ("01_角色總覽設定卡.png", _html_card_01_profile(profile, shots_dir)),
        ("02_基準三視圖與正臉.png", _html_card_02_master(profile, shots_dir)),
        (
            "03_10個方位視圖.png",
            _html_grid_card(
                groups["angles_10"]["card_title"],
                groups["angles_10"].get("subtitle", ""),
                groups["angles_10"]["shots"],
                shots_dir,
                cols=5,
                img_h=520,
            ),
        ),
        (
            "04_10種穿搭風格.png",
            _html_grid_card(
                groups["outfits_10"]["card_title"],
                groups["outfits_10"].get("subtitle", ""),
                groups["outfits_10"]["shots"],
                shots_dir,
                cols=5,
                img_h=520,
                pill_on_top=True,
            ),
        ),
        (
            "05_10種髮型變化合集.png",
            _html_grid_card(
                groups["hairstyles_10"]["card_title"],
                groups["hairstyles_10"].get("subtitle", ""),
                groups["hairstyles_10"]["shots"],
                shots_dir,
                cols=5,
                img_h=440,
            ),
        ),
        (
            "06_18種日常表情.png",
            _html_grid_card(
                groups["expressions_18"]["card_title"],
                groups["expressions_18"].get("subtitle", ""),
                groups["expressions_18"]["shots"],
                shots_dir,
                cols=6,
                img_h=340,
            ),
        ),
        ("07_五官細節卡.png", _html_card_07_facial(profile, shots_dir)),
        (
            "08_身材比例與動作卡.png",
            _html_grid_card(
                groups["poses_10"]["card_title"],
                groups["poses_10"].get("subtitle", ""),
                groups["poses_10"]["shots"],
                shots_dir,
                cols=5,
                img_h=520,
            ),
        ),
    ]

    produced: List[Path] = []
    for fname, (html_doc, w, h) in jobs:
        out_png = out_dir / fname
        render_html_to_png(browser, html_doc, out_png, w, h)
        produced.append(out_png)
        print(f"✅ 已輸出：{out_png} ({w}x{h})", flush=True)
    return produced


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", required=True, help="角色 profile.json 路徑")
    ap.add_argument("--shots", required=True, help="ComfyUI 產出的單張圖目錄")
    ap.add_argument("--out", required=True, help="8 張設定卡輸出目錄")
    args = ap.parse_args()
    compose_all_cards(Path(args.profile), Path(args.shots), Path(args.out))
