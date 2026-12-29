# LLM_Setup Mobile UI (`mobile_ui/`)

此資料夾為 **LLM_Setup 遙控端（Material 3 Expressive 5 頁手機版 UI）** 的獨立前端資源目錄，同時作為：
1. `core/tailscale_remote.py` 即時提供給手機/iPad 瀏覽器的 PWA 來源（Single Source of Truth）。
2. 後續使用 **Capacitor / Android WebView / Trusted Web Activity (TWA)** 封裝成 `.apk` 的直接前端基底。

## 檔案結構
- `index.html`：完整 5 頁遙控端介面（首頁 / 定時任務 / 部屬模型 / 連接 / 設定）
- `manifest.webmanifest`：PWA 應用程式清單
- `icon.svg`：App 圖示
