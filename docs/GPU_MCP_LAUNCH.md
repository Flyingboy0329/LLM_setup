# GPU 還原、停用 mmap 與獨立 MCP

更新日期：2026-11-16（Asia/Taipei）。本次修改為 Python 原始碼，沒有覆蓋既有 EXE。

## 啟動

```powershell
Set-Location 'C:\Users\pan\Desktop\LLM_setup_v1.1.0'
.\.venv-cpu-sensor\Scripts\python.exe gui\app_window.py
```

GPU ACCELERATION 已依最新要求還原原本的標題、雙卡儀表與間距，移除主卡選項和記憶體偵測說明。`core/hardware.py` 也還原修改前版本，雙卡恢復原本固定 `4,3` 的配置，不再自動按容量計算比例。

右欄 Log 與 MCP-Only 使用相同的 layout stretch，各占一半，移除依網路設定區高度固定 MCP 卡片的限制。本次 1705×910 畫面驗證兩張卡片均為 345px 高。

停用 mmap、獨立 MCP Server 與十個工具保留。

## 停用 mmap

啟動前讀取實際 llama-server 的 `--help`：舊引擎使用 `--no-mmap`，本機新版使用 `--load-mode none`。無法確認支援參數時會停止啟動並顯示錯誤，避免默默以 mmap 模式載入。

本機引擎為 0.7.0-dev，build 11852；直接傳 `--no-mmap` 得到 invalid argument。改用 `--load-mode none`，連同主卡、分層及既有參數一起加上 `--version` 解析成功（exit 0）。這驗證參數相容性，未驗證完整 GGUF 載入或推論效能。

## 獨立 MCP

Log 下方選「僅 MCP Server + tools」，再按「啟動 MCP」。不需要選模型，不建立 llama-server，也不自動打開聊天網頁。模式會保存；啟動 GUI 本身不會自動啟動 MCP。完整模式仍使用既有的模型啟動流程。

獨立服務使用目前 Python 環境，綁定 `127.0.0.1`，預設 8765，佔用時尋找後續可用埠；介面顯示實際 `/mcp` 位址，供相容的本機 MCP client 連線。這是 MCP 端點，並非聊天網頁。停止按鈕與關閉主視窗都會清理自己啟動的 MCP 子程序。Windows 下先請求停止，逾時再結束子程序。

共註冊 10 個工具：讀檔、寫檔、PowerShell、搜尋、股票、硬體遙測、符號數學、網頁正文、線性規劃、模型清單。修正原先錯誤的函式 import，補齊三個未註冊工具，並相容本機 MCP 2.x 的 MCPServer 命名。原有工具金鑰驗證保留，沒有修改認證設定。外部搜尋、股票及網頁來源是否可用，於呼叫時才能確認。

## 驗證

```powershell
.\.venv-cpu-sensor\Scripts\python.exe -m unittest discover -s tests -v
.\.venv-cpu-sensor\Scripts\python.exe tools\verify_launch_ui.py
```

- 單元測試：20 項通過，exit 0，包含原有 18 項硬體監控測試。已移除針對撤回的 GPU 自動配置功能所新增的三項測試。
- 真實 HTTP MCP initialize、list_tools（10 個）、模型清單與符號數學呼叫成功；空金鑰寫檔被拒，沒有建立檔案。
- GUI 模式切換、GPU 選項已移除、Log/MCP 等高、MCP 啟動／停止與引擎參數解析通過；驗證期間未啟動模型。
- 最新畫面與機器可讀結果：`docs/verification/gpu_revert_equal_panels_20261116/`。前一輪紀錄保留。畫面使用 offscreen 渲染，不包含真實硬體即時讀數。
- MCP 1.x 相容分支未在另一個環境實測。未重打包 EXE、未測試完整 GGUF 推論、未呼叫外部付費／網路工具。

修改前的來源及設定備份位於 `backups/ui_gpu_mcp_20261116/`；設定備份可能包含本機金鑰，請保留於本機。

本次還原前的程式備份位於 `backups/gpu_revert_equal_panels_20261116/`。沒有修改使用者設定檔；先前儲存的主卡選項不再讀取。
