# 內嵌 CPU Package 感測器整合

實機日期：2026-11-01，Asia/Taipei。JSONL 的時間戳記使用 UTC（加 8 小時即台灣時間）。

## 結果與使用方式

已完成真實 DLL 獨立讀取與正式 TelemetryThread 整合。優先順序：

1. 程序內 LibreHardwareMonitorLib（僅啟用 CPU）。
2. 原有 `http://127.0.0.1:8085/data.json` 備援，保留原有 timeout、localhost、拒絕代理／重新導向與識別檢查。
3. 全部失敗顯示 `N/A`，不推算、不沿用上次失敗前的溫度。

本機 **需要管理員權限** 才能由 DLL 讀到 CPU Package。一般權限實測只能列舉感測器，溫度是 `None`。DLL 依賴已存在且執行中的 PawnIO 2.1.0.0 驅動，並不是不需要驅動的純 Python 方案。

本次 pythonnet 安裝在專案獨立環境，沒有修改全域 Python。請在管理員 PowerShell 執行：

```powershell
Set-Location 'C:\Users\pan\Desktop\LLM_setup_v1.1.0'
.\.venv-cpu-sensor\Scripts\python.exe gui\app_window.py
```

不需要執行 LibreHardwareMonitor.exe 或啟動模型。CPU-only 驗證腳本完全不載入模型啟動流程：

```powershell
.\.venv-cpu-sensor\Scripts\python.exe tools\probe_cpu_package.py --samples 12 --output cpu_probe.jsonl
```

其他 Python 環境需先安裝 `requirements-cpu-sensor.txt`；缺少 pythonnet 時自動保留 HTTP 備援，不會在 GUI 中自動安裝套件或要求提權。

## 調查與階段門檻

- 原始 LHM 為 0.9.6.0、.NET Framework 組件，參考 mscorlib 4.0；本機已安裝 .NET Framework 4.8（CLR 顯示 4.0.30319.42000）。
- 實測 Python 3.14.8 x64 + pythonnet 3.2.1 + clr_loader 0.3.1 可透過 `load("netfx")` 載入並讀取。
- DLL 具有下載來源標記，直接載入原檔實測得到 `0x80131515`。原始 D 槽檔案未修改；專案使用逐位元相同的本機部署副本，不保留來源 ADS。27 個 DLL 的 SHA-256 記錄於 `hardware_monitor/SHA256.json`，均與 D 槽原檔相同。
- PawnIO 已安裝並執行，本次未安裝、更新、停止或修改該驅動。
- 管理員實測完成 HTTP 對照、關閉所有 LHM 程序、12 筆獨立讀數、正常 Close 後，才修改正式 GUI。
- 初始化採用 `Computer.IsCpuEnabled=True`；GPU、RAM、主機板、儲存、網路等 LHM 選項維持未啟用。
- 僅接受 `HardwareType=Cpu`、硬體 `/intelcpu/0`、名稱 `13th Gen Intel Core i5-13600K` 之下，`SensorType=Temperature`、名稱 `CPU Package`、ID `/intelcpu/0/temperature/16` 的有效數值。

## 實機結果

| 測試 | 實際結果 | 原始紀錄 |
|---|---|---|
| 一般權限 DLL | 正確感測器可列舉，溫度 `None`；Close 正常 | `cpu_dll_probe_nonadmin.jsonl` |
| 管理員 DLL 與 HTTP | DLL 8 筆：67/57/53/61/64/66/54/68°C；HTTP 有 7 組有效對照 | `cpu_dll_probe_admin_comparison.jsonl` |
| 所有 LHM 程序已關閉 | 12/12 筆 DLL 有效：62/59/60/59/65/62/67/64/68/55/52/58°C；所有樣本 `monitors=[]`，HTTP 不可用 | `cpu_dll_probe_admin_standalone.jsonl` |
| 正式背景監控及 ThermoMeter | 58 次 telemetry signal、8 次 CPU 輪詢；DLL 來源；CPU widget 有真實讀數；GPU0/GPU1/RAM 持續更新 | `cpu_dll_integrated_telemetry.jsonl` |
| PyInstaller onedir CPU probe | 6/6 筆有效：68/52/62/58/56/56°C；使用包內 DLL，無 LHM 程序，正常 Close | `cpu_dll_packaged_probe.jsonl` |

HTTP 對照差異（DLL − HTTP）：`-16/-5/+7/-4/-4/-5/+9°C`，平均 −2.57°C，平均絕對差 7.14°C。兩者精確對應同一感測器，但為不同程序、不同取樣時間；這份資料無法證明每次讀數只差幾度，亦沒有用平滑或偏移值掩蓋差異。若需嚴格同時誤差校準，尚需同步取樣／穩態測試。

正式流程驗證使用真實 `TelemetryThread` 與 `ThermoMeter`，不初始化完整視窗的模型偵測／生命週期。紀錄確認 CPU 讀取全部在背景執行緒、停止後 `telemetry_running=false`、Computer 已釋放且外部監控程序為空。這不是「完整主應用各功能已全部回歸」的宣稱。

## 生命週期與錯誤處理

- 每個 telemetry worker 擁有一個 CPU provider；首次讀取才載入 CLR 與開啟 Computer。
- 沿用 1.5 秒輪詢間隔，DLL 實測 Update 約 0.22–0.28 秒；不在 GUI 主執行緒進行。
- 讀取失敗立即回傳不可用，關閉 Computer，嘗試 HTTP；DLL 初始化／失敗重試間隔為 30 秒，避免每 0.2 秒反覆載入。
- HTTP 失敗不停止 worker；兩者皆失敗後，下次 telemetry signal 將溫度計清為 `N/A`。
- worker 的 `finally` 關閉 Computer，`stop()` 等待 worker 正常結束；不建立額外常駐程序。
- CLR 由 pythonnet 維持至應用程序退出，並未假稱 `Computer.Close()` 會卸載整個 .NET Runtime。

## 檔案與測試

正式變更：`core/cpu_temperature.py`、`gui/app_window.py`、`requirements-cpu-sensor.txt`、`hardware_monitor/`。

驗證工具：`tools/probe_cpu_package.py`、`tools/verify_cpu_dll_admin.ps1`、`tools/verify_cpu_telemetry.py`、`tools/verify_cpu_packaged_admin.ps1`、`tools/build_cpu_sensor_probe.ps1`。

測試：`tests/test_cpu_dll_probe.py`、`tests/test_hardware_monitor.py`。18 項測試通過，含精確識別、無效溫度、失敗不沿用、Close、重試、DLL 優先／HTTP 備援、輪詢節奏及既有門檻。故障注入的單元測試與上述真實硬體紀錄分開計算。

AST 比對確認 `gui/app_window.py` 只有兩個既有定義改變：`read_cpu_package_temperature`、`TelemetryThread`，另加 CPU provider import。GPU/RAM、RingMeter、llama-server、MCP、模型生命週期定義未改。

## 打包相依性與限制

- 已建置 CPU-only onedir：`dist/cpu-sensor/cpu_sensor_probe/cpu_sensor_probe.exe`；保留整個資料夾，不能單獨搬 exe。
- 重現建置：`tools/build_cpu_sensor_probe.ps1`，使用 PyInstaller 6.22.3、hooks-contrib 2026.9，收集 pythonnet、clr_loader 與 `hardware_monitor` 資料夾。pythonnet 的 Python.Runtime.dll 與 CLR 載入器也必須帶入。
- 正式 provider 在凍結模式以 `sys._MEIPASS/hardware_monitor` 尋找 DLL；不回頭依賴 D 槽安裝路徑。CPU-only exe 實測環境紀錄可核對此路徑。
- 本次沒有重新打包或覆蓋原來的 AI Director Studio exe。完整 GUI、onefile、乾淨 Windows、缺少 PawnIO／.NET 的新機部署仍未驗證。完整應用打包時需沿用上述額外相依檔案，並由使用者選擇以管理員權限啟動；沒有擅自改變主程式的權限 manifest。
- DLL 並未擺脫 PawnIO 驅動與 .NET Framework；已擺脫 LibreHardwareMonitor.exe 常駐程序。沒有安裝自動提權服務或排程。
- 硬體與感測器 ID 綁定本次實機，換 CPU 或 DLL schema 後需重新驗證。重新下載帶有來源標記的 DLL 也可能再次遭 CLR 拒絕，會安全退回 HTTP／N/A。
- DLL 的同步硬體呼叫沒有可中斷的硬性 timeout；本機實測短時間完成，但若底層驅動卡住，可能延遲 telemetry worker 與關閉等待。GUI 不會直接在主執行緒執行該呼叫。
- `hardware_monitor/*.dll` 受既有全域 `*.dll` gitignore 規則影響；若日後納入版本控制／發佈流程，請確保實際部署檔案有被帶入，並保留各上游授權。

參考：[pythonnet runtime 載入](https://pythonnet.github.io/pythonnet/python.html)、[此版本 LHM Computer 原始碼](https://github.com/LibreHardwareMonitor/LibreHardwareMonitor/blob/3d331e3370efb858411f19511373eff65a218701/LibreHardwareMonitorLib/Hardware/Computer.cs)、[此版本 PawnIO 存取](https://github.com/LibreHardwareMonitor/LibreHardwareMonitor/blob/3d331e3370efb858411f19511373eff65a218701/LibreHardwareMonitorLib/PawnIo/PawnIo.cs)、[PyInstaller hooks](https://pyinstaller.org/en/stable/hooks.html)。
