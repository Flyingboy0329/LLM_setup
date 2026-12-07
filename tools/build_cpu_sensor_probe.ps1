# Reproduce the onedir CPU-only packaging validation; does not rebuild the main app.
$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
Push-Location -LiteralPath $taskRoot
try {
    & '.\.venv-cpu-sensor\Scripts\python.exe' -m PyInstaller --noconfirm --onedir --name cpu_sensor_probe --paths . --collect-all pythonnet --collect-all clr_loader --add-data 'hardware_monitor:hardware_monitor' --distpath 'dist\cpu-sensor' --workpath 'build\cpu-sensor' 'tools\probe_cpu_package.py'
    if ($LASTEXITCODE -ne 0) { throw 'CPU probe build failed' }
} finally { Pop-Location }
