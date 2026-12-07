# Run this diagnostic from an elevated PowerShell. No models are started.
$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
$taskPython = Join-Path $taskRoot '.venv-cpu-sensor\Scripts\python.exe'
$taskProbe = Join-Path $PSScriptRoot 'probe_cpu_package.py'
$taskDlls = Join-Path $taskRoot '.cpu_sensor_test_lib'
$taskResult = Join-Path $taskRoot 'cpu_dll_admin_result.json'
$taskAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $taskAdmin) { throw 'Please run this diagnostic as Administrator.' }
$taskSummary = [ordered]@{admin=$taskAdmin; comparison_exit=$null; standalone_exit=$null; error=$null}
try {
    # Establish a temporary HTTP reference for the comparison stage only.
    $taskHttpUp = $false
    try {
        $taskReply = Invoke-WebRequest 'http://127.0.0.1:8085/data.json' -UseBasicParsing -TimeoutSec 2 -Proxy $null
        $taskHttpUp = $taskReply.StatusCode -eq 200
    } catch { }
    if (-not $taskHttpUp) {
        Start-Process -FilePath 'D:\LibreHardwareMonitor\LibreHardwareMonitor.exe' -WorkingDirectory 'D:\LibreHardwareMonitor' -WindowStyle Hidden
        Start-Sleep -Seconds 4
    }
    & $taskPython $taskProbe --dll-dir $taskDlls --samples 8 --output (Join-Path $taskRoot 'cpu_dll_probe_admin_comparison.jsonl')
    $taskSummary.comparison_exit = $LASTEXITCODE

    # This stop is scoped strictly to the monitor processes requested in Phase 2.
    Get-Process -Name LibreHardwareMonitor -ErrorAction SilentlyContinue | Stop-Process -Force
    Start-Sleep -Seconds 2
    & $taskPython $taskProbe --dll-dir $taskDlls --samples 12 --output (Join-Path $taskRoot 'cpu_dll_probe_admin_standalone.jsonl')
    $taskSummary.standalone_exit = $LASTEXITCODE
} catch {
    $taskSummary.error = $_.Exception.Message
} finally {
    $taskSummary | ConvertTo-Json | Set-Content -LiteralPath $taskResult -Encoding UTF8
}
