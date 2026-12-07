$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $PSScriptRoot
$taskAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $taskAdmin) { throw 'Administrator required for the existing PawnIO device.' }
$taskSummary = [ordered]@{admin=$true; integrated_exit=$null; packaged_exit=$null; error=$null}
try {
    & (Join-Path $taskRoot '.venv-cpu-sensor\Scripts\python.exe') (Join-Path $PSScriptRoot 'verify_cpu_telemetry.py') --output (Join-Path $taskRoot 'cpu_dll_integrated_telemetry.jsonl')
    $taskSummary.integrated_exit = $LASTEXITCODE
    & (Join-Path $taskRoot 'dist\cpu-sensor\cpu_sensor_probe\cpu_sensor_probe.exe') --samples 6 --output (Join-Path $taskRoot 'cpu_dll_packaged_probe.jsonl')
    $taskSummary.packaged_exit = $LASTEXITCODE
} catch {
    $taskSummary.error = $_.Exception.Message
} finally {
    $taskSummary | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $taskRoot 'cpu_dll_packaged_result.json') -Encoding UTF8
}
