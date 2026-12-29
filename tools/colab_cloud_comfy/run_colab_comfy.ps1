<#
.SYNOPSIS
    One-shot Google Colab GPU ComfyUI batch launcher (via WSL2 google-colab-cli) with GUARANTEED auto-stop.
.DESCRIPTION
    Provisions a Colab GPU VM (default L4 = ~1.5 CU/hr), uploads your workflow + jobs + reference image,
    runs headless ComfyUI batch generation, downloads /content/colab_outputs.zip back to local disk,
    and ALWAYS calls `colab stop -s $Session` in a `finally` block so you never leak Compute Units.
.EXAMPLE
    .\run_colab_comfy.ps1 -Gpu L4 -Workflow "..\character_sheet_kit\workflow_qwen21_api.json" -RefImage "C:\path\me.png"
#>
param(
    [ValidateSet("T4", "L4", "G4", "A100", "H100")]
    [string]$Gpu = "L4",
    [string]$Session = "agy-comfy",
    [Parameter(Mandatory = $true)]
    [string]$Workflow,
    [string]$Jobs = "",
    [string]$ModelsManifest = "",
    [string]$RefImage = "",
    [string]$Prompt = "",
    [string]$OutputDir = "C:\Users\pan\Desktop\LLM_setup_v1.1.0\runtime\colab_outputs",
    [switch]$KeepSession
)

$ErrorActionPreference = "Stop"

function To-WslPath([string]$WinPath) {
    $abs = (Resolve-Path $WinPath).Path
    $drive = $abs.Substring(0, 1).ToLower()
    $rest = $abs.Substring(2).Replace("\", "/")
    return "/mnt/$drive$rest"
}

function Invoke-Colab([string]$BashCmd) {
    $script = "export PATH=`"`$HOME/.local/bin:`$PATH`"`n$BashCmd`n"
    $script | wsl -d Ubuntu -- bash -s
    if ($LASTEXITCODE -ne 0) {
        throw "WSL colab command failed (exit $LASTEXITCODE): $BashCmd"
    }
}

$scriptWin = Join-Path $PSScriptRoot "colab_comfy_batch.py"
$scriptWsl = To-WslPath $scriptWin
$wfWsl = To-WslPath $Workflow
New-Item -ItemType Directory -Force -Path $OutputDir | Out-Null
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$outZipWin = Join-Path $OutputDir "colab_${Session}_${stamp}.zip"
$outZipWsl = "/mnt/" + $outZipWin.Substring(0, 1).ToLower() + $outZipWin.Substring(2).Replace("\", "/")

Write-Host "[Colab] Provisioning GPU=$Gpu session='$Session'..." -ForegroundColor Cyan
$allocated = $false
try {
    Invoke-Colab "colab new -s '$Session' --gpu '$Gpu'"
    $allocated = $true

    Invoke-Colab "colab upload -s '$Session' '$scriptWsl' /content/colab_comfy_batch.py"
    Invoke-Colab "colab upload -s '$Session' '$wfWsl' /content/workflow_api.json"

    $pyArgs = @("--workflow", "/content/workflow_api.json", "--out-zip", "/content/colab_outputs.zip")
    if ($Jobs) {
        $jobsWsl = To-WslPath $Jobs
        Invoke-Colab "colab upload -s '$Session' '$jobsWsl' /content/jobs.json"
        $pyArgs += @("--jobs", "/content/jobs.json")
    } elseif ($Prompt) {
        $safePrompt = $Prompt.Replace("'", "'""'""'")
        $pyArgs += @("--prompt", "'$safePrompt'")
    }
    if ($ModelsManifest) {
        $mmWsl = To-WslPath $ModelsManifest
        Invoke-Colab "colab upload -s '$Session' '$mmWsl' /content/models.json"
        $pyArgs += @("--models-manifest", "/content/models.json")
    }
    if ($RefImage) {
        $refWsl = To-WslPath $RefImage
        $refName = Split-Path $RefImage -Leaf
        Invoke-Colab "colab upload -s '$Session' '$refWsl' '/content/$refName'"
        $pyArgs += @("--ref-image", "'/content/$refName'")
    }

    $argStr = $pyArgs -join " "
    Write-Host "[Colab] Running headless ComfyUI batch on $Gpu..." -ForegroundColor Yellow
    Invoke-Colab "colab ssh -s '$Session' -- python3 /content/colab_comfy_batch.py $argStr"

    Write-Host "[Colab] Downloading outputs -> $outZipWin" -ForegroundColor Green
    Invoke-Colab "colab download -s '$Session' /content/colab_outputs.zip '$outZipWsl'"
    Expand-Archive -Path $outZipWin -DestinationPath (Join-Path $OutputDir "job_$stamp") -Force
    Write-Host "[Colab] Done! Extracted to $(Join-Path $OutputDir "job_$stamp")" -ForegroundColor Green
}
finally {
    if ($allocated -and -not $KeepSession) {
        Write-Host "[Colab] Releasing session '$Session' to prevent Compute Unit drain..." -ForegroundColor Magenta
        "export PATH=`"`$HOME/.local/bin:`$PATH`"`ncolab stop -s '$Session' || true`n" | wsl -d Ubuntu -- bash -s
    }
}
