<#
.SYNOPSIS
  Runner for the emotion recognition project: predictions, data preparation, training, audits, tests.

.EXAMPLE
  .\scripts\run_recognition.ps1 predict-audio  -Files song.mp3
  .\scripts\run_recognition.ps1 predict-va     -Files song.mp3
  .\scripts\run_recognition.ps1 predict-midi   -Files piece.mid
  .\scripts\run_recognition.ps1 rank           -Target calm -Files a.mid,b.mid,c.mid
  .\scripts\run_recognition.ps1 status
  .\scripts\run_recognition.ps1 rebuild-caches
  .\scripts\run_recognition.ps1 test

.NOTES
  Set EMOTION_PYTHON or EMOTION_GPU_PYTHON to select an interpreter.
  Set HF_HOME to select the Hugging Face cache.
#>
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string]$Action,
    [string[]]$Files = @(),
    [string]$Target = '',
    [string]$Model = '',
    [ValidateSet('symbolic', 'audio')]
    [string]$Domain = 'symbolic',
    [switch]$Force,
    [switch]$AllowDownload,
    [string]$Device = 'auto',
    [string]$Confirm = ''
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot

$Python = $env:EMOTION_PYTHON
if (-not $Python) { $Python = 'python' }
$env:PYTHONIOENCODING = 'utf-8'

$resolved = @($Files | ForEach-Object { (Resolve-Path $_).Path })
switch ($Action) {
    'predict-audio' { $argsList = @('-m', 'src.interfaces', 'audio') + $resolved }
    'predict-va'    { $argsList = @('-m', 'src.interfaces', 'va') + $resolved }
    'predict-midi'  { $argsList = @('-m', 'src.interfaces', 'midi') + $resolved }
    'rank'          { $argsList = @('-m', 'src.interfaces', 'rank', '--target', $Target, '--domain', $Domain) + $resolved }
    default {
        $argsList = @('-m', 'src.workflow', $Action, '--device', $Device)
        if ($Force) { $argsList += '--force' }
        if ($AllowDownload) { $argsList += '--allow-download' }
        if ($Confirm) { $argsList += @('--confirm', $Confirm) }
    }
}
if ($Model -and $Action -in @('predict-va', 'predict-midi', 'rank')) { $argsList += @('--model', $Model) }

Push-Location $Root
try {
    & $Python @argsList
    $code = $LASTEXITCODE
} finally {
    Pop-Location
}
if ($code -ne 0) { Write-Host "[run_recognition] $Action failed (exit $code)" -ForegroundColor Red; exit $code }
