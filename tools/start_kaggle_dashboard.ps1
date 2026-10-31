param(
    [switch]$Once,
    [switch]$Plain
)

$ErrorActionPreference = 'Stop'
$kaggleDashboardPython = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python313\python.exe'
$kaggleDashboardScript = Join-Path $PSScriptRoot 'watch_kaggle_vision.py'
if (-not (Test-Path -LiteralPath $kaggleDashboardPython)) {
    throw "Dashboard Python was not found: $kaggleDashboardPython"
}
try { $Host.UI.RawUI.WindowTitle = 'Kaggle Live Dashboard | GPU usage + remaining quota' } catch { }
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$env:PYTHONUTF8 = '1'
$kaggleDashboardArguments = @($kaggleDashboardScript)
if ($Once) { $kaggleDashboardArguments += '--once' }
if ($Plain) { $kaggleDashboardArguments += '--plain' }
& $kaggleDashboardPython @kaggleDashboardArguments
exit $LASTEXITCODE
