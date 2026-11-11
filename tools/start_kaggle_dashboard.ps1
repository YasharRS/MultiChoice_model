param(
    [switch]$Once,
    [switch]$Plain,
    [string]$Jobs,
    [string]$State,
    [double]$Interval = 30,
    [switch]$Terminal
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
if (-not $Terminal -and -not $Jobs -and -not $State -and -not $Plain) {
    $portalLauncher = Join-Path $PSScriptRoot 'kaggle_live_portal.py'
    $portalAction = if ($Once) { 'status' } else { 'start' }
    & $kaggleDashboardPython -B -X utf8 $portalLauncher $portalAction
    exit $LASTEXITCODE
}
$kaggleDashboardArguments = @($kaggleDashboardScript)
if ([bool]$Jobs -ne [bool]$State) { throw 'Provide both -Jobs and -State, or omit both.' }
if ($Jobs) { $kaggleDashboardArguments += @('--jobs', $Jobs, '--state', $State) }
$kaggleDashboardArguments += @('--interval', $Interval)
if ($Once) { $kaggleDashboardArguments += '--once' }
if ($Plain) { $kaggleDashboardArguments += '--plain' }
& $kaggleDashboardPython @kaggleDashboardArguments
exit $LASTEXITCODE
