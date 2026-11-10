param(
    [string]$RoundId = '20261031t201300z',
    [switch]$Once
)
$ErrorActionPreference = 'Stop'
$researchDashboardPython = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python313\python.exe'
if (-not (Test-Path -LiteralPath $researchDashboardPython)) { throw 'The isolated-account API interpreter is unavailable.' }
$researchRepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $researchRepoRoot
try { $Host.UI.RawUI.WindowTitle = 'SNN to Wang | Human fitting | 6 Kaggle accounts' } catch { }
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$env:PYTHONUTF8 = '1'
$researchPortal = Join-Path (Split-Path -Parent $researchRepoRoot) 'work\dashboard_live_20261031\six_account_terminal.html'
$researchDashboardArguments = @('-X','utf8','-m','tools.watch_research','--round-id',$RoundId,'--interval','30','--html-snapshot',$researchPortal)
if ($Once) { $researchDashboardArguments += '--once' }
& $researchDashboardPython @researchDashboardArguments
exit $LASTEXITCODE
