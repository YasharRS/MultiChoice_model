param(
    [string]$RoundId = '20261031t201300z',
    [string]$StdpWork,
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
if ($StdpWork) {
    $stdpWorkPath = (Resolve-Path -LiteralPath $StdpWork).Path
    try { $Host.UI.RawUI.WindowTitle = 'SNN to Wang | Research terminal | Conv3 STDP' } catch { }
    $stdpArguments = @('-B','-X','utf8','-m','tools.stdp_terminal_dashboard','--work',$stdpWorkPath)
    if ($Once) { $stdpArguments += '--once' }
    & $researchDashboardPython @stdpArguments
    exit $LASTEXITCODE
}
$researchPortal = Join-Path (Split-Path -Parent $researchRepoRoot) 'work\dashboard_live_20261031\six_account_terminal.html'
$researchDashboardArguments = @('-X','utf8','-m','tools.watch_research','--round-id',$RoundId,'--interval','30','--html-snapshot',$researchPortal)
if ($Once) { $researchDashboardArguments += '--once' }
& $researchDashboardPython @researchDashboardArguments
exit $LASTEXITCODE
