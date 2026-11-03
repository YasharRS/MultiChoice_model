param(
    [string]$RoundId = '20261031t201300z',
    [switch]$Once
)
$ErrorActionPreference = 'Stop'
$researchDashboardPython = Join-Path $env:LOCALAPPDATA 'Programs\Python\Python313\python.exe'
if (-not (Test-Path -LiteralPath $researchDashboardPython)) { throw 'The isolated-account API interpreter is unavailable.' }
Set-Location -LiteralPath (Split-Path -Parent $PSScriptRoot)
try { $Host.UI.RawUI.WindowTitle = 'SNN to Wang | Human fitting | 6 Kaggle accounts' } catch { }
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
$env:PYTHONUTF8 = '1'
$researchDashboardArguments = @('-X','utf8','-m','tools.watch_research','--round-id',$RoundId,'--interval','30')
if ($Once) { $researchDashboardArguments += '--once' }
& $researchDashboardPython @researchDashboardArguments
exit $LASTEXITCODE
