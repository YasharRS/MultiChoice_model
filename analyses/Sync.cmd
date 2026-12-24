@echo off
setlocal
python -X utf8 -B "%~dp0tools\sync.py"
if errorlevel 1 (
  echo GitHub update incomplete. Review the messages above.
  pause
  exit /b 1
)
start "" "https://github.com/YasharRS/MultiChoice_model/tree/main/analyses"
