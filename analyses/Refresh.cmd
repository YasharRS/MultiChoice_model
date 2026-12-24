@echo off
setlocal
python -X utf8 -B "%~dp0refresh.py"
if errorlevel 1 (
  echo The analysis catalog needs attention. See the messages above.
  pause
  exit /b 1
)
start "" "%~dp0index.html"
