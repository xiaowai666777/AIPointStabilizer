@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0.."

set "PY=%~dp0..\.venv311\Scripts\python.exe"

if not exist "%PY%" (
  echo [x] 未找到 .venv311 解释器：%PY%
  echo     请先创建虚拟环境：py -3.11 -m venv .venv311
  pause
  exit /b 1
)

"%PY%" -X utf8 "%~dp0start_aips.py" %*
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" pause
exit /b %RC%
