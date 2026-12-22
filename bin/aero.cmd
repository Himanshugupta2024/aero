@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "AERO_PY=%~dp0..\runtime\python\python.exe"
if not exist "%AERO_PY%" set "AERO_PY=%~dp0..\..\runtime\python\python.exe"
if not exist "%AERO_PY%" set "AERO_PY=%USERPROFILE%\.aero\.venv\Scripts\python.exe"
if not exist "%AERO_PY%" set "AERO_PY=%USERPROFILE%\.aero\voice-venv\Scripts\python.exe"
if not exist "%AERO_PY%" set "AERO_PY=python"
set "AERO_CLI=%~dp0..\app\local_agent\cli.py"
if not exist "%AERO_CLI%" set "AERO_CLI=%~dp0..\local_agent\cli.py"
"%AERO_PY%" "%AERO_CLI%" %*
exit /b %ERRORLEVEL%
