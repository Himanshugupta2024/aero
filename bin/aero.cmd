@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
"%USERPROFILE%\.aero\voice-venv\Scripts\python.exe" "%USERPROFILE%\.aero\local_agent\cli.py" %*
exit /b %ERRORLEVEL%
