@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
"%USERPROFILE%\.freefall\voice-venv\Scripts\python.exe" "%USERPROFILE%\.freefall\local_agent\cli.py" %*
exit /b %ERRORLEVEL%
