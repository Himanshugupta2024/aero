@echo off
setlocal
REM Example Aero launcher — copy to %USERPROFILE%\.aero\Aero.cmd and adjust paths if needed.
if not defined AERO_HOME set "AERO_HOME=%USERPROFILE%\.aero"
set "AERO_REPO=%~dp0"
if exist "%~dp0app\local_agent\runner.py" set "AERO_REPO=%~dp0app\"
set "PYTHONUTF8=1"
set "PYTHONPATH=%AERO_REPO%"

REM Optional: local whisper-server binary & model path (if installed)
REM set "WHISPER_SERVER_BIN=%AERO_HOME%\whisper.cpp\whisper-server.exe"
REM set "WHISPER_MODEL=%AERO_HOME%\whisper.cpp\ggml-base.bin"
set "WHISPER_PROMPT=Hey Aero. Open Chrome, Close Chrome, Open VS Code, Open WhatsApp, LinkedIn, YouTube, AutoCAD, Gemini, ChatGPT, open karo, band karo, screen padho."

set "AERO_PY=%~dp0runtime\python\python.exe"
if not exist "%AERO_PY%" set "AERO_PY=%AERO_HOME%\.venv\Scripts\python.exe"
if not exist "%AERO_PY%" set "AERO_PY=%AERO_HOME%\voice-venv\Scripts\python.exe"
if not exist "%AERO_PY%" set "AERO_PY=python"
"%AERO_PY%" -m local_agent.runner --standby --ensure-servers %*
endlocal & exit /b %ERRORLEVEL%
