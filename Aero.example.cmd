@echo off
setlocal
REM Example Aero launcher — copy to %USERPROFILE%\.aero\Aero.cmd and adjust paths if needed.
set "AERO_HOME=%USERPROFILE%\.aero"
set "AERO_REPO=%~dp0"
set "PYTHONUTF8=1"
set "PYTHONPATH=%AERO_REPO%"

REM Optional: local whisper-server binary & model path (if installed)
REM set "WHISPER_SERVER_BIN=%AERO_HOME%\whisper.cpp\whisper-server.exe"
REM set "WHISPER_MODEL=%AERO_HOME%\whisper.cpp\ggml-base.bin"
set "WHISPER_PROMPT=Hey Aero. Open Chrome, Close Chrome, Open VS Code, Open WhatsApp, LinkedIn, YouTube, AutoCAD, Gemini, ChatGPT, open karo, band karo, screen padho."

if exist "%AERO_HOME%\.venv\Scripts\python.exe" (
    "%AERO_HOME%\.venv\Scripts\python.exe" -m local_agent.runner --standby --ensure-servers %*
) else (
    python -m local_agent.runner --standby --ensure-servers %*
)
endlocal
