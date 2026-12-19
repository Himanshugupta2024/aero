@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Aero
set "AERO_HOME=%USERPROFILE%\.aero"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "VOICE_PY=%AERO_HOME%\.venv\Scripts\python.exe"
if not exist "%VOICE_PY%" set "VOICE_PY=%AERO_HOME%\voice-venv\Scripts\python.exe"
if not exist "%VOICE_PY%" set "VOICE_PY=python"
set "WHISPER_PROMPT=Hey Aero. Open Chrome, Close Chrome, Open VS Code, Open WhatsApp, Close WhatsApp, Brave, Edge, Spotify, Telegram, Notepad, VLC, YouTube, LinkedIn, Gemini, ChatGPT, brightness 50%%, volume 60%%, go to sleep, open karo, band karo, awaz kam karo, niche scroll karo, message bhejo."

pushd "%~dp0"
set "AERO_ARGS=%*"
if "%~1"=="" set "AERO_ARGS=--standby"
if /I "%~1"=="--startup" set "AERO_ARGS=--standby --startup"
"%VOICE_PY%" -m local_agent.runner --ensure-servers %AERO_ARGS%
set "EXIT_CODE=%errorlevel%"
popd
exit /b %EXIT_CODE%
