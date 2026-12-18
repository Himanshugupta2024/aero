@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Aero
set "AERO_HOME=%USERPROFILE%\.aero"
set "VOICE_PY=%AERO_HOME%\voice-venv\Scripts\python.exe"
set "WHISPER_PROMPT=Aero, Himanshu here. Open Chrome, Himanshu profile, Close Chrome, Open Antigravity, Open WhatsApp, Close WhatsApp, VS Code, Brave, Edge, Spotify, Telegram, Notepad, VLC, YouTube, brightness 50%%, volume 60%%, go to sleep, open karo, band karo, awaz kam karo, niche scroll karo, message bhejo."

pushd "%AERO_HOME%"
set "AERO_ARGS=%*"
if "%~1"=="" set "AERO_ARGS=--standby"
if /I "%~1"=="--startup" set "AERO_ARGS=--standby --startup"
"%VOICE_PY%" -m local_agent.runner --ensure-servers %AERO_ARGS%
set "EXIT_CODE=%errorlevel%"
popd
exit /b %EXIT_CODE%
