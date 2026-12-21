@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Aero
set "AERO_HOME=%USERPROFILE%\.aero"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONPATH=%~dp0;%PYTHONPATH%"
set "VOICE_PY=%AERO_HOME%\.venv\Scripts\python.exe"
if not exist "%VOICE_PY%" set "VOICE_PY=%AERO_HOME%\voice-venv\Scripts\python.exe"
if not exist "%VOICE_PY%" set "VOICE_PY=%~dp0.venv\Scripts\python.exe"
if not exist "%VOICE_PY%" set "VOICE_PY=python"
if not defined AERO_WAKE_ENGINE (
    if exist "%AERO_HOME%\wake\sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01\tokens.txt" (
        set "AERO_WAKE_ENGINE=sherpa"
    ) else (
        set "AERO_WAKE_ENGINE=legacy"
    )
)
set "WHISPER_PROMPT=Hey Aero. Open Chrome, Close Chrome, Open VS Code, Open WhatsApp, Close WhatsApp, Brave, Edge, Spotify, Telegram, Notepad, VLC, YouTube, LinkedIn, Gemini, ChatGPT, brightness 50%%, volume 60%%, go to sleep, open karo, band karo, awaz kam karo, niche scroll karo, message bhejo."

pushd "%~dp0"
set "AERO_ARGS=%*"
if "%~1"=="" set "AERO_ARGS=--standby"
if /I "%~1"=="--startup" set "AERO_ARGS=--standby --startup"
"%VOICE_PY%" -m local_agent.runner --ensure-servers %AERO_ARGS%
set "EXIT_CODE=%errorlevel%"
popd
exit /b %EXIT_CODE%
