@echo off
setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul
title Aero v1.0.0
if not defined AERO_HOME set "AERO_HOME=%USERPROFILE%\.aero"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "AERO_APP_DIR=%~dp0"
if exist "%~dp0app\local_agent\runner.py" set "AERO_APP_DIR=%~dp0app\"
set "PYTHONPATH=%AERO_APP_DIR%;%PYTHONPATH%"
set "VOICE_PY=%~dp0runtime\python\python.exe"
if not exist "%VOICE_PY%" set "VOICE_PY=%AERO_HOME%\.venv\Scripts\python.exe"
if not exist "%VOICE_PY%" set "VOICE_PY=%AERO_HOME%\voice-venv\Scripts\python.exe"
if not exist "%VOICE_PY%" set "VOICE_PY=%~dp0.venv\Scripts\python.exe"
if not exist "%VOICE_PY%" set "VOICE_PY=python"
if not defined AERO_WAKE_ENGINE (
    if exist "%AERO_HOME%\wake\tokens.txt" (
        set "AERO_WAKE_ENGINE=sherpa"
    ) else if exist "%AERO_HOME%\wake\*.onnx" (
        set "AERO_WAKE_ENGINE=sherpa"
    ) else (
        set "AERO_WAKE_ENGINE=legacy"
    )
)
if not defined AERO_WHISPER_MODEL (
    if exist "%AERO_HOME%\models\ggml-small-q5_1.bin" (
        set "AERO_WHISPER_MODEL=small-q5_1"
    ) else if exist "%AERO_HOME%\whisper\ggml-small-q5_1.bin" (
        set "AERO_WHISPER_MODEL=small-q5_1"
    ) else if exist "%~dp0models\ggml-small-q5_1.bin" (
        set "AERO_WHISPER_MODEL=small-q5_1"
    ) else (
        set "AERO_WHISPER_MODEL=base"
    )
)
if not defined WHISPER_PROMPT set "WHISPER_PROMPT=Hey Aero. Open Chrome, Close Chrome, Open VS Code, Open Notepad, Open Explorer, screenshot, brightness 50%%, volume 60%%, go to sleep, open karo, band karo, awaz kam karo, niche scroll karo."

pushd "%AERO_APP_DIR%"
set "AERO_ARGS=%*"
if "%~1"=="" set "AERO_ARGS=--standby"
if /I "%~1"=="--startup" set "AERO_ARGS=--standby --startup"
"%VOICE_PY%" -m local_agent.runner --ensure-servers %AERO_ARGS%
set "EXIT_CODE=%errorlevel%"
popd
exit /b %EXIT_CODE%
