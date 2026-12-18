@echo off
setlocal EnableExtensions DisableDelayedExpansion
title Aero
set "AERO_HOME=%USERPROFILE%\.freefall"
set "VOICE_PY=%AERO_HOME%\voice-venv\Scripts\python.exe"
set "WHISPER_EXE=%AERO_HOME%\whisper.cpp\Release\whisper-server.exe"
set "WHISPER_MODEL=%AERO_HOME%\whisper.cpp\models\ggml-base.bin"
set "WHISPER_PROMPT=Aero, Himanshu here. Open Chrome, Notepad, YouTube, WhatsApp, brightness 50%%, volume 60%%, go to sleep, awaz kam karo, niche scroll karo, rahul ko message bhejo."
set "OLLAMA_EXE=%LOCALAPPDATA%\Programs\Ollama\ollama.exe"

echo Checking local Whisper STT server...
powershell -NoProfile -InputFormat None -Command "try { $r = Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:8178/' -TimeoutSec 2; exit 0 } catch { exit 1 }" <nul >nul 2>&1
if errorlevel 1 (
  echo Starting local Whisper server in minimized window...
  start "Whisper local" /min /D "%AERO_HOME%\whisper.cpp\Release" "%WHISPER_EXE%" --host 127.0.0.1 --port 8178 --inference-path /v1/audio/transcriptions -t 6 -l auto -sns --prompt "%WHISPER_PROMPT%" -m "%WHISPER_MODEL%"
  powershell -NoProfile -InputFormat None -Command "for ($i=0; $i -lt 12; $i++) { try { Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:8178/' -TimeoutSec 1 | Out-Null; exit 0 } catch {}; Start-Sleep -Milliseconds 700 }; exit 0" <nul >nul 2>&1
)

echo Checking Ollama vision server (for fallback UI clicks)...
powershell -NoProfile -InputFormat None -Command "try { Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/tags' -TimeoutSec 2 | Out-Null; exit 0 } catch { exit 1 }" <nul >nul 2>&1
if errorlevel 1 (
  echo Starting Ollama in minimized window...
  start "Ollama" /min "%OLLAMA_EXE%" serve
)

pushd "%AERO_HOME%"
set "AERO_ARGS=%*"
if "%~1"=="" set "AERO_ARGS=--standby"
if /I "%~1"=="--startup" set "AERO_ARGS=--standby --startup"
"%VOICE_PY%" -m local_agent.runner %AERO_ARGS%
set "EXIT_CODE=%errorlevel%"
popd
exit /b %EXIT_CODE%
