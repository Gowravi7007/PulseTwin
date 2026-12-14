@echo off
REM Starts the viewer and the ML sender at the same time (two windows).
REM Build the project in Code::Blocks first (Debug or Release).
cd /d "%~dp0"

set EXE=bin\Debug\HeartSimulator.exe
if not exist "%EXE%" set EXE=bin\Release\HeartSimulator.exe
if not exist "%EXE%" (
    echo HeartSimulator.exe not found. Build the project in Code::Blocks first.
    pause
    exit /b 1
)

REM 1) viewer (opens its own window, listens on UDP 9000)
start "Cora Viewer" "%EXE%"

REM 2) short pause so the viewer's socket is ready, then the ML sender in its own console
timeout /t 2 /nobreak >nul
start "Cora ML Sender" cmd /k python cora_ml_sender.py

echo Both are running. Close the sender window (or press Ctrl+C in it) to stop data -
echo the viewer should switch to NO DATA after about 2 seconds.
