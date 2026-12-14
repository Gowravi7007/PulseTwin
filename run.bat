@echo off
setlocal
cd /d "%~dp0"

if not exist "runtime" mkdir "runtime"

rem Find Python 3.12 (MediaPipe-supported)
set "PY_CMD="
where py >nul 2>nul
if %ERRORLEVEL%==0 (
    py -3.12 -c "import sys" >nul 2>nul && set "PY_CMD=py -3.12"
)
if "%PY_CMD%"=="" (
    if exist "%LocalAppData%\Programs\Python\Python312\python.exe" (
        set "PY_CMD=%LocalAppData%\Programs\Python\Python312\python.exe"
    ) else (
        set "PY_CMD=python"
    )
)

rem Add MSYS2 UCRT64 or MinGW bin to PATH if FreeGLUT DLL lives there
if exist "C:\msys64\ucrt64\bin\libfreeglut.dll" set "PATH=C:\msys64\ucrt64\bin;%PATH%"
if exist "C:\MinGW\bin\freeglut.dll" set "PATH=C:\MinGW\bin;%PATH%"

if not exist "bin\Debug\PulseTwin.exe" (
    if not exist "bin\Release\PulseTwin.exe" (
        echo Building PulseTwin C++17 renderer...
        if not exist "bin\Debug" mkdir "bin\Debug"
        g++ -std=c++17 -Wall -Wextra -g renderer\main.cpp renderer\BloodFlow.cpp renderer\CameraLighting.cpp renderer\CoraProtocol.cpp renderer\EcgStrip.cpp renderer\HeartGeometry.cpp renderer\PulseApp.cpp renderer\PulseHud.cpp renderer\StateFile.cpp -o bin\Debug\PulseTwin.exe -lfreeglut -lglu32 -lopengl32 -lws2_32
        if errorlevel 1 (
            echo Failed to build PulseTwin.exe. Open HeartSimulator.cbp in Code::Blocks or check g++ / FreeGLUT.
            exit /b 1
        )
    )
)

%PY_CMD% app\main.py %*
endlocal
