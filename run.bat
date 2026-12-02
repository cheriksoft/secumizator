@echo off
setlocal EnableExtensions
cd /d "%~dp0"

if exist "venv\Scripts\python.exe" goto run
if exist "venv\bin\python" (
    echo [Secumizator] Found a Linux venv, but this is Windows.
    echo Delete venv and run recreate_venv.bat.
    pause
    exit /b 1
)
echo [Secumizator] venv not found.
echo Run recreate_venv.bat to create it and install dependencies.
pause
exit /b 1

:run
if not exist "ffmpeg\ffmpeg.exe" (
    where ffmpeg >nul 2>nul
    if errorlevel 1 (
        echo [Secumizator] FFmpeg not found.
        echo Put ffmpeg.exe/ffprobe.exe into the ffmpeg folder or add FFmpeg to PATH.
        pause
        exit /b 1
    )
)
"venv\Scripts\python.exe" -m secumizator.app %*
if errorlevel 1 pause
