@echo off
setlocal EnableExtensions
cd /d "%~dp0"

set "YES="
set "NOCUDA="

:parse
if "%~1"=="" goto parsed
if /I "%~1"=="--yes" set "YES=1"
if /I "%~1"=="-y" set "YES=1"
if /I "%~1"=="--no-cuda" set "NOCUDA=1"
shift
goto parse

:parsed
if "%YES%"=="1" goto create
set "ANSWER="
set /p "ANSWER=Recreate venv and reinstall dependencies? [y/N] "
if /I not "%ANSWER%"=="y" (
    echo Cancelled.
    exit /b 1
)

:create
echo.
echo [1/5] Checking Python...
python -c "import sys; sys.exit(0 if sys.version_info >= (3,11) else 1)" >nul 2>nul
if errorlevel 1 (
    echo Python 3.11+ is required ^(3.13 recommended^). Install Python and retry.
    pause
    exit /b 1
)

echo [2/5] Removing old venv...
if exist venv rmdir /s /q venv
if exist venv (
    echo Could not remove venv. Close any program using it and retry.
    pause
    exit /b 1
)

echo [3/5] Creating venv...
python -m venv venv
if errorlevel 1 (
    echo Failed to create venv.
    pause
    exit /b 1
)

echo [4/5] Installing core dependencies...
"venv\Scripts\python.exe" -m pip install --upgrade pip setuptools wheel
if errorlevel 1 goto fail
"venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto fail

echo [5/5] CUDA dependencies...
if defined NOCUDA (
    echo Skipped by --no-cuda.
    goto success
)
where nvidia-smi >nul 2>nul
if errorlevel 1 (
    echo NVIDIA GPU not detected; core/CPU installation is enough.
    goto success
)
"venv\Scripts\python.exe" -m pip install -r requirements-cuda.txt
if errorlevel 1 (
    echo.
    echo WARNING: CUDA dependencies failed to install.
    echo The application will still work on CPU.
    goto success
)

:success
echo.
echo Done. Launch with run.bat
pause
exit /b 0

:fail
echo.
echo Dependency installation failed.
pause
exit /b 1
