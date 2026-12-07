@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ============================================================
echo   Deutsch All-in-One Monorepo - Windows Setup
echo ============================================================
echo.

set "PY_CMD="
py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)" >nul 2>&1
if %errorlevel%==0 (
    set "PY_CMD=py -3"
) else (
    python -c "import sys; sys.exit(0 if sys.version_info >= (3,10) else 1)" >nul 2>&1
    if !errorlevel!==0 (
        set "PY_CMD=python"
    )
)

if "%PY_CMD%"=="" (
    echo [ERROR] Python 3.10 or newer was NOT found on this PC.
    echo Please install Python 3.10+ from https://www.python.org/downloads/
    echo IMPORTANT: Check "Add Python to PATH" during installation.
    pause
    exit /b 1
)

for /f "delims=" %%v in ('%PY_CMD% -c "import sys; print(sys.version.split()[0])"') do set "PY_VER=%%v"
echo [OK] Found Python %PY_VER% (%PY_CMD%)

if not exist "%~dp0.venv\Scripts\python.exe" (
    echo [1/4] Creating local virtual environment in .venv ...
    %PY_CMD% -m venv "%~dp0.venv"
    if errorlevel 1 (
        echo [ERROR] Failed to create .venv.
        pause
        exit /b 1
    )
) else (
    echo [1/4] Existing .venv found - reusing it.
)

set "VENV_PY=%~dp0.venv\Scripts\python.exe"

echo [2/4] Upgrading pip ...
"%VENV_PY%" -m pip install --upgrade pip
if errorlevel 1 (
    echo [WARN] pip upgrade failed; continuing with existing pip...
)

echo [3/4] Installing required Python packages from requirements_windows.txt ...
"%VENV_PY%" -m pip install -r "%~dp0requirements_windows.txt"
if errorlevel 1 (
    echo [ERROR] Failed installing dependencies. Check internet connection and retry.
    pause
    exit /b 1
)

echo [4/4] Verifying core imports ...
"%VENV_PY%" -c "import fastapi, uvicorn, httpx, docx, pypdf, google.genai, dotenv, pydantic_settings, pytest; print('[OK] All core packages verified!')"
if errorlevel 1 (
    echo [ERROR] Package verification failed.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo   [SUCCESS] Setup completed cleanly!
echo   Next step: Double-click 2_start_deutsch.bat to launch.
echo ============================================================
echo.
pause
