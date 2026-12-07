@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

set "VENV_PY=%~dp0.venv\Scripts\python.exe"
if not exist "%VENV_PY%" (
    echo [ERROR] Virtual environment not found!
    echo Please run 1_setup_windows.bat first.
    pause
    exit /b 1
)

echo ============================================================
echo   Starting Deutsch All-in-One Monorepo on Windows...
echo ============================================================
echo.

echo [1/3] Starting German Coach on http://127.0.0.1:8000 ...
pushd "%~dp0german_coach"
start "DE-German-Coach-8000" /min "%VENV_PY%" -m uvicorn app.main:app --host 127.0.0.1 --port 8000
popd

echo [2/3] Starting Vocab Tutor on http://127.0.0.1:8085 ...
pushd "%~dp0sprechen1"
start "DE-Vocab-Tutor-8085" /min "%VENV_PY%" -m uvicorn app.main:app --host 127.0.0.1 --port 8085
popd

timeout /t 2 /nobreak >nul

echo [3/3] Starting Unified Portal (videos1) on http://0.0.0.0:8095 ...
pushd "%~dp0"
start "DE-Unified-Portal-8095" /min "%VENV_PY%" -m uvicorn app.main:app --host 0.0.0.0 --port 8095
popd

echo.
echo Waiting for http://127.0.0.1:8095/api/version to return HTTP 200...
powershell -NoProfile -Command "$ok = $false; for ($i = 0; $i -lt 30; $i++) { try { $r = Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:8095/api/version' -TimeoutSec 2; if ($r.StatusCode -eq 200) { Write-Host ('[OK] Platform Ready: ' + $r.Content); $ok = $true; break } } catch {} Start-Sleep -Seconds 1 }; if (-not $ok) { exit 1 }"

if errorlevel 1 (
    echo [ERROR] Server did not respond within 30s. Check the minimized server windows for details.
    pause
    exit /b 1
)

echo.
echo Opening http://localhost:8095 in your default browser...
start "" "http://localhost:8095"
echo.
echo   Portal URL : http://localhost:8095
echo   Vocab API  : http://127.0.0.1:8085
echo   Coach API  : http://127.0.0.1:8000
echo   To stop    : Run 3_stop_deutsch.bat
echo   To backup  : Run 4_backup_data.bat
echo.
pause
