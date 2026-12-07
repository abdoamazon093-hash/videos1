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
echo   Deutsch All-in-One - 1-Click Private Data Backup
echo ============================================================
echo.

"%VENV_PY%" "%~dp0scripts\backup_data.py"
if errorlevel 1 (
    echo.
    echo [ERROR] Backup failed! Check messages above.
    pause
    exit /b 1
)

echo.
echo Opening D:\DeutschApp_Backup in Explorer so you can upload to Google Drive...
if exist "D:\DeutschApp_Backup" (
    start "" explorer.exe "D:\DeutschApp_Backup"
)
echo.
pause
