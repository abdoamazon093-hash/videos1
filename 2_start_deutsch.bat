@echo off
setlocal
cd /d "%~dp0"

set "VENV_PYW=%~dp0.venv\Scripts\pythonw.exe"
if not exist "%VENV_PYW%" (
    echo [ERROR] Virtual environment not found!
    echo Please run 1_setup_windows.bat first.
    pause
    exit /b 1
)

start "" "%VENV_PYW%" "%~dp0scripts\launch_app.py"
exit /b 0
