@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo   Stopping DE Coach (videos1) Servers Surgically...
echo ============================================================
echo.

set "VENV_PY=%~dp0.venv\Scripts\python.exe"
if exist "%VENV_PY%" (
    "%VENV_PY%" -m app.runtime_ports --stop
) else (
    powershell -NoProfile -Command "$rt = Join-Path '%~dp0' '.runtime_ports.json'; if (-not (Test-Path $rt)) { Write-Host '[INFO] No .runtime_ports.json found; leaving all other ports untouched.' } else { $data = Get-Content $rt -Raw | ConvertFrom-Json; $svcs = $data.services; if ($svcs) { foreach ($prop in $svcs.PSObject.Properties) { $p = [int]$prop.Value.pid; if ($p -gt 0) { $wmi = Get-CimInstance Win32_Process -Filter ('ProcessId=' + $p) -ErrorAction SilentlyContinue; if ($wmi -and $wmi.CommandLine -match 'uvicorn' -and $wmi.CommandLine -match 'app\.main:app' -and $wmi.CommandLine -match 'videos1') { Stop-Process -Id $p -Force -ErrorAction SilentlyContinue; Write-Host ('[STOPPED] ' + $prop.Name + ' (PID ' + $p + ')') } else { Write-Host ('[PROTECTED] Skipped non-videos1 PID ' + $p) } } } }; Remove-Item $rt -Force -ErrorAction SilentlyContinue }"
)

echo.
echo [DONE] Surgical cleanup finished (unrelated local servers left untouched).
pause
