@echo off
setlocal
echo ============================================================
echo   Stopping Deutsch All-in-One Platform Servers...
echo ============================================================
echo.

powershell -NoProfile -Command "$ports = @(8095, 8085, 8000, 8086, 8001); $pids = Get-NetTCPConnection -LocalPort $ports -State Listen -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique; if (-not $pids) { Write-Host '[INFO] No listening processes found on ports 8000/8001/8085/8086/8095.' } else { foreach ($p in $pids) { if ($p -gt 0) { try { $proc = Get-Process -Id $p -ErrorAction SilentlyContinue; Stop-Process -Id $p -Force -ErrorAction Stop; Write-Host ('[STOPPED] PID ' + $p + ' (' + $proc.ProcessName + ')') } catch { Write-Host ('[WARN] Could not stop PID ' + $p) } } } }"

echo.
echo [DONE] Cleanup finished.
pause
