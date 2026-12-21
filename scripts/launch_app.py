"""Silent Windows Desktop launcher for the standalone videos1 DeutschApp monorepo.

- Reads VERSION dynamically and appends ?v=<version> to http://localhost:8095
  so clicking DE Coach.lnk always busts any browser cache.
- Checks 127.0.0.1:8000 (german_coach), 127.0.0.1:8085 (sprechen1), and
  127.0.0.1:8095 (videos1 portal) in parallel first. If all 3 respond 200 OK,
  opens the app window immediately (<1s) with zero sleeps or restarts.
- Launches ONLY missing services in parallel with CREATE_NO_WINDOW / hidden
  STARTUPINFO and explicit cwd + absolute .env paths, then polls health at
  0.25s intervals.
- Opens http://localhost:8095/?v=<version> in Chrome/Edge standalone --app mode.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import webbrowser
from pathlib import Path
from typing import Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent.parent
VENV_PYTHON = BASE_DIR / ".venv" / "Scripts" / "python.exe"
PORTAL_BASE_URL = "http://localhost:8095"

SERVICES: List[Tuple[str, int, Path, str, str]] = [
    ("german_coach", 8000, BASE_DIR / "german_coach", "127.0.0.1", "http://127.0.0.1:8000/api/health"),
    ("sprechen1", 8085, BASE_DIR / "sprechen1", "127.0.0.1", "http://127.0.0.1:8085/health"),
    ("videos1", 8095, BASE_DIR, "0.0.0.0", "http://127.0.0.1:8095/health"),
]


def get_current_version() -> str:
    vf = BASE_DIR / "VERSION"
    if vf.is_file():
        val = vf.read_text(encoding="utf-8").strip()
        if val:
            return val
    return "v90"


def build_portal_launch_url() -> str:
    ver = urllib.parse.quote(get_current_version())
    return f"{PORTAL_BASE_URL}/?v={ver}"


def is_url_healthy(url: str, timeout: float = 0.6) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return 200 <= resp.status < 300
    except Exception:
        return False


def check_services_health(timeout: float = 0.5) -> Dict[str, bool]:
    with ThreadPoolExecutor(max_workers=len(SERVICES)) as pool:
        futures = {
            name: pool.submit(is_url_healthy, health_url, timeout)
            for name, _port, _work_dir, _host, health_url in SERVICES
        }
        return {name: bool(fut.result()) for name, fut in futures.items()}


def _hidden_creation_flags(detached: bool = False) -> int:
    if os.name != "nt":
        return 0
    if detached:
        return (
            getattr(subprocess, "DETACHED_PROCESS", 0)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        )
    return (
        getattr(subprocess, "CREATE_NO_WINDOW", 0)
        | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    )


def _hidden_startupinfo():
    if os.name != "nt":
        return None
    si = subprocess.STARTUPINFO()
    si.dwFlags |= getattr(subprocess, "STARTF_USESHOWWINDOW", 0)
    si.wShowWindow = getattr(subprocess, "SW_HIDE", 0)
    return si


def _build_service_env(name: str, work_dir: Path) -> Dict[str, str]:
    env = os.environ.copy()
    for stale_key in ("DB_PATH", "HOST", "PORT"):
        env.pop(stale_key, None)
    env_file = (work_dir / ".env").resolve()
    if env_file.is_file():
        env["APP_ENV_FILE"] = str(env_file)
    if name == "videos1":
        env["VIDEOS1_EXTERNAL_SERVICES"] = "1"
    else:
        env.pop("VIDEOS1_EXTERNAL_SERVICES", None)
    return env


def start_service_silently(work_dir: Path, host: str, port: int, name: str = "") -> None:
    py_exe = str(VENV_PYTHON if VENV_PYTHON.is_file() else Path(sys.executable))
    resolved_dir = work_dir.resolve()
    popen_kwargs: Dict[str, object] = {
        "cwd": str(resolved_dir),
        "env": _build_service_env(name, resolved_dir),
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "creationflags": _hidden_creation_flags(detached=False),
        "close_fds": (os.name != "nt"),
    }
    startupinfo = _hidden_startupinfo()
    if startupinfo is not None:
        popen_kwargs["startupinfo"] = startupinfo
    subprocess.Popen(
        [py_exe, "-m", "uvicorn", "app.main:app", "--host", host, "--port", str(port)],
        **popen_kwargs,
    )


def ensure_all_services_running(wait_timeout_sec: float = 15.0) -> bool:
    health_map = check_services_health(timeout=0.5)
    missing = [svc for svc in SERVICES if not health_map.get(svc[0])]
    if not missing:
        return True

    with ThreadPoolExecutor(max_workers=len(missing)) as pool:
        futs = [
            pool.submit(start_service_silently, work_dir, host, port, name)
            for name, port, work_dir, host, _health_url in missing
        ]
        for fut in futs:
            fut.result()

    deadline = time.monotonic() + wait_timeout_sec
    while time.monotonic() < deadline:
        status_map = check_services_health(timeout=0.5)
        if all(status_map.values()):
            return True
        time.sleep(0.25)
    return check_services_health(timeout=0.5).get("videos1", False)


def _find_app_browser() -> Optional[str]:
    candidates = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        Path(os.environ.get("LOCALAPPDATA", "")) / r"Google\Chrome\Application\chrome.exe",
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ]
    for path in candidates:
        if str(path) and path.is_file():
            return str(path)
    for exe in ("chrome.exe", "msedge.exe"):
        found = shutil.which(exe)
        if found:
            return found
    return None


def open_app_window(url: Optional[str] = None) -> str:
    target_url = url or build_portal_launch_url()
    browser_exe = _find_app_browser()
    if browser_exe:
        subprocess.Popen(
            [browser_exe, f"--app={target_url}"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=_hidden_creation_flags(detached=True),
        )
        return browser_exe
    webbrowser.open(target_url)
    return "default-browser"


def main() -> int:
    parser = argparse.ArgumentParser(description="Silently launch DE Coach desktop app.")
    parser.add_argument("--no-browser", action="store_true", help="Only ensure backend services are running.")
    parser.add_argument("--timeout", type=float, default=15.0, help="Max seconds to wait for services.")
    args = parser.parse_args()

    ready = ensure_all_services_running(wait_timeout_sec=args.timeout)
    if not ready:
        return 1
    if not args.no_browser:
        open_app_window(build_portal_launch_url())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
