"""Silent Windows Desktop launcher for the standalone videos1 DeutschApp monorepo.

- Reads VERSION dynamically and appends ?v=<version> to http://localhost:8095
  so clicking DE Coach.lnk always busts any browser cache.
- Checks 127.0.0.1:8000 (german_coach), 127.0.0.1:8085 (sprechen1), and
  127.0.0.1:8095 (videos1 portal).
- Starts ONLY services that are not already responding, completely silently
  (DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW with DEVNULL
  redirection — zero visible terminal windows and never hangs).
- Waits up to 15s until http://127.0.0.1:8095/api/version returns HTTP 200.
- Opens http://localhost:8095/?v=<version> in Chrome/Edge standalone --app mode.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import webbrowser
from pathlib import Path
from typing import Optional

BASE_DIR = Path(__file__).resolve().parent.parent
VENV_PYTHON = BASE_DIR / ".venv" / "Scripts" / "python.exe"
PORTAL_BASE_URL = "http://localhost:8095"

SERVICES = [
    ("german_coach", 8000, BASE_DIR / "german_coach", "127.0.0.1", "http://127.0.0.1:8000/api/version"),
    ("sprechen1", 8085, BASE_DIR / "sprechen1", "127.0.0.1", "http://127.0.0.1:8085/api/documents"),
    ("videos1", 8095, BASE_DIR, "0.0.0.0", "http://127.0.0.1:8095/api/version"),
]


def get_current_version() -> str:
    vf = BASE_DIR / "VERSION"
    if vf.is_file():
        val = vf.read_text(encoding="utf-8").strip()
        if val:
            return val
    return "v64"


def build_portal_launch_url() -> str:
    ver = urllib.parse.quote(get_current_version())
    return f"{PORTAL_BASE_URL}/?v={ver}"


def is_url_healthy(url: str, timeout: float = 1.5) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return 200 <= resp.status < 300
    except Exception:
        return False


def _hidden_creation_flags() -> int:
    if os.name != "nt":
        return 0
    return (
        getattr(subprocess, "DETACHED_PROCESS", 0)
        | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        | getattr(subprocess, "CREATE_NO_WINDOW", 0)
    )


def start_service_silently(work_dir: Path, host: str, port: int) -> None:
    py_exe = str(VENV_PYTHON if VENV_PYTHON.is_file() else Path(sys.executable))
    subprocess.Popen(
        [py_exe, "-m", "uvicorn", "app.main:app", "--host", host, "--port", str(port)],
        cwd=str(work_dir),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=_hidden_creation_flags(),
        close_fds=(os.name != "nt"),
    )


def ensure_all_services_running(wait_timeout_sec: float = 15.0) -> bool:
    for _name, port, work_dir, host, health_url in SERVICES:
        if not is_url_healthy(health_url, timeout=1.2):
            start_service_silently(work_dir=work_dir, host=host, port=port)
            if port in (8000, 8085):
                time.sleep(0.35)

    deadline = time.monotonic() + wait_timeout_sec
    portal_health = "http://127.0.0.1:8095/api/version"
    while time.monotonic() < deadline:
        if is_url_healthy(portal_health, timeout=1.5):
            return True
        time.sleep(0.4)
    return is_url_healthy(portal_health, timeout=1.5)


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
            creationflags=_hidden_creation_flags(),
        )
        return browser_exe
    webbrowser.open(target_url)
    return "default-browser"


def main() -> int:
    parser = argparse.ArgumentParser(description="Silently launch DE Coach desktop app.")
    parser.add_argument("--no-browser", action="store_true", help="Only ensure backend services are running.")
    parser.add_argument("--timeout", type=float, default=15.0, help="Max seconds to wait for 8095.")
    args = parser.parse_args()

    ready = ensure_all_services_running(wait_timeout_sec=args.timeout)
    if not ready:
        return 1
    if not args.no_browser:
        open_app_window(build_portal_launch_url())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
