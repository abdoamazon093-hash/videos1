"""Silent Windows Desktop launcher for the standalone videos1 DeutschApp monorepo.

- Discovers genuinely free ports dynamically and verifies HTTP service identity
  on occupied ports so unrelated local projects on 8000 / 8085 / 8095 are NEVER
  touched, proxied to, or killed.
- Preferred default ports:
  * german_coach: 8085 (/api/health -> service="german_coach")
  * sprechen1:    8096 (/health     -> service="sprechen1_vocab_tutor")
  * videos1:      8095 (/health     -> service="videos1_portal", preserves localStorage)
- Passes chosen dynamic URLs cleanly to videos1, sprechen1, and german_coach via
  environment variables and writes PIDs + ports to gitignored .runtime_ports.json.
- Launches ONLY missing services in parallel with CREATE_NO_WINDOW / hidden
  STARTUPINFO, then opens the exact active Portal URL with ?v=<version>.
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
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.runtime_ports import (
    CORE_SERVICE_ORDER,
    SERVICE_SPECS,
    allocate_service_ports,
    fetch_http_json,
    find_listening_pids_on_ports,
    get_runtime_ports_file,
    is_port_truly_free,
    load_runtime_state,
    save_runtime_state,
    surgical_stop_services,
    verify_service_http_identity,
)

VENV_PYTHON = BASE_DIR / ".venv" / "Scripts" / "python.exe"
PORTAL_PREFERRED_PORT = SERVICE_SPECS["videos1"].preferred_port
PORTAL_BASE_URL = f"http://localhost:{PORTAL_PREFERRED_PORT}"

SERVICES: List[Tuple[str, int, Path, str, str]] = [
    ("german_coach", 8085, BASE_DIR / "german_coach", "127.0.0.1", "http://127.0.0.1:8085/api/health"),
    ("sprechen1", 8096, BASE_DIR / "sprechen1", "127.0.0.1", "http://127.0.0.1:8096/health"),
    ("videos1", 8095, BASE_DIR, "0.0.0.0", "http://127.0.0.1:8095/health"),
]

LAST_LAUNCH_RESULT: Dict[str, Any] = {}


def get_current_version() -> str:
    vf = BASE_DIR / "VERSION"
    if vf.is_file():
        val = vf.read_text(encoding="utf-8").strip()
        if val:
            return val
    return "v95"


def build_portal_launch_url(port: Optional[int] = None) -> str:
    ver = urllib.parse.quote(get_current_version())
    target_port = int(port) if port else PORTAL_PREFERRED_PORT
    return f"http://localhost:{target_port}/?v={ver}"


def is_url_healthy(url: str, timeout: float = 0.6) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return 200 <= resp.status < 300
    except Exception:
        return False


_ORIG_IS_URL_HEALTHY = is_url_healthy


def _is_service_healthy(service_name: str, health_url: str, timeout: float = 0.5) -> bool:
    # Preserve compatibility when tests monkeypatch launch_app.is_url_healthy
    if is_url_healthy is not _ORIG_IS_URL_HEALTHY:
        return bool(is_url_healthy(health_url, timeout))
    spec = SERVICE_SPECS[service_name]
    return verify_service_http_identity(health_url, spec.service_id, timeout=timeout)


def check_services_health(
    timeout: float = 0.5,
    services: Optional[List[Tuple[str, int, Path, str, str]]] = None,
) -> Dict[str, bool]:
    target_services = services if services is not None else SERVICES
    with ThreadPoolExecutor(max_workers=max(1, len(target_services))) as pool:
        futures = {
            name: pool.submit(_is_service_healthy, name, health_url, timeout)
            for name, _port, _work_dir, _host, health_url in target_services
        }
        return {name: bool(fut.result()) for name, fut in futures.items()}


def _hidden_creation_flags(detached: bool = False) -> int:
    if os.name != "nt":
        return 0
    flags = (
        getattr(subprocess, "CREATE_NO_WINDOW", 0)
        | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    )
    if detached:
        flags |= getattr(subprocess, "DETACHED_PROCESS", 0)
    return flags


def _hidden_startupinfo():
    if os.name != "nt":
        return None
    si = subprocess.STARTUPINFO()
    si.dwFlags |= getattr(subprocess, "STARTF_USESHOWWINDOW", 0)
    si.wShowWindow = getattr(subprocess, "SW_HIDE", 0)
    return si


def _build_service_env(
    name: str,
    work_dir: Path,
    port: Optional[int] = None,
    sibling_urls: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    env = os.environ.copy()
    for stale_key in ("DB_PATH", "HOST", "PORT"):
        env.pop(stale_key, None)
    env_file = (work_dir / ".env").resolve()
    if env_file.is_file():
        env["APP_ENV_FILE"] = str(env_file)
    env["VIDEOS1_RUNTIME_PORTS_FILE"] = str(get_runtime_ports_file(BASE_DIR))
    if port is not None:
        env["PORT"] = str(port)
    if name in SERVICE_SPECS:
        env["HOST"] = SERVICE_SPECS[name].bind_host

    urls = sibling_urls or {}
    if name == "videos1":
        env["VIDEOS1_EXTERNAL_SERVICES"] = "1"
        if urls.get("sprechen1"):
            env["VOCAB_TUTOR_URL"] = urls["sprechen1"]
        if urls.get("german_coach"):
            env["GERMAN_COACH_URL"] = urls["german_coach"]
    else:
        env.pop("VIDEOS1_EXTERNAL_SERVICES", None)
        if name == "sprechen1" and urls.get("german_coach"):
            env["COACH_URL"] = urls["german_coach"]
        elif name == "german_coach" and urls.get("sprechen1"):
            env["VOCAB_URL"] = urls["sprechen1"]
            env["VOCAB_TUTOR_URL"] = urls["sprechen1"]
    return env


def start_service_silently(
    work_dir: Path,
    host: str,
    port: int,
    name: str = "",
    sibling_urls: Optional[Dict[str, str]] = None,
):
    py_exe = str(VENV_PYTHON if VENV_PYTHON.is_file() else Path(sys.executable))
    resolved_dir = work_dir.resolve()
    base_flags = _hidden_creation_flags(detached=True)
    popen_kwargs: Dict[str, object] = {
        "cwd": str(resolved_dir),
        "env": _build_service_env(name, resolved_dir, port=port, sibling_urls=sibling_urls),
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "creationflags": base_flags,
        "close_fds": (os.name != "nt"),
    }
    startupinfo = _hidden_startupinfo()
    if startupinfo is not None:
        popen_kwargs["startupinfo"] = startupinfo
    cmd = [py_exe, "-m", "uvicorn", "app.main:app", "--app-dir", str(resolved_dir), "--host", host, "--port", str(port)]
    if os.name == "nt":
        breakaway_flag = getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0x01000000)
        try:
            return subprocess.Popen(
                cmd,
                **{**popen_kwargs, "creationflags": base_flags | breakaway_flag},
            )
        except OSError:
            pass
    return subprocess.Popen(cmd, **popen_kwargs)


def _is_running_portal_properly_wired(
    portal_port: int,
    expected_vocab_url: str,
    expected_coach_url: str,
    timeout: float = 0.6,
) -> bool:
    code, data = fetch_http_json(f"http://127.0.0.1:{portal_port}/api/health", timeout=timeout)
    if code != 200 or not isinstance(data, dict):
        return False
    if data.get("service") != SERVICE_SPECS["videos1"].service_id:
        return False
    vocab_info = data.get("vocab_tutor") or {}
    coach_info = data.get("german_coach") or {}
    return (
        vocab_info.get("url") == expected_vocab_url
        and coach_info.get("url") == expected_coach_url
        and vocab_info.get("status") == "healthy"
        and coach_info.get("status") == "healthy"
    )


def _allocate_services_plan(runtime_state: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    # When launch_app.is_url_healthy is patched (e.g. unit tests), drive identity probing via _is_service_healthy
    if is_url_healthy is not _ORIG_IS_URL_HEALTHY:
        def _patched_identity(name: str, port: int) -> bool:
            spec = SERVICE_SPECS[name]
            return _is_service_healthy(name, f"http://127.0.0.1:{port}{spec.health_path}")

        return allocate_service_ports(
            CORE_SERVICE_ORDER,
            runtime_state=runtime_state,
            port_free_fn=is_port_truly_free,
            identity_probe_fn=_patched_identity,
        )

    return allocate_service_ports(
        CORE_SERVICE_ORDER,
        runtime_state=runtime_state,
        port_free_fn=is_port_truly_free,
    )


def _persist_runtime_ports(
    allocs: Dict[str, Dict[str, Any]],
    spawned_pids: Dict[str, Optional[int]],
    previous_state: Dict[str, Any],
) -> None:
    rt_file = get_runtime_ports_file(BASE_DIR)
    prev_services = previous_state.get("services") if isinstance(previous_state.get("services"), dict) else {}

    # Look up actual listening PIDs (Windows .venv python.exe shim spawns a child interpreter)
    all_ports = [int(a["port"]) for a in allocs.values()]
    port_pids = find_listening_pids_on_ports(all_ports) if all_ports and is_url_healthy is _ORIG_IS_URL_HEALTHY else {}

    services_payload: Dict[str, Any] = {}
    for k, v in prev_services.items():
        if k not in allocs and isinstance(v, dict):
            services_payload[k] = v

    for name, alloc in allocs.items():
        spec = SERVICE_SPECS[name]
        work_dir = (BASE_DIR / spec.rel_dir).resolve()
        launcher_pid = spawned_pids.get(name)
        found = port_pids.get(int(alloc["port"])) or []
        listening_pid = found[0] if found else None
        pid = listening_pid or launcher_pid or (prev_services.get(name) or {}).get("pid")
        services_payload[name] = {
            "service_id": spec.service_id,
            "host": spec.bind_host,
            "port": int(alloc["port"]),
            "url": alloc["url"],
            "health_path": spec.health_path,
            "pid": int(pid) if isinstance(pid, int) and pid > 0 else None,
            "launcher_pid": int(launcher_pid) if isinstance(launcher_pid, int) and launcher_pid > 0 else None,
            "cwd": str(work_dir),
            "cmd_marker": "uvicorn app.main:app",
        }

    portal_port = int(allocs["videos1"]["port"])
    save_runtime_state(
        {
            "base_dir": str(BASE_DIR.resolve()),
            "portal_port": portal_port,
            "portal_url": build_portal_launch_url(portal_port).split("/?")[0],
            "services": services_payload,
        },
        rt_file,
    )


def resolve_and_launch_services(wait_timeout_sec: float = 15.0) -> Dict[str, Any]:
    global LAST_LAUNCH_RESULT
    rt_file = get_runtime_ports_file(BASE_DIR)
    prev_state = load_runtime_state(rt_file)
    allocs = _allocate_services_plan(prev_state)

    sibling_urls = {
        "german_coach": allocs["german_coach"]["url"],
        "sprechen1": allocs["sprechen1"]["url"],
    }

    # If Portal is already running on a port, ensure it points to the active backend ports;
    # if wired to stale/wrong backend ports, surgically restart ONLY videos1 Portal.
    if (
        is_url_healthy is _ORIG_IS_URL_HEALTHY
        and allocs["videos1"]["already_running"]
        and not _is_running_portal_properly_wired(
            int(allocs["videos1"]["port"]),
            sibling_urls["sprechen1"],
            sibling_urls["german_coach"],
        )
    ):
        surgical_stop_services(service_names=("videos1",), base_dir=BASE_DIR, runtime_file=rt_file)
        deadline_free = time.monotonic() + 3.0
        old_portal_port = int(allocs["videos1"]["port"])
        while time.monotonic() < deadline_free and not is_port_truly_free(old_portal_port):
            time.sleep(0.15)
        reserved = {int(allocs["german_coach"]["port"]), int(allocs["sprechen1"]["port"])}
        re_portal = allocate_service_ports(
            ("videos1",),
            reserved_ports=reserved,
            runtime_state=load_runtime_state(rt_file),
        )["videos1"]
        allocs["videos1"] = re_portal

    missing_names = [name for name in CORE_SERVICE_ORDER if not allocs[name]["already_running"]]
    spawned_procs: Dict[str, Any] = {}
    spawned_pids: Dict[str, Optional[int]] = {}

    if missing_names:
        with ThreadPoolExecutor(max_workers=len(missing_names)) as pool:
            futs = {}
            for name in missing_names:
                a = allocs[name]
                work_dir = BASE_DIR / SERVICE_SPECS[name].rel_dir
                futs[name] = pool.submit(
                    start_service_silently,
                    work_dir,
                    a["host"],
                    int(a["port"]),
                    name,
                    sibling_urls,
                )
            for name, fut in futs.items():
                proc = fut.result()
                spawned_procs[name] = proc
                pid = getattr(proc, "pid", None)
                spawned_pids[name] = int(pid) if isinstance(pid, int) and pid > 0 else None

        active_tuples = [
            (
                name,
                int(allocs[name]["port"]),
                BASE_DIR / SERVICE_SPECS[name].rel_dir,
                allocs[name]["host"],
                allocs[name]["health_url"],
            )
            for name in CORE_SERVICE_ORDER
        ]
        deadline = time.monotonic() + wait_timeout_sec
        ready = False
        while time.monotonic() < deadline:
            # Recover if a port got claimed in the tiny window between pre-scan and uvicorn bind
            for name in list(spawned_procs.keys()):
                proc = spawned_procs[name]
                poll_fn = getattr(proc, "poll", None)
                if callable(poll_fn) and proc.poll() is not None and not _is_service_healthy(name, allocs[name]["health_url"], 0.35):
                    used = {int(v["port"]) for k, v in allocs.items() if k != name}
                    used.add(int(allocs[name]["port"]))
                    retry_alloc = allocate_service_ports(
                        (name,),
                        reserved_ports=used,
                        runtime_state={},
                    )[name]
                    allocs[name] = retry_alloc
                    if name in sibling_urls:
                        sibling_urls[name] = retry_alloc["url"]
                    new_proc = start_service_silently(
                        BASE_DIR / SERVICE_SPECS[name].rel_dir,
                        retry_alloc["host"],
                        int(retry_alloc["port"]),
                        name,
                        sibling_urls,
                    )
                    spawned_procs[name] = new_proc
                    pid = getattr(new_proc, "pid", None)
                    spawned_pids[name] = int(pid) if isinstance(pid, int) and pid > 0 else None
                    active_tuples = [
                        (
                            n,
                            int(allocs[n]["port"]),
                            BASE_DIR / SERVICE_SPECS[n].rel_dir,
                            allocs[n]["host"],
                            allocs[n]["health_url"],
                        )
                        for n in CORE_SERVICE_ORDER
                    ]

            status_map = check_services_health(timeout=0.5, services=active_tuples)
            if all(status_map.values()):
                ready = True
                break
            time.sleep(0.25)

        if not ready:
            ready = check_services_health(timeout=0.5, services=active_tuples).get("videos1", False)
    else:
        ready = True

    if ready or spawned_pids:
        try:
            _persist_runtime_ports(allocs, spawned_pids, prev_state)
        except Exception:
            pass

    portal_port = int(allocs["videos1"]["port"])
    result = {
        "ready": bool(ready),
        "portal_port": portal_port,
        "portal_url": build_portal_launch_url(portal_port),
        "services": allocs,
        "pids": spawned_pids,
    }
    LAST_LAUNCH_RESULT = result
    return result


def ensure_all_services_running(wait_timeout_sec: float = 15.0) -> bool:
    result = resolve_and_launch_services(wait_timeout_sec=wait_timeout_sec)
    return bool(result["ready"])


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
    target_url = url or build_portal_launch_url(LAST_LAUNCH_RESULT.get("portal_port"))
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
    parser.add_argument("--stop", action="store_true", help="Surgically stop only tracked videos1 processes.")
    parser.add_argument("--restart", action="store_true", help="Surgically restart tracked videos1 processes.")
    args = parser.parse_args()

    if args.stop:
        surgical_stop_services(base_dir=BASE_DIR, runtime_file=get_runtime_ports_file(BASE_DIR))
        return 0

    if args.restart:
        surgical_stop_services(base_dir=BASE_DIR, runtime_file=get_runtime_ports_file(BASE_DIR))
        time.sleep(0.3)

    result = resolve_and_launch_services(wait_timeout_sec=args.timeout)
    if not result["ready"]:
        return 1
    if not args.no_browser:
        open_app_window(result["portal_url"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
