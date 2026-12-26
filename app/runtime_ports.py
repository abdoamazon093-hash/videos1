"""Dynamic free-port discovery, HTTP service identity verification, and surgical stop for videos1."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

BASE_DIR = Path(__file__).resolve().parent.parent
RUNTIME_PORTS_FILENAME = ".runtime_ports.json"


@dataclass(frozen=True)
class ServiceSpec:
    name: str
    service_id: str
    preferred_port: int
    bind_host: str
    health_path: str
    rel_dir: str


SERVICE_SPECS: Dict[str, ServiceSpec] = {
    "german_coach": ServiceSpec(
        name="german_coach",
        service_id="german_coach",
        preferred_port=8085,
        bind_host="127.0.0.1",
        health_path="/api/health",
        rel_dir="german_coach",
    ),
    "sprechen1": ServiceSpec(
        name="sprechen1",
        service_id="sprechen1_vocab_tutor",
        preferred_port=8096,
        bind_host="127.0.0.1",
        health_path="/health",
        rel_dir="sprechen1",
    ),
    "videos1": ServiceSpec(
        name="videos1",
        service_id="videos1_portal",
        preferred_port=8095,
        bind_host="0.0.0.0",
        health_path="/health",
        rel_dir=".",
    ),
    "english_vocab": ServiceSpec(
        name="english_vocab",
        service_id="english_vocab_tutor",
        preferred_port=8086,
        bind_host="127.0.0.1",
        health_path="/health",
        rel_dir="english_vocab",
    ),
    "english_coach": ServiceSpec(
        name="english_coach",
        service_id="english_coach",
        preferred_port=8001,
        bind_host="127.0.0.1",
        health_path="/api/health",
        rel_dir="english_coach",
    ),
}

CORE_SERVICE_ORDER: Tuple[str, ...] = ("german_coach", "sprechen1", "videos1")
ALL_PREFERRED_PORTS: Set[int] = {spec.preferred_port for spec in SERVICE_SPECS.values()}


def get_runtime_ports_file(base_dir: Optional[Path] = None) -> Path:
    override = os.getenv("VIDEOS1_RUNTIME_PORTS_FILE", "").strip()
    if override:
        return Path(override)
    return (base_dir or BASE_DIR) / RUNTIME_PORTS_FILENAME


def load_runtime_state(runtime_file: Optional[Path] = None) -> Dict[str, Any]:
    path = runtime_file or get_runtime_ports_file()
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_runtime_state(state: Dict[str, Any], runtime_file: Optional[Path] = None) -> Path:
    path = runtime_file or get_runtime_ports_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(state)
    payload.setdefault("schema_version", 1)
    payload["updated_at"] = datetime.now(timezone.utc).isoformat()
    fd, tmp_name = tempfile.mkstemp(prefix=".runtime_ports_", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return path


def resolve_initial_service_url(
    service_name: str,
    env_var: str,
    default_port: int,
    runtime_file: Optional[Path] = None,
) -> str:
    env_val = os.getenv(env_var, "").strip()
    if env_val:
        return env_val.rstrip("/")
    state = load_runtime_state(runtime_file)
    svc = (state.get("services") or {}).get(service_name)
    if isinstance(svc, dict) and svc.get("url"):
        return str(svc["url"]).rstrip("/")
    return f"http://127.0.0.1:{default_port}"


def _try_exclusive_bind(family: socket.AddressFamily, host: str, port: int, ignore_missing_stack: bool = False) -> bool:
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        sock.bind((host, port))
        return True
    except OSError as exc:
        if ignore_missing_stack:
            err = getattr(exc, "winerror", None) or exc.errno
            # EAFNOSUPPORT / WSAEAFNOSUPPORT (10047) / WSAEADDRNOTAVAIL (10049) -> stack unavailable
            if err in (97, 99, 10047, 10049):
                return True
        return False
    finally:
        sock.close()


def is_port_truly_free(port: int) -> bool:
    """Checks IPv4 (0.0.0.0 & 127.0.0.1), IPv6 (:: & ::1), and loopback connect to confirm port is genuinely free."""
    if not (1 <= int(port) <= 65535):
        return False

    if not _try_exclusive_bind(socket.AF_INET, "0.0.0.0", port):
        return False
    if not _try_exclusive_bind(socket.AF_INET, "127.0.0.1", port):
        return False

    if getattr(socket, "has_ipv6", False):
        if not _try_exclusive_bind(socket.AF_INET6, "::", port, ignore_missing_stack=True):
            return False
        if not _try_exclusive_bind(socket.AF_INET6, "::1", port, ignore_missing_stack=True):
            return False

    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.settimeout(0.12)
    try:
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            return False
    except OSError:
        pass
    finally:
        probe.close()

    return True


def fetch_http_json(url: str, timeout: float = 0.6) -> Tuple[Optional[int], Optional[Dict[str, Any]]]:
    try:
        req = urllib.request.Request(url, headers={"Cache-Control": "no-store"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status_code = int(getattr(resp, "status", 200))
            raw = resp.read()
        data = json.loads(raw.decode("utf-8"))
        return status_code, data if isinstance(data, dict) else None
    except urllib.error.HTTPError as http_err:
        return int(http_err.code), None
    except Exception:
        return None, None


def verify_service_http_identity(url: str, expected_service_id: str, timeout: float = 0.6) -> bool:
    status_code, data = fetch_http_json(url, timeout=timeout)
    if status_code is None or not (200 <= status_code < 300) or not isinstance(data, dict):
        return False
    return data.get("service") == expected_service_id


def probe_service_identity(service_name: str, port: int, timeout: float = 0.6) -> bool:
    spec = SERVICE_SPECS[service_name]
    url = f"http://127.0.0.1:{port}{spec.health_path}"
    return verify_service_http_identity(url, spec.service_id, timeout=timeout)


def allocate_service_ports(
    service_names: Sequence[str] = CORE_SERVICE_ORDER,
    *,
    reserved_ports: Optional[Iterable[int]] = None,
    runtime_state: Optional[Dict[str, Any]] = None,
    max_scan: int = 60,
    port_free_fn: Callable[[int], bool] = is_port_truly_free,
    identity_probe_fn: Callable[[str, int], bool] = probe_service_identity,
) -> Dict[str, Dict[str, Any]]:
    """
    Allocates distinct free or identity-verified live ports for each requested service.
    Foreign servers on occupied ports are never disturbed and always skipped.
    """
    used_ports: Set[int] = set(int(p) for p in (reserved_ports or ()))
    state_services = (runtime_state or {}).get("services") or {}
    allocations: Dict[str, Dict[str, Any]] = {}

    for name in service_names:
        spec = SERVICE_SPECS[name]
        other_preferred = ALL_PREFERRED_PORTS - {spec.preferred_port}
        chosen_port: Optional[int] = None
        already_running = False

        # 1. Check tracked port from previous .runtime_ports.json first (e.g. if fallback port was used)
        tracked_entry = state_services.get(name) if isinstance(state_services, dict) else None
        tracked_port = tracked_entry.get("port") if isinstance(tracked_entry, dict) else None
        if isinstance(tracked_port, int) and tracked_port not in used_ports:
            if not port_free_fn(tracked_port) and identity_probe_fn(name, tracked_port):
                chosen_port = tracked_port
                already_running = True

        # 2. Check preferred port (preserving browser origin e.g. 8095 when free/ours)
        if chosen_port is None and spec.preferred_port not in used_ports:
            if port_free_fn(spec.preferred_port):
                chosen_port = spec.preferred_port
                already_running = False
            elif identity_probe_fn(name, spec.preferred_port):
                chosen_port = spec.preferred_port
                already_running = True

        # 3. Scan forward (first avoiding other services' preferred ports, then any available port)
        if chosen_port is None:
            for allow_other_preferred in (False, True):
                for offset in range(1, max_scan + 1):
                    candidate = spec.preferred_port + offset
                    if candidate > 65535 or candidate in used_ports:
                        continue
                    if not allow_other_preferred and candidate in other_preferred:
                        continue
                    if port_free_fn(candidate):
                        chosen_port = candidate
                        already_running = False
                        break
                    if identity_probe_fn(name, candidate):
                        chosen_port = candidate
                        already_running = True
                        break
                if chosen_port is not None:
                    break

        if chosen_port is None:
            raise RuntimeError(
                f"Could not find a free or matching port for '{name}' starting from {spec.preferred_port}."
            )

        used_ports.add(chosen_port)
        allocations[name] = {
            "name": name,
            "service_id": spec.service_id,
            "host": spec.bind_host,
            "port": chosen_port,
            "url": f"http://127.0.0.1:{chosen_port}",
            "health_path": spec.health_path,
            "health_url": f"http://127.0.0.1:{chosen_port}{spec.health_path}",
            "already_running": already_running,
        }

    return allocations


def _hidden_ps_kwargs() -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {}
    if os.name == "nt":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        si = subprocess.STARTUPINFO()
        si.dwFlags |= getattr(subprocess, "STARTF_USESHOWWINDOW", 0)
        si.wShowWindow = getattr(subprocess, "SW_HIDE", 0)
        kwargs["startupinfo"] = si
    return kwargs


def inspect_processes(pids: Iterable[int]) -> Dict[int, Dict[str, Any]]:
    """Inspects live process metadata (command line & executable path) for specific PIDs without touching others."""
    clean_pids = sorted({int(p) for p in pids if isinstance(p, int) and p > 0})
    if not clean_pids:
        return {}

    if os.name == "nt":
        filter_expr = " OR ".join(f"ProcessId={p}" for p in clean_pids)
        ps_cmd = (
            f"Get-CimInstance Win32_Process -Filter \"{filter_expr}\" "
            "| Select-Object ProcessId, Name, ExecutablePath, CommandLine "
            "| ConvertTo-Json -Compress"
        )
        try:
            res = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                capture_output=True,
                text=True,
                timeout=8,
                **_hidden_ps_kwargs(),
            )
            raw = (res.stdout or "").strip()
            if not raw:
                return {}
            parsed = json.loads(raw)
            rows = parsed if isinstance(parsed, list) else [parsed]
            out: Dict[int, Dict[str, Any]] = {}
            for row in rows:
                if not isinstance(row, dict) or not row.get("ProcessId"):
                    continue
                pid = int(row["ProcessId"])
                out[pid] = {
                    "pid": pid,
                    "name": str(row.get("Name") or ""),
                    "executable": str(row.get("ExecutablePath") or ""),
                    "command_line": str(row.get("CommandLine") or ""),
                }
            return out
        except Exception:
            return {}

    out = {}
    for pid in clean_pids:
        try:
            res = subprocess.run(
                ["ps", "-p", str(pid), "-o", "pid=,comm=,args="],
                capture_output=True,
                text=True,
                timeout=3,
            )
            line = (res.stdout or "").strip()
            if not line:
                continue
            parts = line.split(None, 2)
            out[pid] = {
                "pid": pid,
                "name": parts[1] if len(parts) > 1 else "",
                "executable": "",
                "command_line": parts[2] if len(parts) > 2 else line,
            }
        except Exception:
            continue
    return out


def find_listening_pids_on_ports(ports: Iterable[int]) -> Dict[int, List[int]]:
    """Returns {port: [owning_pids]} for active TCP listeners on Windows/POSIX."""
    clean_ports = sorted({int(p) for p in ports if 1 <= int(p) <= 65535})
    if not clean_ports:
        return {}

    if os.name == "nt":
        port_list = ",".join(str(p) for p in clean_ports)
        ps_cmd = (
            f"Get-NetTCPConnection -LocalPort @({port_list}) -State Listen -ErrorAction SilentlyContinue "
            "| Select-Object LocalPort, OwningProcess | ConvertTo-Json -Compress"
        )
        try:
            res = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                capture_output=True,
                text=True,
                timeout=6,
                **_hidden_ps_kwargs(),
            )
            raw = (res.stdout or "").strip()
            if not raw:
                return {}
            parsed = json.loads(raw)
            rows = parsed if isinstance(parsed, list) else [parsed]
            out: Dict[int, List[int]] = {}
            for row in rows:
                if not isinstance(row, dict):
                    continue
                port = int(row.get("LocalPort") or 0)
                pid = int(row.get("OwningProcess") or 0)
                if port > 0 and pid > 0:
                    out.setdefault(port, [])
                    if pid not in out[port]:
                        out[port].append(pid)
            return out
        except Exception:
            return {}

    return {}


def is_videos1_process_command(command_line: str, base_dir: Optional[Path] = None, executable: str = "") -> bool:
    """Strictly verifies a process command line belongs to videos1's uvicorn services."""
    cmd_low = f"{executable} {command_line}".lower()
    if "uvicorn" not in cmd_low or "app.main:app" not in cmd_low:
        return False
    root = (base_dir or BASE_DIR).resolve()
    root_low = str(root).lower()
    root_fwd = root_low.replace("\\", "/")
    if root_low in cmd_low or root_fwd in cmd_low:
        return True
    # Also accept any tracked path under the videos1 folder name
    folder_token = f"{os.sep}{root.name.lower()}{os.sep}"
    return folder_token in cmd_low or f"/{root.name.lower()}/" in cmd_low


def terminate_pid(pid: int, timeout_sec: float = 4.0) -> bool:
    """Terminates a single verified PID cleanly without touching unrelated processes."""
    if pid <= 0 or pid == os.getpid():
        return False
    if os.name == "nt":
        try:
            res = subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                capture_output=True,
                text=True,
                timeout=max(2, int(timeout_sec) + 2),
                **_hidden_ps_kwargs(),
            )
            return res.returncode == 0
        except Exception:
            return False
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        return False
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
            time.sleep(0.1)
        except OSError:
            return True
    try:
        os.kill(pid, signal.SIGKILL)
        return True
    except OSError:
        return True


def surgical_stop_services(
    *,
    service_names: Optional[Sequence[str]] = None,
    base_dir: Optional[Path] = None,
    runtime_file: Optional[Path] = None,
    inspect_pids_fn: Callable[[Iterable[int]], Dict[int, Dict[str, Any]]] = inspect_processes,
    find_port_pids_fn: Callable[[Iterable[int]], Dict[int, List[int]]] = find_listening_pids_on_ports,
    identity_probe_fn: Callable[[str, int], bool] = probe_service_identity,
    terminate_pid_fn: Callable[[int], bool] = terminate_pid,
) -> Dict[str, Any]:
    """
    Terminates ONLY verified videos1-managed processes (by tracked PID + command line / service identity).
    NEVER kills foreign servers running on 8000, 8085, 8095, or any other port.
    """
    root = (base_dir or BASE_DIR).resolve()
    rt_path = runtime_file or get_runtime_ports_file(root)
    state = load_runtime_state(rt_path)
    state_services = state.get("services") if isinstance(state.get("services"), dict) else {}
    target_names = set(service_names) if service_names else set(SERVICE_SPECS.keys())

    candidates: Dict[int, Dict[str, Any]] = {}

    # 1. Tracked PIDs/ports from .runtime_ports.json
    for name, entry in state_services.items():
        if name not in target_names or not isinstance(entry, dict):
            continue
        port = entry.get("port")
        for pid_key in ("pid", "launcher_pid"):
            pid = entry.get(pid_key)
            if isinstance(pid, int) and pid > 0 and pid not in candidates:
                candidates[pid] = {
                    "service": name,
                    "port": port if isinstance(port, int) else None,
                    "source": "runtime_file",
                }

    # 2. Also discover verified videos1 listeners on tracked/preferred ports (only if identity matches!)
    probe_ports: Dict[int, str] = {}
    for name in target_names:
        spec = SERVICE_SPECS.get(name)
        if spec:
            probe_ports[spec.preferred_port] = name
        entry = state_services.get(name)
        if isinstance(entry, dict) and isinstance(entry.get("port"), int):
            probe_ports[int(entry["port"])] = name

    port_listeners = find_port_pids_fn(probe_ports.keys())
    for port, pids in port_listeners.items():
        svc_name = probe_ports.get(port)
        if not svc_name:
            continue
        # Mathematically verify HTTP service identity BEFORE considering any listening PID
        if not identity_probe_fn(svc_name, port):
            continue
        for pid in pids:
            if pid > 0 and pid not in candidates:
                candidates[pid] = {"service": svc_name, "port": port, "source": "identity_probe"}

    proc_info_map = inspect_pids_fn(candidates.keys())

    stopped: List[Dict[str, Any]] = []
    skipped_foreign: List[Dict[str, Any]] = []
    not_running: List[Dict[str, Any]] = []

    for pid, meta in candidates.items():
        info = proc_info_map.get(pid)
        if not info:
            not_running.append({"pid": pid, **meta})
            continue
        cmd_line = str(info.get("command_line") or "")
        exe = str(info.get("executable") or "")
        port = meta.get("port")
        svc_name = meta.get("service")

        cmd_ok = is_videos1_process_command(cmd_line, base_dir=root, executable=exe)
        id_ok = bool(port and svc_name and svc_name in SERVICE_SPECS and identity_probe_fn(svc_name, int(port)))

        # Require verified videos1 uvicorn command line (prevents killing recycled PIDs or foreign servers)
        if not cmd_ok:
            skipped_foreign.append({"pid": pid, "command_line": cmd_line, **meta})
            continue

        # If tracked from file on a live port, ensure the port isn't held by a foreign server if command alone were ambiguous
        if meta["source"] == "identity_probe" and not id_ok:
            skipped_foreign.append({"pid": pid, "command_line": cmd_line, **meta})
            continue

        if terminate_pid_fn(pid):
            stopped.append({"pid": pid, **meta})

    # Clean up or prune .runtime_ports.json
    if rt_path.is_file():
        if not service_names:
            try:
                rt_path.unlink()
            except OSError:
                pass
        else:
            remaining = {k: v for k, v in state_services.items() if k not in target_names}
            if remaining:
                save_runtime_state({**state, "services": remaining}, rt_path)
            else:
                try:
                    rt_path.unlink()
                except OSError:
                    pass

    return {
        "stopped": stopped,
        "skipped_foreign": skipped_foreign,
        "not_running": not_running,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="videos1 dynamic runtime port manager.")
    parser.add_argument("--stop", action="store_true", help="Surgically stop tracked videos1 processes only.")
    args = parser.parse_args(argv)

    if args.stop:
        result = surgical_stop_services()
        stopped = result["stopped"]
        skipped = result["skipped_foreign"]
        if not stopped:
            print("[INFO] No active DE Coach (videos1) server processes found to stop.")
        else:
            for item in stopped:
                port_txt = f" on port {item['port']}" if item.get("port") else ""
                print(f"[STOPPED] {item['service']} (PID {item['pid']}{port_txt})")
        if skipped:
            for item in skipped:
                print(f"[PROTECTED] Left non-videos1 process untouched (PID {item['pid']})")
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
