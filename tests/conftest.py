"""Isolated pytest harness for root portal tests (temp SQLite DBs, ZERO prod DB touches, ZERO Gemini calls)."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Dict, List

import pytest

BASE_DIR = Path(__file__).resolve().parent.parent
_RUNTIME_TEMP_DIR = Path(tempfile.mkdtemp(prefix="videos1_pytest_rt_"))
os.environ["VIDEOS1_EXTERNAL_SERVICES"] = "1"
os.environ["VIDEOS1_RUNTIME_PORTS_FILE"] = str(_RUNTIME_TEMP_DIR / ".runtime_ports.json")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_http(url: str, timeout_sec: float = 12.0) -> None:
    deadline = time.monotonic() + timeout_sec
    last_err = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=0.6) as resp:
                if 200 <= resp.status < 300:
                    return
        except Exception as exc:
            last_err = exc
        time.sleep(0.15)
    raise RuntimeError(f"Isolated test upstream failed to start at {url}: {last_err}")


@pytest.fixture(scope="session", autouse=True)
def _isolated_portal_upstreams(tmp_path_factory):
    """Spawns isolated temp-DB sub-apps with offline AI stub so tests never touch prod DBs or Gemini."""
    tmp_dir = tmp_path_factory.mktemp("isolated_upstreams")
    p_coach = _free_port()
    p_vocab = _free_port()
    p_en_coach = _free_port()
    p_en_vocab = _free_port()

    base_env = os.environ.copy()
    for k in ("HOST", "PORT", "APP_ENV_FILE", "GEMINI_API_KEY", "GEMINI_API_KEYS", "GROQ_API_KEY"):
        base_env.pop(k, None)
    base_env["GEMINI_API_KEY"] = ""
    base_env["GEMINI_API_KEYS"] = ""
    base_env["GROQ_API_KEY"] = ""
    base_env["VIDEOS1_RUNTIME_PORTS_FILE"] = str(tmp_dir / ".runtime_ports.json")

    py_exe = sys.executable
    procs: List[subprocess.Popen] = []

    try:
        # 1. Isolated german_coach
        coach_env = {
            **base_env,
            "DB_PATH": str(tmp_dir / "german_coach.db"),
            "VOCAB_URL": f"http://127.0.0.1:{p_vocab}",
            "VOCAB_TUTOR_URL": f"http://127.0.0.1:{p_vocab}",
        }
        procs.append(subprocess.Popen(
            [py_exe, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(p_coach)],
            cwd=str(BASE_DIR / "german_coach"),
            env=coach_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ))

        # 2. Isolated sprechen1
        vocab_env = {
            **base_env,
            "DB_PATH": str(tmp_dir / "sprechen.db"),
            "READER_FILES_DIR": str(tmp_dir / "reader_files"),
            "COACH_URL": f"http://127.0.0.1:{p_coach}",
        }
        procs.append(subprocess.Popen(
            [py_exe, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(p_vocab)],
            cwd=str(BASE_DIR / "sprechen1"),
            env=vocab_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ))

        # 3. Isolated english_coach (with deterministic offline correction stub; ZERO Gemini calls)
        en_coach_env = {
            **base_env,
            "DB_PATH": str(tmp_dir / "english_coach.db"),
            "VOCAB_URL": f"http://127.0.0.1:{p_en_vocab}",
        }
        en_coach_runner = (
            "import uvicorn\n"
            "import app.main as m\n"
            "def _stub_correct(text, level='B2', tone='casual'):\n"
            "    return {\n"
            "        'original_text': text,\n"
            "        'corrected_text': 'Please turn on the light, I am looking forward to seeing you.',\n"
            "        'direct_correction': 'Please turn on the light, I am looking forward to seeing you.',\n"
            "        'native_version': 'Could you switch the light on? Looking forward to seeing you!',\n"
            "        'direct_arabic_meaning': 'من فضلك افتح النور، أتطلع لرؤيتك.',\n"
            "        'native_arabic_meaning': 'ممكن تشغل النور؟ مستني أشوفك!',\n"
            "        'level': level,\n"
            "        'explanation': 'استخدم turn on مع النور و seeing بعد look forward to.',\n"
            "        'arabic_translations': [],\n"
            "        'diff_data': [],\n"
            "        'contextual_examples': [],\n"
            "        'errors': [{'category': 'logic_l1', 'original': 'open the light', 'correction': 'turn on the light', 'arabic_trap': True, 'explanation': 'ترجمة حرفية'}],\n"
            "    }\n"
            "m.correct_sentence = _stub_correct\n"
            f"uvicorn.run(m.app, host='127.0.0.1', port={p_en_coach}, log_level='warning')\n"
        )
        procs.append(subprocess.Popen(
            [py_exe, "-c", en_coach_runner],
            cwd=str(BASE_DIR / "english_coach"),
            env=en_coach_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ))

        # 4. Isolated english_vocab
        en_vocab_env = {
            **base_env,
            "DB_PATH": str(tmp_dir / "english_vocab.db"),
            "COACH_URL": f"http://127.0.0.1:{p_en_coach}",
        }
        procs.append(subprocess.Popen(
            [py_exe, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(p_en_vocab)],
            cwd=str(BASE_DIR / "english_vocab"),
            env=en_vocab_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ))

        _wait_http(f"http://127.0.0.1:{p_coach}/api/health")
        _wait_http(f"http://127.0.0.1:{p_vocab}/health")
        _wait_http(f"http://127.0.0.1:{p_en_coach}/api/health")
        _wait_http(f"http://127.0.0.1:{p_en_vocab}/health")

        import app.main as portal_main

        urls: Dict[str, str] = {
            "VOCAB_TUTOR_URL": f"http://127.0.0.1:{p_vocab}",
            "GERMAN_COACH_URL": f"http://127.0.0.1:{p_coach}",
            "EN_VOCAB_URL": f"http://127.0.0.1:{p_en_vocab}",
            "EN_COACH_URL": f"http://127.0.0.1:{p_en_coach}",
        }
        for k, v in urls.items():
            os.environ[k] = v
        portal_main.VOCAB_URL = urls["VOCAB_TUTOR_URL"]
        portal_main.COACH_URL = urls["GERMAN_COACH_URL"]
        portal_main.EN_VOCAB_URL = urls["EN_VOCAB_URL"]
        portal_main.EN_COACH_URL = urls["EN_COACH_URL"]

        yield urls
    finally:
        for proc in procs:
            try:
                proc.terminate()
            except Exception:
                pass
        for proc in procs:
            try:
                proc.wait(timeout=4)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
