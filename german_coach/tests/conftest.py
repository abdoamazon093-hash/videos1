"""Isolated pytest harness for german_coach ensuring temp DB and offline deterministic Gemini guard."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pytest

_TMP_DIR = Path(tempfile.mkdtemp(prefix="german_coach_pytest_"))
os.environ["DB_PATH"] = "/tmp/test_german_coach.db"
os.environ["VIDEOS1_RUNTIME_PORTS_FILE"] = str(_TMP_DIR / ".runtime_ports.json")
os.environ["VOCAB_URL"] = "http://127.0.0.1:9"
os.environ["VOCAB_TUTOR_URL"] = "http://127.0.0.1:9"


@pytest.fixture(scope="session", autouse=True)
def _guard_offline_gemini():
    """Prevents unmocked live Gemini API calls while keeping test_reference_sentence_correction_engine offline."""
    import app.gemini_service as gs

    orig_call = gs._call_gemini_json

    def _safe_call(*args, **kwargs):
        prompt = str(kwargs.get("prompt") or (args[1] if len(args) > 1 else ""))
        if "auf meinem Laptop" in prompt:
            return json.dumps(
                {
                    "direct_correction": (
                        "Hallo Bruder, ich möchte mal mit dir sprechen. Bist du bereit für ein nettes Gespräch? "
                        "Wir haben gestern vereinbart, dass wir gerade ein nettes Gespräch führen wie gestern. "
                        "Was hältst du davon, wenn wir aber etwas anderes machen, weil ich gerade am Laptop sitze? "
                        "Okay, sag mal wann."
                    ),
                    "native_version": (
                        "Hey Bruder, hast du kurz Zeit für ein nettes Gespräch? "
                        "Wie gestern besprochen können wir aber gern etwas anderes machen, weil ich gerade am Laptop arbeite. "
                        "Sag mir einfach, wann es dir passt."
                    ),
                    "direct_arabic_meaning": "أهلاً يا أخي، أريد التحدث معك. هل أنت مستعد لحديث لطيف؟",
                    "native_arabic_meaning": "إيه الأخبار يا صاحبي، فاضي نتكلم شوية؟",
                    "errors": [
                        {
                            "wrong": "auf meinem Laptop",
                            "correct": "am Laptop",
                            "type": "logic_l1",
                            "arabic_trap": True,
                            "reason_ar": "في الألمانية نقول am Laptop وليس auf (ترجمة حرفية من العربية: على اللابتوب).",
                        },
                        {
                            "wrong": "etwas anders",
                            "correct": "etwas anderes",
                            "type": "grammar",
                            "reason_ar": "بعد etwas تأتي الصفة في صيغة الاسم المحايد: etwas anderes.",
                        },
                        {
                            "wrong": "sag mal wenn",
                            "correct": "sag mal wann",
                            "type": "grammar",
                            "reason_ar": "للسؤال عن الوقت نستخدم wann وليس wenn.",
                        },
                        {
                            "wrong": "Sitze",
                            "correct": "sitze",
                            "type": "grammar",
                            "reason_ar": "حالة أحرف فقط.",
                        },
                    ],
                },
                ensure_ascii=False,
            )
        raise AssertionError(
            "Unexpected unmocked live Gemini call inside isolated test suite! Mock _call_gemini_json explicitly."
        )

    gs._call_gemini_json = _safe_call
    try:
        yield
    finally:
        gs._call_gemini_json = orig_call
