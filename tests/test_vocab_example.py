import json
from unittest.mock import patch
import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


class _FakeUpstreamResp:
    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self.content = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.headers = {"content-type": "application/json"}


def test_proxy_vocab_generate_example_endpoint():
    """Verify POST /api/vocab/generate-example proxy works without touching production DB."""
    payload = {
        "word": "entscheiden",
        "meaning": "يقرر / يحسم",
        "level": "B1",
        "previousExamples": ["Ich entscheide mich für diesen Weg."]
    }

    async def _fake_req(self, method, url, headers=None, content=None):
        return _FakeUpstreamResp(200, {
            "status": "success",
            "word": "entscheiden",
            "level": "B1",
            "german": "Wir müssen uns heute schnell entscheiden.",
            "arabic": "يجب أن نقرر بسرعة اليوم.",
        })

    with patch("httpx.AsyncClient.request", _fake_req):
        response = client.post("/api/vocab/generate-example", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert "entscheiden" in data["word"]
    assert data["level"] == "B1"
    assert len(data["german"]) > 5
    assert len(data["arabic"]) > 2


def test_vocab_generate_example_missing_word():
    """Verify empty word returns 400 cleanly via proxy."""
    async def _fake_req(self, method, url, headers=None, content=None):
        return _FakeUpstreamResp(400, {"detail": "Word cannot be empty"})

    with patch("httpx.AsyncClient.request", _fake_req):
        response = client.post("/api/vocab/generate-example", json={"word": ""})
    assert response.status_code == 400


def test_vocab_add_from_clipboard():
    """Verify /api/vocab/add-from-clipboard proxy deduplication using isolated in-memory mock (0 prod DB writes)."""
    import time
    unique_word = f"TestWort_{time.time_ns()}"
    payload = {
        "text": unique_word,
        "arabic": "كلمة اختبارية",
        "label": "مضافة من الحافظة"
    }
    seen_words = {}

    async def _fake_req(self, method, url, headers=None, content=None):
        req_data = json.loads(content.decode("utf-8"))
        w = req_data["text"]
        if w in seen_words:
            return _FakeUpstreamResp(200, {
                "status": "already_exists",
                "exists": True,
                "word": seen_words[w],
                "message": f"الكلمة '{w}' موجودة بالفعل في القاموس!",
            })
        seen_words[w] = {"word": w, "arabic": req_data["arabic"]}
        return _FakeUpstreamResp(200, {
            "status": "added",
            "exists": False,
            "word": seen_words[w],
            "message": f"تمت إضافة '{w}' بنجاح!",
        })

    with patch("httpx.AsyncClient.request", _fake_req):
        # 1. First add
        response = client.post("/api/vocab/add-from-clipboard", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "added"
        assert data["exists"] is False
        assert data["word"]["word"] == unique_word
        assert data["word"]["arabic"] == "كلمة اختبارية"

        # 2. Duplicate add should detect existing
        dup_res = client.post("/api/vocab/add-from-clipboard", json=payload)
        assert dup_res.status_code == 200
        dup_data = dup_res.json()
        assert dup_data["status"] == "already_exists"
        assert dup_data["exists"] is True
        assert "موجودة بالفعل" in dup_data["message"]

