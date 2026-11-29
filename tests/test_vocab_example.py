import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_proxy_vocab_generate_example_endpoint():
    """Verify POST /api/vocab/generate-example works via videos1 proxy."""
    payload = {
        "word": "entscheiden",
        "meaning": "يقرر / يحسم",
        "level": "B1",
        "previousExamples": ["Ich entscheide mich für diesen Weg."]
    }
    response = client.post("/api/vocab/generate-example", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert "entscheiden" in data["word"]
    assert data["level"] == "B1"
    assert len(data["german"]) > 5
    assert len(data["arabic"]) > 2


def test_vocab_generate_example_missing_word():
    """Verify empty word returns 400."""
    response = client.post("/api/vocab/generate-example", json={"word": ""})
    assert response.status_code == 400


def test_vocab_add_from_clipboard():
    """Verify adding a word from clipboard to dictionary and deduplication."""
    import time
    unique_word = f"TestWort_{time.time_ns()}"
    payload = {
        "text": unique_word,
        "arabic": "كلمة اختبارية",
        "label": "مضافة من الحافظة"
    }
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

