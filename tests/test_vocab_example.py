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
