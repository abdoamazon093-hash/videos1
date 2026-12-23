import importlib.util
import io
import json
import subprocess
import sys
import uuid
from pathlib import Path
import docx
import pytest
from fastapi.testclient import TestClient

from app.main import app

BASE_DIR = Path(__file__).resolve().parent.parent


def _load_module(name: str, file_path: Path):
    pkg_root = str(file_path.parent.parent.parent if "services" in file_path.parts else file_path.parent.parent)
    if pkg_root not in sys.path:
        sys.path.insert(0, pkg_root)
    spec = importlib.util.spec_from_file_location(name, str(file_path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_javascript_syntax_guard_node():
    """Node.js Syntax Guard across unified hub, German/English Vocab inline scripts, and Coach JS bundles."""
    node_script = r"""
const fs = require('fs');
const inlineFiles = [
  'static/index.html',
  'english_vocab/app/static/index.html',
  'sprechen1/app/static/index.html',
  'sprechen1/app/static/audio_trimmer.html',
];
for (const rel of inlineFiles) {
  const html = fs.readFileSync(rel, 'utf8');
  const scripts = [...html.matchAll(/<script(?![^>]*\bsrc=)[^>]*>([\s\S]*?)<\/script>/gi)];
  if (scripts.length === 0) throw new Error('Expected inline script in ' + rel);
  scripts.forEach((m) => {
    new Function(m[1]);
  });
}
"""
    res = subprocess.run(["node", "-e", node_script], cwd=str(BASE_DIR), capture_output=True, text=True)
    assert res.returncode == 0, f"Inline JS syntax guard failed: {res.stderr}"

    for js_file in ["english_coach/app/static/app.js", "german_coach/app/static/app.js"]:
        chk = subprocess.run(
            ["node", "--check", js_file],
            cwd=str(BASE_DIR),
            capture_output=True,
            text=True,
        )
        assert chk.returncode == 0, f"{js_file} syntax check failed: {chk.stderr}"


def test_english_views_headers_and_adaptation():
    """Verifies English Vocab & Coach HTML/JS/CSS assets, US/UK TTS, YouGlish /english, POS filters & anti-cache."""
    with TestClient(app) as client:
        v_res = client.get("/en/vocab/")
        assert v_res.status_code == 200
        assert "no-cache" in v_res.headers.get("cache-control", "")
        for tok in [
            "English Vocab",
            "en-accent-select",
            "en-US",
            "en-GB",
            "/english",
            "phrasal",
            "idiom",
            "V2 (Past)",
            "V3 (P.P.)",
            "EN_API_BASE",
        ]:
            assert tok in v_res.text, f"Missing '{tok}' in /en/vocab/"
        assert "der (أزرق)" not in v_res.text
        assert "akk_only" not in v_res.text

        c_res = client.get("/en/coach/")
        assert c_res.status_code == 200
        assert "no-cache" in c_res.headers.get("cache-control", "")
        assert "English Coach" in c_res.text
        assert "btn-mic-uk" in c_res.text
        assert "tts-accent-select" in c_res.text
        assert "gender-legend-bar" not in c_res.text

        js_res = client.get("/en/coach/static/app.js")
        assert js_res.status_code == 200
        assert "no-cache" in js_res.headers.get("cache-control", "")
        assert "EN_API_BASE" in js_res.text
        assert "https://youglish.com/pronounce/" in js_res.text


def test_english_pos_classifier_and_sanitizer():
    """Tests English POS classifier, TTS cleanup, Schema v6 usage normalization, and preposition validation in isolated process."""
    code = r"""
from app.services.case_classifier import classify_case
from app.services.extractor import clean_for_tts, clean_for_youglish
from app.services.usage_analyzer import normalize_usage_meta, is_usage_meta_valid_v6
from app.services.preposition_analyzer import normalize_preposition_meta, is_preposition_meta_valid_v3

assert classify_case("", "put off", True) == "phrasal"
assert classify_case("", "undertake", True) == "verb"
assert classify_case("", "feasible", False) == "adjective"
assert classify_case("", "subsequently", False) == "adverb"
assert classify_case("", "cut corners", False) == "idiom"
assert clean_for_tts("look forward to (sth)") == "look forward to"
assert clean_for_youglish("to undertake") == "undertake"

norm = normalize_usage_meta({
    "frequency": "medium",
    "context": "work",
    "spoken_note": "تأجيل موعد أو خطة للغد.",
    "quick_example": "We had to postpone the launch until Monday.",
    "quick_example_ar": "اضطررنا لتأجيل الإطلاق حتى يوم الاثنين.",
    "headword_pos": "verb",
    "street_mode": "street_preferred",
    "street_alternative": "put off",
    "street_alt_pos": "phrasal",
    "street_alt_meaning_ar": "يؤجّل",
    "street_alt_grammar": "فعل مركب منفصل",
    "street_usage_pct": 85,
    "work_vs_street": {
        "work_use_ar": "في الرسائل المهنية وجدولة الاجتماعات.",
        "street_use_ar": "في المحادثات اليومية لتأجيل أي موعد.",
    },
    "street_example": "Let's put it off until tomorrow.",
    "street_example_ar": "خلّينا نأجلها لبكرة.",
}, word="postpone")
assert norm is not None and is_usage_meta_valid_v6(norm, "postpone")
assert normalize_usage_meta({"spoken_note": "مفردة شائعة في الحياة اليومية."}, word="postpone") is None

prep = normalize_preposition_meta({
    "pos": "phrasal",
    "usage_mode": "required_prep",
    "items": [{
        "preposition": "on",
        "case": "+ Noun / V-ing",
        "case_short": "+N/ing",
        "when_ar": "يأتي دائماً مع حرف الجر on.",
        "mini_example": "You can always rely on our team.",
        "mini_example_ar": "يمكنك دائماً الاعتماد على فريقنا.",
    }],
}, word="rely on")
assert prep is not None and is_preposition_meta_valid_v3(prep)
print("isolated english_vocab sanity OK")
"""
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(BASE_DIR / "english_vocab"),
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"Isolated english_vocab check failed:\n{res.stdout}\n{res.stderr}"


def test_english_ai_correction_word_and_usage_isolation():
    """Tests English Coach correction + Arabic-trap radar + word lookup & Vocab usage_meta without touching German DB."""
    with TestClient(app) as client:
        # 1. Live English Coach correction with Arabic trap ("open the light")
        corr = client.post("/en/api/correct", json={
            "text": "Please open the light, I am looking forward to see you.",
            "level": "B2",
            "tone": "casual",
        })
        assert corr.status_code == 200
        cdata = corr.json()
        assert cdata["direct_correction"]
        assert cdata["native_version"]
        assert len(cdata["errors"]) >= 1

        # 2. Live English Starter words usage_meta Schema v6 check
        en_words = client.get("/en/api/documents/1/words").json()["words"]
        assert len(en_words) >= 20
        postpone = next(w for w in en_words if w["word"] == "postpone")
        assert postpone["usage_meta"]["usage_schema_version"] == 6
        assert postpone["usage_meta"]["street_alternative"] == "put off"
        assert postpone["usage_meta"]["quick_example"]

        # 3. Verify English clips/turns remain completely absent from German /api/history & /api/clips
        de_clips = client.get("/api/clips").json()["items"]
        en_clip = client.post("/en/api/clips", json={
            "text": "cut corners",
            "arabic_meaning": "يستسهل على حساب الجودة",
            "is_special": True,
        })
        assert en_clip.status_code == 200
        en_clip_id = en_clip.json()["id"]
        assert not any(c["text"] == "cut corners" for c in client.get("/api/clips").json()["items"])
        assert any(c["text"] == "cut corners" for c in client.get("/en/api/clips").json()["items"])
        # Clean up test clip from English clips DB
        client.delete(f"/en/api/clips/{en_clip_id}")
        assert len(client.get("/api/clips").json()["items"]) == len(de_clips)


def test_english_data_isolation_upload_and_delete():
    """
    Verifies live isolation between German and English databases via unified portal proxies:
    - English starter pack & uploaded docs stay invisible in German /api/documents.
    - Deleting a temp English document removes it cleanly and returns 404 thereafter.
    """
    with TestClient(app) as client:
        # 1. German docs remain intact and untouched
        de_docs = client.get("/api/documents").json()
        assert any("werkstatt" in d["title"].lower() or d["id"] == 1 for d in de_docs)
        assert not any("english core" in d["title"].lower() for d in de_docs)

        # 2. English docs contain English Starter Pack and NO German starter pack
        en_docs = client.get("/en/api/documents").json()
        assert any("english core" in d["title"].lower() for d in en_docs)
        assert not any("werkstatt" in d["title"].lower() for d in en_docs)

        # 3. Upload a temporary English Word doc and delete it cleanly
        doc = docx.Document()
        table = doc.add_table(rows=2, cols=5)
        for i, h in enumerate(["Word", "V2", "V3", "Arabic", "Example"]):
            table.rows[0].cells[i].text = h
        unique_term = f"resilience_{uuid.uuid4().hex[:6]}"
        for i, v in enumerate([unique_term, "-", "-", "المرونة النفسية", "Resilience helps teams recover."]):
            table.rows[1].cells[i].text = v
        bio = io.BytesIO()
        doc.save(bio)
        bio.seek(0)

        up_res = client.post(
            "/en/api/upload",
            files={"file": ("en_test.docx", bio.getvalue(), "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
            data={"title": "Temp English Test Doc"},
        )
        assert up_res.status_code == 200
        temp_doc_id = up_res.json()["document_id"]

        # Confirm temp_doc appears ONLY in English docs, NOT in German docs
        assert any(d["id"] == temp_doc_id for d in client.get("/en/api/documents").json())
        assert not any(d["title"] == "Temp English Test Doc" for d in client.get("/api/documents").json())

        # Delete temp doc and verify clean 404
        del_res = client.delete(f"/en/api/documents/{temp_doc_id}")
        assert del_res.status_code == 200
        gone_res = client.get(f"/en/api/documents/{temp_doc_id}/words")
        assert gone_res.status_code == 404


def test_secrets_and_dbs_gitignored():
    """Verifies .env secrets, isolated DBs, uploads, and backups are strictly ignored by Git."""
    for rel in [
        "english_vocab/.env",
        "english_vocab/english_vocab.db",
        "english_coach/.env",
        "english_coach/data/english_coach.db",
        "english_vocab/uploads/sample.pdf",
        "english_coach/backups/bak.db",
    ]:
        res = subprocess.run(["git", "check-ignore", "-q", rel], cwd=str(BASE_DIR))
        assert res.returncode == 0, f"Path is NOT gitignored: {rel}"
