"""
Isolated unit and FastAPI integration tests for structured bilingual Glossar
PDF import, scanned-page OCR fallback, offline local backfill, section-scoped
Groq enrichment, 429 rate-limit handling, clean TTS sanitization, and filtering.

All tests run against isolated temporary SQLite databases with mocked OCR/Groq
and make ZERO real network, Gemini, or external API calls.
"""

from __future__ import annotations

import os

os.environ.setdefault("DB_PATH", "/tmp/test_vocab_tutor_isolated.db")
os.environ.setdefault("COACH_URL", "http://127.0.0.1:9")

import json
import sqlite3
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import pymupdf as fitz
import numpy as np
import pytest
from fastapi.testclient import TestClient


SPRECHEN_ROOT = str(Path(__file__).resolve().parents[1])
if SPRECHEN_ROOT not in sys.path:
    sys.path.insert(0, SPRECHEN_ROOT)

from app import config as app_config
from app import db as app_db
from app.main import app as fastapi_app
from app.services.extractor import clean_for_tts
from app.services.glossar_enricher import (
    backfill_glossar_entries_offline,
    enrich_glossar_words_with_groq,
)
from app.services.glossar_importer import (
    GREEK_CHAR_RE,
    WordBox,
    _find_vertical_gutter_split,
    extract_glossar_from_pdf_bytes,
)


def _setup_isolated_env(monkeypatch, tmp_path: Path):
    db_file = tmp_path / "test_glossar.db"
    uploads_dir = tmp_path / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(app_config, "DB_PATH", db_file)
    monkeypatch.setattr(app_config, "UPLOADS_DIR", uploads_dir)
    from app.routers import upload as upload_router
    monkeypatch.setattr(upload_router, "UPLOADS_DIR", uploads_dir)
    app_db.init_db()
    return db_file


def _build_bilingual_glossar_pdf_bytes(*, include_scanned_page: bool = False) -> bytes:
    """Create a realistic synthetic bilingual German/Greek exam Glossar PDF."""
    doc = fitz.open()

    # Page 1: Modelltest 1, Lesen - Teil 1, Seite 6, plus Lesen Teil 3 at bottom
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((45, 36), "Projekt B2 neu - Glossar 6", fontsize=9)
    p1.insert_text((250, 66), "Modelltest 1", fontsize=13)
    p1.insert_text((252, 86), "Lesen - Teil 1", fontsize=11)
    p1.insert_text((48, 108), "Seite 6", fontsize=10)

    # Margin marker a + wrapped noun plural + Greek translation
    p1.insert_text((26, 134), "a", fontsize=9)
    p1.insert_text((48, 134), "der Anspruch,", fontsize=10)
    p1.insert_text((325, 134), "η απαίτηση", fontsize=10)
    p1.insert_text((56, 148), "¨-e", fontsize=10)

    # Wrapped separable verb + irregular conjugations across 2 lines
    p1.insert_text((48, 174), "zu/treffen (er trifft zu, traf zu,", fontsize=10)
    p1.insert_text((325, 174), "ισχύω, επαληθεύομαι", fontsize=10)
    p1.insert_text((56, 188), "hat zugetroffen)", fontsize=10)

    # Prepositional verb wrapped across 2 lines
    p1.insert_text((48, 214), "berichten", fontsize=10)
    p1.insert_text((325, 214), "αναφέρω για", fontsize=10)
    p1.insert_text((56, 228), "über + A", fontsize=10)

    # Dative verb + left margin section symbol
    p1.insert_text((22, 254), "§ 28", fontsize=9)
    p1.insert_text((48, 254), "vertrauen + D", fontsize=10)
    p1.insert_text((325, 254), "εμπιστεύομαι", fontsize=10)

    # Sub-marker noise lines that MUST NOT become fake vocab cards
    p1.insert_text((48, 280), "Aufgaben", fontsize=10)
    p1.insert_text((48, 296), "Thema A/B", fontsize=10)

    # Reflexive entry after noun MUST stay separate (no over-stitching!)
    p1.insert_text((48, 322), "die Erinnerung, -en", fontsize=10)
    p1.insert_text((325, 322), "η ανάμνηση", fontsize=10)
    p1.insert_text((48, 344), "(sich) erinnern (an + A)", fontsize=10)
    p1.insert_text((325, 344), "θυμάμαι", fontsize=10)

    # Dual gender article slash noun (not a separable verb!)
    p1.insert_text((48, 368), "der/die Bekannte, -n", fontsize=10)
    p1.insert_text((325, 368), "ο/η γνωστός/-ή", fontsize=10)

    # Skill + Teil without hyphen + Hören section
    p1.insert_text((250, 410), "Lesen Teil 3", fontsize=11)
    p1.insert_text((48, 434), "ein/büßen (hat eingebüßt)", fontsize=10)
    p1.insert_text((325, 434), "χάνω, στερούμαι", fontsize=10)

    p1.insert_text((250, 480), "Hören - Teil 2", fontsize=11)
    p1.insert_text((48, 500), "Seite 48", fontsize=10)
    p1.insert_text((48, 524), "der Verzicht (Sg.)", fontsize=10)
    p1.insert_text((325, 524), "η παραίτηση", fontsize=10)

    # Future glossary exam header (Kapitel 2 / Schreiben - Teil 2)
    p1.insert_text((250, 560), "Modelltest 2", fontsize=12)
    p1.insert_text((252, 580), "Sprechen - Teil 2", fontsize=11)
    p1.insert_text((48, 604), "in Betracht ziehen", fontsize=10)
    p1.insert_text((325, 604), "λαμβάνω υπόψη", fontsize=10)

    p1.insert_text((250, 640), "Kapitel 3", fontsize=12)
    p1.insert_text((252, 660), "Schreiben Teil 1", fontsize=11)
    p1.insert_text((48, 684), "Stellung nehmen zu + D", fontsize=10)
    p1.insert_text((325, 684), "παίρνω θέση", fontsize=10)

    # Standalone page number footer to strip
    p1.insert_text((290, 815), "6", fontsize=9)

    if include_scanned_page:
        # Page 2: pure image page (no selectable text at all, like scanned pages 103-110)
        p2 = doc.new_page(width=595, height=842)
        pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 200, 280), False)
        pix.set_rect(pix.irect, (255, 255, 255))
        p2.insert_image(fitz.Rect(0, 0, 595, 842), pixmap=pix)

    data = doc.tobytes()
    doc.close()
    return data


def test_clean_for_tts_glossar_sanitization():
    assert clean_for_tts("berichten über + A") == "berichten über"
    assert clean_for_tts("vertrauen + D") == "vertrauen"
    assert clean_for_tts("zu/treffen") == "zutreffen"
    assert clean_for_tts("ein/büßen (hat eingebüßt)") == "einbüßen"
    assert clean_for_tts("der Anspruch, ¨-e") == "der Anspruch"
    assert clean_for_tts("der Anspruch ¨-e") == "der Anspruch"
    assert clean_for_tts("der/die Bekannte, -n") == "der Bekannte"
    assert clean_for_tts("Chefsekretärin, -nen") == "Chefsekretärin"


def test_bilingual_glossar_left_column_extraction_and_greek_removal():
    pdf_bytes = _build_bilingual_glossar_pdf_bytes()
    res = extract_glossar_from_pdf_bytes(pdf_bytes, filename="Projekt_B2_neu_Glossar.pdf")

    assert res["is_glossar"] is True
    assert res["total_pages"] == 1
    assert res["ocr_pages_count"] == 0

    entries = res["entries"]
    words = [e["word"] for e in entries]

    # Zero Greek characters or margin/header/footer noise anywhere
    for e in entries:
        assert not GREEK_CHAR_RE.search(e["word"])
        assert not GREEK_CHAR_RE.search(e["grammar_note"])
        assert "Projekt B2" not in e["word"]
        assert e["word"] not in {"a", "§ 28", "Aufgaben", "Thema A/B", "6"}

    # Check multi-line stitching & preserved linguistics
    assert "der Anspruch, ¨-e" in words
    anspruch = next(e for e in entries if e["word"] == "der Anspruch, ¨-e")
    assert anspruch["spoken_word"] == "der Anspruch"
    assert anspruch["exam_unit"] == "Modelltest 1"
    assert anspruch["skill"] == "Lesen"
    assert anspruch["teil"] == "Teil 1"
    assert anspruch["book_page"] == "Seite 6"
    assert "¨-e" in anspruch["grammar_note"]

    zutreffen = next(e for e in entries if e["word"] == "zu/treffen")
    assert zutreffen["spoken_word"] == "zutreffen"
    assert zutreffen["is_separable"] is True
    assert zutreffen["is_verb"] is True
    assert zutreffen["praeteritum"] == "traf zu"
    assert zutreffen["perfekt"] == "hat zugetroffen"
    assert "er trifft zu" in zutreffen["grammar_note"]

    berichten = next(e for e in entries if e["word"] == "berichten über + A")
    assert berichten["spoken_word"] == "berichten über"
    assert berichten["grammatical_case"] == "akk"
    assert "+ A" in berichten["grammar_note"]

    vertrauen = next(e for e in entries if e["word"] == "vertrauen + D")
    assert vertrauen["spoken_word"] == "vertrauen"
    assert vertrauen["grammatical_case"] == "dat"

    # Reflexive verb after noun was NOT glued to previous noun
    assert "die Erinnerung, -en" in words
    assert "(sich) erinnern (an + A)" in words

    # Dual-gender noun not tagged separable & speaks cleanly
    bekannte = next(e for e in entries if e["word"] == "der/die Bekannte, -n")
    assert bekannte["is_separable"] is False
    assert bekannte["spoken_word"] == "der Bekannte"

    # Lesen Teil 3 without hyphen
    einbuessen = next(e for e in entries if e["word"] == "ein/büßen")
    assert einbuessen["exam_unit"] == "Modelltest 1"
    assert einbuessen["skill"] == "Lesen"
    assert einbuessen["teil"] == "Teil 3"
    assert einbuessen["perfekt"] == "hat eingebüßt"

    # Hören - Teil 2 + Seite 48
    verzicht = next(e for e in entries if e["word"] == "der Verzicht (Sg.)")
    assert verzicht["exam_unit"] == "Modelltest 1"
    assert verzicht["skill"] == "Hören"
    assert verzicht["teil"] == "Teil 2"
    assert verzicht["book_page"] == "Seite 48"

    # Modelltest 2 resets Skill cleanly
    betracht = next(e for e in entries if e["word"] == "in Betracht ziehen")
    assert betracht["exam_unit"] == "Modelltest 2"
    assert betracht["skill"] == "Sprechen"
    assert betracht["teil"] == "Teil 2"

    # Generalized future glossary unit (Kapitel 3 / Schreiben Teil 1)
    stellung = next(e for e in entries if e["word"] == "Stellung nehmen zu + D")
    assert stellung["exam_unit"] == "Kapitel 3"
    assert stellung["skill"] == "Schreiben"
    assert stellung["teil"] == "Teil 1"
    assert stellung["spoken_word"] == "Stellung nehmen zu"

    # Dynamic Skill -> Teil map contains ONLY existing parts
    sec = res["sections_summary"]
    assert sec["exam_units"] == ["Modelltest 1", "Modelltest 2", "Kapitel 3"]
    assert sec["skills"] == ["Lesen", "Hören", "Schreiben", "Sprechen"]
    assert sec["skills_parts"]["Lesen"] == ["Teil 1", "Teil 3"]
    assert sec["skills_parts"]["Hören"] == ["Teil 2"]
    assert sec["skills_parts"]["Schreiben"] == ["Teil 1"]
    assert sec["skills_parts"]["Sprechen"] == ["Teil 2"]


def test_scanned_image_page_detection_and_ocr_fallback():
    # Verify vertical whitespace gutter detection separates bilingual scan halves cleanly
    img = np.full((300, 400), 255, dtype=np.uint8)
    img[50:250, 30:175] = 20   # Left German dark ink
    img[50:250, 225:370] = 20  # Right Greek dark ink
    split_ratio = _find_vertical_gutter_split(img, expected_ratio=0.50)
    assert 0.45 <= split_ratio <= 0.55

    # Synthetic 2-page PDF where Page 2 has NO selectable text layer
    pdf_bytes = _build_bilingual_glossar_pdf_bytes(include_scanned_page=True)
    ocr_calls: List[int] = []

    def fake_ocr_fn(page, expected_ratio: float):
        ocr_calls.append(page.number + 1)
        header_tokens = [
            WordBox(200, 40, 290, 58, "Modelltest"),
            WordBox(295, 40, 320, 58, "15"),
            WordBox(200, 68, 280, 84, "Sprechen"),
            WordBox(285, 68, 295, 84, "-"),
            WordBox(300, 68, 335, 84, "Teil"),
            WordBox(340, 68, 355, 84, "1"),
            WordBox(40, 92, 85, 108, "Seite"),
            WordBox(90, 92, 120, 108, "238"),
        ]
        left_tokens = [
            WordBox(40, 130, 135, 146, "vor/schlagen"),
            WordBox(140, 130, 165, 146, "(er"),
            WordBox(170, 130, 225, 146, "schlägt"),
            WordBox(230, 130, 265, 146, "vor,"),
            WordBox(52, 150, 110, 166, "schlug"),
            WordBox(115, 150, 150, 166, "vor,"),
            WordBox(155, 150, 185, 166, "hat"),
            WordBox(190, 150, 295, 166, "vorgeschlagen)"),
            WordBox(20, 184, 30, 198, "b"),
            WordBox(40, 184, 150, 200, "teil/nehmen"),
            WordBox(155, 184, 180, 200, "an"),
            WordBox(185, 184, 200, 200, "+"),
            WordBox(205, 184, 220, 200, "D"),
        ]
        return header_tokens, left_tokens, 600.0, 840.0

    res = extract_glossar_from_pdf_bytes(
        pdf_bytes,
        filename="Projekt_B2_neu_Glossar.pdf",
        ocr_page_fn=fake_ocr_fn,
    )
    assert ocr_calls == [2]
    assert res["ocr_pages_count"] == 1
    assert res["scanned_page_numbers"] == [2]

    scanned_words = [e for e in res["entries"] if e["page_number"] == 2]
    assert len(scanned_words) == 2

    vorschlag = scanned_words[0]
    assert vorschlag["word"] == "vor/schlagen"
    assert vorschlag["spoken_word"] == "vorschlagen"
    assert vorschlag["exam_unit"] == "Modelltest 15"
    assert vorschlag["skill"] == "Sprechen"
    assert vorschlag["teil"] == "Teil 1"
    assert vorschlag["book_page"] == "Seite 238"
    assert vorschlag["perfekt"] == "hat vorgeschlagen"
    assert vorschlag["praeteritum"] == "schlug vor"

    teilnehmen = scanned_words[1]
    assert teilnehmen["word"] == "teil/nehmen an + D"
    assert teilnehmen["spoken_word"] == "teilnehmen an"
    assert teilnehmen["grammatical_case"] == "dat"


def test_offline_backfill_reuses_local_db_without_api(monkeypatch, tmp_path: Path):
    db_file = _setup_isolated_env(monkeypatch, tmp_path)

    # Create isolated external german_coach.db with a rich clip
    coach_db = tmp_path / "coach.db"
    c_conn = sqlite3.connect(str(coach_db))
    c_conn.executescript("""
        CREATE TABLE clips (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text TEXT,
            lemma TEXT,
            arabic_meaning TEXT,
            rich_card_json TEXT,
            usage_meta_json TEXT,
            preposition_meta_json TEXT,
            synonym_meta_json TEXT,
            examples_json TEXT,
            synonyms_json TEXT,
            perfekt TEXT,
            praeteritum TEXT,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE word_meanings_cache (
            key_lower TEXT PRIMARY KEY,
            text TEXT,
            arabic_meaning TEXT,
            examples_json TEXT,
            synonyms_json TEXT,
            rich_card_json TEXT
        );
    """)
    rich_zutreffen = {
        "schema_version": 2,
        "extra_meanings_ar": ["ينطبق على", "يكون صحيحاً"],
        "extra_examples": [
            {"tag": "B2", "de": "Diese Aussage trifft genau zu.", "ar": "هذا التصريح ينطبق تماماً."}
        ],
    }
    c_conn.execute(
        "INSERT INTO clips (text, lemma, arabic_meaning, rich_card_json, perfekt, praeteritum) VALUES (?, ?, ?, ?, ?, ?)",
        ("zutreffen", "zutreffen", "ينطبق / يصدق", json.dumps(rich_zutreffen, ensure_ascii=False), "hat zugetroffen", "traf zu"),
    )
    c_conn.commit()
    c_conn.close()

    with app_db.get_db() as conn:
        conn.execute(
            "INSERT INTO documents (title, filename, file_type, total_words) VALUES (?, ?, ?, ?)",
            ("Seed Doc", "seed.txt", "txt", 1),
        )
        conn.execute(
            """
            INSERT INTO vocabulary_words
            (document_id, page_number, word, spoken_word, youglish_query, arabic, grammar_note)
            VALUES (1, 1, 'der Anspruch', 'der Anspruch', 'Anspruch', 'المطالبة / الاستحقاق', '')
            """
        )

        entries = [
            {"word": "der Anspruch, ¨-e", "spoken_word": "der Anspruch"},
            {"word": "zu/treffen", "spoken_word": "zutreffen"},
            {"word": "sich verheddern_unbekannt + D", "spoken_word": "verheddern_unbekannt"},
        ]
        stats = backfill_glossar_entries_offline(conn, entries, coach_db_path=str(coach_db))

    assert stats["matched_offline"] == 2
    assert stats["pending_arabic"] == 1
    assert entries[0]["arabic"] == "المطالبة / الاستحقاق"
    assert entries[1]["arabic"] == "ينطبق / يصدق"
    assert "ينطبق على" in entries[1]["extra_meanings_ar"]
    # Unknown word must remain untranslated (never filled with German text!)
    assert entries[2]["arabic"] == ""


def test_upload_glossar_zero_llm_and_filtered_words_api(monkeypatch, tmp_path: Path):
    _setup_isolated_env(monkeypatch, tmp_path)

    # Guard: neither Gemini nor Groq may be called during upload
    from app.routers import upload as upload_router
    from app.services import glossar_enricher

    def _forbid(*args, **kwargs):
        raise AssertionError("LLM API must NOT be called during Glossar upload!")

    monkeypatch.setattr(upload_router, "enrich_vocabulary_batch", _forbid)
    monkeypatch.setattr(upload_router, "schedule_document_enrichment", _forbid)
    monkeypatch.setattr(glossar_enricher, "post_groq_chat_json", _forbid)
    monkeypatch.setattr(glossar_enricher, "_resolve_coach_db_path", lambda: "")

    pdf_bytes = _build_bilingual_glossar_pdf_bytes()
    client = TestClient(fastapi_app)

    resp = client.post(
        "/api/upload",
        files={"file": ("Projekt_B2_neu_Glossar.pdf", pdf_bytes, "application/pdf")},
        data={"title": "Projekt B2 neu Glossar"},
    )
    assert resp.status_code == 200, resp.text
    up_data = resp.json()
    assert up_data["status"] == "success"
    assert up_data["doc_format"] == "glossar"
    assert up_data["enrichment_started"] is False
    doc_id = up_data["document_id"]

    # Document listing carries doc_format & glossar_meta
    docs = client.get("/api/documents").json()
    gdoc = next(d for d in docs if d["id"] == doc_id)
    assert gdoc["doc_format"] == "glossar"
    assert gdoc["glossar_meta"]["exam_units"] == ["Modelltest 1", "Modelltest 2", "Kapitel 3"]

    # Filter by Modelltest 1 -> Lesen -> Teil 1
    filtered_res = client.get(
        f"/api/documents/{doc_id}/words",
        params={"exam_unit": "Modelltest 1", "skill": "Lesen", "teil": "Teil 1"},
    )
    assert filtered_res.status_code == 200
    f_body = filtered_res.json()
    assert f_body["doc_format"] == "glossar"
    assert f_body["glossar_sections"]["skills_parts"]["Lesen"] == ["Teil 1", "Teil 3"]
    filtered_words = [w["word"] for w in f_body["words"]]
    assert "zu/treffen" in filtered_words
    assert "ein/büßen" not in filtered_words  # Teil 3 excluded
    assert "in Betracht ziehen" not in filtered_words  # Modelltest 2 excluded

    # Async start + poll job also works cleanly
    start_res = client.post(
        "/api/upload/start",
        files={"file": ("Projekt_B2_neu_Glossar.pdf", pdf_bytes, "application/pdf")},
        data={"title": "Glossar Async"},
    )
    assert start_res.status_code == 200
    job_id = start_res.json()["job_id"]
    final_job = None
    for _ in range(30):
        st = client.get(f"/api/upload/status/{job_id}").json()
        if st["status"] in ("done", "error"):
            final_job = st
            break
        time.sleep(0.05)
    assert final_job is not None and final_job["status"] == "done"
    assert final_job["result"]["doc_format"] == "glossar"


def test_section_scoped_groq_enrichment_partial_rate_limit_and_reaudit(monkeypatch, tmp_path: Path):
    _setup_isolated_env(monkeypatch, tmp_path)

    from app.services import glossar_enricher

    monkeypatch.setattr(glossar_enricher, "_resolve_coach_db_path", lambda: "")
    monkeypatch.setattr(glossar_enricher, "_resolve_groq_api_key", lambda: "test-groq-key")

    with app_db.get_db() as conn:
        cur = conn.execute(
            "INSERT INTO documents (title, filename, file_type, total_words, doc_format) VALUES (?, ?, ?, ?, 'glossar')",
            ("Glossar Test", "glossar.pdf", "pdf", 3),
        )
        doc_id = cur.lastrowid
        ids = []
        for word, sk in [
            ("berichten über + A", "Lesen"),
            ("zu/treffen", "Lesen"),
            ("der Verzicht (Sg.)", "Hören"),
        ]:
            c = conn.execute(
                """
                INSERT INTO vocabulary_words
                (document_id, page_number, word, spoken_word, youglish_query, arabic, exam_unit, skill, teil, book_page)
                VALUES (?, 1, ?, ?, ?, '', 'Modelltest 1', ?, 'Teil 1', 'Seite 6')
                """,
                (doc_id, word, clean_for_tts(word), clean_for_tts(word), sk),
            )
            ids.append(c.lastrowid)
        w1, w2, w3 = ids

    call_count = 0

    def mock_groq_caller(api_key, messages, **kwargs):
        nonlocal call_count
        call_count += 1
        user_txt = messages[-1]["content"]
        # First chunk succeeds (w1), second chunk raises 429
        if f"id={w1}" in user_txt:
            return {
                "items": [
                    {
                        "id": w1,
                        "word": "berichten über + A",
                        # Deliberately include a stray Greek char to prove anti-Greek sanitizer removes it
                        "arabic": "يقدم تقريراً عن ω",
                        "extra_meanings_ar": ["يخبر عن", "يروي تفاصيل"],
                        "is_verb": True,
                        "perfekt": "hat berichtet",
                        "praeteritum": "berichtete",
                        "grammatical_case": "akk",
                        "usage_meta": {
                            "frequency": "high",
                            "context": "work",
                            "headword_pos": "verb",
                            "headword_usage_pct": 88,
                            "spoken_note": "فعل رسمي وشائع جداً في الأخبار",
                            "quick_example": "Die Zeitung berichtet über das neue Gesetz.",
                            "quick_example_ar": "تقدم الصحيفة تقريراً عن القانون الجديد.",
                            "street_mode": "original_is_natural",
                            "street_alternative": None,
                        },
                        "synonym_meta": [
                            {
                                "word": "informieren",
                                "meaning_ar": "يبلغ / يخبر",
                                "pos": "verb",
                                "match_pct": 85,
                                "register": "daily",
                                "fits_main_sentence": False,
                                "own_example": "Er informiert die Kollegen über die Änderung.",
                                "own_example_ar": "هو يبلغ الزملاء بالتغيير.",
                                "nuance_ar": "أقرب لمعنى إعلام الشخص مباشرة",
                            }
                        ],
                        "examples": [
                            {"tag": "B1", "de": "Wir berichten heute über das Projekt.", "ar": "نحن نقدم تقريراً اليوم عن المشروع."},
                            {"tag": "C1", "de": "Die Medien berichten ausführlich über die Reform.", "ar": "وسائل الإعلام تنقل بتفصيل عن الإصلاح."},
                        ],
                    }
                ]
            }
        raise glossar_enricher.GroqCallError(
            "TPM rate limit",
            status_code=429,
            retry_after_sec=14,
            limit_type="tokens_tpm",
        )

    monkeypatch.setattr(glossar_enricher, "post_groq_chat_json", mock_groq_caller)

    client = TestClient(fastapi_app)
    # Chunk size 1 so w1 succeeds cleanly and w2 triggers partial 429 rate-limit response
    batch_res = client.post(
        f"/api/documents/{doc_id}/enrich-section-batch",
        json={"exam_unit": "Modelltest 1", "skill": "Lesen", "teil": "Teil 1", "chunk_size": 1, "limit": 4},
    )
    assert batch_res.status_code == 200
    body = batch_res.json()
    assert body["status"] == "rate_limited"
    assert body["partial"] is True
    assert body["retry_after_sec"] == 14
    assert body["limit_type"] == "tokens_tpm"
    assert body["enriched_count"] == 1
    assert len(body["items"]) == 1

    enriched = body["items"][0]
    assert enriched["id"] == w1
    assert enriched["arabic"] == "يقدم تقريراً عن"
    assert not GREEK_CHAR_RE.search(enriched["arabic"])
    assert enriched["extra_meanings_ar"] == ["يخبر عن", "يروي تفاصيل"]
    assert enriched["usage_meta"]["headword_usage_pct"] == 88
    assert enriched["preposition_meta"]["items"][0]["preposition"] == "über"
    assert enriched["synonym_meta"][0]["word"] == "informieren"
    assert enriched["synonym_meta"][0]["meaning_ar"] == "يبلغ / يخبر"
    assert len(enriched["examples"]) >= 2

    # Ensure Hören card w3 was never targeted in Lesen batch
    with app_db.get_db() as conn:
        row_w3 = conn.execute("SELECT arabic FROM vocabulary_words WHERE id = ?", (w3,)).fetchone()
        assert row_w3["arabic"] == ""

    # Single-card ↻ re-audit endpoint propagates 429 cleanly when limited
    reaudit_429 = client.post(f"/api/words/{w2}/enrich-rich", json={"force": True})
    assert reaudit_429.status_code == 429
    assert reaudit_429.json()["retry_after_sec"] == 14

    # Single-card ↻ re-audit on w1 succeeds via Groq
    reaudit_ok = client.post(f"/api/words/{w1}/enrich-rich", json={"force": True})
    assert reaudit_ok.status_code == 200
    assert reaudit_ok.json()["status"] == "ok"
    assert reaudit_ok.json()["word"]["arabic"] == "يقدم تقريراً عن"


def _build_inked_scanned_glossar_pdf_bytes() -> bytes:
    """Create a 2-page Glossar PDF whose Page 2 is an inked raster scan with a clear gutter."""
    doc = fitz.open()

    p1 = doc.new_page(width=595, height=842)
    p1.insert_text((45, 36), "Projekt B2 neu - Glossar 6", fontsize=9)
    p1.insert_text((250, 66), "Modelltest 1", fontsize=13)
    p1.insert_text((252, 86), "Lesen - Teil 1", fontsize=11)
    p1.insert_text((48, 108), "Seite 6", fontsize=10)
    p1.insert_text((48, 134), "der Anspruch,", fontsize=10)
    p1.insert_text((325, 134), "η απαίτηση", fontsize=10)
    p1.insert_text((56, 148), "¨-e", fontsize=10)

    # Page 2: pure raster image (no selectable text), with dark ink blocks on left & right columns
    # and a clean center gutter + clean top band separator near 14% height
    p2 = doc.new_page(width=595, height=842)
    scan_arr = np.full((842, 595, 3), 255, dtype=np.uint8)
    scan_arr[42:62, 220:360] = 25   # Top centered header ink
    scan_arr[72:90, 48:130] = 25    # Top Seite ink
    scan_arr[150:720, 45:255] = 25  # Left German column ink
    scan_arr[150:720, 330:545] = 25 # Right Greek column ink
    pix = fitz.Pixmap(fitz.csRGB, 595, 842, scan_arr.tobytes(), False)
    p2.insert_image(fitz.Rect(0, 0, 595, 842), pixmap=pix)

    data = doc.tobytes()
    doc.close()
    return data


def test_preprocess_scan_image_accepts_pil_and_numpy_arrays():
    from PIL import Image
    from app.services.reader_ocr import _preprocess_scan_image

    full_gray = np.full((160, 220), 220, dtype=np.uint8)
    full_gray[30:120, 40:180] = 35
    non_contig_slice = full_gray[10:130, 15:195]
    assert not non_contig_slice.flags["C_CONTIGUOUS"]

    out_slice = _preprocess_scan_image(non_contig_slice)
    assert isinstance(out_slice, Image.Image)
    assert out_slice.mode == "L"
    assert out_slice.size == (180, 120)

    arr_3d = np.full((64, 96, 1), 180, dtype=np.uint8)
    out_3d = _preprocess_scan_image(arr_3d)
    assert isinstance(out_3d, Image.Image)
    assert out_3d.mode == "L"
    assert out_3d.size == (96, 64)

    pil_rgb = Image.new("RGB", (90, 50), color=(240, 240, 240))
    out_pil = _preprocess_scan_image(pil_rgb)
    assert isinstance(out_pil, Image.Image)
    assert out_pil.mode == "L"
    assert out_pil.size == (90, 50)


def _install_real_handoff_tesseract_spy(monkeypatch, tmp_path: Path):
    """
    Keep real PyMuPDF rendering, numpy slicing, gutter detection, PIL conversion,
    and reader_ocr._preprocess_scan_image active; spy only on pytesseract.image_to_data.
    """
    import pytesseract
    from PIL import Image
    from app.services import glossar_importer

    tessdata_dir = tmp_path / "tessdata"
    tessdata_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(
        glossar_importer,
        "get_ocr_readiness",
        lambda: {
            "tesseract_ready": True,
            "tesseract_cmd": "tesseract",
            "has_deu_traineddata": True,
            "tessdata_dir": str(tessdata_dir),
            "missing_reason_ar": "",
            "install_cmd": "",
        },
    )

    observed_crops: List[Dict[str, Any]] = []

    def fake_image_to_data(img, lang="deu", config="", output_type=None, timeout=0):
        assert isinstance(img, Image.Image), f"Expected PIL.Image.Image, got {type(img).__name__}"
        assert img.mode == "L"
        w, h = img.size
        assert w >= 16 and h >= 16
        observed_crops.append({"size": (w, h), "mode": img.mode, "lang": lang})

        # Header band crop is wide & short; body crop is taller than wide
        if w > h * 2:
            words = [
                (200, 36, 95, 18, "Modelltest", "96"),
                (302, 36, 26, 18, "15", "96"),
                (200, 62, 85, 16, "Sprechen", "95"),
                (290, 62, 10, 16, "-", "95"),
                (305, 62, 38, 16, "Teil", "95"),
                (348, 62, 16, 16, "1", "95"),
                (45, 90, 48, 16, "Seite", "94"),
                (98, 90, 34, 16, "238", "94"),
            ]
        else:
            words = [
                (42, 40, 110, 18, "vor/schlagen", "94"),
                (158, 40, 26, 18, "(er", "93"),
                (188, 40, 62, 18, "schlägt", "93"),
                (254, 40, 36, 18, "vor,", "93"),
                (54, 64, 58, 18, "schlug", "94"),
                (118, 64, 34, 18, "vor,", "94"),
                (158, 64, 30, 18, "hat", "94"),
                (194, 64, 115, 18, "vorgeschlagen)", "94"),
                (20, 104, 10, 16, "b", "90"),
                (42, 104, 105, 18, "teil/nehmen", "95"),
                (152, 104, 24, 18, "an", "95"),
                (182, 104, 12, 18, "+", "95"),
                (200, 104, 14, 18, "D", "95"),
            ]
        return {
            "text": [item[4] for item in words],
            "conf": [item[5] for item in words],
            "left": [item[0] for item in words],
            "top": [item[1] for item in words],
            "width": [item[2] for item in words],
            "height": [item[3] for item in words],
        }

    monkeypatch.setattr(pytesseract, "image_to_data", fake_image_to_data)
    return observed_crops


def test_default_ocr_scanned_page_real_pixmap_numpy_pil_handoff(monkeypatch, tmp_path: Path):
    observed_crops = _install_real_handoff_tesseract_spy(monkeypatch, tmp_path)
    pdf_bytes = _build_inked_scanned_glossar_pdf_bytes()

    progress_events: List[Dict[str, Any]] = []

    def on_progress(ev: Dict[str, Any]) -> None:
        progress_events.append({**ev, "crops_seen_so_far": len(observed_crops)})

    # Crucial: do NOT pass ocr_page_fn so the REAL _default_ocr_scanned_page -> numpy -> PIL
    # -> _preprocess_scan_image -> pytesseract.image_to_data path runs end-to-end.
    res = extract_glossar_from_pdf_bytes(
        pdf_bytes,
        filename="ilide.info-projekt-b2-glossar-pr_db2b752d6a805925846acaba4a101a16.pdf",
        progress_cb=on_progress,
    )

    assert res["is_glossar"] is True
    assert res["total_pages"] == 2
    assert res["ocr_pages_count"] == 1
    assert res["scanned_page_numbers"] == [2]
    assert len(observed_crops) == 2  # header band + left column crop

    # OCR phase must be reported BEFORE Tesseract runs on Page 2
    ocr_before = [e for e in progress_events if e["phase"] == "ocr" and e["current_page"] == 2 and e["crops_seen_so_far"] == 0]
    assert len(ocr_before) == 1

    scanned_words = [e for e in res["entries"] if e["page_number"] == 2]
    assert len(scanned_words) == 2
    assert scanned_words[0]["word"] == "vor/schlagen"
    assert scanned_words[0]["exam_unit"] == "Modelltest 15"
    assert scanned_words[0]["skill"] == "Sprechen"
    assert scanned_words[0]["teil"] == "Teil 1"
    assert scanned_words[0]["book_page"] == "Seite 238"
    assert scanned_words[0]["praeteritum"] == "schlug vor"
    assert scanned_words[0]["perfekt"] == "hat vorgeschlagen"
    assert scanned_words[1]["word"] == "teil/nehmen an + D"
    assert scanned_words[1]["grammatical_case"] == "dat"


def test_empty_title_fallback_and_async_scanned_glossar_upload(monkeypatch, tmp_path: Path):
    _setup_isolated_env(monkeypatch, tmp_path)
    _install_real_handoff_tesseract_spy(monkeypatch, tmp_path)

    from app.routers import upload as upload_router
    from app.services import glossar_enricher

    def _forbid(*args, **kwargs):
        raise AssertionError("LLM API must NOT be called during Glossar upload!")

    monkeypatch.setattr(upload_router, "enrich_vocabulary_batch", _forbid)
    monkeypatch.setattr(upload_router, "schedule_document_enrichment", _forbid)
    monkeypatch.setattr(glossar_enricher, "post_groq_chat_json", _forbid)
    monkeypatch.setattr(glossar_enricher, "_resolve_coach_db_path", lambda: "")

    pdf_bytes = _build_inked_scanned_glossar_pdf_bytes()
    client = TestClient(fastapi_app)

    start_res = client.post(
        "/api/upload/start",
        files={
            "file": (
                "ilide.info-projekt-b2-glossar-pr_db2b752d6a805925846acaba4a101a16.pdf",
                pdf_bytes,
                "application/pdf",
            )
        },
        data={"title": ""},
    )
    assert start_res.status_code == 200
    job_id = start_res.json()["job_id"]

    final_job = None
    for _ in range(40):
        st = client.get(f"/api/upload/status/{job_id}").json()
        if st["status"] in ("done", "error"):
            final_job = st
            break
        time.sleep(0.05)

    assert final_job is not None
    assert final_job["status"] == "done", final_job.get("error")
    result = final_job["result"]
    assert result["doc_format"] == "glossar"
    assert result["title"] == "Projekt B2 Glossar Pr"
    assert result["ocr_pages_count"] == 1
    assert result["enrichment_started"] is False

    words_res = client.get(
        f"/api/documents/{result['document_id']}/words",
        params={"exam_unit": "Modelltest 15", "skill": "Sprechen", "teil": "Teil 1"},
    )
    assert words_res.status_code == 200
    words = [w["word"] for w in words_res.json()["words"]]
    assert "vor/schlagen" in words
    assert "teil/nehmen an + D" in words
