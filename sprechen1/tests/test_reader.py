import io
import json
import os
import re
import subprocess
from pathlib import Path

os.environ["DB_PATH"] = "/tmp/test_vocab_tutor_isolated.db"
os.environ["COACH_URL"] = "http://127.0.0.1:9"

import docx
import pytest
from fastapi.testclient import TestClient
from pypdf import PdfWriter

from app.db import init_db
from app.main import app
from app.services import reader_service as rs_mod


@pytest.fixture(scope="module", autouse=True)
def setup_isolated_db():
    init_db()


@pytest.fixture
def client(tmp_path, monkeypatch):
    reader_dir = tmp_path / "reader_files"
    reader_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("READER_FILES_DIR", str(reader_dir))
    with TestClient(app) as c:
        yield c, reader_dir


def _build_valid_pdf_bytes(num_pages: int = 2) -> bytes:
    writer = PdfWriter()
    for _ in range(num_pages):
        writer.add_blank_page(width=300, height=400)
    bio = io.BytesIO()
    writer.write(bio)
    return bio.getvalue()


def _build_valid_docx_bytes() -> bytes:
    doc = docx.Document()
    doc.add_heading("Kapitel 1: Einführung", level=1)
    doc.add_paragraph("Die Verantwortung liegt bei uns allen.")
    doc.add_paragraph("Wichtiger Punkt", style="List Bullet")
    bio = io.BytesIO()
    doc.save(bio)
    return bio.getvalue()


def test_reader_html_sanitization_strips_xss():
    raw = (
        '<h1>Titel</h1>'
        '<script>alert("xss")</script>'
        '<p onclick="evil()" style="color:red">Hallo <strong>Welt</strong></p>'
        '<img src="data:image/png;base64,iVBORw0KGgo=" onerror="alert(1)" alt="pic">'
        '<a href="javascript:alert(2)">Bad</a>'
        '<iframe src="https://evil.example"></iframe>'
    )
    cleaned = rs_mod.sanitize_docx_html(raw)
    assert "<script" not in cleaned.lower()
    assert "alert(" not in cleaned
    assert "onclick" not in cleaned.lower()
    assert "onerror" not in cleaned.lower()
    assert "javascript:" not in cleaned.lower()
    assert "<iframe" not in cleaned.lower()
    assert "<h1>Titel</h1>" in cleaned
    assert "<p>Hallo <strong>Welt</strong></p>" in cleaned
    assert 'src="data:image/png;base64,iVBORw0KGgo="' in cleaned


def test_upload_pdf_docx_validation_range_206_and_delete(client):
    c, reader_dir = client

    # 1. Reject unsupported extension cleanly
    bad_res = c.post(
        "/api/reader/documents",
        files={"file": ("legacy.doc", b"dummy", "application/msword")},
    )
    assert bad_res.status_code == 400
    assert "يرجى رفع ملف PDF أو Word بصيغة .docx فقط" in bad_res.json()["detail"]

    bad_exe = c.post(
        "/api/reader/documents",
        files={"file": ("malware.exe", b"MZ...", "application/octet-stream")},
    )
    assert bad_exe.status_code == 400

    # 2. Upload valid PDF
    pdf_bytes = _build_valid_pdf_bytes(num_pages=3)
    up_pdf = c.post(
        "/api/reader/documents",
        data={"title": "Testbuch B2"},
        files={"file": ("testbuch.pdf", pdf_bytes, "application/pdf")},
    )
    assert up_pdf.status_code == 200
    pdf_doc = up_pdf.json()
    pdf_id = pdf_doc["id"]
    assert pdf_doc["title"] == "Testbuch B2"
    assert pdf_doc["file_type"] == "pdf"
    assert pdf_doc["page_count"] == 3
    assert pdf_doc["file_size_bytes"] == len(pdf_bytes)
    assert (reader_dir / pdf_doc["stored_filename"]).is_file()

    # 3. Upload valid DOCX (converted via mammoth + sanitized)
    docx_bytes = _build_valid_docx_bytes()
    up_docx = c.post(
        "/api/reader/documents",
        files={
            "file": (
                "kapitel1.docx",
                docx_bytes,
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert up_docx.status_code == 200
    docx_doc = up_docx.json()
    docx_id = docx_doc["id"]
    assert docx_doc["file_type"] == "docx"

    # List endpoint omits html_content
    list_res = c.get("/api/reader/documents")
    assert list_res.status_code == 200
    listed = {d["id"]: d for d in list_res.json()["items"]}
    assert pdf_id in listed and docx_id in listed
    assert "html_content" not in listed[docx_id]

    # Full get returns html_content for docx
    docx_detail = c.get(f"/api/reader/documents/{docx_id}").json()
    assert "Kapitel 1: Einführung" in docx_detail["html_content"]
    assert "Die Verantwortung liegt bei uns allen." in docx_detail["html_content"]

    # 4. HTTP Range 206 Partial Content check for PDF streaming
    head_res = c.head(f"/api/reader/documents/{pdf_id}/file")
    assert head_res.status_code == 200
    assert head_res.headers.get("accept-ranges") == "bytes"

    range_res = c.get(
        f"/api/reader/documents/{pdf_id}/file",
        headers={"Range": "bytes=0-10"},
    )
    assert range_res.status_code == 206
    assert range_res.headers.get("accept-ranges") == "bytes"
    assert range_res.headers.get("content-range") == f"bytes 0-10/{len(pdf_bytes)}"
    assert len(range_res.content) == 11
    assert range_res.content == pdf_bytes[:11]

    # 5. State update persistence
    st_res = c.patch(
        f"/api/reader/documents/{pdf_id}/state",
        json={"last_page": 2, "last_zoom": 1.35},
    )
    assert st_res.status_code == 200
    assert st_res.json()["last_page"] == 2
    assert st_res.json()["last_zoom"] == 1.35

    # 6. Highlight CRUD
    hl_create = c.post(
        f"/api/reader/documents/{pdf_id}/highlights",
        json={
            "page_num": 2,
            "color": "yellow",
            "selected_text": "Die Verantwortung",
            "rects_json": [{"x": 0.12, "y": 0.25, "w": 0.34, "h": 0.03}],
            "note": "Wichtig",
        },
    )
    assert hl_create.status_code == 200
    hl_obj = hl_create.json()
    hl_id = hl_obj["id"]
    assert hl_obj["color"] == "yellow"
    assert hl_obj["rects"][0]["x"] == 0.12

    hl_list = c.get(f"/api/reader/documents/{pdf_id}/highlights?page_num=2").json()
    assert hl_list["total"] == 1
    assert hl_list["items"][0]["id"] == hl_id

    hl_patch = c.patch(
        f"/api/reader/highlights/{hl_id}",
        json={"color": "green", "note": "Gemerkt"},
    )
    assert hl_patch.status_code == 200
    assert hl_patch.json()["color"] == "green"
    assert hl_patch.json()["note"] == "Gemerkt"

    # 7. Delete document removes DB rows, highlights, AND disk file
    stored_path = reader_dir / pdf_doc["stored_filename"]
    assert stored_path.is_file()
    del_pdf = c.delete(f"/api/reader/documents/{pdf_id}")
    assert del_pdf.status_code == 200
    assert del_pdf.json()["deleted"] is True
    assert not stored_path.exists()
    assert c.get(f"/api/reader/documents/{pdf_id}").status_code == 404
    assert c.get(f"/api/reader/documents/{pdf_id}/highlights").status_code == 404

    # Delete highlight & docx cleanup
    hl_docx = c.post(
        f"/api/reader/documents/{docx_id}/highlights",
        json={
            "page_num": 1,
            "color": "blue",
            "selected_text": "Verantwortung",
            "rects_json": {"type": "docx", "block_index": 1, "start_offset": 4, "end_offset": 17},
        },
    ).json()
    assert c.delete(f"/api/reader/highlights/{hl_docx['id']}").status_code == 200
    assert c.delete(f"/api/reader/documents/{docx_id}").status_code == 200


def test_translate_passage_uses_groq_and_sqlite_cache_zero_gemini(client, monkeypatch):
    from app.db import get_db

    c, _ = client
    with get_db() as conn:
        conn.execute("DELETE FROM reader_passage_translations")
    groq_calls = []

    async def fake_groq_passage(text_de: str, context_de: str = ""):
        groq_calls.append((text_de, context_de))
        return "تقع المسؤولية على عاتقنا جميعاً."

    async def fail_fallback(_text_de: str):
        raise AssertionError("Free fallback should not run when Groq succeeds")

    monkeypatch.setattr(rs_mod, "_call_groq_passage_translate", fake_groq_passage)
    monkeypatch.setattr(rs_mod, "_translate_passage_free_fallback", fail_fallback)

    payload = {
        "text_de": "Die Verantwortung liegt bei uns allen im Alltag.",
        "context_de": "Im Kapitel geht es um gesellschaftliche Aufgaben.",
    }

    # First call -> Groq + writes SQLite cache
    r1 = c.post("/api/reader/translate-passage", json=payload)
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["translation_ar"] == "تقع المسؤولية على عاتقنا جميعاً."
    assert d1["provider"] == "groq"
    assert d1["cached"] is False
    assert len(groq_calls) == 1

    # Second call -> SQLite cache hit (0ms, 0 LLM calls)
    r2 = c.post("/api/reader/translate-passage", json=payload)
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["translation_ar"] == "تقع المسؤولية على عاتقنا جميعاً."
    assert d2["cached"] is True
    assert len(groq_calls) == 1

    # Fallback path when Groq returns None
    async def none_groq(_t: str, context_de: str = ""):
        return None

    async def ok_fallback(_t: str):
        return "ترجمة احتياطية مجانية."

    monkeypatch.setattr(rs_mod, "_call_groq_passage_translate", none_groq)
    monkeypatch.setattr(rs_mod, "_translate_passage_free_fallback", ok_fallback)

    r3 = c.post(
        "/api/reader/translate-passage",
        json={"text_de": "Ein völlig neuer Satz für den Fallback-Test."},
    )
    assert r3.status_code == 200
    d3 = r3.json()
    assert d3["provider"] == "fallback"
    assert d3["cached"] is False
    assert d3["translation_ar"] == "ترجمة احتياطية مجانية."

    # Verify reader_service.py has ZERO Gemini imports/calls
    import ast
    rs_src = Path(rs_mod.__file__).read_text(encoding="utf-8")
    tree = ast.parse(rs_src)
    imported_names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_names.extend(alias.name.lower() for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imported_names.append(node.module.lower())
            imported_names.extend(alias.name.lower() for alias in node.names)
    assert all("gemini" not in name and "genai" not in name for name in imported_names)
    assert "google.genai" not in rs_src
    assert "_call_gemini" not in rs_src


def test_reader_frontend_ui_local_pdfjs_and_js_syntax(client):
    c, _ = client

    res = c.get("/reader/")
    assert res.status_code == 200
    assert "no-store" in res.headers.get("cache-control", "")
    html = res.text

    for expected in (
        "/static/vendor/pdfjs/pdf.min.mjs",
        "/static/vendor/pdfjs/pdf.worker.min.mjs",
        "/static/vendor/pdfjs/pdf_viewer.css",
        "data-pop-hl=\"yellow\"",
        "data-pop-hl=\"green\"",
        "data-pop-hl=\"pink\"",
        "data-pop-hl=\"blue\"",
        "/api/translate/quick",
        "/api/reader/translate-passage",
        "/api/tts",
        "/api/clips",
        "de_coach_clips_updated",
        "هذه الصفحة صورة بدون طبقة نصية",
        "direction: ltr !important;",
        "unicode-bidi: isolate;",
        ".textLayer .endOfContent",
        ".textLayer .endOfContent.active",
        "endOfContent",
        "selectionchange",
        "pointerdown",
        "pointerup",
        "resetTextLayerSelectionTrap",
        "--total-scale-factor",
        ".highlight-layer .hl-rect",
        "pointer-events: none;",
        "pointer-events: auto;",
        "handleReaderScrollDismiss",
        "handleGlobalPointerOrMouseDown",
    ):
        assert expected in html

    # Verify offline vendored pdfjs assets serve cleanly
    for asset_url, expected_ct in (
        ("/static/vendor/pdfjs/pdf.min.mjs", "javascript"),
        ("/static/vendor/pdfjs/pdf.worker.min.mjs", "javascript"),
        ("/static/vendor/pdfjs/pdf_viewer.css", "css"),
    ):
        a_res = c.get(asset_url)
        assert a_res.status_code == 200, f"Missing vendored asset {asset_url}"
        assert expected_ct in a_res.headers.get("content-type", "").lower()

    # Validate reader.html inline JS with Node
    scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, re.DOTALL)
    assert len(scripts) >= 1
    for i, s in enumerate(scripts):
        proc = subprocess.run(["node", "--check", "-"], input=s, text=True, capture_output=True)
        assert proc.returncode == 0, f"reader.html script #{i} syntax error:\n{proc.stderr}"

    # Verify OCR & Dual Reading Mode UI controls
    for ocr_tok in (
        "الصفحة الأصلية",
        "النص النضيف",
        "النص النضيف (بدون بكسلة)",
        "توضيح الصورة",
        "تنضيف أخطاء الاسكانر",
        "إعادة قراءة الصفحة",
        "تجهيز صفحات",
        "من صفحة",
        "إلى صفحة",
        "quietPrewarmNextPage",
        "renderOcrTextOverlay",
        "renderCleanReadingView",
        "scan-enhanced",
        "/ocr-cleanup",
        "/ocr-batch",
        "ink_dark",
        "ink_strong",
        "warm_paper",
        "getImageData",
        "putImageData",
        "enhanceScannedCanvasInk",
        "ورق دافئ",
        "IntersectionObserver",
        ".pdf-page-slot",
        "evictPdfSlot",
        "buildPdfPageSlots",
        "activeSelectionTextLayerEl",
        "ctrlKey",
        "تثقيل الخط",
        "cleanFontWeight",
        "btn-focus-mode",
        "/search",
        "btn-copy-tesseract-cmd",
    ):
        assert ocr_tok in html


def _build_scanned_pdf_bytes(num_pages: int = 3) -> bytes:
    """Creates a multi-page image-only PDF (no native text layer) using Pillow + PyMuPDF."""
    import pymupdf
    from PIL import Image, ImageDraw

    doc = pymupdf.open()
    try:
        for idx in range(num_pages):
            img = Image.new("L", (600, 800), color=255)
            draw = ImageDraw.Draw(img)
            draw.text((40, 60), f"Seite {idx + 1}: Die Verantwortung eingeschli-", fill=0)
            draw.text((40, 100), "chen in den Alltag mit E-Mail.", fill=0)
            bio = io.BytesIO()
            img.save(bio, format="PNG")
            page = doc.new_page(width=450, height=600)
            page.insert_image(page.rect, stream=bio.getvalue())
        return doc.tobytes()
    finally:
        doc.close()


def test_german_dehyphenation_and_paragraph_grouping():
    from app.services import reader_ocr as ocr_mod

    words = [
        {"i": 0, "text": "Das", "x": 0.1, "y": 0.1, "w": 0.05, "h": 0.02, "block": 1, "par": 1, "line": 1, "conf": 95},
        {"i": 1, "text": "hat", "x": 0.16, "y": 0.1, "w": 0.05, "h": 0.02, "block": 1, "par": 1, "line": 1, "conf": 94},
        {"i": 2, "text": "sich", "x": 0.22, "y": 0.1, "w": 0.06, "h": 0.02, "block": 1, "par": 1, "line": 1, "conf": 93},
        {"i": 3, "text": "eingeschli-", "x": 0.3, "y": 0.1, "w": 0.15, "h": 0.02, "block": 1, "par": 1, "line": 1, "conf": 92},
        {"i": 4, "text": "chen,", "x": 0.1, "y": 0.13, "w": 0.08, "h": 0.02, "block": 1, "par": 1, "line": 2, "conf": 91},
        {"i": 5, "text": "wie", "x": 0.2, "y": 0.13, "w": 0.05, "h": 0.02, "block": 1, "par": 1, "line": 2, "conf": 94},
        {"i": 6, "text": "per", "x": 0.27, "y": 0.13, "w": 0.05, "h": 0.02, "block": 1, "par": 1, "line": 2, "conf": 95},
        {"i": 7, "text": "E-Mail", "x": 0.34, "y": 0.13, "w": 0.09, "h": 0.02, "block": 1, "par": 1, "line": 2, "conf": 93},
        {"i": 8, "text": "im", "x": 0.45, "y": 0.13, "w": 0.03, "h": 0.02, "block": 1, "par": 1, "line": 2, "conf": 90},
        {"i": 9, "text": "„Tatort“-Krimi.", "x": 0.5, "y": 0.13, "w": 0.18, "h": 0.02, "block": 1, "par": 1, "line": 2, "conf": 91},
        {"i": 10, "text": "Vor-", "x": 0.1, "y": 0.25, "w": 0.06, "h": 0.02, "block": 2, "par": 1, "line": 1, "conf": 90},
        {"i": 11, "text": "und", "x": 0.1, "y": 0.28, "w": 0.05, "h": 0.02, "block": 2, "par": 1, "line": 2, "conf": 92},
        {"i": 12, "text": "Nachteile.", "x": 0.17, "y": 0.28, "w": 0.12, "h": 0.02, "block": 2, "par": 1, "line": 2, "conf": 94},
    ]
    paras = ocr_mod.build_clean_paragraphs_from_words(words)
    assert len(paras) == 2
    assert paras[0]["id"] == 1
    assert "eingeschlichen," in paras[0]["text"]
    assert "E-Mail" in paras[0]["text"]
    assert "„Tatort“-Krimi." in paras[0]["text"]
    assert paras[1]["text"] == "Vor- und Nachteile."


def test_reader_ocr_single_page_cache_cleanup_and_delete(client, tmp_path, monkeypatch):
    import ast
    from app.db import get_db
    from app.services import reader_ocr as ocr_mod

    c, _ = client
    pdf_bytes = _build_scanned_pdf_bytes(num_pages=3)
    up = c.post(
        "/api/reader/documents",
        data={"title": "Scan Buch"},
        files={"file": ("scan_buch.pdf", pdf_bytes, "application/pdf")},
    )
    assert up.status_code == 200
    doc_id = up.json()["id"]

    # 1. Missing tesseract -> GET returns cached=False, POST returns 503 with Arabic msg
    monkeypatch.setattr(ocr_mod, "find_tesseract_cmd", lambda: None)
    g0 = c.get(f"/api/reader/documents/{doc_id}/pages/1/ocr")
    assert g0.status_code == 200
    assert g0.json()["cached"] is False
    assert g0.json()["tesseract_ready"] is False

    p_missing = c.post(f"/api/reader/documents/{doc_id}/pages/1/ocr", json={})
    assert p_missing.status_code == 503
    assert "Tesseract" in p_missing.json()["detail"]

    # 2. Configure mock tesseract exe + fake deu.traineddata
    fake_tess = tmp_path / "tesseract.exe"
    fake_tess.write_bytes(b"MZ")
    tess_dir = tmp_path / "tessdata"
    tess_dir.mkdir(parents=True, exist_ok=True)
    (tess_dir / "deu.traineddata").write_bytes(b"\x18\x00\x00\x00" + b"0" * 12000)

    monkeypatch.setenv("TESSERACT_CMD", str(fake_tess))
    monkeypatch.setenv("READER_TESSDATA_DIR", str(tess_dir))
    monkeypatch.setattr(ocr_mod, "find_tesseract_cmd", lambda: str(fake_tess))

    ocr_calls = []

    def fake_image_to_data(img, lang=None, config=None, output_type=None):
        ocr_calls.append({"size": img.size, "lang": lang, "config": config})
        assert lang == "deu"
        assert "--oem 3 --psm 3" in (config or "")
        return {
            "text": ["", "eingeschli-", "chen", "für", "E-Mail", "noise"],
            "conf": [-1, 91, 93, 88, 95, 5],
            "left": [0, 60, 60, 140, 220, 10],
            "top": [0, 80, 120, 120, 120, 10],
            "width": [0, 140, 90, 60, 110, 15],
            "height": [0, 30, 30, 30, 30, 10],
            "block_num": [0, 1, 1, 1, 1, 1],
            "par_num": [0, 1, 1, 1, 1, 1],
            "line_num": [0, 1, 2, 2, 2, 3],
        }

    monkeypatch.setattr(ocr_mod.pytesseract, "image_to_data", fake_image_to_data)

    # First POST runs OCR once & normalizes coordinates to 0..1
    r1 = c.post(f"/api/reader/documents/{doc_id}/pages/1/ocr", json={})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["cached"] is False
    assert len(ocr_calls) == 1
    assert len(d1["words"]) == 4  # conf=5 noise filtered out
    for w in d1["words"]:
        assert 0.0 <= w["x"] <= 1.0
        assert 0.0 <= w["y"] <= 1.0
        assert 0.0 < w["w"] <= 1.0
        assert 0.0 < w["h"] <= 1.0
    assert d1["paragraphs"] == [{"id": 1, "text": "eingeschlichen für E-Mail"}]

    # GET returns cached=True in 0ms without invoking OCR
    g1 = c.get(f"/api/reader/documents/{doc_id}/pages/1/ocr")
    assert g1.status_code == 200
    assert g1.json()["cached"] is True
    assert g1.json()["tesseract_ready"] is True
    assert g1.json()["paragraphs"] == [{"id": 1, "text": "eingeschlichen für E-Mail"}]
    assert len(ocr_calls) == 1

    # Second POST hits SQLite cache with 0 OCR invocations
    r2 = c.post(f"/api/reader/documents/{doc_id}/pages/1/ocr", json={"force": False})
    assert r2.status_code == 200
    assert r2.json()["cached"] is True
    assert r2.json()["elapsed_ms"] == 0
    assert len(ocr_calls) == 1

    # 3. Groq-only OCR cleanup + SQLite caching
    groq_cleanup_calls = []

    async def fake_groq_cleanup(paragraphs):
        groq_cleanup_calls.append(paragraphs)
        return [{"id": 1, "text": "eingeschlichen für E-Mail."}]

    monkeypatch.setattr(ocr_mod, "_call_groq_ocr_typo_cleanup", fake_groq_cleanup)

    c1 = c.post(f"/api/reader/documents/{doc_id}/pages/1/ocr-cleanup", json={})
    assert c1.status_code == 200
    assert c1.json()["cached"] is False
    assert c1.json()["provider"] == "groq"
    assert c1.json()["cleaned_paragraphs"] == [{"id": 1, "text": "eingeschlichen für E-Mail."}]
    assert len(groq_cleanup_calls) == 1

    c2 = c.post(f"/api/reader/documents/{doc_id}/pages/1/ocr-cleanup", json={})
    assert c2.status_code == 200
    assert c2.json()["cached"] is True
    assert c2.json()["provider"] == "cache"
    assert len(groq_cleanup_calls) == 1

    # Verify reader_ocr.py has ZERO Gemini imports/calls
    ocr_src = Path(ocr_mod.__file__).read_text(encoding="utf-8")
    tree = ast.parse(ocr_src)
    imported_names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_names.extend(alias.name.lower() for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imported_names.append(node.module.lower())
            imported_names.extend(alias.name.lower() for alias in node.names)
    assert all("gemini" not in name and "genai" not in name for name in imported_names)
    assert "google.genai" not in ocr_src

    # Verify deleting document clears reader_ocr_pages rows
    with get_db() as conn:
        cnt_before = conn.execute("SELECT COUNT(*) FROM reader_ocr_pages WHERE doc_id = ?", (doc_id,)).fetchone()[0]
    assert cnt_before == 1

    del_res = c.delete(f"/api/reader/documents/{doc_id}")
    assert del_res.status_code == 200
    with get_db() as conn:
        cnt_after = conn.execute("SELECT COUNT(*) FROM reader_ocr_pages WHERE doc_id = ?", (doc_id,)).fetchone()[0]
    assert cnt_after == 0


def test_reader_ocr_batch_validation_sequential_progress_and_cancel(client, tmp_path, monkeypatch):
    import threading
    from app.services import reader_ocr as ocr_mod

    c, _ = client
    pdf_bytes = _build_scanned_pdf_bytes(num_pages=4)
    up = c.post(
        "/api/reader/documents",
        data={"title": "Batch Buch"},
        files={"file": ("batch_buch.pdf", pdf_bytes, "application/pdf")},
    )
    assert up.status_code == 200
    doc_id = up.json()["id"]

    fake_tess = tmp_path / "tesseract.exe"
    fake_tess.write_bytes(b"MZ")
    tess_dir = tmp_path / "tessdata"
    tess_dir.mkdir(parents=True, exist_ok=True)
    (tess_dir / "deu.traineddata").write_bytes(b"\x18\x00\x00\x00" + b"0" * 12000)
    monkeypatch.setenv("READER_TESSDATA_DIR", str(tess_dir))
    monkeypatch.setattr(ocr_mod, "find_tesseract_cmd", lambda: str(fake_tess))

    # Reject invalid ranges with HTTP 400
    for bad_payload in (
        {"start_page": 0, "end_page": 2},
        {"start_page": 3, "end_page": 1},
        {"start_page": 1, "end_page": 10},
    ):
        bad = c.post(f"/api/reader/documents/{doc_id}/ocr-batch", json=bad_payload)
        assert bad.status_code == 400

    # Sequential batch processing for pages 1..3
    def fast_fake_ocr(img, lang=None, config=None, output_type=None):
        return {
            "text": ["Hallo", "Welt"],
            "conf": [92, 94],
            "left": [50, 120],
            "top": [50, 50],
            "width": [60, 60],
            "height": [24, 24],
            "block_num": [1, 1],
            "par_num": [1, 1],
            "line_num": [1, 1],
        }

    monkeypatch.setattr(ocr_mod.pytesseract, "image_to_data", fast_fake_ocr)
    b_res = c.post(f"/api/reader/documents/{doc_id}/ocr-batch", json={"start_page": 1, "end_page": 3})
    assert b_res.status_code == 200
    assert b_res.json()["status"] == "running"
    ocr_mod.wait_for_batch_worker_for_tests(timeout_sec=5.0)

    st = c.get(f"/api/reader/documents/{doc_id}/ocr-batch/status").json()
    assert st["status"] == "completed"
    assert st["completed_pages"] == 3
    assert st["newly_ocred"] == 3
    assert st["cached_pages_count"] == 3

    # Test cancel on page 4 (with controlled barrier)
    gate = threading.Event()
    entered = threading.Event()

    def slow_fake_ocr(img, lang=None, config=None, output_type=None):
        entered.set()
        gate.wait(timeout=2.0)
        return fast_fake_ocr(img, lang=lang, config=config, output_type=output_type)

    monkeypatch.setattr(ocr_mod.pytesseract, "image_to_data", slow_fake_ocr)
    b2 = c.post(f"/api/reader/documents/{doc_id}/ocr-batch", json={"start_page": 1, "end_page": 4, "force": True})
    assert b2.status_code == 200
    assert entered.wait(timeout=2.0)
    can_res = c.post(f"/api/reader/documents/{doc_id}/ocr-batch/cancel")
    assert can_res.status_code == 200
    assert can_res.json()["cancelling"] is True
    gate.set()
    ocr_mod.wait_for_batch_worker_for_tests(timeout_sec=5.0)
    st2 = c.get(f"/api/reader/documents/{doc_id}/ocr-batch/status").json()
    assert st2["status"] == "cancelled"
    assert st2["completed_pages"] < 4

    assert c.delete(f"/api/reader/documents/{doc_id}").status_code == 200


def test_reader_state_persistence_and_search_pdf_docx(client):
    import json
    from app.db import get_db

    c, _ = client

    # 1. Upload a PDF book & verify defaults + persistence of ink/paper/view settings
    pdf_bytes = _build_valid_pdf_bytes(num_pages=2)
    up_pdf = c.post(
        "/api/reader/documents",
        data={"title": "Suchbuch PDF"},
        files={"file": ("suchbuch.pdf", pdf_bytes, "application/pdf")},
    )
    assert up_pdf.status_code == 200
    pdf_doc = up_pdf.json()
    pdf_id = pdf_doc["id"]
    assert pdf_doc["clarity_boost"] == 0
    assert pdf_doc["ink_mode"] == "original"
    assert pdf_doc["warm_paper"] == 0
    assert pdf_doc["view_mode"] == "original"

    # Reject invalid ink_mode / view_mode cleanly
    bad_ink = c.patch(f"/api/reader/documents/{pdf_id}/state", json={"ink_mode": "neon"})
    assert bad_ink.status_code == 400
    bad_view = c.patch(f"/api/reader/documents/{pdf_id}/state", json={"view_mode": "split"})
    assert bad_view.status_code == 400

    # Persist reading & ink settings via PATCH /state and confirm GET restores them
    st_res = c.patch(
        f"/api/reader/documents/{pdf_id}/state",
        json={
            "last_page": 2,
            "last_zoom": 1.35,
            "clarity_boost": 1,
            "ink_mode": "ink_dark",
            "warm_paper": 1,
            "view_mode": "clean",
        },
    )
    assert st_res.status_code == 200
    st_json = st_res.json()
    assert st_json["last_page"] == 2
    assert st_json["last_zoom"] == 1.35
    assert st_json["clarity_boost"] == 1
    assert st_json["ink_mode"] == "ink_dark"
    assert st_json["warm_paper"] == 1
    assert st_json["view_mode"] == "clean"

    got = c.get(f"/api/reader/documents/{pdf_id}").json()
    assert got["last_page"] == 2
    assert got["ink_mode"] == "ink_dark"
    assert got["warm_paper"] == 1
    assert got["view_mode"] == "clean"
    assert got["clarity_boost"] == 1

    # Switch to ink_strong and back via GET list check
    assert c.patch(f"/api/reader/documents/{pdf_id}/state", json={"ink_mode": "ink_strong"}).status_code == 200
    listed = c.get("/api/reader/documents").json()["items"]
    match_doc = next(d for d in listed if d["id"] == pdf_id)
    assert match_doc["ink_mode"] == "ink_strong"
    assert match_doc["warm_paper"] == 1

    # 2. Insert cached OCR pages (page 1 raw OCR, page 2 AI-cleaned override) and verify /search
    with get_db() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO reader_ocr_pages
            (doc_id, page_num, words_json, clean_paragraphs_json, cleaned_ai_paragraphs_json, engine, created_at)
            VALUES (?, ?, ?, ?, ?, 'tesseract-deu', '2026-01-01T00:00:00+00:00')
            """,
            (
                pdf_id,
                1,
                "[]",
                json.dumps([{"id": 1, "text": "Die Verantwortung liegt bei uns."}]),
                "",
            ),
        )
        conn.execute(
            """
            INSERT OR REPLACE INTO reader_ocr_pages
            (doc_id, page_num, words_json, clean_paragraphs_json, cleaned_ai_paragraphs_json, engine, created_at)
            VALUES (?, ?, ?, ?, ?, 'tesseract-deu', '2026-01-01T00:00:00+00:00')
            """,
            (
                pdf_id,
                2,
                "[]",
                json.dumps([{"id": 1, "text": "Roher OCR Text mit Tippfehhler."}]),
                json.dumps([{"id": 1, "text": "Unsere gemeinsame Verantwortung wächst überall im Land."}]),
            ),
        )

    sr_pdf = c.get(f"/api/reader/documents/{pdf_id}/search?q=verantwortung")
    assert sr_pdf.status_code == 200
    sr_data = sr_pdf.json()
    assert sr_data["total"] == 2
    assert [m["page_num"] for m in sr_data["matches"]] == [1, 2]
    assert "Verantwortung" in sr_data["matches"][0]["snippet"]
    assert "überall" in sr_data["matches"][1]["snippet"]

    sr_empty = c.get(f"/api/reader/documents/{pdf_id}/search?q=   ")
    assert sr_empty.status_code == 200
    assert sr_empty.json()["total"] == 0

    # 3. Verify DOCX search + 404 for unknown document
    docx_bytes = _build_valid_docx_bytes()
    up_docx = c.post(
        "/api/reader/documents",
        data={"title": "Suchbuch Word"},
        files={"file": ("suchbuch.docx", docx_bytes, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
    )
    assert up_docx.status_code == 200
    docx_id = up_docx.json()["id"]

    sr_docx = c.get(f"/api/reader/documents/{docx_id}/search?q=verantwortung")
    assert sr_docx.status_code == 200
    assert sr_docx.json()["total"] == 1
    assert sr_docx.json()["matches"][0]["page_num"] == 1
    assert "Verantwortung" in sr_docx.json()["matches"][0]["snippet"]

    assert c.get("/api/reader/documents/999999/search?q=test").status_code == 404

    assert c.delete(f"/api/reader/documents/{pdf_id}").status_code == 200
    assert c.delete(f"/api/reader/documents/{docx_id}").status_code == 200


def test_reader_passage_translate_and_popover_fixes(client, monkeypatch):
    from unittest.mock import AsyncMock
    from app.services import reader_service

    c, _ = client
    groq_mock = AsyncMock(return_value="المسؤولية تقع على عاتقنا جميعاً.")
    monkeypatch.setattr(reader_service, "_call_groq_passage_translate", groq_mock)

    payload = {
        "text_de": "Die Verantwortung liegt bei uns allen.",
        "context_de": "Im Alltag tragen wir gemeinsam die Verantwortung.",
    }
    res1 = c.post("/api/reader/translate-passage", json=payload)
    assert res1.status_code == 200
    d1 = res1.json()
    assert d1["translation_ar"] == "المسؤولية تقع على عاتقنا جميعاً."
    assert d1["provider"] == "groq"
    assert d1["cached"] is False
    assert groq_mock.await_count == 1

    # Second call hits SQLite reader_passage_translations cache in 0ms without Groq/Gemini
    res2 = c.post("/api/reader/translate-passage", json=payload)
    assert res2.status_code == 200
    d2 = res2.json()
    assert d2["translation_ar"] == "المسؤولية تقع على عاتقنا جميعاً."
    assert d2["provider"] == "groq"
    assert d2["cached"] is True
    assert groq_mock.await_count == 1

    # Verify reader.html popover isolation, auto-translate, unified highlight card, and single-word highlight fixes
    html = c.get("/reader/").text
    for tok in (
        "isEventInsidePopover",
        "e.stopPropagation()",
        "let activeSelection = null;",
        "isSingleGermanWord",
        "computeWordRectsObj",
        "resolveHighlightContextSentence",
        "updateHighlightNote",
        "selectedText.length <= 350",
        "data-pop-save-note",
        "snap.trPromise",
        "تعذر جلب الترجمة العربية قبل الحفظ",
    ):
        assert tok in html
