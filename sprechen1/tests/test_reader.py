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
        "btn-collapse-toolbar",
        "toolbar-collapsed-pill",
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
        "🧠 مدرب Lesen",
        "👁 هايلايت الحلول",
        "نسخ برومبت الـ Teil",
        "الصق رد الـ JSON هنا...",
        "تطبيق وتلوين الكتاب",
        "exam-highlight-layer",
        "Lösungen PDF",
        "lesen_bridge_v1" if False else "renderPdfExamHighlights",
        "/lesen-prompt",
        "/lesen-import-json",
        "/lesen-analyses",
        "/answer-key",
    ):
        assert tok in html


def _build_digital_b2_exam_pdf_bytes() -> bytes:
    """Builds a 2-page digital German PDF with PyMuPDF for deterministic prompt & bbox matching."""
    import pymupdf

    doc = pymupdf.open()
    try:
        p1 = doc.new_page(width=595, height=842)
        p1.insert_text(
            (50, 70),
            "Modelltest 2 - LESEN Teil 1\n"
            "Frage 1: Welche Aussage passt zum Thema Homeoffice im Winter?\n"
            "Viele Angestellte arbeiten wegen der Heizkosten lieber im Buero.\n"
            "Im Alltag suchen Familien nach guenstigen Alternativen.",
            fontsize=12,
        )
        p2 = doc.new_page(width=595, height=842)
        p2.insert_text(
            (50, 70),
            "Forumstext B: Marina schreibt dazu:\n"
            "Seit den hohen Energiepreisen komme ich taeglich ins geheizte Buero zurueck.\n"
            "Am Anfang habe ich zu Hause gefroren, aber das war nur eine kurze Phase.",
            fontsize=12,
        )
        return doc.tobytes()
    finally:
        doc.close()


def _build_synthetic_loesungen_pdf_bytes() -> bytes:
    """Builds a multi-test Lösungen PDF including LESEN Teil 1..5 (with Cyrillic а) and HÖREN."""
    import pymupdf

    doc = pymupdf.open()
    try:
        p1 = doc.new_page(width=595, height=842)
        p1.insert_text(
            (50, 60),
            "Projekt B2 neu - Loesungen\n"
            "Modelltest 1\n"
            "LESEN\n"
            "Teil 1: 1a 2c 3b 4d\n"
            "Teil 2: 10e 11a 12f\n"
            "HOEREN\n"
            "Teil 1: 1b 2a\n\n"
            "Modelltest 2\n"
            "LESEN\n"
            "Teil 1\n"
            "1 b  2 d  3 c  4 a\n"
            "Teil 2\n"
            "10 g  11 h\n"
            "Teil 3\n"
            "16 a  17 c\n"
            "Teil 4\n"
            "22 b\n"
            "Teil 5\n"
            "28 f\n"
            "HÖREN\n"
            "Teil 1: 1c 2c 3c 4c\n",
            fontsize=11,
        )
        return doc.tobytes()
    finally:
        doc.close()


def test_reader_lesen_coach_json_bridge_answer_key_and_ui(client, monkeypatch):
    import ast
    from app.db import get_db
    from app.services import reader_lesen as rl_mod
    from app.services import reader_ocr as ocr_mod

    c, _ = client

    # 0. Verify reader_lesen.py has ZERO Gemini imports/calls
    lesen_src = Path(rl_mod.__file__).read_text(encoding="utf-8")
    tree = ast.parse(lesen_src)
    imported_names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_names.extend(alias.name.lower() for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imported_names.append(node.module.lower())
            imported_names.extend(alias.name.lower() for alias in node.names)
    assert all("gemini" not in name and "genai" not in name for name in imported_names)
    assert "google.genai" not in lesen_src

    # 1. Upload 2-page digital exam PDF
    up = c.post(
        "/api/reader/documents",
        data={"title": "Projekt B2 Neu Test"},
        files={"file": ("b2_exam.pdf", _build_digital_b2_exam_pdf_bytes(), "application/pdf")},
    )
    assert up.status_code == 200
    doc_id = up.json()["id"]

    # 2. Deterministic Lösungen PDF upload -> parses LESEN, ignores HÖREN, normalizes Cyrillic а -> a
    loesungen_bytes = _build_synthetic_loesungen_pdf_bytes()
    ak_res = c.post(
        f"/api/reader/documents/{doc_id}/answer-key",
        files={"file": ("loesungen.pdf", loesungen_bytes, "application/pdf")},
        data={"source_name": "Projekt B2 Lösungen"},
    )
    assert ak_res.status_code == 200
    ak_data = ak_res.json()
    assert ak_data["attached"] is True
    assert ak_data["tests_count"] == 2
    assert ak_data["available_tests"] == [1, 2]
    # Verify Cyrillic lookalike 'а' (\u0430) -> 'a' normalization in parse_loesungen_text AND HÖREN exclusion
    cyrillic_parsed = rl_mod.parse_loesungen_text(
        "Modelltest 1\nLESEN\nTeil 1: 1\u0430 2c 3b 4d\nHÖREN\nTeil 1: 1b 2a\n"
    )
    assert cyrillic_parsed["tests"]["1"]["1"]["1"] == "a"
    assert ak_data["answers_by_test"]["1"]["1"]["1"] == "a"
    assert ak_data["answers_by_test"]["1"]["1"]["2"] == "c"
    assert ak_data["answers_by_test"]["2"]["1"]["1"] == "b"
    assert ak_data["answers_by_test"]["2"]["5"]["28"] == "f"

    got_key = c.get(f"/api/reader/documents/{doc_id}/answer-key")
    assert got_key.status_code == 200
    assert got_key.json()["tests_count"] == 2

    # 3. Generate copyable Super-Prompt (Zero LLM calls) with official key locked
    pr_res = c.post(
        f"/api/reader/documents/{doc_id}/lesen-prompt",
        json={"teil_num": 1, "page_start": 1, "page_end": 2, "modelltest_num": 2},
    )
    assert pr_res.status_code == 200
    pr = pr_res.json()
    assert pr["has_official_key"] is True
    assert pr["official_answers"]["1"] == "b"
    assert pr["pages_with_text"] == 2
    assert pr["pages_missing_text"] == []
    assert "lesen_bridge_v1" in pr["prompt_text"]
    assert 'الإجابة الرسمية = "b"' in pr["prompt_text"]
    assert "=== صفحة 1 ===" in pr["prompt_text"]
    assert "=== صفحة 2 ===" in pr["prompt_text"]
    assert "2 إلى 7 كلمات" in pr["prompt_text"]
    for tok in (
        '"trick_100"',
        '"hint_50"',
        '"comprehension"',
        "ANTI-BS RULES",
        "Wegen",
        "reusable_trick_ar",
        "evidence_triggers",
        "question_triggers",
        "schon",
        "Zahl",
        "paraphrase_bridge",
        "اختياري",
    ):
        assert tok in pr["prompt_text"], f"Missing expected prompt honesty rule token: {tok}"

    # Reject invalid page span (> 4 pages or beyond page_count) with HTTP 400
    bad_range = c.post(
        f"/api/reader/documents/{doc_id}/lesen-prompt",
        json={"teil_num": 1, "page_start": 1, "page_end": 3, "modelltest_num": 2},
    )
    assert bad_range.status_code == 400

    import pymupdf as _pm
    _d6 = _pm.open()
    for _ in range(6):
        _d6.new_page(width=400, height=600)
    up6 = c.post(
        "/api/reader/documents",
        data={"title": "Six Page Exam"},
        files={"file": ("six.pdf", _d6.tobytes(), "application/pdf")},
    )
    _d6.close()
    assert up6.status_code == 200
    six_id = up6.json()["id"]
    bad_span = c.post(
        f"/api/reader/documents/{six_id}/lesen-prompt",
        json={"teil_num": 1, "page_start": 1, "page_end": 5},
    )
    assert bad_span.status_code == 400
    assert "4 صفحات" in bad_span.json()["detail"]
    assert c.delete(f"/api/reader/documents/{six_id}").status_code == 200

    # 4. External JSON Bridge import: fenced markdown + prose + trailing comma + fuzzy quote matching
    fenced_external_json = """
Here is your deep B2 analysis:
```json
{
  "schema_version": "lesen_bridge_v1",
  "modelltest_num": 2,
  "teil_num": 1,
  "teil_strategy": {
    "summary_ar": "ركز على الفكرة الرئيسية ولا تنخدع بالكلمات المتكررة.",
    "guaranteed_methods": ["طابق السبب في الجملة الأولى"],
    "medium_methods": ["استبعد الأراء المعاكسة"],
    "common_traps": ["التشابه اللفظي الخادع"],
  },
  "items": [
    {
      "q_num": 1,
      "answer": "c",
      "reliability_tier": "guaranteed",
      "question_key_quote": "wegen der Heizkosten lieber im Buero",
      "question_key_page": 2,
      "evidence_quote": "komme ich taeglich ins geheizte Buero zurueck",
      "evidence_page": 2,
      "trap_quote": "nur eine kurze Phase",
      "trap_page": 2,
      "paraphrase_bridge": {
        "question_de": "wegen der Heizkosten",
        "text_de": "Seit den hohen Energiepreisen",
        "relation_ar": "ارتفاع أسعار الطاقة يعني تكاليف التدفئة"
      },
      "why_correct_ar": "لأنها رجعت للمكتب المدفأ يومياً بسبب ارتفاع أسعار الطاقة.",
      "distractor_trap_ar": "الفخ كلمة قصيرة المدة.",
      "reusable_trick_ar": "السبب المادي يتعبر عنه بمرادفات الأسعار والتكاليف.",
    },
    {
      "q_num": 2,
      "answer": "d",
      "reliability_tier": "trap_warning",
      "question_key_quote": "this nonexistent quote fails matching gracefully",
      "question_key_page": 1,
      "evidence_quote": "also completely absent from pdf text",
      "evidence_page": 2,
      "paraphrase_bridge": {},
      "why_correct_ar": "اقتباس غير موجود لا يكسر الاستيراد نهائياً.",
      "distractor_trap_ar": "فخ لفظي.",
      "reusable_trick_ar": "تأكد دائماً من المعنى."
    }
  ]
}
```
Hope this helps!
"""
    imp_res = c.post(
        f"/api/reader/documents/{doc_id}/lesen-import-json",
        json={
            "teil_num": 1,
            "page_start": 1,
            "page_end": 2,
            "modelltest_num": 2,
            "raw_json": fenced_external_json,
        },
    )
    assert imp_res.status_code == 200
    imp = imp_res.json()
    assert imp["provider"] == "external_json_bridge"
    assert imp["used_answer_key"] is True
    # Official answer key locked Q1 to "b" even though pasted JSON had "c"!
    assert imp["analysis"]["items"][0]["answer"] == "b"
    # Fuzzy matcher matched Q1's question_key (even with wrong page hint 2 -> fallback to page 1!), evidence (page 2), and trap (page 2)!
    matched_hls = [h for h in imp["highlights"] if h["matched"] and not h["role"].endswith("_trigger")]
    unmatched_hls = [h for h in imp["highlights"] if not h["matched"]]
    assert len(matched_hls) == 3
    assert len(unmatched_hls) == 2  # Q2 unmatched quotes preserved gracefully without failing import!
    assert any(h["role"] == "question_trigger" and h["matched"] for h in imp["highlights"])
    assert any(h["role"] == "evidence_trigger" and h["matched"] for h in imp["highlights"])
    assert any(h["role"] == "trap_trigger" and h["matched"] for h in imp["highlights"])
    qk_hl = next(h for h in matched_hls if h["q_num"] == 1 and h["role"] == "question_key")
    assert qk_hl["page_num"] == 1  # off-by-one page fallback succeeded!
    assert qk_hl["color"] == "blue"
    assert len(qk_hl["rects"]) >= 1
    ev_hl = next(h for h in matched_hls if h["q_num"] == 1 and h["role"] == "evidence")
    assert ev_hl["page_num"] == 2
    assert ev_hl["color"] == "green"
    tr_hl = next(h for h in matched_hls if h["q_num"] == 1 and h["role"] == "trap")
    assert tr_hl["color"] == "red"

    # Invalid JSON returns crisp 400 error
    bad_json = c.post(
        f"/api/reader/documents/{doc_id}/lesen-import-json",
        json={"teil_num": 1, "page_start": 1, "page_end": 2, "raw_json": "{broken json"},
    )
    assert bad_json.status_code == 400

    # List saved analyses (0ms offline)
    lst = c.get(f"/api/reader/documents/{doc_id}/lesen-analyses")
    assert lst.status_code == 200
    assert lst.json()["total"] == 1
    analysis_id = lst.json()["items"][0]["id"]

    # Manual answer key paste works gracefully too + scanned PDF without OCR produces note in prompt without error
    up_scan = c.post(
        "/api/reader/documents",
        data={"title": "Scanned Missing OCR"},
        files={"file": ("scan.pdf", _build_scanned_pdf_bytes(num_pages=2), "application/pdf")},
    )
    assert up_scan.status_code == 200
    scan_id = up_scan.json()["id"]
    monkeypatch.setattr(ocr_mod, "find_tesseract_cmd", lambda: None)

    man_res = c.post(
        f"/api/reader/documents/{scan_id}/answer-key",
        json={"manual_text": "1b, 2c, 3a"},
    )
    assert man_res.status_code == 200
    assert man_res.json()["answers_by_test"]["1"]["1"]["2"] == "c"

    scan_prompt = c.post(
        f"/api/reader/documents/{scan_id}/lesen-prompt",
        json={"teil_num": 1, "page_start": 1, "page_end": 2, "modelltest_num": 1},
    )
    assert scan_prompt.status_code == 200
    sp_data = scan_prompt.json()
    assert sp_data["pages_with_text"] == 0
    assert sp_data["pages_missing_text"] == [1, 2]
    assert "أرفق لقطة شاشة للصفحة مع هذا البرومبت" in sp_data["prompt_text"]

    # Verify deleting analysis works, and deleting document cleans both reader_answer_keys & reader_lesen_analyses
    assert c.delete(f"/api/reader/lesen-analyses/{analysis_id}").status_code == 200
    assert c.get(f"/api/reader/documents/{doc_id}/lesen-analyses").json()["total"] == 0

    with get_db() as conn:
        assert conn.execute("SELECT COUNT(*) FROM reader_answer_keys WHERE doc_id = ?", (scan_id,)).fetchone()[0] == 1

    assert c.delete(f"/api/reader/documents/{scan_id}").status_code == 200
    assert c.delete(f"/api/reader/documents/{doc_id}").status_code == 200

    with get_db() as conn:
        assert conn.execute("SELECT COUNT(*) FROM reader_answer_keys WHERE doc_id IN (?, ?)", (doc_id, scan_id)).fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM reader_lesen_analyses WHERE doc_id IN (?, ?)", (doc_id, scan_id)).fetchone()[0] == 0


def test_reader_drawings_crud_validation_cascade_and_15_colors(client):
    from app.db import get_db
    from app.services import reader_service as rs

    c, _ = client

    # 1. Upload 2-page PDF
    pdf_bytes = _build_valid_pdf_bytes(num_pages=2)
    up = c.post(
        "/api/reader/documents",
        data={"title": "Drawing Test Buch"},
        files={"file": ("draw_test.pdf", pdf_bytes, "application/pdf")},
    )
    assert up.status_code == 200
    doc_id = up.json()["id"]
    assert up.json()["drawings_count"] == 0

    # 2. Verify all 15 named colors + valid #RRGGBB hex work on highlights (POST + PATCH)
    all_15_colors = [
        "yellow", "green", "pink", "blue", "orange",
        "red", "purple", "teal", "lime", "indigo",
        "amber", "coral", "cyan", "brown", "black",
    ]
    created_hl_ids = []
    for idx, col in enumerate(all_15_colors):
        r_hl = c.post(
            f"/api/reader/documents/{doc_id}/highlights",
            json={
                "page_num": 1,
                "color": col,
                "selected_text": f"Wort {idx}",
                "rects_json": [{"x": 0.1, "y": 0.1 + idx * 0.03, "w": 0.2, "h": 0.02}],
            },
        )
        assert r_hl.status_code == 200, f"Color {col} failed: {r_hl.text}"
        assert r_hl.json()["color"] == col
        created_hl_ids.append(r_hl.json()["id"])

    # Hex color support + PATCH recolor to another of the 15 colors and hex
    r_hex_hl = c.patch(f"/api/reader/highlights/{created_hl_ids[0]}", json={"color": "#A855F7"})
    assert r_hex_hl.status_code == 200
    assert r_hex_hl.json()["color"] == "#a855f7"
    r_named_hl = c.patch(f"/api/reader/highlights/{created_hl_ids[0]}", json={"color": "coral"})
    assert r_named_hl.status_code == 200
    assert r_named_hl.json()["color"] == "coral"
    assert c.post(
        f"/api/reader/documents/{doc_id}/highlights",
        json={"page_num": 1, "color": "invalid_neon", "selected_text": "bad", "rects_json": []},
    ).status_code == 400

    # 3. Create drawings with all 5 tools across page 1 & page 2
    strokes_spec = [
        {"page_num": 1, "tool": "pen", "color": "red", "stroke_width": 0.0045, "opacity": 1.0, "points": [[0.1, 0.2], [0.25, 0.22], [0.4, 0.3]]},
        {"page_num": 1, "tool": "highlighter", "color": "yellow", "stroke_width": 0.022, "opacity": 0.38, "points": [[0.12, 0.45], [0.55, 0.45]]},
        {"page_num": 1, "tool": "line", "color": "#6366f1", "stroke_width": 0.005, "opacity": 1.0, "points": [[0.2, 0.6], [0.7, 0.6]]},
        {"page_num": 1, "tool": "rect", "color": "teal", "stroke_width": 0.004, "opacity": 1.0, "points": [[0.15, 0.65], [0.45, 0.8]]},
        {"page_num": 2, "tool": "ellipse", "color": "orange", "stroke_width": 0.006, "opacity": 0.9, "points": [[0.3, 0.3], [0.6, 0.5]]},
    ]
    created_ids = []
    for spec in strokes_spec:
        res = c.post(f"/api/reader/documents/{doc_id}/drawings", json=spec)
        assert res.status_code == 200, res.text
        assert "no-store" in res.headers.get("cache-control", "")
        body = res.json()
        assert body["doc_id"] == doc_id
        assert body["tool"] == spec["tool"]
        assert body["color"] == spec["color"].lower()
        assert body["points"] == spec["points"]
        created_ids.append(body["id"])

    # Verify document metadata exposes drawings_count
    doc_detail = c.get(f"/api/reader/documents/{doc_id}").json()
    assert doc_detail["drawings_count"] == 5

    # Verify GET all & page-filtered
    g_all = c.get(f"/api/reader/documents/{doc_id}/drawings")
    assert g_all.status_code == 200
    assert "no-store" in g_all.headers.get("cache-control", "")
    assert g_all.json()["total"] == 5
    assert [x["id"] for x in g_all.json()["items"]] == created_ids

    g_p2 = c.get(f"/api/reader/documents/{doc_id}/drawings?page_num=2")
    assert g_p2.status_code == 200
    assert g_p2.json()["total"] == 1
    assert g_p2.json()["items"][0]["tool"] == "ellipse"

    # 4. Validation rejections (HTTP 400)
    bad_payloads = [
        {"page_num": 1, "tool": "spray", "color": "red", "stroke_width": 0.004, "opacity": 1.0, "points": [[0.1, 0.1]]},
        {"page_num": 1, "tool": "pen", "color": "notacolor", "stroke_width": 0.004, "opacity": 1.0, "points": [[0.1, 0.1]]},
        {"page_num": 1, "tool": "pen", "color": "red", "stroke_width": 0.004, "opacity": 1.0, "points": []},
        {"page_num": 1, "tool": "pen", "color": "red", "stroke_width": 0.004, "opacity": 1.0, "points": [[1.2, 0.5]]},
        {"page_num": 1, "tool": "pen", "color": "red", "stroke_width": 0.004, "opacity": 1.0, "points": [[-0.01, 0.5]]},
        {"page_num": 1, "tool": "line", "color": "red", "stroke_width": 0.004, "opacity": 1.0, "points": [[0.2, 0.2]]},
        {"page_num": 1, "tool": "pen", "color": "red", "stroke_width": 0.2, "opacity": 1.0, "points": [[0.2, 0.2]]},
        {"page_num": 1, "tool": "pen", "color": "red", "stroke_width": 0.004, "opacity": 0.02, "points": [[0.2, 0.2]]},
    ]
    for bad in bad_payloads:
        assert c.post(f"/api/reader/documents/{doc_id}/drawings", json=bad).status_code == 400

    # 5. Single stroke delete (Eraser / Undo) + single-page clear (?page_num=1)
    del_one = c.delete(f"/api/reader/drawings/{created_ids[0]}")
    assert del_one.status_code == 200
    assert "no-store" in del_one.headers.get("cache-control", "")
    assert del_one.json()["deleted"] is True
    assert c.delete(f"/api/reader/drawings/{created_ids[0]}").status_code == 404

    clear_p1 = c.delete(f"/api/reader/documents/{doc_id}/drawings?page_num=1")
    assert clear_p1.status_code == 200
    assert "no-store" in clear_p1.headers.get("cache-control", "")
    assert clear_p1.json()["deleted"] == 3  # 4 created on page 1 minus 1 already deleted
    rem = c.get(f"/api/reader/documents/{doc_id}/drawings").json()
    assert rem["total"] == 1
    assert rem["items"][0]["page_num"] == 2

    # 6. Deleting document cascade-deletes reader_drawings & reader_highlights
    assert c.delete(f"/api/reader/documents/{doc_id}").status_code == 200
    with get_db() as conn:
        assert conn.execute("SELECT COUNT(*) FROM reader_drawings WHERE doc_id = ?", (doc_id,)).fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM reader_highlights WHERE doc_id = ?", (doc_id,)).fetchone()[0] == 0
    assert c.get(f"/api/reader/documents/{doc_id}/drawings").status_code == 404
    assert len(rs.ALLOWED_HIGHLIGHT_COLORS) == 15


def test_reader_html_drawing_layer_and_15_colors_ui(client):
    c, _ = client
    res = c.get("/reader/")
    assert res.status_code == 200
    html = res.text

    scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, re.DOTALL)
    assert len(scripts) >= 1
    for i, s in enumerate(scripts):
        proc = subprocess.run(["node", "--check", "-"], input=s, text=True, capture_output=True)
        assert proc.returncode == 0, f"reader.html script #{i} syntax error:\n{proc.stderr}"

    for tok in (
        "READER_COLORS",
        "#fde047",
        "#4ade80",
        "#f472b6",
        "#38bdf8",
        "#fb923c",
        "#ef4444",
        "#a855f7",
        "#14b8a6",
        "#a3e635",
        "#6366f1",
        "#f59e0b",
        "#fb7185",
        "#22d3ee",
        "#a16207",
        "#1f2937",
        "📚 الكتاب ▾",
        "🎨 العرض ▾",
        "btn-dd-book",
        "btn-dd-view",
        "btn-dd-draw",
        "dd-book-popover",
        "dd-view-popover",
        "dd-draw-popover",
        "btn-select-mode",
        "btn-toggle-draw-mode",
        "btn-unified-color-picker",
        "btn-quick-eraser",
        "btn-auto-highlight-toggle",
        "btn-collapse-toolbar",
        "btn-expand-toolbar",
        "☰ الأدوات",
        "reader_toolbar_collapsed_v1",
        'data-draw-tool="pen"',
        'data-draw-tool="highlighter"',
        'data-draw-tool="line"',
        'data-draw-tool="rect"',
        'data-draw-tool="ellipse"',
        'data-draw-tool="eraser"',
        'data-draw-width="thin"',
        'data-draw-width="medium"',
        'data-draw-width="thick"',
        "btn-draw-undo",
        "btn-draw-visibility",
        "btn-draw-clear-page",
        "btn-draw-clear-confirm",
        "renderPdfPageDrawings",
        "undoLastDrawing",
        "mix-blend-mode: multiply",
        "stroke-linecap",
        "stroke-linejoin",
        "draw-layer",
        "body:not(.draw-mode-active) .pdfViewer .page .draw-layer *",
        "tag-margin-left",
        "tag-margin-right",
        "firstValidRect.x < 0.45",
        "arr[i - 1].topPx + 18",
        "applyExamHighlightIsolation",
        "exam-hl-isolating",
        "exam-hl-isolated",
        "opacity: 0.30",
        "rgba(34, 197, 94, 0.24)",
        "rgba(250, 204, 21, 0.32)",
        "rgba(248, 113, 113, 0.24)",
        "position: sticky",
        "btn-close-lesen",
        "btn-lesen-clear-json",
        "notes-layer",
        "notes-arrows-svg",
        "btn-quick-callout",
        'data-note-tool="callout"',
        'data-note-tool="text"',
        "btn-notes-visibility",
        "data-pop-toggle-word-note",
        "data-pop-word-note-input",
        "data-pop-word-note-save",
        "buildArrowSvgGroupForNote",
        "updatePageNote",
        "lk-green",
        "lk-yellow",
        "lk-red",
        "lk-scan-reason",
        "lk-purple-pill",
        "getLesenTierMeta",
        "🟢 تركة 100%",
        "🟡 تقريب 50%",
        "⚪ فهم سياق",
        "🟡 تقريب 50% + فخ",
        "🟢 النص:",
        "🟡 الإجابة:",
        "💡 السبب:",
        "🟣 القاعدة:",
        "showExamHighlights = false",
        "👁 إظهار الحلول",
        "✗ غلطت فيه",
        "btn-lesen-filter-mistakes",
        "lesen-mistakes/toggle",
    ):
        assert tok in html, f"Missing expected slim-toolbar/highlight token: {tok}"
    assert "lesen-eq-bar" not in html
    assert "trig-pill" not in html
    assert "lesen-details-box" not in html
    assert "الرابط اللغوي" not in html

    # Verify old multi-row draw-mini-bar and duplicate toolbar controls were removed cleanly
    assert "draw-mini-bar" not in html
    assert "btn-pen-palette" not in html
    assert "btn-draw-color-picker" not in html
    header_m = re.search(r'<header id="reader-toolbar".*?</header>', html, re.DOTALL)
    assert header_m is not None
    header_html = header_m.group(0)
    assert header_html.count("🎨 15 لون") == 0
    assert header_html.count('class="unified-color-btn"') == 1
    assert header_html.count(">تحديد<") == 1
    assert "z-index: 100;" in html


def test_reader_notes_crud_validation_and_cascade_delete(client):
    from app.db import get_db

    c, _ = client
    up = c.post(
        "/api/reader/documents",
        data={"title": "Notes Test Buch"},
        files={"file": ("notes_test.pdf", _build_valid_pdf_bytes(num_pages=3), "application/pdf")},
    )
    assert up.status_code == 200
    doc_id = up.json()["id"]

    # 1. Create all 3 note types: callout, text, word_note
    payloads = [
        {
            "page_num": 1,
            "note_type": "callout",
            "anchor_x": 0.42,
            "anchor_y": 0.31,
            "box_x": 0.05,
            "box_y": 0.28,
            "color": "amber",
            "word_text": "",
            "body": "ملحوظة مهمة بالـ سهم هنا",
        },
        {
            "page_num": 1,
            "note_type": "text",
            "anchor_x": 0.72,
            "anchor_y": 0.55,
            "box_x": 0.72,
            "box_y": 0.55,
            "color": "#4ade80",
            "word_text": "",
            "body": "Freie Notiz auf Seite 1",
        },
        {
            "page_num": 2,
            "note_type": "word_note",
            "anchor_x": 0.33,
            "anchor_y": 0.62,
            "box_x": 0.015,
            "box_y": 0.62,
            "color": "purple",
            "word_text": "Verantwortung",
            "body": "معناها هنا المسؤولية الاجتماعية",
        },
    ]
    created_ids = []
    for p in payloads:
        res = c.post(f"/api/reader/documents/{doc_id}/notes", json=p)
        assert res.status_code == 200, res.text
        assert "no-store" in res.headers.get("cache-control", "")
        row = res.json()
        assert row["doc_id"] == doc_id
        assert row["note_type"] == p["note_type"]
        assert row["anchor_x"] == pytest.approx(p["anchor_x"])
        assert row["box_x"] == pytest.approx(p["box_x"])
        assert row["color"] == p["color"].lower()
        assert row["word_text"] == p["word_text"]
        assert row["body"] == p["body"]
        created_ids.append(row["id"])

    # 2. List all & filter by page_num (ordered by id ASC)
    g_all = c.get(f"/api/reader/documents/{doc_id}/notes")
    assert g_all.status_code == 200
    assert "no-store" in g_all.headers.get("cache-control", "")
    assert g_all.json()["total"] == 3
    assert [n["id"] for n in g_all.json()["items"]] == created_ids

    g_p2 = c.get(f"/api/reader/documents/{doc_id}/notes?page_num=2")
    assert g_p2.status_code == 200
    assert g_p2.json()["total"] == 1
    assert g_p2.json()["items"][0]["word_text"] == "Verantwortung"

    # 3. PATCH body, color, and dragged box coordinates
    patched = c.patch(
        f"/api/reader/notes/{created_ids[0]}",
        json={"body": "تعديل الملحوظة", "color": "teal", "box_x": 0.88, "box_y": 0.44},
    )
    assert patched.status_code == 200
    assert "no-store" in patched.headers.get("cache-control", "")
    pdata = patched.json()
    assert pdata["body"] == "تعديل الملحوظة"
    assert pdata["color"] == "teal"
    assert pdata["box_x"] == pytest.approx(0.88)
    assert pdata["box_y"] == pytest.approx(0.44)
    assert pdata["anchor_x"] == pytest.approx(0.42)

    # 4. Validation errors (400 / 422 / 404)
    assert c.post(
        f"/api/reader/documents/{doc_id}/notes",
        json={"page_num": 1, "note_type": "invalid", "anchor_x": 0.2, "anchor_y": 0.2, "box_x": 0.2, "box_y": 0.2, "body": "x"},
    ).status_code == 400
    assert c.post(
        f"/api/reader/documents/{doc_id}/notes",
        json={"page_num": 1, "note_type": "callout", "anchor_x": 1.4, "anchor_y": 0.2, "box_x": 0.2, "box_y": 0.2, "body": "x"},
    ).status_code == 400
    assert c.post(
        f"/api/reader/documents/{doc_id}/notes",
        json={"page_num": 1, "note_type": "callout", "anchor_x": 0.2, "anchor_y": 0.2, "box_x": 0.2, "box_y": 0.2, "color": "badcolor", "body": "x"},
    ).status_code == 400
    assert c.post(
        f"/api/reader/documents/{doc_id}/notes",
        json={"page_num": 1, "note_type": "callout", "anchor_x": 0.2, "anchor_y": 0.2, "box_x": 0.2, "box_y": 0.2, "body": "   "},
    ).status_code == 400
    assert c.patch(f"/api/reader/notes/{created_ids[0]}", json={"body": "  "}).status_code == 400
    assert c.patch(f"/api/reader/notes/{created_ids[0]}", json={"box_x": -0.1}).status_code == 400
    assert c.patch("/api/reader/notes/999999", json={"body": "hi"}).status_code == 404

    # 5. Delete single note & cascade delete remaining notes with document
    del_one = c.delete(f"/api/reader/notes/{created_ids[1]}")
    assert del_one.status_code == 200
    assert "no-store" in del_one.headers.get("cache-control", "")
    assert c.delete(f"/api/reader/notes/{created_ids[1]}").status_code == 404
    assert c.get(f"/api/reader/documents/{doc_id}/notes").json()["total"] == 2

    assert c.delete(f"/api/reader/documents/{doc_id}").status_code == 200
    assert c.get(f"/api/reader/documents/{doc_id}/notes").status_code == 404
    with get_db() as conn:
        assert conn.execute("SELECT COUNT(*) FROM reader_notes WHERE doc_id = ?", (doc_id,)).fetchone()[0] == 0


def test_reader_lesen_mistakes_toggle_list_and_cascade(client):
    from app.db import get_db

    c, _ = client
    up = c.post(
        "/api/reader/documents",
        data={"title": "Mistakes Tracker Buch"},
        files={"file": ("mistakes.pdf", _build_digital_b2_exam_pdf_bytes(), "application/pdf")},
    )
    assert up.status_code == 200
    doc_id = up.json()["id"]

    sample_json = json.dumps({
        "schema_version": "lesen_bridge_v1",
        "modelltest_num": 2,
        "teil_num": 1,
        "teil_strategy": {"summary_ar": "خطة", "guaranteed_methods": ["طريقة"], "medium_methods": [], "common_traps": []},
        "items": [
            {
                "q_num": 1,
                "answer": "b",
                "reliability_tier": "guaranteed",
                "question_key_quote": "wegen der Heizkosten",
                "question_key_page": 1,
                "evidence_quote": "ins geheizte Buero zurueck",
                "evidence_page": 2,
                "trap_quote": "nur eine kurze Phase",
                "trap_page": 2,
                "why_correct_ar": "عشان رجعت المكتب.",
                "distractor_trap_ar": "فترة قصيرة فخ.",
                "reusable_trick_ar": "السبب المادي",
            },
            {
                "q_num": 2,
                "answer": "a",
                "reliability_tier": "medium",
                "question_key_quote": "Homeoffice im Winter",
                "question_key_page": 1,
                "evidence_quote": "zu Hause gefroren",
                "evidence_page": 2,
                "why_correct_ar": "كانت سقعانة في البيت.",
                "distractor_trap_ar": "",
                "reusable_trick_ar": "راقب النتيجة",
            },
        ],
    })
    imp = c.post(
        f"/api/reader/documents/{doc_id}/lesen-import-json",
        json={"teil_num": 1, "page_start": 1, "page_end": 2, "modelltest_num": 2, "raw_json": sample_json},
    )
    assert imp.status_code == 200
    analysis_id = imp.json()["id"]

    # Initially 0 mistakes
    g0 = c.get(f"/api/reader/documents/{doc_id}/lesen-mistakes")
    assert g0.status_code == 200
    assert "no-store" in g0.headers.get("cache-control", "")
    assert g0.json()["total"] == 0

    # Toggle q1 ON, q2 ON
    t1 = c.post(f"/api/reader/documents/{doc_id}/lesen-mistakes/toggle", json={"analysis_id": analysis_id, "q_num": 1})
    assert t1.status_code == 200
    assert "no-store" in t1.headers.get("cache-control", "")
    assert t1.json()["marked"] is True
    assert t1.json()["total_mistakes"] == 1

    t2 = c.post(f"/api/reader/documents/{doc_id}/lesen-mistakes/toggle", json={"analysis_id": analysis_id, "q_num": 2})
    assert t2.status_code == 200
    assert t2.json()["marked"] is True
    assert t2.json()["total_mistakes"] == 2

    g1 = c.get(f"/api/reader/documents/{doc_id}/lesen-mistakes")
    assert g1.status_code == 200
    assert g1.json()["total"] == 2
    assert [(x["q_num"], x["modelltest_num"], x["teil_num"]) for x in g1.json()["items"]] == [(1, 2, 1), (2, 2, 1)]

    # Toggle q1 OFF
    t1_off = c.post(f"/api/reader/documents/{doc_id}/lesen-mistakes/toggle", json={"analysis_id": analysis_id, "q_num": 1})
    assert t1_off.status_code == 200
    assert t1_off.json()["marked"] is False
    assert t1_off.json()["total_mistakes"] == 1

    # Deleting analysis cascade-deletes its mistakes
    assert c.delete(f"/api/reader/lesen-analyses/{analysis_id}").status_code == 200
    assert c.get(f"/api/reader/documents/{doc_id}/lesen-mistakes").json()["total"] == 0

    # Re-import, mark q1, then delete document -> cascade-deletes reader_lesen_mistakes
    imp2 = c.post(
        f"/api/reader/documents/{doc_id}/lesen-import-json",
        json={"teil_num": 1, "page_start": 1, "page_end": 2, "modelltest_num": 2, "raw_json": sample_json},
    )
    assert imp2.status_code == 200
    aid2 = imp2.json()["id"]
    assert c.post(f"/api/reader/documents/{doc_id}/lesen-mistakes/toggle", json={"analysis_id": aid2, "q_num": 1}).json()["marked"] is True
    assert c.delete(f"/api/reader/documents/{doc_id}").status_code == 200
    with get_db() as conn:
        assert conn.execute("SELECT COUNT(*) FROM reader_lesen_mistakes WHERE doc_id = ?", (doc_id,)).fetchone()[0] == 0


def _build_trigger_b2_exam_pdf_bytes() -> bytes:
    import pymupdf

    doc = pymupdf.open()
    try:
        p1 = doc.new_page(width=595, height=842)
        p1.insert_text(
            (50, 70),
            "Lesen Teil 2 Text:\n"
            "Statistisch bewiesen ist die Kombination Freitag und 13 keinesfalls.\n"
            "Merkwuerdigerweise steigt die Zahl der Krankmeldungen.\n",
            fontsize=12,
        )
        p2 = doc.new_page(width=595, height=842)
        p2.insert_text(
            (50, 70),
            "Antworten:\n"
            "c: Doch die Vorurteile gegenueber diesem Datum sitzen tief.\n"
            "d: Deswegen gilt sie als Unglueckszahl.\n"
            "g: Sie sind bis zu fuenfmal hoeher als im Monatsdurchschnitt.\n",
            fontsize=12,
        )
        return doc.tobytes()
    finally:
        doc.close()


def test_reader_lesen_triggers_explicit_fallback_and_refresh(client):
    from app.db import get_db

    c, _ = client
    up = c.post(
        "/api/reader/documents",
        data={"title": "Trigger Exam Buch"},
        files={"file": ("triggers.pdf", _build_trigger_b2_exam_pdf_bytes(), "application/pdf")},
    )
    assert up.status_code == 200
    doc_id = up.json()["id"]

    # 1. Explicit *_triggers fields in lesen_bridge_v1 JSON
    explicit_json = json.dumps({
        "schema_version": "lesen_bridge_v1",
        "teil_num": 2,
        "teil_strategy": {"summary_ar": "خطة", "guaranteed_methods": ["ركز"], "medium_methods": [], "common_traps": []},
        "items": [
            {
                "q_num": 10,
                "answer": "c",
                "reliability_tier": "guaranteed",
                "question_key_quote": "Doch die Vorurteile gegenueber diesem Datum sitzen tief.",
                "question_key_page": 2,
                "question_triggers": ["Doch", "diesem Datum"],
                "evidence_quote": "Statistisch bewiesen ist die Kombination Freitag und 13 keinesfalls.",
                "evidence_page": 1,
                "evidence_triggers": ["keinesfalls"],
                "trap_quote": "Deswegen gilt sie als Unglueckszahl.",
                "trap_page": 2,
                "trap_triggers": ["Deswegen"],
                "why_correct_ar": "نفي قبل الفراغ وبعده Doch.",
                "distractor_trap_ar": "فخ Deswegen.",
                "reusable_trick_ar": "عكس النفي",
            }
        ],
    })
    imp1 = c.post(
        f"/api/reader/documents/{doc_id}/lesen-import-json",
        json={"teil_num": 2, "page_start": 1, "page_end": 2, "raw_json": explicit_json},
    )
    assert imp1.status_code == 200
    d1 = imp1.json()
    hls1 = d1["highlights"]
    ev_sent = next(h for h in hls1 if h["q_num"] == 10 and h["role"] == "evidence")
    ev_trig = next(h for h in hls1 if h["q_num"] == 10 and h["role"] == "evidence_trigger")
    qk_trigs = [h for h in hls1 if h["q_num"] == 10 and h["role"] == "question_trigger"]
    tr_trig = next(h for h in hls1 if h["q_num"] == 10 and h["role"] == "trap_trigger")
    assert ev_trig["matched"] is True and ev_trig["color"] == "green" and ev_trig["quote"] == "keinesfalls"
    assert ev_trig["rects"][0]["w"] < ev_sent["rects"][0]["w"]
    assert {h["quote"] for h in qk_trigs} == {"Doch", "diesem Datum"}
    assert all(h["color"] == "yellow" for h in qk_trigs)
    assert tr_trig["matched"] is True and tr_trig["color"] == "red" and tr_trig["quote"] == "Deswegen"

    # 2. Fallback extraction for older JSON without *_triggers + auto-refresh endpoint
    legacy_analysis = {
        "schema_version": "lesen_bridge_v1",
        "teil_strategy": {"summary_ar": "خطة", "guaranteed_methods": [], "medium_methods": [], "common_traps": []},
        "items": [
            {
                "q_num": 10,
                "answer": "c",
                "reliability_tier": "guaranteed",
                "question_key_quote": "Doch die Vorurteile gegenueber diesem Datum sitzen tief.",
                "question_key_page": 2,
                "evidence_quote": "Statistisch bewiesen ist die Kombination Freitag und 13 keinesfalls.",
                "evidence_page": 1,
                "trap_quote": "Deswegen gilt sie als Unglueckszahl.",
                "trap_page": 2,
                "paraphrase_bridge": {
                    "question_de": "Doch ... diesem Datum",
                    "text_de": "keinesfalls ... Freitag und 13",
                    "relation_ar": "عكس النفي",
                },
                "why_correct_ar": "نفي قاطع (keinesfalls) ثم عكس (Doch).",
                "distractor_trap_ar": "فخ d (Deswegen): نتيجة خاطئة.",
                "reusable_trick_ar": "راقب النفي",
            },
            {
                "q_num": 11,
                "answer": "g",
                "reliability_tier": "guaranteed",
                "question_key_quote": "Sie sind bis zu fuenfmal hoeher als im Monatsdurchschnitt.",
                "question_key_page": 2,
                "evidence_quote": "Merkwuerdigerweise steigt die Zahl der Krankmeldungen.",
                "evidence_page": 1,
                "trap_quote": "",
                "trap_page": 1,
                "paraphrase_bridge": {
                    "question_de": "Sie sind ... fuenfmal hoeher",
                    "text_de": "steigt die Zahl der Krankmeldungen",
                    "relation_ar": "الجمع Sie sind يعود على Krankmeldungen.",
                },
                "why_correct_ar": "الضمير (Sie sind) يعود على (Krankmeldungen).",
                "distractor_trap_ar": "",
                "reusable_trick_ar": "طابق الجمع",
            },
        ],
    }
    # Simulate an existing DB row created prior to trigger-word upgrade
    with get_db() as conn:
        conn.execute(
            "UPDATE reader_lesen_analyses SET analysis_json = ?, highlights_json = ? WHERE id = ?",
            (json.dumps(legacy_analysis, ensure_ascii=False), "[]", d1["id"]),
        )

    ref_res = c.post(f"/api/reader/lesen-analyses/{d1['id']}/refresh-triggers")
    assert ref_res.status_code == 200
    assert "no-store" in ref_res.headers.get("cache-control", "")
    ref = ref_res.json()
    q10_item = next(x for x in ref["analysis"]["items"] if x["q_num"] == 10)
    q11_item = next(x for x in ref["analysis"]["items"] if x["q_num"] == 11)
    assert "keinesfalls" in q10_item["evidence_triggers"]
    assert "Doch" in q10_item["question_triggers"]
    assert "diesem Datum" in q10_item["question_triggers"]
    assert "Deswegen" in q10_item["trap_triggers"]
    assert "Krankmeldungen" in q11_item["evidence_triggers"]
    assert "Sie sind" in q11_item["question_triggers"]
    assert any(h["q_num"] == 11 and h["role"] == "evidence_trigger" and h["quote"] == "Krankmeldungen" and h["matched"] for h in ref["highlights"])
    assert any(h["q_num"] == 11 and h["role"] == "question_trigger" and h["quote"] == "Sie sind" and h["matched"] for h in ref["highlights"])
    assert c.post("/api/reader/lesen-analyses/999999/refresh-triggers").status_code == 404


def test_reader_lesen_drawings_crud_validation_and_cascade(client):
    from app.db import get_db

    c, _ = client
    up = c.post(
        "/api/reader/documents",
        data={"title": "Lesen Draw Buch"},
        files={"file": ("ldraw.pdf", _build_trigger_b2_exam_pdf_bytes(), "application/pdf")},
    )
    assert up.status_code == 200
    doc_id = up.json()["id"]

    imp = c.post(
        f"/api/reader/documents/{doc_id}/lesen-import-json",
        json={
            "teil_num": 2,
            "page_start": 1,
            "page_end": 2,
            "raw_json": json.dumps({
                "schema_version": "lesen_bridge_v1",
                "teil_num": 2,
                "items": [{
                    "q_num": 10,
                    "answer": "c",
                    "reliability_tier": "guaranteed",
                    "question_key_quote": "Doch die Vorurteile gegenueber diesem Datum sitzen tief.",
                    "question_key_page": 2,
                    "evidence_quote": "Statistisch bewiesen ist die Kombination Freitag und 13 keinesfalls.",
                    "evidence_page": 1,
                    "why_correct_ar": "نفي قبل الفراغ.",
                }],
            }),
        },
    )
    assert imp.status_code == 200
    analysis_id = imp.json()["id"]

    # Create strokes anchored per section_key (strategy, q_10, q_10_details)
    specs = [
        {"section_key": "strategy", "tool": "pen", "color": "indigo", "stroke_width": 0.009, "opacity": 1.0, "points": [[0.1, 0.2], [0.5, 0.3]]},
        {"section_key": "q_10", "tool": "highlighter", "color": "lime", "stroke_width": 0.045, "opacity": 0.38, "points": [[0.2, 0.4], [0.6, 0.4]]},
        {"section_key": "q_10", "tool": "ellipse", "color": "#ef4444", "stroke_width": 0.009, "opacity": 1.0, "points": [[0.15, 0.2], [0.35, 0.35]]},
        {"section_key": "q_10_details", "tool": "line", "color": "teal", "stroke_width": 0.008, "opacity": 1.0, "points": [[0.1, 0.8], [0.9, 0.8]]},
    ]
    created_ids = []
    for sp in specs:
        res = c.post(f"/api/reader/lesen-analyses/{analysis_id}/drawings", json=sp)
        assert res.status_code == 200, res.text
        assert "no-store" in res.headers.get("cache-control", "")
        b = res.json()
        assert b["analysis_id"] == analysis_id
        assert b["doc_id"] == doc_id
        assert b["section_key"] == sp["section_key"]
        created_ids.append(b["id"])

    # List all and filter by section_key
    g_all = c.get(f"/api/reader/lesen-analyses/{analysis_id}/drawings")
    assert g_all.status_code == 200
    assert "no-store" in g_all.headers.get("cache-control", "")
    assert g_all.json()["total"] == 4

    g_q10 = c.get(f"/api/reader/lesen-analyses/{analysis_id}/drawings?section_key=q_10")
    assert g_q10.status_code == 200
    assert g_q10.json()["total"] == 2

    # Validation errors
    assert c.post(f"/api/reader/lesen-analyses/{analysis_id}/drawings", json={"section_key": "bad key!", "tool": "pen", "color": "red", "points": [[0.1, 0.1]]}).status_code == 400
    assert c.post(f"/api/reader/lesen-analyses/{analysis_id}/drawings", json={"section_key": "q_10", "tool": "pen", "color": "red", "points": [[1.4, 0.1]]}).status_code == 400
    assert c.post("/api/reader/lesen-analyses/999999/drawings", json=specs[0]).status_code == 404
    assert c.get("/api/reader/lesen-analyses/999999/drawings").status_code == 404

    # Single delete & section clear
    d_one = c.delete(f"/api/reader/lesen-drawings/{created_ids[0]}")
    assert d_one.status_code == 200
    assert "no-store" in d_one.headers.get("cache-control", "")
    assert c.delete(f"/api/reader/lesen-drawings/{created_ids[0]}").status_code == 404

    clr_q10 = c.delete(f"/api/reader/lesen-analyses/{analysis_id}/drawings?section_key=q_10")
    assert clr_q10.status_code == 200
    assert clr_q10.json()["deleted"] == 2
    assert c.get(f"/api/reader/lesen-analyses/{analysis_id}/drawings").json()["total"] == 1

    # Cascade delete on analysis delete
    assert c.delete(f"/api/reader/lesen-analyses/{analysis_id}").status_code == 200
    with get_db() as conn:
        assert conn.execute("SELECT COUNT(*) FROM reader_lesen_drawings WHERE analysis_id = ?", (analysis_id,)).fetchone()[0] == 0

    # Cascade delete on document delete
    imp2 = c.post(
        f"/api/reader/documents/{doc_id}/lesen-import-json",
        json={
            "teil_num": 2,
            "page_start": 1,
            "page_end": 2,
            "raw_json": json.dumps({
                "schema_version": "lesen_bridge_v1",
                "teil_num": 2,
                "items": [{"q_num": 10, "answer": "c", "why_correct_ar": "سبب"}],
            }),
        },
    )
    aid2 = imp2.json()["id"]
    assert c.post(f"/api/reader/lesen-analyses/{aid2}/drawings", json=specs[0]).status_code == 200
    assert c.delete(f"/api/reader/documents/{doc_id}").status_code == 200
    with get_db() as conn:
        assert conn.execute("SELECT COUNT(*) FROM reader_lesen_drawings WHERE doc_id = ?", (doc_id,)).fetchone()[0] == 0


def test_reader_lesen_honest_tiers_comprehension_and_stopword_filtering(client):
    from app.db import get_db

    c, _ = client
    up = c.post(
        "/api/reader/documents",
        data={"title": "Honest Tiers Exam Buch"},
        files={"file": ("honest.pdf", _build_trigger_b2_exam_pdf_bytes(), "application/pdf")},
    )
    assert up.status_code == 200
    doc_id = up.json()["id"]

    # 1. Explicit comprehension with [] triggers emits ZERO trigger circles while preserving soft sentence highlights
    #    + explicit trick_100 strips every German stopword/filler word (schon, Zahl, in, an, der, die, das, etc.)
    #    + hint_50 tier accepted cleanly
    payload_json = json.dumps({
        "schema_version": "lesen_bridge_v1",
        "teil_num": 2,
        "items": [
            {
                "q_num": 10,
                "answer": "c",
                "reliability_tier": "trick_100",
                "question_key_quote": "Doch die Vorurteile gegenueber diesem Datum sitzen tief.",
                "question_key_page": 2,
                "question_triggers": ["der", "die", "das", "ein", "eine", "einem", "einen", "ist", "sind", "Doch"],
                "evidence_quote": "Statistisch bewiesen ist die Kombination Freitag und 13 keinesfalls.",
                "evidence_page": 1,
                "evidence_triggers": [
                    "schon", "auch", "und", "in", "an", "zu", "für", "mit", "von",
                    "auf", "im", "am", "als", "bei", "aus", "nach", "vor", "über", "unter",
                    "Zahl", "keinesfalls",
                ],
                "trap_quote": "",
                "trap_triggers": [],
                "why_correct_ar": "وجود keinesfalls مع Doch يحسم التناقض فوراً.",
                "distractor_trap_ar": "",
                "reusable_trick_ar": "النفي القاطع يتبعه تناقض بـ Doch.",
            },
            {
                "q_num": 11,
                "answer": "g",
                "reliability_tier": "comprehension",
                "question_key_quote": "Sie sind bis zu fuenfmal hoeher als im Monatsdurchschnitt.",
                "question_key_page": 2,
                "question_triggers": [],
                "evidence_quote": "Merkwuerdigerweise steigt die Zahl der Krankmeldungen.",
                "evidence_page": 1,
                "evidence_triggers": [],
                "trap_quote": "",
                "trap_triggers": [],
                "why_correct_ar": "معنى الفقرة يتكلم عن زيادة الإجازات المرضية خمس مرات.",
                "distractor_trap_ar": "",
                "reusable_trick_ar": "",
            },
            {
                "q_num": 12,
                "answer": "d",
                "reliability_tier": "hint_50",
                "question_key_quote": "Deswegen gilt sie als Unglueckszahl.",
                "question_key_page": 2,
                "question_triggers": ["Deswegen"],
                "evidence_quote": "Statistisch bewiesen ist die Kombination Freitag und 13 keinesfalls.",
                "evidence_page": 1,
                "evidence_triggers": ["Statistisch"],
                "why_correct_ar": "كلمة Deswegen تشير للنتيجة لكن يلزم تأكيد المعنى.",
            },
        ],
    })
    imp = c.post(
        f"/api/reader/documents/{doc_id}/lesen-import-json",
        json={"teil_num": 2, "page_start": 1, "page_end": 2, "raw_json": payload_json},
    )
    assert imp.status_code == 200
    d = imp.json()
    q10 = next(x for x in d["analysis"]["items"] if x["q_num"] == 10)
    q11 = next(x for x in d["analysis"]["items"] if x["q_num"] == 11)
    q12 = next(x for x in d["analysis"]["items"] if x["q_num"] == 12)
    assert q10["reliability_tier"] == "trick_100"
    assert q10["evidence_triggers"] == ["keinesfalls"]
    assert q10["question_triggers"] == ["Doch"]
    assert q11["reliability_tier"] == "comprehension"
    assert q11["evidence_triggers"] == []
    assert q11["question_triggers"] == []
    assert q12["reliability_tier"] == "hint_50"

    # Soft sentence highlights exist for Q11 comprehension, ZERO trigger highlights exist for Q11!
    q11_hls = [h for h in d["highlights"] if h["q_num"] == 11]
    assert any(h["role"] == "evidence" and h["matched"] for h in q11_hls)
    assert any(h["role"] == "question_key" and h["matched"] for h in q11_hls)
    assert not any(h["role"].endswith("_trigger") for h in q11_hls)

    # 2. Comprehension item WITHOUT *_triggers keys + legacy item with "schon" and "Zahl"
    legacy_mix = {
        "schema_version": "lesen_bridge_v1",
        "items": [
            {
                "q_num": 10,
                "answer": "c",
                "reliability_tier": "comprehension",
                "question_key_quote": "Doch die Vorurteile gegenueber diesem Datum sitzen tief.",
                "question_key_page": 2,
                "evidence_quote": "Statistisch bewiesen ist die Kombination Freitag und 13 keinesfalls.",
                "evidence_page": 1,
                "why_correct_ar": "فهم سياق عام.",
            },
            {
                "q_num": 11,
                "answer": "g",
                "reliability_tier": "medium",
                "question_key_quote": "Sie sind bis zu fuenfmal hoeher als im Monatsdurchschnitt.",
                "question_key_page": 2,
                "evidence_quote": "Merkwuerdigerweise steigt die Zahl der Krankmeldungen.",
                "evidence_page": 1,
                "why_correct_ar": "كلمة (Zahl) أو (schon) لا يجوز تلوينها أبداً، المهم (Krankmeldungen).",
            },
        ],
    }
    with get_db() as conn:
        conn.execute(
            "UPDATE reader_lesen_analyses SET analysis_json = ?, highlights_json = ? WHERE id = ?",
            (json.dumps(legacy_mix, ensure_ascii=False), "[]", d["id"]),
        )
    ref_res = c.post(f"/api/reader/lesen-analyses/{d['id']}/refresh-triggers")
    assert ref_res.status_code == 200
    ref = ref_res.json()
    ref_q10 = next(x for x in ref["analysis"]["items"] if x["q_num"] == 10)
    ref_q11 = next(x for x in ref["analysis"]["items"] if x["q_num"] == 11)
    assert ref_q10["evidence_triggers"] == []
    assert ref_q10["question_triggers"] == []
    assert not any(h["q_num"] == 10 and h["role"].endswith("_trigger") for h in ref["highlights"])
    assert "Zahl" not in ref_q11["evidence_triggers"]
    assert "schon" not in ref_q11["evidence_triggers"]
    assert "Krankmeldungen" in ref_q11["evidence_triggers"]


def test_reader_lesen_drawer_upgrades_ui_and_js_syntax(client):
    c, _ = client
    res = c.get("/reader/")
    assert res.status_code == 200
    html = res.text

    scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, re.DOTALL)
    assert len(scripts) >= 1
    for i, s in enumerate(scripts):
        proc = subprocess.run(["node", "--check", "-"], input=s, text=True, capture_output=True)
        assert proc.returncode == 0, f"reader.html script #{i} syntax error:\n{proc.stderr}"

    for tok in (
        "exam-hl-evidence-trigger",
        "exam-hl-question-trigger",
        "exam-hl-trap-trigger",
        "inline-trig-green",
        "inline-trig-yellow",
        "inline-trig-red",
        "lk-jump-label",
        "trig-jump-btn",
        "lk-scan-reason",
        "getLesenTierMeta",
        "LESEN_TIER_META",
        "lesen-tier-trick_100",
        "lesen-tier-hint_50",
        "lesen-tier-comprehension",
        "lesen-tier-trap_warning",
        "🟢 تركة 100%",
        "🟡 تقريب 50%",
        "⚪ فهم سياق",
        "🟡 تقريب 50% + فخ",
        "🟢 النص:",
        "🟡 الإجابة:",
        "💡 السبب:",
        "🔴 الفخ:",
        "🟣 القاعدة:",
        "isMeaningfulLesenTrigger",
        "LESEN_TRIGGER_STOPWORDS",
        "خطة وتركات هذا الجزء",
        "maybeRefreshLesenTriggers",
        "/refresh-triggers",
        "btn-lesen-draw-toggle",
        "lesen-draw-bar",
        "lesen-draw-toolbar",
        "lesen-drawable",
        "lesen-draw-svg",
        "data-lesen-draw-tool",
        "undoLastLesenDrawing",
        "clearLesenAnalysisDrawings",
        "extractLesenContextSentence",
        "computeLesenDrawHighlightRects",
        "GERMAN_LETTER_RE",
        "sourceType === 'lesen_drawer'",
    ):
        assert tok in html, f"Missing expected Lesen upgrade token: {tok}"
    for removed in (
        "draw-mini-bar",
        "lesen-eq-bar",
        "trig-pill",
        "الرابط اللغوي",
        "lesen-details-box",
    ):
        assert removed not in html, f"Removed Lesen clutter token still present: {removed}"

    # Execute actual card-rendering & tier-mapping JS functions in Node (zero browser needed)
    main_script = scripts[-1]
    fn_start = main_script.index("const LESEN_TIER_META =")
    fn_end = main_script.index("function renderLesenCards()")
    extracted_js = main_script[fn_start:fn_end]
    node_harness = f"""
const GERMAN_LETTER_RE = /[A-Za-zÄÖÜäöüß]/;
const currentPage = 1;
function escHtml(s) {{
  return String(s == null ? '' : s)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}}
function isQuestionMistakeMarked() {{ return false; }}
function renderPdfExamHighlights() {{}}
function syncExamHighlightsVisibilityUI() {{}}
function showToast() {{}}
function renderLesenSavedChips() {{}}
function syncLesenFilterUI() {{}}
function syncLesenDrawToolbarUI() {{}}
function loadLesenDrawingsForAnalysis() {{}}
function maybeRefreshLesenTriggers() {{}}
const refreshedTriggerAnalysisIds = new Set();
let currentDoc = null;
let pageSlotsMap = new Map();
let showExamHighlights = false;
let activeLesenAnalysis = null;
let lesenAnalysesList = [];
{extracted_js}
const tiers = ['trick_100', 'guaranteed', 'hint_50', 'medium', 'comprehension', 'trap_warning'].map((t) => getLesenTierMeta(t).label);
const compHtml = buildSingleLesenQuestionCardHtml({{
  q_num: 14,
  answer: 'f',
  reliability_tier: 'comprehension',
  evidence_quote: 'Viele Pendler nehmen schon das Rad.',
  evidence_triggers: [],
  question_key_quote: 'Fahrrad fahren im Alltag',
  question_key_page: 1,
  question_triggers: [],
  why_correct_ar: 'الفقرة تتكلم عن ركوب الدراجة يومياً.',
  distractor_trap_ar: '',
  reusable_trick_ar: 'قاعدة مزيفة لا يجب أن تظهر',
}}, {{ id: 7, page_start: 1, page_end: 2 }}, new Map(), false);
const trickHtml = buildSingleLesenQuestionCardHtml({{
  q_num: 10,
  answer: 'c',
  reliability_tier: 'trick_100',
  evidence_quote: 'Statistisch ist die Zahl keinesfalls bewiesen.',
  evidence_triggers: ['schon', 'Zahl', 'keinesfalls'],
  question_key_quote: 'Doch die Vorurteile sitzen tief.',
  question_triggers: ['Doch'],
  why_correct_ar: 'نفي قاطع يتبعه Doch.',
  distractor_trap_ar: 'فخ الكلمة المتكررة',
  reusable_trick_ar: 'نفي + Doch = عكس مؤكد',
}}, {{ id: 7, page_start: 1, page_end: 2 }}, new Map(), false);
console.log(JSON.stringify({{ tiers, compHtml, trickHtml }}));
"""
    js_run = subprocess.run(["node", "-e", node_harness], text=True, capture_output=True)
    assert js_run.returncode == 0, f"Node harness error:\n{js_run.stderr}"
    parsed_js = json.loads(js_run.stdout)
    assert parsed_js["tiers"] == [
        "🟢 تركة 100%",
        "🟢 تركة 100%",
        "🟡 تقريب 50%",
        "🟡 تقريب 50%",
        "⚪ فهم سياق",
        "🟡 تقريب 50% + فخ",
    ]
    comp_html = parsed_js["compHtml"]
    assert "⚪ فهم سياق" in comp_html
    assert "🟢 النص:" in comp_html
    assert "🟡 الإجابة:" in comp_html
    assert "💡 السبب:" in comp_html
    assert "🟣 القاعدة:" not in comp_html
    assert "قاعدة مزيفة" not in comp_html
    assert "inline-trig-" not in comp_html
    assert "🔴 الفخ:" not in comp_html

    trick_html = parsed_js["trickHtml"]
    assert "🟢 تركة 100%" in trick_html
    assert "🟣 القاعدة:" in trick_html
    assert "🔴 الفخ:" in trick_html
    assert '<span class="inline-trig-green">keinesfalls</span>' in trick_html
    assert "inline-trig-green\">Zahl" not in trick_html
    assert '<span class="inline-trig-yellow">Doch</span>' in trick_html
    assert "lesen-eq-bar" not in trick_html
    assert "الرابط اللغوي" not in trick_html


def test_reader_lesen_grounded_ai_qa_uses_groq_and_page_text_zero_gemini(client, monkeypatch):
    import httpx
    from app import config as app_config
    from app.services import reader_lesen

    c, _ = client
    up = c.post(
        "/api/reader/documents",
        data={"title": "Grounded QA Buch"},
        files={"file": ("qa.pdf", _build_trigger_b2_exam_pdf_bytes(), "application/pdf")},
    )
    assert up.status_code == 200
    doc_id = up.json()["id"]

    imp = c.post(
        f"/api/reader/documents/{doc_id}/lesen-import-json",
        json={
            "teil_num": 2,
            "page_start": 1,
            "page_end": 2,
            "modelltest_num": 1,
            "raw_json": json.dumps({
                "schema_version": "lesen_bridge_v1",
                "teil_num": 2,
                "items": [{
                    "q_num": 10,
                    "answer": "c",
                    "reliability_tier": "trick_100",
                    "question_key_quote": "Doch die Vorurteile gegenueber diesem Datum sitzen tief.",
                    "question_key_page": 2,
                    "evidence_quote": "Statistisch bewiesen ist die Kombination Freitag und 13 keinesfalls.",
                    "evidence_page": 1,
                    "trap_quote": "Deswegen gilt sie als Unglueckszahl.",
                    "trap_page": 2,
                    "why_correct_ar": "وجود keinesfalls ينفي الإحصاء ثم Doch يثبت استمرار التحيز.",
                    "distractor_trap_ar": "كلمة Deswegen تخص النتيجة وليس التضاد.",
                    "reusable_trick_ar": "النفي القاطع + Doch = تضاد مباشر.",
                }],
            }),
        },
    )
    assert imp.status_code == 200
    aid = imp.json()["id"]

    monkeypatch.setattr(app_config, "GEMINI_API_KEY", "", raising=False)
    monkeypatch.setattr(app_config, "GEMINI_API_KEYS", [], raising=False)
    monkeypatch.setattr(reader_lesen, "_resolve_groq_api_key", lambda: "gsk-test-key")

    captured = []
    real_async_client = httpx.AsyncClient

    # 1. Primary active Groq model (qwen/qwen3.8-27b) + automatic fallback on 404 model_not_found
    def mock_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append((str(request.url), dict(request.headers), body))
        return httpx.Response(
            200,
            json={
                "choices": [{
                    "message": {
                        "content": "كلمة Deswegen هنا تربط نتيجة غير صحيحة، لأن النص ينفي وجود دليل إحصائي ثم يعارضه بـ Doch.\nمثال صح: Es regnet, deswegen bleibe ich zu Hause (يمطر، ولذلك أبقى).\nمثال مختلف: Es regnet, doch ich gehe raus (يمطر، لكنني أخرج)."
                    }
                }]
            },
        )

    transport = httpx.MockTransport(mock_handler)

    def patched_async_client(*args, **kwargs):
        kwargs["transport"] = transport
        return real_async_client(*args, **kwargs)

    monkeypatch.setattr(reader_lesen.httpx, "AsyncClient", patched_async_client)

    long_history = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"رسالة رقم {i}"}
        for i in range(10)
    ]
    res = c.post(
        f"/api/reader/lesen-analyses/{aid}/ask",
        json={
            "q_num": 10,
            "question": "ليه الفخ غلط هنا وليه Deswegen ما تنفعش؟",
            "history": long_history,
        },
    )
    assert res.status_code == 200, res.text
    assert "no-store" in res.headers.get("cache-control", "")
    data = res.json()
    assert data["provider"] == "groq"
    assert data["model"] == reader_lesen.GROQ_LESEN_MODELS[0]
    assert data["q_num"] == 10
    assert "Deswegen" in data["answer_ar"]

    assert len(captured) == 1
    req_url, req_headers, req_body = captured[0]
    assert req_url == "https://api.groq.com/openai/v1/chat/completions"
    assert "generativelanguage.googleapis.com" not in req_url
    assert req_headers.get("authorization") == "Bearer gsk-test-key"
    assert req_body["model"] == reader_lesen.GROQ_LESEN_MODELS[0]
    assert req_body["temperature"] <= 0.3

    msgs = req_body["messages"]
    assert msgs[0]["role"] == "system"
    sys_txt = msgs[0]["content"]
    assert "س10 -> c" in sys_txt
    assert "Statistisch bewiesen ist die Kombination Freitag und 13 keinesfalls." in sys_txt
    assert "Doch die Vorurteile gegenueber diesem Datum sitzen tief." in sys_txt
    assert "Deswegen gilt sie als Unglueckszahl." in sys_txt
    # system (1) + capped last 6 history items + current user question (1) == 8
    assert len(msgs) == 8
    assert msgs[1]["content"] == "رسالة رقم 4"
    assert msgs[-2]["content"] == "رسالة رقم 9"
    assert msgs[-1] == {"role": "user", "content": "ليه الفخ غلط هنا وليه Deswegen ما تنفعش؟"}

    # Fallback when first Groq model returns 404 model_not_found
    fallback_models_tried = []

    def fallback_404_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        fallback_models_tried.append(body["model"])
        if len(fallback_models_tried) == 1:
            return httpx.Response(
                404,
                json={"error": {"message": "model_not_found", "code": "model_not_found"}},
            )
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "شرح سليم بعد التبديل لموديل Groq البديل."}}]},
        )

    fb_transport = httpx.MockTransport(fallback_404_handler)
    monkeypatch.setattr(
        reader_lesen.httpx,
        "AsyncClient",
        lambda *a, **kw: real_async_client(*a, **{**kw, "transport": fb_transport}),
    )
    fb_res = c.post(f"/api/reader/lesen-analyses/{aid}/ask", json={"q_num": 10, "question": "اشرح س10"})
    assert fb_res.status_code == 200, fb_res.text
    assert len(fallback_models_tried) == 2
    assert fb_res.json()["model"] == fallback_models_tried[1]
    assert "شرح سليم" in fb_res.json()["answer_ar"]

    # All models returning 404 -> clean 502 with HTTP 404 in detail
    all_404_transport = httpx.MockTransport(
        lambda req: httpx.Response(404, json={"error": {"message": "No access", "code": "model_not_found"}})
    )
    monkeypatch.setattr(
        reader_lesen.httpx,
        "AsyncClient",
        lambda *a, **kw: real_async_client(*a, **{**kw, "transport": all_404_transport}),
    )
    all404_res = c.post(f"/api/reader/lesen-analyses/{aid}/ask", json={"q_num": 10, "question": "سؤال"})
    assert all404_res.status_code == 502
    assert "404" in all404_res.json()["detail"]

    # Validation & missing errors
    assert c.post(f"/api/reader/lesen-analyses/{aid}/ask", json={"q_num": 10, "question": "   "}).status_code == 400
    assert c.post(f"/api/reader/lesen-analyses/{aid}/ask", json={"q_num": 99, "question": "ليه؟"}).status_code == 404
    assert c.post("/api/reader/lesen-analyses/999999/ask", json={"q_num": 10, "question": "ليه؟"}).status_code == 404

    # 401 auth error -> immediate 502 without masking
    auth_transport = httpx.MockTransport(lambda req: httpx.Response(401, json={"error": {"message": "Invalid API Key"}}))
    monkeypatch.setattr(
        reader_lesen.httpx,
        "AsyncClient",
        lambda *a, **kw: real_async_client(*a, **{**kw, "transport": auth_transport}),
    )
    auth_res = c.post(f"/api/reader/lesen-analyses/{aid}/ask", json={"q_num": 10, "question": "سؤال"})
    assert auth_res.status_code == 502
    assert "401" in auth_res.json()["detail"]

    # 429 rate-limit handling
    def rate_limit_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"message": "Rate limit"}})

    rl_transport = httpx.MockTransport(rate_limit_handler)
    monkeypatch.setattr(
        reader_lesen.httpx,
        "AsyncClient",
        lambda *a, **kw: real_async_client(*a, **{**kw, "transport": rl_transport}),
    )
    rl_res = c.post(f"/api/reader/lesen-analyses/{aid}/ask", json={"q_num": 10, "question": "سؤال"})
    assert rl_res.status_code == 429
    assert "429" in rl_res.json()["detail"]

    # Missing Groq key -> clean 503 Arabic error
    monkeypatch.setattr(reader_lesen, "_resolve_groq_api_key", lambda: "")
    nokey_res = c.post(f"/api/reader/lesen-analyses/{aid}/ask", json={"q_num": 10, "question": "سؤال"})
    assert nokey_res.status_code == 503
    assert "GROQ_API_KEY" in nokey_res.json()["detail"]


def test_resolve_groq_api_key_independent_of_cwd_and_no_duplicate_reader_routes(tmp_path, monkeypatch):
    from app import config as app_config
    from app.routers.reader import router as reader_router
    from app.services import fast_media

    # 1. Explicit absolute .env path resolution even when cwd is an unrelated temp folder
    fake_base = tmp_path / "sprechen1"
    fake_base.mkdir(parents=True, exist_ok=True)
    (fake_base / ".env").write_text("GROQ_API_KEY=gsk-from-explicit-abs-env\n", encoding="utf-8")
    unrelated_cwd = tmp_path / "windows_system32_like"
    unrelated_cwd.mkdir(parents=True, exist_ok=True)

    monkeypatch.chdir(unrelated_cwd)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(app_config, "GROQ_API_KEY", "", raising=False)
    monkeypatch.setattr(fast_media, "BASE_DIR", fake_base, raising=False)
    assert fast_media._resolve_groq_api_key() == "gsk-from-explicit-abs-env"

    # 2. Reader router has zero accidental duplicate (method, path) registrations
    seen = set()
    dups = []
    for route in reader_router.routes:
        path = getattr(route, "path", "")
        for method in (getattr(route, "methods", None) or ()):
            key = (method, path)
            if key in seen:
                dups.append(key)
            seen.add(key)
    assert dups == [], f"Duplicate reader routes detected: {dups}"


def test_reader_lesen_card_notes_crud_and_cascade_delete(client):
    from app.db import get_db

    c, _ = client
    up = c.post(
        "/api/reader/documents",
        data={"title": "Card Notes Buch"},
        files={"file": ("cnotes.pdf", _build_trigger_b2_exam_pdf_bytes(), "application/pdf")},
    )
    assert up.status_code == 200
    doc_id = up.json()["id"]

    imp = c.post(
        f"/api/reader/documents/{doc_id}/lesen-import-json",
        json={
            "teil_num": 2,
            "page_start": 1,
            "page_end": 2,
            "raw_json": json.dumps({
                "schema_version": "lesen_bridge_v1",
                "teil_num": 2,
                "items": [
                    {"q_num": 10, "answer": "c", "why_correct_ar": "سبب ١٠"},
                    {"q_num": 11, "answer": "g", "why_correct_ar": "سبب ١١"},
                ],
            }),
        },
    )
    assert imp.status_code == 200
    aid = imp.json()["id"]

    g0 = c.get(f"/api/reader/lesen-analyses/{aid}/card-notes")
    assert g0.status_code == 200
    assert "no-store" in g0.headers.get("cache-control", "")
    assert g0.json()["items"] == []

    p1 = c.post(
        f"/api/reader/lesen-analyses/{aid}/card-notes",
        json={"q_num": 10, "question_text": "ليه الفخ غلط؟", "answer_text": "لأن doch للتضاد."},
    )
    assert p1.status_code == 200, p1.text
    assert "no-store" in p1.headers.get("cache-control", "")
    n1 = p1.json()
    assert n1["doc_id"] == doc_id
    assert n1["analysis_id"] == aid
    assert n1["q_num"] == 10
    assert n1["question_text"] == "ليه الفخ غلط؟"
    assert n1["answer_text"] == "لأن doch للتضاد."

    p2 = c.post(
        f"/api/reader/lesen-analyses/{aid}/card-notes",
        json={"q_num": 11, "answer_text": "ملحوظة سؤال ١١"},
    )
    assert p2.status_code == 200
    n2 = p2.json()

    g1 = c.get(f"/api/reader/lesen-analyses/{aid}/card-notes")
    assert g1.status_code == 200
    assert [x["id"] for x in g1.json()["items"]] == [n1["id"], n2["id"]]

    # Edit note
    patch_res = c.patch(
        f"/api/reader/lesen-card-notes/{n1['id']}",
        json={"answer_text": "تعديل: doch للتضاد، و deswegen للنتيجة."},
    )
    assert patch_res.status_code == 200
    assert "no-store" in patch_res.headers.get("cache-control", "")
    assert patch_res.json()["answer_text"] == "تعديل: doch للتضاد، و deswegen للنتيجة."

    # Validation / 404 checks
    assert c.post(f"/api/reader/lesen-analyses/{aid}/card-notes", json={"q_num": 10, "answer_text": "   "}).status_code == 400
    assert c.patch(f"/api/reader/lesen-card-notes/{n1['id']}", json={"answer_text": "   "}).status_code == 400
    assert c.patch("/api/reader/lesen-card-notes/999999", json={"answer_text": "abc"}).status_code == 404
    assert c.get("/api/reader/lesen-analyses/999999/card-notes").status_code == 404

    # Single delete
    del1 = c.delete(f"/api/reader/lesen-card-notes/{n1['id']}")
    assert del1.status_code == 200
    assert "no-store" in del1.headers.get("cache-control", "")
    assert c.delete(f"/api/reader/lesen-card-notes/{n1['id']}").status_code == 404
    assert [x["id"] for x in c.get(f"/api/reader/lesen-analyses/{aid}/card-notes").json()["items"]] == [n2["id"]]

    # Cascade delete on analysis deletion
    assert c.delete(f"/api/reader/lesen-analyses/{aid}").status_code == 200
    with get_db() as conn:
        assert conn.execute("SELECT COUNT(*) FROM reader_lesen_card_notes WHERE analysis_id = ?", (aid,)).fetchone()[0] == 0

    # Re-import, add note, then cascade delete on document deletion
    imp2 = c.post(
        f"/api/reader/documents/{doc_id}/lesen-import-json",
        json={
            "teil_num": 2,
            "page_start": 1,
            "page_end": 2,
            "raw_json": json.dumps({
                "schema_version": "lesen_bridge_v1",
                "teil_num": 2,
                "items": [{"q_num": 10, "answer": "c", "why_correct_ar": "سبب"}],
            }),
        },
    )
    aid2 = imp2.json()["id"]
    assert c.post(f"/api/reader/lesen-analyses/{aid2}/card-notes", json={"q_num": 10, "answer_text": "ملحوظة للحذف"}).status_code == 200
    assert c.delete(f"/api/reader/documents/{doc_id}").status_code == 200
    with get_db() as conn:
        assert conn.execute("SELECT COUNT(*) FROM reader_lesen_card_notes WHERE doc_id = ?", (doc_id,)).fetchone()[0] == 0


def test_reader_lesen_qa_and_pinned_notes_ui_and_js_syntax(client):
    c, _ = client
    res = c.get("/reader/")
    assert res.status_code == 200
    html = res.text

    scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, re.DOTALL)
    assert len(scripts) >= 1
    for i, s in enumerate(scripts):
        proc = subprocess.run(["node", "--check", "-"], input=s, text=True, capture_output=True)
        assert proc.returncode == 0, f"reader.html script #{i} syntax error:\n{proc.stderr}"

    for tok in (
        "💬 اسأل",
        "ليه الفخ غلط؟",
        "اشرح القاعدة بمثال",
        "ليه الإجابة دي بالذات؟",
        "📋 لـ Gemini",
        "✓ تم النسخ لـ Gemini",
        "📌 ثبت كملحوظة",
        "✓ مثبّتة",
        "✏️ تعديل",
        "🗑 حذف",
        "lesenQaOpenKeys",
        "lesenCardNotesMap",
        "/ask",
        "/card-notes",
        "/lesen-card-notes/",
        "lesen-qa-msg-body",
        "lesen-pinned-note-body",
        "rerenderSingleLesenCard",
        "formatLesenQaErrorMessage",
        "submitLesenCardQuestion",
        "copyLesenQuestionToGemini",
    ):
        assert tok in html, f"Missing expected Lesen Q&A token: {tok}"
    main_script = scripts[-1]
    qa_runtime_start = main_script.index("function rerenderSingleLesenCard")
    qa_runtime_end = main_script.index("if (lesenBodyScroll)", qa_runtime_start)
    assert "window.confirm(" not in main_script[qa_runtime_start:qa_runtime_end]

    err_fn_start = main_script.index("function formatLesenQaErrorMessage(")
    err_fn_end = main_script.index("async function submitLesenCardQuestion(", err_fn_start)
    err_fn_js = main_script[err_fn_start:err_fn_end]
    err_node = f"""
{err_fn_js}
const e502 = formatLesenQaErrorMessage(502, {{ error: 'Upstream service unreachable', details: 'Connection refused' }});
const e429 = formatLesenQaErrorMessage(429, {{ detail: 'تم الوصول للحد المؤقت لطلبات Groq (HTTP 429).' }});
const e422 = formatLesenQaErrorMessage(422, {{ detail: [{{ msg: 'Field required' }}] }});
const e503empty = formatLesenQaErrorMessage(503, {{}}, '');
const eNet = formatLesenQaErrorMessage(0, null, '', new TypeError('Failed to fetch'));
console.log(JSON.stringify({{ e502, e429, e422, e503empty, eNet }}));
"""
    err_run = subprocess.run(["node", "-"], input=err_node, text=True, capture_output=True)
    assert err_run.returncode == 0, f"Error formatter node check failed:\n{err_run.stderr}"
    err_parsed = json.loads(err_run.stdout)
    assert "502" in err_parsed["e502"] and "Upstream service unreachable" in err_parsed["e502"]
    assert "429" in err_parsed["e429"]
    assert "422" in err_parsed["e422"] and "Field required" in err_parsed["e422"]
    assert "503" in err_parsed["e503empty"] and "GROQ_API_KEY" in err_parsed["e503empty"]
    assert "تعذر الاتصال بالسيرفر المحلي" in err_parsed["eNet"]

    fn_start = main_script.index("function getLesenQaKey(")
    fn_end = main_script.index("function renderLesenCards()")
    extracted_js = main_script[fn_start:fn_end]

    node_harness = f"""
const GERMAN_LETTER_RE = /[A-Za-zÄÖÜäöüß]/;
const currentPage = 1;
function escHtml(s) {{
  return String(s == null ? '' : s)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}}
function isQuestionMistakeMarked() {{ return false; }}
function renderPdfExamHighlights() {{}}
function syncExamHighlightsVisibilityUI() {{}}
function showToast() {{}}
function renderLesenSavedChips() {{}}
function syncLesenFilterUI() {{}}
function syncLesenDrawToolbarUI() {{}}
function loadLesenDrawingsForAnalysis() {{}}
function maybeRefreshLesenTriggers() {{}}
const refreshedTriggerAnalysisIds = new Set();
const lesenQaOpenKeys = new Set(['7:10']);
const lesenQaThreadsMap = new Map([
  ['7:10', [
    {{ id: 'm1', role: 'user', text: 'ليه الفخ غلط؟' }},
    {{ id: 'm2', role: 'assistant', text: 'لأن doch هنا تفيد التضاد.', questionText: 'ليه الفخ غلط؟', pinnedNoteId: null }},
  ]],
]);
const lesenQaBusyMap = new Map();
const lesenQaDraftsMap = new Map([['7:10', 'سؤال عن dafür']]);
const lesenQaGeminiCopiedKeys = new Set();
const lesenCardNotesMap = new Map([
  [7, [
    {{ id: 101, doc_id: 1, analysis_id: 7, q_num: 10, question_text: 'إيه الفرق؟', answer_text: 'dafür تأتي مع warten؟ لا، warten auf (darauf).' }},
    {{ id: 102, doc_id: 1, analysis_id: 7, q_num: 11, question_text: '', answer_text: 'ملحوظة دائمة على س11 حتى لو الشات مقفول' }},
  ]],
]);
let editingLesenCardNoteId = null;
let lesenCardNoteEditDraft = '';
let confirmingDeleteLesenCardNoteId = null;
let currentDoc = null;
let pageSlotsMap = new Map();
let showExamHighlights = false;
let activeLesenAnalysis = null;
let lesenAnalysesList = [];
{extracted_js}
const entry = {{ id: 7, teil_num: 2, page_start: 1, page_end: 2 }};
const openCardHtml = buildSingleLesenQuestionCardHtml({{
  q_num: 10,
  answer: 'c',
  reliability_tier: 'trick_100',
  evidence_quote: 'Statistisch ist das keinesfalls bewiesen.',
  question_key_quote: 'Doch die Vorurteile sitzen tief.',
  trap_quote: 'Deswegen gilt sie als Unglueckszahl.',
  why_correct_ar: 'نفي + Doch',
  distractor_trap_ar: 'فخ Deswegen',
  reusable_trick_ar: 'Doch للتضاد',
}}, entry, new Map(), false);
const closedCardHtml = buildSingleLesenQuestionCardHtml({{
  q_num: 11,
  answer: 'g',
  reliability_tier: 'comprehension',
  evidence_quote: 'Sie steigt stark.',
  question_key_quote: 'Sie sind hoeher.',
  why_correct_ar: 'فهم سياق',
}}, entry, new Map(), false);
console.log(JSON.stringify({{ openCardHtml, closedCardHtml }}));
"""
    js_run = subprocess.run(["node", "-"], input=node_harness, text=True, capture_output=True)
    assert js_run.returncode == 0, f"Node Q&A harness error:\n{js_run.stderr}"
    parsed = json.loads(js_run.stdout)
    open_html = parsed["openCardHtml"]
    closed_html = parsed["closedCardHtml"]

    assert "💬 اسأل" in open_html
    assert "📌 1" in open_html
    assert "ليه الفخ غلط؟" in open_html
    assert "اشرح القاعدة بمثال" in open_html
    assert "ليه الإجابة دي بالذات؟" in open_html
    assert "📋 لـ Gemini" in open_html
    assert "📌 ثبت كملحوظة" in open_html
    assert "✏️ تعديل" in open_html
    assert "🗑 حذف" in open_html
    assert "dafür تأتي مع warten؟" in open_html
    assert 'data-qa-panel="1"' in open_html

    # Collapsed Q&A panel on Q11 stays hidden, while pinned note stays always visible!
    assert "💬 اسأل" in closed_html
    assert "📌 1" in closed_html
    assert 'data-qa-panel="1"' not in closed_html
    assert "ملحوظة دائمة على س11 حتى لو الشات مقفول" in closed_html
    assert "✏️ تعديل" in closed_html
    assert "🗑 حذف" in closed_html


def test_reader_compact_popover_and_auto_yellow_clip_highlight(client):
    c, _ = client
    res = c.get("/reader/")
    assert res.status_code == 200
    html = res.text

    # 1. Verify compact popover CSS & single-row controls
    for tok in (
        "width: 284px;",
        "width: 316px;",
        "padding: 7px 9px;",
        "border-radius: 10px;",
        "gap: 5px;",
        "flex-wrap: nowrap;",
        "height: 26px;",
        "font-size: 11px;",
        "width: 16px;",
        "height: 16px;",
        "width: 20px;",
        "height: 20px;",
        "pop-source-caption",
        "btn-copy",
        "data-pop-copy",
        "🎨 15",
        "📋 حافظة",
        "★ مميز",
        "📝 ملحوظة",
        "🔊 نطق",
        "hasExistingDocumentYellowHighlight",
        "hasExistingLesenYellowStroke",
        "applyPopoverHighlight",
    ):
        assert tok in html, f"Missing compact popover/auto-yellow token: {tok}"

    # Verify old bloated popover patterns were removed
    for removed in (
        "width: 345px;",
        "🖍️ تظليل الكلمة:",
        "🖍️ حفظ التظليل:",
        "pop-provider-tag",
    ):
        assert removed not in html, f"Old bloated popover token still present: {removed}"

    # 2. Validate inline JS syntax cleanly with Node
    scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, re.DOTALL)
    assert len(scripts) >= 1
    main_script = scripts[-1]
    for i, s in enumerate(scripts):
        chk = subprocess.run(["node", "--check", "-"], input=s, text=True, capture_output=True)
        assert chk.returncode == 0, f"reader.html script #{i} syntax error:\n{chk.stderr}"

    # 3. Execute real extracted JS helpers in Node:
    #    - auto-yellow highlight on clip save (PDF + Lesen drawer)
    #    - duplicate guard on same page/rect & same Lesen stroke
    #    - compact popover HTML & single action row
    fn_extract_start = main_script.index("function _extractPageRectList(")
    fn_extract_end = main_script.index("function matchOcrPageRectsForPhrase(")
    extract_rect_js = main_script[fn_extract_start:fn_extract_end]

    pop_fn_start = main_script.index("function normalizeHighlightMatchText(")
    pop_fn_end = main_script.index("function fetchWordTranslationForPopover(")
    pop_js = main_script[pop_fn_start:pop_fn_end]

    apply_fn_start = main_script.index("async function applyPopoverHighlight(")
    apply_fn_end = main_script.index("readerPopover.addEventListener('click',", apply_fn_start)
    apply_js = main_script[apply_fn_start:apply_fn_end]

    click_handler_start = apply_fn_end
    click_handler_end = main_script.index("// Dismiss Popover on outside click", click_handler_start)
    click_handler_js = main_script[click_handler_start:click_handler_end]
    assert "applyPopoverHighlight(snap, 'yellow'" in click_handler_js
    assert "skipIfAlreadyColor: true" in click_handler_js
    assert "preserveMode: true" in click_handler_js
    assert "activeSelection = snap;" in click_handler_js

    node_harness = f"""
const READER_COLORS = [
  {{ key: 'yellow', hex: '#fde047', label: 'أصفر' }},
  {{ key: 'green', hex: '#4ade80', label: 'أخضر' }},
  {{ key: 'pink', hex: '#f472b6', label: 'وردي' }},
  {{ key: 'blue', hex: '#38bdf8', label: 'أزرق سماوي' }},
];
function getColorEntry(k) {{ return READER_COLORS.find((x) => x.key === k) || READER_COLORS[0]; }}
function escHtml(s) {{
  return String(s == null ? '' : s)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}}
const savedClipsStatusMap = new Map();
const lesenDrawingsMap = new Map();
let highlightsList = [];
let currentDoc = {{ id: 1, file_type: 'pdf' }};
let currentPage = 2;
let activeLesenAnalysis = {{ id: 7 }};
let lesenResultsArea = null;
let portalZoomScale = 1.0;
let activeSelection = null;
let popoverState = null;
function isPdfCleanModeActive() {{ return false; }}
function computeWordRectsObj() {{ return []; }}
function positionPopover() {{}}

const classSet = new Set(['hidden']);
const readerPopover = {{
  innerHTML: '',
  style: {{}},
  classList: {{
    add: (c) => classSet.add(c),
    remove: (c) => classSet.delete(c),
    toggle: (c, force) => {{
      if (force === undefined) {{
        if (classSet.has(c)) classSet.delete(c);
        else classSet.add(c);
      }} else if (force) {{
        classSet.add(c);
      }} else {{
        classSet.delete(c);
      }}
    }},
    contains: (c) => classSet.has(c),
  }},
}};

const savedDocHighlights = [];
const savedLesenStrokes = [];
async function saveNewHighlight({{ pageNum, color, selectedText, rectsObj }}) {{
  const created = {{
    id: 100 + savedDocHighlights.length + 1,
    doc_id: 1,
    page_num: pageNum,
    color,
    selected_text: selectedText,
    rects: rectsObj,
  }};
  savedDocHighlights.push(created);
  highlightsList.push(created);
  return created;
}}
async function changeHighlightColor(hlId, newColor) {{
  const item = highlightsList.find((x) => x.id === hlId);
  if (item) item.color = newColor;
}}
async function commitLesenDrawingStroke(aid, payload) {{
  const row = {{ id: 200 + savedLesenStrokes.length + 1, analysis_id: aid, ...payload }};
  savedLesenStrokes.push(row);
  const arr = lesenDrawingsMap.get(aid) || [];
  arr.push(row);
  lesenDrawingsMap.set(aid, arr);
  return row;
}}

{extract_rect_js}
{pop_js}
{apply_js}

(async () => {{
  const wordSnap = {{
    mode: 'word',
    sourceType: 'document',
    word: 'Verantwortung',
    pageNum: 2,
    rectsObj: [{{ x: 0.12, y: 0.30, w: 0.15, h: 0.025 }}],
    anchorRect: {{ left: 100, right: 180, top: 200, bottom: 220, width: 80, height: 20 }},
    trStatus: 'done',
    trData: {{ context_meaning_ar: 'المسؤولية', other_meanings_ar: '', cached: true }},
  }};

  // First click on للحافظة -> creates persistent yellow highlight
  const r1 = await applyPopoverHighlight(wordSnap, 'yellow', {{ skipIfAlreadyColor: true, preserveMode: true }});
  // Second click on same page & rect -> duplicate guard skips creation!
  const wordSnap2 = {{ ...wordSnap, autoCreatedHl: null, justHighlighted: false }};
  const r2 = await applyPopoverHighlight(wordSnap2, 'yellow', {{ skipIfAlreadyColor: true, preserveMode: true }});
  // Same word at a DIFFERENT rect on page 2 -> creates yellow highlight!
  const wordSnapOtherRect = {{
    ...wordSnap,
    autoCreatedHl: null,
    justHighlighted: false,
    rectsObj: [{{ x: 0.55, y: 0.72, w: 0.15, h: 0.025 }}],
  }};
  const r3 = await applyPopoverHighlight(wordSnapOtherRect, 'yellow', {{ skipIfAlreadyColor: true, preserveMode: true }});
  // Existing green highlight at a new rect does NOT block auto-yellow highlight
  highlightsList.push({{
    id: 999,
    page_num: 2,
    color: 'green',
    selected_text: 'Bedeutung',
    rects: [{{ x: 0.2, y: 0.5, w: 0.12, h: 0.02 }}],
  }});
  const greenWordSnap = {{
    mode: 'word',
    sourceType: 'document',
    word: 'Bedeutung',
    pageNum: 2,
    rectsObj: [{{ x: 0.2, y: 0.5, w: 0.12, h: 0.02 }}],
  }};
  const r4 = await applyPopoverHighlight(greenWordSnap, 'yellow', {{ skipIfAlreadyColor: true, preserveMode: true }});

  // Lesen drawer auto-yellow + duplicate guard
  const lesenSnap = {{
    mode: 'word',
    sourceType: 'lesen_drawer',
    lesenAnalysisId: 7,
    lesenSectionKey: 'q_10',
    lesenDrawSegments: [{{ points: [[0.10, 0.25], [0.28, 0.25]], strokeWidth: 0.04 }}],
    word: 'keinesfalls',
  }};
  const l1 = await applyPopoverHighlight(lesenSnap, 'yellow', {{ skipIfAlreadyColor: true, preserveMode: true }});
  const l2 = await applyPopoverHighlight({{ ...lesenSnap, justLesenHighlighted: false }}, 'yellow', {{ skipIfAlreadyColor: true, preserveMode: true }});

  // Render compact word popover (with empty other_meanings_ar) and passage popover
  popoverState = wordSnap;
  renderPopover();
  const wordHtml = readerPopover.innerHTML;
  const wordIsWide = classSet.has('is-wide');

  popoverState = {{
    mode: 'passage',
    sourceType: 'document',
    selectedText: 'Die Verantwortung liegt bei uns allen.',
    pageNum: 2,
    rectsObj: [{{ x: 0.1, y: 0.4, w: 0.5, h: 0.03 }}],
    anchorRect: {{ left: 100, right: 260, top: 240, bottom: 260, width: 160, height: 20 }},
    trStatus: 'done',
    trData: {{ translation_ar: 'المسؤولية تقع على عاتقنا جميعاً.', provider: 'groq', cached: false }},
  }};
  renderPopover();
  const passageHtml = readerPopover.innerHTML;
  const passageIsWide = classSet.has('is-wide');

  console.log(JSON.stringify({{
    savedDocCount: savedDocHighlights.length,
    savedDocColors: savedDocHighlights.map((x) => x.color),
    r1Created: Boolean(r1.created),
    r2SkippedDup: Boolean(r2.alreadyHighlighted),
    r3Created: Boolean(r3.created),
    r4Created: Boolean(r4.created),
    savedLesenCount: savedLesenStrokes.length,
    savedLesenColor: savedLesenStrokes[0] && savedLesenStrokes[0].color,
    l1Created: Boolean(l1.created),
    l2SkippedDup: Boolean(l2.alreadyHighlighted),
    wordHtml,
    wordIsWide,
    passageHtml,
    passageIsWide,
  }}));
}})();
"""
    run = subprocess.run(["node", "-"], input=node_harness, text=True, capture_output=True)
    assert run.returncode == 0, f"Node popover harness error:\n{run.stderr}"
    out = json.loads(run.stdout)

    assert out["r1Created"] is True
    assert out["r2SkippedDup"] is True
    assert out["r3Created"] is True
    assert out["r4Created"] is True
    assert out["savedDocCount"] == 3
    assert out["savedDocColors"] == ["yellow", "yellow", "yellow"]

    assert out["l1Created"] is True
    assert out["l2SkippedDup"] is True
    assert out["savedLesenCount"] == 1
    assert out["savedLesenColor"] == "yellow"

    word_html = out["wordHtml"]
    assert out["wordIsWide"] is False
    assert word_html.count('class="pop-actions"') == 1
    assert "📋 حافظة" in word_html
    assert "★ مميز" in word_html
    assert "📝 ملحوظة" in word_html
    assert "🔊 نطق" in word_html
    assert "pop-source-caption" in word_html
    assert "SQLite" in word_html
    assert "pop-meaning-sub" not in word_html
    assert "pop-provider-tag" not in word_html

    passage_html = out["passageHtml"]
    assert out["passageIsWide"] is True
    assert passage_html.count('class="pop-actions"') == 1
    assert "📋 حافظة" in passage_html
    assert "★ مميز" in passage_html
    assert "📝 ملحوظة" in passage_html
    assert "🔊 نطق" in passage_html
    assert "Groq" in passage_html
    assert "pop-provider-tag" not in passage_html


def test_reader_optimistic_clip_save_and_instant_yellow_highlight(tmp_path, monkeypatch):
    """
    Verifies clicking 📋 حافظة in reader.html:
    1) Paints the yellow highlight overlay optimistically at 0ms BEFORE network await.
    2) Closes popover immediately without clipBusy freeze.
    3) Fires clip-save POST and highlight POST concurrently via Promise.allSettled.
    4) Replaces temp highlight ID with real SQLite ID in-place (DOM + highlightsList).
    5) Guards against duplicate yellow highlights and rolls back cleanly on failure.
    6) Applies the same concurrent 0ms optimistic pattern in the Lesen side drawer.
    """
    import json
    import re
    import subprocess
    from fastapi.testclient import TestClient
    from app import config as app_config
    from app.db import init_db
    from app.main import app

    monkeypatch.setattr(app_config, "DB_PATH", tmp_path / "reader_optimistic_test.db")
    init_db()

    c = TestClient(app)
    html = c.get("/reader/").text
    scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, re.DOTALL)
    assert len(scripts) >= 1
    main_script = scripts[-1]

    for i, s in enumerate(scripts):
        chk = subprocess.run(["node", "--check", "-"], input=s, text=True, capture_output=True)
        assert chk.returncode == 0, f"reader.html script #{i} syntax error:\n{chk.stderr}"

    save_clips_start = main_script.index("async function saveToCoachClips(")
    save_clips_end = main_script.index("// PDF.js Lazy Loader", save_clips_start)
    save_clips_js = main_script[save_clips_start:save_clips_end]

    extract_start = main_script.index("function _extractPageRectList(")
    extract_end = main_script.index("function matchOcrPageRectsForPhrase(")
    extract_js = main_script[extract_start:extract_end]

    render_hl_start = main_script.index("function createPdfHighlightDiv(")
    render_hl_end = main_script.index("function mergeLineRects(")
    render_hl_js = main_script[render_hl_start:render_hl_end]

    crud_start = main_script.index("function updateHighlightsUI(")
    crud_end = main_script.index("async function jumpToHighlight(")
    crud_js = main_script[crud_start:crud_end]

    pop_start = main_script.index("function closePopover(")
    pop_end = main_script.index("function positionPopover(")
    close_pop_js = main_script[pop_start:pop_end]

    match_start = main_script.index("function normalizeHighlightMatchText(")
    match_end = main_script.index("function fetchWordTranslationForPopover(")
    match_js = main_script[match_start:match_end]

    apply_start = main_script.index("async function applyPopoverHighlight(")
    apply_end = main_script.index("// Dismiss Popover on outside click", apply_start)
    apply_and_click_js = main_script[apply_start:apply_end]

    rollback_lesen_start = main_script.index("function swapLesenDrawingOverlayId(")
    rollback_lesen_end = main_script.index("async function eraseLesenDrawingById(", rollback_lesen_start)
    rollback_lesen_js = main_script[rollback_lesen_start:rollback_lesen_end]

    node_test = f"""
const READER_COLORS = [
  {{ key: 'yellow', hex: '#fde047', hlBg: 'rgba(254, 240, 138, 0.72)', border: '#eab308', clsKey: 'yellow', label: 'أصفر' }},
];
function getColorEntry(k) {{
  return READER_COLORS.find((x) => x.key === k) || {{ key: k || 'yellow', clsKey: k || 'yellow', hex: '#fde047', hlBg: 'rgba(254, 240, 138, 0.72)', border: '#eab308' }};
}}
function escHtml(s) {{ return String(s == null ? '' : s); }}
function isPdfCleanModeActive() {{ return false; }}
function applyCleanHighlights() {{}}
function applyDocxHighlights() {{}}
function computeWordRectsObj() {{ return []; }}
function positionPopover() {{}}
function renderPopover() {{}}
function speakGermanText() {{}}
function fetchWordTranslationForPopover() {{ return Promise.resolve(null); }}
function fetchPassageTranslationForPopover() {{ return Promise.resolve(null); }}
function syncLesenDrawToolbarUI() {{}}

const toasts = [];
function showToast(msg) {{ toasts.push(String(msg)); }}

const makeClassList = (initial = []) => {{
  const set = new Set(initial);
  return {{
    add: (c) => set.add(c),
    remove: (c) => set.delete(c),
    contains: (c) => set.has(c),
    toggle: (c, f) => {{
      if (f === undefined) {{ if (set.has(c)) set.delete(c); else set.add(c); }}
      else if (f) set.add(c); else set.delete(c);
    }},
  }};
}};

const makeDomEl = () => {{
  const attrs = new Map();
  const el = {{
    style: {{}},
    className: '',
    children: [],
    classList: makeClassList(),
    setAttribute: (k, v) => attrs.set(String(k), String(v)),
    getAttribute: (k) => attrs.has(String(k)) ? attrs.get(String(k)) : null,
    appendChild: (ch) => {{ el.children.push(ch); return ch; }},
    remove: () => {{
      if (el._parent) el._parent.children = el._parent.children.filter((x) => x !== el);
    }},
    querySelectorAll: (sel) => {{
      const m = sel.match(/\\[data-hl-id="([^"]+)"\\]/);
      if (!m) return [];
      const target = m[1];
      return el.children.filter((ch) => ch.getAttribute('data-hl-id') === target);
    }},
  }};
  const origAppend = el.appendChild;
  el.appendChild = (ch) => {{ ch._parent = el; return origAppend(ch); }};
  return el;
}};

const document = {{
  createElement: () => makeDomEl(),
  querySelectorAll: () => [],
}};
const window = {{
  location: {{ origin: 'http://127.0.0.1:8095' }},
  parent: null,
  getSelection: () => ({{ removeAllRanges: () => {{}} }}),
}};
const localStorage = {{ setItem: () => {{}} }};

const page2HlLayer = makeDomEl();
const page3HlLayer = makeDomEl();
let page3Reads = 0;
Object.defineProperty(page3HlLayer, 'innerHTML', {{
  get: () => '',
  set: () => {{ page3Reads += 1; }},
}});
const pageSlotsMap = new Map([
  [2, {{ pageNum: 2, state: 'rendered', hlLayerEl: page2HlLayer }}],
  [3, {{ pageNum: 3, state: 'rendered', hlLayerEl: page3HlLayer }}],
]);
const cleanCardsMap = new Map();
const docxContent = null;
const highlightsDrawer = {{ classList: makeClassList(['hidden']) }};
const highlightsCountBadge = {{ textContent: '0' }};
const hlDrawerTotal = {{ textContent: '0' }};
const hlDrawerList = {{ innerHTML: '' }};
let hlFilterColor = 'all';

const lesenRenderCalls = [];
function renderLesenDrawings(aid, sec) {{
  lesenRenderCalls.push({{ aid, sec, count: (lesenDrawingsMap.get(aid) || []).length }});
}}
let lesenDrawUndoStack = [];
const lesenResultsArea = null;

const readerPopover = {{
  innerHTML: '',
  classList: makeClassList(['hidden']),
  listeners: {{}},
  addEventListener: (ev, fn) => {{ readerPopover.listeners[ev] = fn; }},
  querySelector: () => null,
}};

let currentDoc = {{ id: 1, title: 'TestBuch', file_type: 'pdf' }};
let currentPage = 2;
let portalZoomScale = 1.0;
let activeSelection = null;
let popoverState = null;
let highlightsList = [];
let hlDrawerDirty = false;
let optimisticTempIdSeq = 0;
const pendingHighlightCommits = new Map();
const pendingLesenDrawingCommits = new Map();
const savedClipsStatusMap = new Map();
const lesenDrawingsMap = new Map();
let activeLesenAnalysis = {{ id: 7 }};

const fetchCalls = [];
const deferredQueue = [];
function fetch(url, opts = {{}}) {{
  const rec = {{ url, method: opts.method || 'GET', body: opts.body ? JSON.parse(opts.body) : null }};
  fetchCalls.push(rec);
  let resolveFn, rejectFn;
  const promise = new Promise((res, rej) => {{ resolveFn = res; rejectFn = rej; }});
  deferredQueue.push({{ rec, resolveFn, rejectFn }});
  return promise;
}}

{save_clips_js}
{extract_js}
{render_hl_js}
{crud_js}
{close_pop_js}
{match_js}
{rollback_lesen_js}
{apply_and_click_js}

function makeClickEvent(clipVal = '0') {{
  const btn = {{
    getAttribute: (k) => (k === 'data-pop-clip' ? clipVal : null),
  }};
  return {{
    stopPropagation: () => {{}},
    target: {{ closest: (sel) => (sel === '[data-pop-clip]' ? btn : null) }},
  }};
}}

(async () => {{
  // Case 1: Instant 0ms yellow highlight + concurrent POSTs
  const snap1 = {{
    mode: 'word',
    sourceType: 'document',
    word: 'Verantwortung',
    pageNum: 2,
    rectsObj: [{{ x: 0.12, y: 0.30, w: 0.15, h: 0.025 }}],
    trStatus: 'done',
    trData: {{ context_meaning_ar: 'المسؤولية' }},
  }};
  activeSelection = snap1;
  popoverState = snap1;
  readerPopover.classList.remove('hidden');

  // Trigger click WITHOUT awaiting network!
  readerPopover.listeners.click(makeClickEvent('0'));

  const immediateHighlightsLen = highlightsList.length;
  const immediateHlColor = highlightsList[0] && highlightsList[0].color;
  const immediateHlTempId = highlightsList[0] && highlightsList[0].id;
  const immediatePage2DomCount = page2HlLayer.children.length;
  const immediatePage2DomId = page2HlLayer.children[0] && page2HlLayer.children[0].getAttribute('data-hl-id');
  const immediatePopoverClosed = popoverState === null && readerPopover.classList.contains('hidden');
  const immediateInFlightUrls = fetchCalls.map((x) => `${{x.method}}:${{x.url}}`);

  // Resolve both concurrent requests (highlight first, clip second)
  const hlDeferred = deferredQueue.find((d) => d.rec.url.includes('/highlights'));
  const clipDeferred = deferredQueue.find((d) => d.rec.url === '/api/clips');
  hlDeferred.resolveFn({{
    ok: true,
    status: 200,
    json: async () => ({{
      id: 888,
      doc_id: 1,
      page_num: 2,
      color: 'yellow',
      selected_text: 'Verantwortung',
      rects: [{{ x: 0.12, y: 0.30, w: 0.15, h: 0.025 }}],
    }}),
  }});
  clipDeferred.resolveFn({{
    ok: true,
    status: 200,
    json: async () => ({{ id: 501, text: 'Verantwortung', is_special: false }}),
  }});
  await new Promise((r) => setTimeout(r, 15));

  const postCommitHlId = highlightsList[0] && highlightsList[0].id;
  const postCommitDomId = page2HlLayer.children[0] && page2HlLayer.children[0].getAttribute('data-hl-id');

  // Case 2: Duplicate yellow guard (same page & rect) -> NO new highlight POST
  deferredQueue.length = 0;
  fetchCalls.length = 0;
  const snapDup = {{
    mode: 'word',
    sourceType: 'document',
    word: 'Verantwortung',
    pageNum: 2,
    rectsObj: [{{ x: 0.12, y: 0.30, w: 0.15, h: 0.025 }}],
    trStatus: 'done',
    trData: {{ context_meaning_ar: 'المسؤولية' }},
  }};
  activeSelection = snapDup;
  popoverState = snapDup;
  readerPopover.listeners.click(makeClickEvent('0'));
  const dupUrls = fetchCalls.map((x) => x.url);
  deferredQueue[0].resolveFn({{ ok: true, status: 200, json: async () => ({{ id: 501, text: 'Verantwortung', is_special: false }}) }});
  await new Promise((r) => setTimeout(r, 15));

  // Case 3: Highlight POST fails -> rolls back optimistic temp highlight cleanly
  deferredQueue.length = 0;
  fetchCalls.length = 0;
  const snapFail = {{
    mode: 'word',
    sourceType: 'document',
    word: 'Gefahr',
    pageNum: 2,
    rectsObj: [{{ x: 0.40, y: 0.60, w: 0.10, h: 0.02 }}],
    trStatus: 'done',
    trData: {{ context_meaning_ar: 'خطر' }},
  }};
  activeSelection = snapFail;
  popoverState = snapFail;
  readerPopover.listeners.click(makeClickEvent('0'));
  const failBeforeDomCount = page2HlLayer.children.length;
  deferredQueue.find((d) => d.rec.url.includes('/highlights')).resolveFn({{
    ok: false,
    status: 500,
    json: async () => ({{ detail: 'خطأ تجريبي' }}),
  }});
  deferredQueue.find((d) => d.rec.url === '/api/clips').resolveFn({{
    ok: true,
    status: 200,
    json: async () => ({{ id: 502, text: 'Gefahr', is_special: false }}),
  }});
  await new Promise((r) => setTimeout(r, 15));
  const failAfterHighlightsLen = highlightsList.length;
  const failAfterDomCount = page2HlLayer.children.length;

  // Case 4: Lesen side drawer concurrent 0ms optimistic yellow strokes
  deferredQueue.length = 0;
  fetchCalls.length = 0;
  const snapLesen = {{
    mode: 'passage',
    sourceType: 'lesen_drawer',
    lesenAnalysisId: 7,
    lesenSectionKey: 'q_12',
    lesenDrawSegments: [
      {{ points: [[0.10, 0.20], [0.40, 0.20]], strokeWidth: 0.04 }},
      {{ points: [[0.10, 0.26], [0.35, 0.26]], strokeWidth: 0.04 }},
    ],
    selectedText: 'keinesfalls akzeptabel',
    trStatus: 'done',
    trData: {{ translation_ar: 'غير مقبول إطلاقاً' }},
  }};
  activeSelection = snapLesen;
  popoverState = snapLesen;
  readerPopover.listeners.click(makeClickEvent('0'));
  const lesenImmediateCount = (lesenDrawingsMap.get(7) || []).length;
  const lesenImmediateUrls = fetchCalls.map((x) => x.url);
  let drawSeq = 900;
  for (const d of deferredQueue) {{
    if (d.rec.url.includes('/drawings')) {{
      const realId = ++drawSeq;
      d.resolveFn({{ ok: true, status: 200, json: async () => ({{ id: realId, analysis_id: 7, section_key: 'q_12', ...d.rec.body }}) }});
    }} else {{
      d.resolveFn({{ ok: true, status: 200, json: async () => ({{ id: 503, text: 'keinesfalls akzeptabel', is_special: false }}) }});
    }}
  }}
  await new Promise((r) => setTimeout(r, 15));
  const lesenFinalIds = (lesenDrawingsMap.get(7) || []).map((x) => x.id);

  // Case 5: Resolved lemma handoff sends clean base word + surface_form while highlight stays on clicked word
  deferredQueue.length = 0;
  fetchCalls.length = 0;
  const snapLemma = {{
    mode: 'word',
    sourceType: 'document',
    word: 'kuschelt',
    pageNum: 2,
    rectsObj: [{{ x: 0.20, y: 0.45, w: 0.12, h: 0.025 }}],
    trStatus: 'done',
    trData: {{ context_meaning_ar: 'يتحاضن', display_lemma: 'kuscheln', lemma: 'kuscheln' }},
  }};
  activeSelection = snapLemma;
  popoverState = snapLemma;
  readerPopover.listeners.click(makeClickEvent('0'));
  const lemmaHlBody = deferredQueue.find((d) => d.rec.url.includes('/highlights')).rec.body;
  const lemmaClipBody = deferredQueue.find((d) => d.rec.url === '/api/clips').rec.body;
  for (const d of deferredQueue) {{
    if (d.rec.url.includes('/highlights')) {{
      d.resolveFn({{ ok: true, status: 200, json: async () => ({{ id: 889, doc_id: 1, page_num: 2, color: 'yellow', selected_text: 'kuschelt', rects: snapLemma.rectsObj }}) }});
    }} else {{
      d.resolveFn({{ ok: true, status: 200, json: async () => ({{ id: 504, text: 'kuscheln', surface_form: 'kuschelt', is_special: false }}) }});
    }}
  }}
  await new Promise((r) => setTimeout(r, 15));

  console.log(JSON.stringify({{
    immediateHighlightsLen,
    immediateHlColor,
    immediateHlTempId,
    immediatePage2DomCount,
    immediatePage2DomId,
    immediatePopoverClosed,
    immediateInFlightUrls,
    page3Untouched: page3Reads === 0,
    postCommitHlId,
    postCommitDomId,
    dupUrls,
    failBeforeDomCount,
    failAfterHighlightsLen,
    failAfterDomCount,
    lesenImmediateCount,
    lesenImmediateUrls,
    lesenFinalIds,
    lemmaHlSelectedText: lemmaHlBody.selected_text,
    lemmaClipText: lemmaClipBody.text,
    lemmaClipSurface: lemmaClipBody.surface_form,
    toasts,
  }}));
}})();
"""
    run = subprocess.run(["node", "-"], input=node_test, text=True, capture_output=True)
    assert run.returncode == 0, f"Optimistic Node test error:\n{run.stderr}"
    out = json.loads(run.stdout)

    assert out["immediateHighlightsLen"] == 1
    assert out["immediateHlColor"] == "yellow"
    assert out["immediateHlTempId"] < 0
    assert out["immediatePage2DomCount"] == 1
    assert out["immediatePage2DomId"] == str(out["immediateHlTempId"])
    assert out["immediatePopoverClosed"] is True
    assert set(out["immediateInFlightUrls"]) == {
        "POST:/api/reader/documents/1/highlights",
        "POST:/api/clips",
    }
    assert out["page3Untouched"] is True
    assert out["postCommitHlId"] == 888
    assert out["postCommitDomId"] == "888"

    assert out["dupUrls"] == ["/api/clips"]
    assert out["failBeforeDomCount"] == 2
    assert out["failAfterHighlightsLen"] == 1
    assert out["failAfterDomCount"] == 1

    assert out["lesenImmediateCount"] == 2
    assert out["lesenImmediateUrls"].count("/api/reader/lesen-analyses/7/drawings") == 2
    assert "/api/clips" in out["lesenImmediateUrls"]
    assert out["lesenFinalIds"] == [901, 902]
    assert out["lemmaHlSelectedText"] == "kuschelt"
    assert out["lemmaClipText"] == "kuscheln"
    assert out["lemmaClipSurface"] == "kuschelt"
    assert any("تعذر التظليل" in t for t in out["toasts"])


def test_reader_text_layer_alignment_and_full_highlight_rects(tmp_path, monkeypatch):
    """
    Verifies 1:1 textLayer/OCR overlay alignment, zoom rescaling, single-word full-box
    highlights (e.g. Almhütte / Blick), bottom-of-page multi-line highlight merging,
    and bottom-edge selection trap resolution without stopping short.
    """
    import json
    import re
    import subprocess
    from fastapi.testclient import TestClient
    from app import config as app_config
    from app.db import init_db
    from app.main import app

    monkeypatch.setattr(app_config, "DB_PATH", tmp_path / "reader_alignment_test.db")
    init_db()

    c = TestClient(app)
    res = c.get("/reader/")
    assert res.status_code == 200
    html = res.text

    for expected_tok in (
        "outline: 1px solid #cbd5e1;",
        "box-sizing: border-box;",
        "transform-origin: left top;",
        "white-space: nowrap;",
        "rescaleOcrTextOverlay",
        "measureOcrTextWidthPx",
        "sortOcrWordsForOverlay",
        "getPdfPageContentRect",
        "getOcrSpanNormalizedBox",
        "resolveValidPdfFocusAtLayer",
        "scheduleFitWidthReflow",
    ):
        assert expected_tok in html, f"Missing expected alignment token: {expected_tok}"

    scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, re.DOTALL)
    assert len(scripts) >= 1
    main_script = scripts[-1]
    for i, s in enumerate(scripts):
        chk = subprocess.run(["node", "--check", "-"], input=s, text=True, capture_output=True)
        assert chk.returncode == 0, f"reader.html script #{i} syntax error:\n{chk.stderr}"

    ocr_slice = main_script[
        main_script.index("let _ocrMeasureCtx = null;")
        : main_script.index("async function fetchCachedPageOcr(")
    ]
    rect_ctx_slice = main_script[
        main_script.index("function getPdfPageContentRect(")
        : main_script.index("function _extractPageRectList(")
    ]
    merge_slice = main_script[
        main_script.index("function mergeLineRects(")
        : main_script.index("function getOffsetInsideBlock(")
    ]
    word_slice = main_script[
        main_script.index("function getEdgeTextNode(")
        : main_script.index("function resolveHighlightContextSentence(")
    ]
    trap_slice = main_script[
        main_script.index("function resolveValidPdfFocusAtLayer(")
        : main_script.index("async function handleDocumentMouseUp(")
    ]

    node_test = f"""
const Node = {{ TEXT_NODE: 3, DOCUMENT_POSITION_FOLLOWING: 4, DOCUMENT_POSITION_PRECEDING: 2 }};
const NodeFilter = {{ SHOW_TEXT: 4 }};
const WORD_CHAR_RE = /[\\p{{L}}\\p{{M}}]/u;
let currentDoc = {{ id: 1, file_type: 'pdf' }};
let currentPage = 1;
let currentZoom = 1.0;
let activeSelectionTextLayerEl = null;
let activeSelectionEndOfContentEl = null;
let isSelectingPdfText = false;
let emptySpacePdfPointerDown = false;
let isAdjustingPdfSelection = false;
let lastPdfMouseDownDetail = 1;
let lastValidPdfSelection = null;
let lastPdfPointerPos = null;
const pageMetaCache = new Map();
const pageSlotsMap = new Map();

function resetTextLayerSelectionTrap() {{
  isSelectingPdfText = false;
  lastValidPdfSelection = null;
  lastPdfPointerPos = null;
}}
function isPdfCleanModeActive() {{ return false; }}
function extractSentenceFromText(t, w) {{ return t || w; }}
function extractDocxAnchorFromRange() {{ return {{}}; }}
function extractBlockAnchorFromRange() {{ return {{}}; }}
function getPagePlainText() {{ return ''; }}
function getCaretPoint() {{ return null; }}
function isDomPointBefore(a, ao, b, bo) {{
  if (a === b) return ao <= bo;
  return (a._order || 0) <= (b._order || 0);
}}

function makeEl(tag, opts = {{}}) {{
  const attrs = new Map();
  const el = {{
    tagName: tag.toUpperCase(),
    nodeType: 1,
    className: opts.className || '',
    style: {{ setProperty: () => {{}} }},
    dataset: {{}},
    children: [],
    childNodes: [],
    clientWidth: opts.clientWidth || 0,
    clientHeight: opts.clientHeight || 0,
    _rect: opts.rect || {{ left: 0, top: 0, right: 0, bottom: 0, width: 0, height: 0 }},
    setAttribute: (k, v) => attrs.set(String(k), String(v)),
    getAttribute: (k) => attrs.has(String(k)) ? attrs.get(String(k)) : null,
    classList: {{
      contains: (c) => String(el.className || '').split(/\\s+/).includes(c),
      add: (c) => {{ if (!el.classList.contains(c)) el.className = (el.className + ' ' + c).trim(); }},
      remove: () => {{}},
    }},
    closest: (sel) => {{
      let cur = el;
      while (cur) {{
        if (sel.includes('.ocr-word-span') && cur.classList && cur.classList.contains('ocr-word-span')) return cur;
        if (sel.includes('.textLayer') && cur.classList && cur.classList.contains('textLayer')) return cur;
        if (sel.includes('.pdf-page-slot') && cur.classList && cur.classList.contains('pdf-page-slot')) return cur;
        cur = cur.parentElement;
      }}
      return null;
    }},
    contains: (node) => {{
      if (node === el) return true;
      for (const ch of el.childNodes) {{
        if (ch === node || (ch.contains && ch.contains(node))) return true;
      }}
      return false;
    }},
    appendChild: (ch) => {{
      if (ch.nodeType === 11) {{
        for (const sub of ch.childNodes) el.appendChild(sub);
        return ch;
      }}
      ch.parentNode = el;
      ch.parentElement = el;
      el.childNodes.push(ch);
      if (ch.nodeType === 1) el.children.push(ch);
      return ch;
    }},
    querySelector: (sel) => el.querySelectorAll(sel)[0] || null,
    querySelectorAll: (sel) => {{
      const wantsWord = sel.includes('.ocr-word-span');
      const wantsSpace = sel.includes('.ocr-space-span');
      const wantsEoc = sel.includes('.endOfContent');
      const out = [];
      const walk = (n) => {{
        for (const c of (n.children || [])) {{
          if ((wantsWord && c.classList.contains('ocr-word-span')) ||
              (wantsSpace && c.classList.contains('ocr-space-span')) ||
              (wantsEoc && c.classList.contains('endOfContent'))) {{
            out.push(c);
          }}
          walk(c);
        }}
      }};
      walk(el);
      return out;
    }},
    getBoundingClientRect: () => {{
      if (el._dynRect) return el._dynRect();
      return el._rect;
    }},
  }};
  Object.defineProperty(el, 'textContent', {{
    get: () => el.childNodes.map((n) => n.nodeValue != null ? n.nodeValue : (n.textContent || '')).join(''),
    set: (v) => {{
      const txtNode = {{ nodeType: 3, nodeValue: String(v || ''), parentNode: el, parentElement: el }};
      el.childNodes = [txtNode];
      el.children = [];
      el.firstChild = txtNode;
    }},
  }});
  return el;
}}

const document = {{
  createElement: (tag) => {{
    if (tag === 'canvas') {{
      return {{
        getContext: () => ({{
          font: '',
          measureText: (txt) => {{
            const m = String(document._lastFont || _ocrMeasureCtxFont || '12px').match(/([0-9.]+)px/);
            const px = m ? parseFloat(m[1]) : 12;
            return {{ width: Math.max(1, String(txt || '').length * px * 0.52) }};
          }},
        }}),
      }};
    }}
    return makeEl(tag);
  }},
  createDocumentFragment: () => ({{
    nodeType: 11,
    childNodes: [],
    appendChild: function(ch) {{ this.childNodes.push(ch); return ch; }},
  }}),
  createTreeWalker: (root) => {{
    const nodes = [];
    const collect = (n) => {{
      if (n.nodeType === 3) nodes.push(n);
      for (const ch of (n.childNodes || [])) collect(ch);
    }};
    collect(root);
    let idx = 0;
    return {{ nextNode: () => (idx < nodes.length ? nodes[idx++] : null) }};
  }},
  createRange: () => ({{
    setStart: function(n, o) {{ this.startContainer = n; this.startOffset = o; }},
    setEnd: function(n, o) {{ this.endContainer = n; this.endOffset = o; }},
    getBoundingClientRect: function() {{ return {{ left: 0, top: 0, right: 0, bottom: 0, width: 0, height: 0 }}; }},
    getClientRects: function() {{ return []; }},
  }}),
  elementFromPoint: () => null,
}};
let _ocrMeasureCtxFont = '12px';

{ocr_slice}
{rect_ctx_slice}
{merge_slice}
{word_slice}
{trap_slice}

// Patch _ocrMeasureCtx mock so font tracking matches Canvas 2D
_ocrMeasureCtx = {{
  _f: '12px',
  set font(v) {{ this._f = v; }},
  get font() {{ return this._f; }},
  measureText: (txt) => {{
    const m = String(_ocrMeasureCtx._f || '12px').match(/([0-9.]+)px/);
    const px = m ? parseFloat(m[1]) : 12;
    return {{ width: Math.max(1, String(txt || '').length * px * 0.52) }};
  }},
}};

// 1. Test OCR overlay sorting (scrambled line/par near bottom of page) + scaling (both hidden & visible)
const textLayer = makeEl('div', {{
  className: 'textLayer',
  clientWidth: 800,
  clientHeight: 1000,
  rect: {{ left: 100, top: 50, right: 900, bottom: 1050, width: 800, height: 1000 }},
}});
const slotEl = makeEl('div', {{
  className: 'page pdf-page-slot',
  clientWidth: 800,
  clientHeight: 1000,
  // Simulate outer slot vs exact content rect (textLayer)
  rect: {{ left: 99, top: 49, right: 901, bottom: 1051, width: 802, height: 1002 }},
}});
slotEl.setAttribute('data-page-num', '1');
slotEl.appendChild(textLayer);
const slot = {{ pageNum: 1, slotEl, textLayerEl: textLayer, wrapperEl: textLayer, hlLayerEl: textLayer, viewport: {{ width: 800, height: 1000, scale: 1.0 }} }};
pageSlotsMap.set(1, slot);

const bottomWords = [
  {{ i: 0, text: 'Der', x: 0.08, y: 0.892, w: 0.06, h: 0.016, block: 1, par: 2, line: 1 }},
  {{ i: 1, text: 'weite', x: 0.16, y: 0.891, w: 0.08, h: 0.016, block: 1, par: 1, line: 2 }},
  {{ i: 2, text: 'Blick', x: 0.27, y: 0.889, w: 0.09, h: 0.019, block: 1, par: 2, line: 1 }},
  {{ i: 3, text: 'zur', x: 0.39, y: 0.893, w: 0.05, h: 0.015, block: 1, par: 1, line: 2 }},
  {{ i: 4, text: 'Almhütte', x: 0.47, y: 0.888, w: 0.16, h: 0.020, block: 1, par: 2, line: 1 }},
  {{ i: 5, text: 'hinauf.', x: 0.66, y: 0.890, w: 0.14, h: 0.018, block: 1, par: 1, line: 2 }},
];
renderOcrTextOverlay({{ words: bottomWords, paragraphs: [] }}, slot.viewport, slot);

const renderedWordSpans = textLayer.querySelectorAll('.ocr-word-span');
const renderedOrder = renderedWordSpans.map((s) => s.textContent);
const almSpan = renderedWordSpans.find((s) => s.textContent === 'Almhütte');
const blickSpan = renderedWordSpans.find((s) => s.textContent === 'Blick');

// Verify zoom rescaling updates fontSize and scaleX accurately
rescaleOcrTextOverlay(slot, 1600, 2000);
const almZoomedFont = almSpan.style.fontSize;
const almZoomedTransform = almSpan.style.transform;

// Re-attach exact 100% scale & test single-word full-box highlight even if caret text range is narrow
rescaleOcrTextOverlay(slot, 800, 1000);
let orderSeq = 1;
for (const ch of textLayer.childNodes) {{
  ch._order = orderSeq++;
  if (ch.firstChild) ch.firstChild._order = orderSeq++;
}}
// Give Almhütte span a narrow client rect on text node (simulating glyph mismatch) while box normW=0.16
almSpan._rect = {{ left: 100 + 0.47 * 800, top: 50 + 0.888 * 1000, right: 100 + 0.47 * 800 + 128, bottom: 50 + 0.908 * 1000, width: 128, height: 20 }};
const narrowWordRange = {{
  startContainer: almSpan.firstChild,
  startOffset: 0,
  endContainer: almSpan.firstChild,
  endOffset: 'Almhütte'.length,
  getBoundingClientRect: () => ({{ left: 476, top: 938, right: 500, bottom: 958, width: 24, height: 20 }}),
  getClientRects: () => [{{ left: 476, top: 938, right: 500, bottom: 958, width: 24, height: 20 }}],
}};
const singleWordRects = computeWordRectsObj(narrowWordRange, 'Almhütte', 1, null, [getOcrSpanNormalizedBox(almSpan)]);

// Multi-word drag selection across the entire bottom-of-page sentence
const fullLineRange = {{
  startContainer: renderedWordSpans[0].firstChild,
  startOffset: 0,
  endContainer: renderedWordSpans[5].firstChild,
  endOffset: 'hinauf.'.length,
  intersectsNode: (n) => renderedWordSpans.includes(n),
}};
const fullLineRects = extractNormalizedPdfRectsFromRange(fullLineRange, slot);

// Native PDF range test (no OCR spans, includes thin 1.1px glyph at 50% zoom, measured against content rect not outer border)
const nativeLayer = makeEl('div', {{
  className: 'textLayer',
  rect: {{ left: 100, top: 50, right: 500, bottom: 550, width: 400, height: 500 }},
}});
const nativeSlotEl = makeEl('div', {{
  className: 'page pdf-page-slot',
  rect: {{ left: 99, top: 49, right: 501, bottom: 551, width: 402, height: 502 }},
}});
nativeSlotEl.setAttribute('data-page-num', '2');
nativeSlotEl.appendChild(nativeLayer);
const nativeSpan = makeEl('span');
nativeSpan.textContent = 'Almhütte.';
nativeLayer.appendChild(nativeSpan);
const nativeSlot = {{ pageNum: 2, slotEl: nativeSlotEl, textLayerEl: nativeLayer, wrapperEl: nativeLayer, hlLayerEl: nativeLayer }};
pageSlotsMap.set(2, nativeSlot);
const nativeRange = {{
  startContainer: nativeSpan.firstChild,
  startOffset: 0,
  endContainer: nativeSpan.firstChild,
  endOffset: 9,
  getClientRects: () => [
    {{ left: 140, top: 450, right: 200, bottom: 465, width: 60, height: 15 }},
    {{ left: 200, top: 450, right: 201.1, bottom: 465, width: 1.1, height: 15 }},
  ],
}};
const nativeRects = extractNormalizedPdfRectsFromRange(nativeRange, nativeSlot);

// Selection trap bottom-edge resolution test: pointer at bottom line resolves to end of hinauf. instead of truncating,
// while pointer high up on the page refuses to jump to the bottom span.
for (const sp of renderedWordSpans) {{
  const nb = getOcrSpanNormalizedBox(sp);
  sp._rect = {{ left: 100 + nb.x * 800, top: 50 + nb.y * 1000, right: 100 + (nb.x + nb.w) * 800, bottom: 50 + (nb.y + nb.h) * 1000, width: nb.w * 800, height: nb.h * 1000 }};
}}
lastPdfPointerPos = {{ x: 760, y: 950 }};
const resolvedBottom = resolveValidPdfFocusAtLayer(
  textLayer,
  textLayer,
  textLayer.childNodes.length - 1,
  renderedWordSpans[0].firstChild,
  0
);
lastPdfPointerPos = {{ x: 300, y: 200 }};
const blockedJump = resolveValidPdfFocusAtLayer(
  textLayer,
  textLayer,
  textLayer.childNodes.length - 1,
  renderedWordSpans[0].firstChild,
  0
);

console.log(JSON.stringify({{
  renderedOrder,
  almNormW: almSpan.dataset.normW,
  almTransformOrigin: almSpan.style.transformOrigin,
  almTransform: almSpan.style.transform,
  almZoomedFont,
  almZoomedTransform,
  blickTransform: blickSpan.style.transform,
  singleWordRects,
  fullLineRects,
  nativeRects,
  resolvedBottomText: resolvedBottom && resolvedBottom.node.nodeValue,
  resolvedBottomOffset: resolvedBottom && resolvedBottom.offset,
  blockedJumpIsNull: blockedJump === null,
}}));
"""
    run = subprocess.run(["node", "-"], input=node_test, text=True, capture_output=True)
    assert run.returncode == 0, f"Alignment Node test error:\n{run.stderr}"
    out = json.loads(run.stdout)

    assert out["renderedOrder"] == ["Der", "weite", "Blick", "zur", "Almhütte", "hinauf."]
    assert out["almTransformOrigin"] == "left top"
    assert out["almTransform"].startswith("scaleX(")
    assert out["blickTransform"].startswith("scaleX(")
    assert float(out["almZoomedFont"].replace("px", "")) == pytest.approx(36.0, abs=0.2)

    # Full word box covered 100% (never narrow 24px sliver)
    assert len(out["singleWordRects"]) == 1
    assert out["singleWordRects"][0]["x"] == pytest.approx(0.47, abs=1e-4)
    assert out["singleWordRects"][0]["w"] == pytest.approx(0.16, abs=1e-4)
    assert out["singleWordRects"][0]["y"] == pytest.approx(0.888, abs=1e-4)
    assert out["singleWordRects"][0]["h"] == pytest.approx(0.020, abs=1e-4)

    # Full bottom-of-page sentence merges left-to-right from 0.08 to 0.80 (w = 0.72) in one continuous line rect
    assert len(out["fullLineRects"]) == 1
    assert out["fullLineRects"][0]["x"] == pytest.approx(0.08, abs=1e-4)
    assert out["fullLineRects"][0]["w"] == pytest.approx(0.72, abs=1e-4)

    # Native PDF thin trailing punctuation (1.1px) preserved & normalized relative to content rect (left=100, width=400)
    assert len(out["nativeRects"]) == 1
    assert out["nativeRects"][0]["x"] == pytest.approx((140 - 100) / 400, abs=1e-4)
    assert out["nativeRects"][0]["w"] == pytest.approx(61.1 / 400, abs=1e-4)

    assert out["resolvedBottomText"] == "hinauf."
    assert out["resolvedBottomOffset"] == 7
    assert out["blockedJumpIsNull"] is True


def test_reader_context_sentence_extraction_and_dehyphenation(client):
    c, _ = client
    html = c.get("/reader/").text
    scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, re.DOTALL)
    assert len(scripts) >= 1
    main_script = scripts[-1]

    ctx_slice = main_script[
        main_script.index("const WORD_CHAR_RE =")
        : main_script.index("function getEdgeTextNode(")
    ]
    dom_slice = main_script[
        main_script.index("function extractDomTextAndRangeOffsets(")
        : main_script.index("function getEdgeTextNode(")
    ]
    # Remove duplicate if ctx_slice already contains dom_slice
    if "function extractDomTextAndRangeOffsets(" in ctx_slice:
        dom_slice = ""

    node_code = f"""
{ctx_slice}
{dom_slice}

// 1. Dehyphenation: Gesundheits-\\nfragen -> Gesundheitsfragen, suspended hyphen preserved
const dehyph1 = dehyphenateGermanText('Viele Patienten haben Gesundheits-\\nfragen im Alltag.');
const dehyph2 = dehyphenateGermanText('Es gibt viele Gesundheits-\\nund Sozialfragen.');

// 2. Sentence extraction with German abbreviations & ordinal dates intact
const multiSent = 'Am 12. Mai sprach Dr. Müller z. B. über Sport. Das Interesse richtet sich auf Krankheiten. Viele zweifeln daran, dass diese Portale stimmen.';
const sRichtet = extractSentenceFromText(multiSent, 'richtet');
const sDr = extractSentenceFromText(multiSent, 'Müller');

// 3. Missing punctuation fallback (~250 chars before & after)
const leftWords = Array.from({{ length: 65 }}, (_, i) => `WortL${{i}}`).join(' ');
const rightWords = Array.from({{ length: 65 }}, (_, i) => `WortR${{i}}`).join(' ');
const noPunct = `${{leftWords}} Zielwort ${{rightWords}}`;
const sNoPunct = extractSentenceFromText(noPunct, 'Zielwort');
const targetPos = sNoPunct.indexOf('Zielwort');

// 4. DOM .textLayer extraction: repeated word ('an') picks EXACT clicked occurrence + joins hyphenated line-break
function makeTextLayerSpan(txt, rect) {{
  const tn = {{ nodeType: 3, nodeValue: txt }};
  const el = {{
    nodeType: 1,
    tagName: 'SPAN',
    classList: {{ contains: () => false }},
    dataset: {{}},
    childNodes: [tn],
    getAttribute: () => null,
    getBoundingClientRect: () => rect,
  }};
  tn.parentElement = el;
  return {{ el, tn }};
}}

const s1 = makeTextLayerSpan('Die Zahl steigt an.', {{ left: 10, top: 10, right: 140, bottom: 26, width: 130, height: 16 }});
const s2 = makeTextLayerSpan('Viele Nutzer klicken', {{ left: 10, top: 40, right: 150, bottom: 56, width: 140, height: 16 }});
const s3a = makeTextLayerSpan('Gesund', {{ left: 156, top: 40, right: 205, bottom: 56, width: 49, height: 16 }});
const s3b = makeTextLayerSpan('heits-', {{ left: 205, top: 40, right: 245, bottom: 56, width: 40, height: 16 }});
const s4 = makeTextLayerSpan('portale', {{ left: 10, top: 62, right: 65, bottom: 78, width: 55, height: 16 }});
const s5 = makeTextLayerSpan('an.', {{ left: 71, top: 62, right: 92, bottom: 78, width: 21, height: 16 }});
const eoc = {{ nodeType: 1, tagName: 'DIV', classList: {{ contains: (c) => c === 'endOfContent' }}, childNodes: [] }};

const textLayerEl = {{
  nodeType: 1,
  tagName: 'DIV',
  classList: {{ contains: () => false }},
  childNodes: [s1.el, s2.el, s3a.el, s3b.el, s4.el, s5.el, eoc],
  getAttribute: () => null,
}};

const clickedAnRange = {{
  startContainer: s5.tn,
  startOffset: 0,
  endContainer: s5.tn,
  endOffset: 2,
}};
const exactCtxForSecondAn = extractRangeSentenceContext(textLayerEl, clickedAnRange, 'an', {{ isPdfTextLayer: true }});

const clickedFirstAnRange = {{
  startContainer: s1.tn,
  startOffset: 16,
  endContainer: s1.tn,
  endOffset: 18,
}};
const exactCtxForFirstAn = extractRangeSentenceContext(textLayerEl, clickedFirstAnRange, 'an', {{ isPdfTextLayer: true }});

console.log(JSON.stringify({{
  dehyph1,
  dehyph2,
  sRichtet,
  sDr,
  sNoPunctLen: sNoPunct.length,
  beforeTargetLen: targetPos,
  afterTargetLen: sNoPunct.length - (targetPos + 'Zielwort'.length),
  exactCtxForSecondAn,
  exactCtxForFirstAn,
}}));
"""
    run = subprocess.run(["node", "-"], input=node_code, text=True, capture_output=True)
    assert run.returncode == 0, f"Context extraction Node test error:\n{run.stderr}"
    out = json.loads(run.stdout)

    assert out["dehyph1"] == "Viele Patienten haben Gesundheitsfragen im Alltag."
    assert out["dehyph2"] == "Es gibt viele Gesundheits- und Sozialfragen."
    assert out["sRichtet"] == "Das Interesse richtet sich auf Krankheiten."
    assert out["sDr"] == "Am 12. Mai sprach Dr. Müller z. B. über Sport."
    assert 180 <= out["beforeTargetLen"] <= 260
    assert 180 <= out["afterTargetLen"] <= 260
    assert out["exactCtxForSecondAn"] == "Viele Nutzer klicken Gesundheitsportale an."
    assert out["exactCtxForFirstAn"] == "Die Zahl steigt an."


def test_reader_popup_display_lemma_copy_button_and_context_cache(client):
    c, _ = client
    html = c.get("/reader/").text
    scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, re.DOTALL)
    main_script = scripts[-1]

    pop_slice = main_script[
        main_script.index("function closePopover(")
        : main_script.index("function hitTestPdfHighlight(")
    ]
    copy_slice = main_script[
        main_script.index("async function copyTextToClipboardSafe(")
        : main_script.index("async function jumpToExamHighlight(")
    ]
    click_slice = main_script[
        main_script.index("readerPopover.addEventListener('click',")
        : main_script.index("// Dismiss Popover on outside click")
    ]

    node_code = f"""
const assert = require('assert');
function dehyphenateGermanText(s) {{ return String(s || '').replace(/([A-Za-zÄÖÜäöüß]{{2,}})-[ \\t]*\\r?\\n[ \\t]*([a-zäöüß]+)/g, '$1$2'); }}
function isSingleGermanWord(s) {{ const c = String(s || '').trim(); return c && !/\\s/.test(c) ? c : ''; }}
const savedClipsStatusMap = new Map();
const wordTranslationCache = new Map();
const passageTranslationCache = new Map();
const READER_COLORS = [{{ key: 'yellow', hex: '#fde047', label: 'أصفر' }}];
function getColorEntry() {{ return READER_COLORS[0]; }}
function escHtml(v) {{ return String(v ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;'); }}
function computeWordRectsObj() {{ return []; }}
function speakGermanText() {{}}
function stopAllAudio() {{}}
function showToast() {{}}
function isPdfCleanModeActive() {{ return false; }}
let currentDoc = {{ id: 1, file_type: 'pdf' }};
let currentPage = 1;
let portalZoomScale = 1.0;
let autoTtsEnabled = false;
let popoverState = null;
let activeSelection = null;
const window = {{ innerWidth: 1280, innerHeight: 800 }};
function positionPopover() {{}}

const classSet = new Set(['hidden']);
const listeners = {{}};
const readerPopover = {{
  innerHTML: '',
  style: {{}},
  classList: {{
    add: (x) => classSet.add(x),
    remove: (x) => classSet.delete(x),
    toggle: (x, f) => (f ? classSet.add(x) : classSet.delete(x)),
    contains: (x) => classSet.has(x),
  }},
  addEventListener: (ev, fn) => {{ listeners[ev] = fn; }},
  querySelector: () => null,
}};

let clipboardCalls = [];
let execCopyCalls = [];
let useClipboardReject = false;
const navigator = {{
  clipboard: {{
    writeText: async (txt) => {{
      if (useClipboardReject) throw new Error('denied');
      clipboardCalls.push(txt);
    }},
  }},
}};
const document = {{
  createElement: () => ({{
    value: '',
    style: {{}},
    setAttribute: () => {{}},
    focus: () => {{}},
    select: () => {{}},
  }}),
  body: {{
    appendChild: (el) => {{ document._lastTa = el; }},
    removeChild: () => {{}},
  }},
  execCommand: (cmd) => {{
    if (cmd === 'copy' && document._lastTa) execCopyCalls.push(document._lastTa.value);
    return true;
  }},
}};

const fetchCalls = [];
async function fetch(url, opts) {{
  fetchCalls.push({{ url, body: JSON.parse(opts.body) }});
  return {{
    ok: true,
    status: 200,
    json: async () => ({{
      display_lemma: 'sich richten auf + A',
      lemma: 'sich richten auf + A',
      meaning_in_context: 'يتركز على',
      context_meaning_ar: 'يتركز على',
      other_meanings: ['يوجه نحو', 'يضبط'],
      other_meanings_ar: 'يوجه نحو • يضبط',
      provider: 'groq',
      cached: false,
    }}),
  }};
}}

{pop_slice}
{copy_slice}
async function applyPopoverHighlight() {{ return {{}}; }}
{click_slice}

(async () => {{
  // 1. Context-aware frontend cache key differentiates same prefix > 120 chars with different endings
  const longPrefix = 'In einem ausführlichen Bericht über moderne medizinische Informationsportale und digitale Beratung für Patienten im Alltag ';
  const k1 = makeWordLookupCacheKey('klicken', longPrefix + 'klicken sie Gesundheitsportale an.');
  const k2 = makeWordLookupCacheKey('klicken', longPrefix + 'klicken sie das Video weg.');
  assert.notStrictEqual(k1, k2);

  // 2. Open word popover -> renders display_lemma pill, meaning_in_context, other_meanings, and compact Copy button
  openWordPopover({{
    word: 'richtet',
    selectedText: 'richtet',
    pageNum: 1,
    anchorRect: {{ left: 50, right: 100, top: 100, bottom: 120, width: 50, height: 20 }},
    contextSentence: 'Das Interesse richtet sich auf Krankheiten.',
    rectsObj: [],
  }});
  await popoverState.trPromise;

  assert(readerPopover.innerHTML.includes('pop-lemma-pill'));
  assert(readerPopover.innerHTML.includes('sich richten auf + A'));
  assert(readerPopover.innerHTML.includes('يتركز على'));
  assert(readerPopover.innerHTML.includes('يوجه نحو • يضبط'));
  assert(readerPopover.innerHTML.includes('data-pop-copy="1"'));
  assert(!classSet.has('hidden'));

  // 3. Click Copy on word mode -> copies exact selectedText ('richtet'), NOT display_lemma, keeps popup open!
  await listeners.click({{
    stopPropagation: () => {{}},
    target: {{ closest: (sel) => (sel === '[data-pop-copy]' ? {{}} : null) }},
  }});
  assert.deepStrictEqual(clipboardCalls, ['richtet']);
  assert(!classSet.has('hidden'), 'Popup must stay open after Copy');
  assert(readerPopover.innerHTML.includes('تم النسخ'));
  assert(readerPopover.innerHTML.includes('is-copied'));

  // Wait ~1.3s for Copy feedback to reset cleanly
  await new Promise((r) => setTimeout(r, 1300));
  assert(!readerPopover.innerHTML.includes('تم النسخ'));

  // 4. Multi-word passage Copy with fallback execCommand when navigator.clipboard rejects
  useClipboardReject = true;
  const passageSnap = {{
    mode: 'passage',
    sourceType: 'document',
    selectedText: 'klicken Gesundheitsportale an',
    text_de: 'klicken Gesundheitsportale an',
    anchorRect: {{ left: 50, right: 200, top: 100, bottom: 120, width: 150, height: 20 }},
    trStatus: 'done',
    trData: {{ translation_ar: 'ينقرون على البوابات الصحية', provider: 'groq', cached: false }},
  }};
  activeSelection = passageSnap;
  popoverState = passageSnap;
  renderPopover();
  assert(readerPopover.innerHTML.includes('data-pop-copy="1"'));

  await listeners.click({{
    stopPropagation: () => {{}},
    target: {{ closest: (sel) => (sel === '[data-pop-copy]' ? {{}} : null) }},
  }});
  assert.deepStrictEqual(execCopyCalls, ['klicken Gesundheitsportale an']);
  assert(!classSet.has('hidden'));
  closePopover();

  console.log('POPUP_COPY_AND_LEMMA_OK');
}})().catch((e) => {{
  console.error(e);
  process.exit(1);
}});
"""
    run = subprocess.run(["node", "-"], input=node_code, text=True, capture_output=True)
    assert run.returncode == 0, f"Popup Node test error:\n{run.stderr}"
    assert "POPUP_COPY_AND_LEMMA_OK" in run.stdout


def test_groq_context_verb_frames_and_safe_cache_api(client, monkeypatch):
    from unittest.mock import AsyncMock
    from app.db import context_translation_cache_key, get_db
    from app.services import fast_media as fm

    c, _ = client
    with get_db() as conn:
        conn.execute("DELETE FROM context_word_translations")

    sent_a = "Das Interesse richtet sich auf Krankheiten."
    sent_b = "Er richtet das neue Zimmer gemütlich ein."
    sent_c = "Viele Nutzer klicken Gesundheits-\nportale an."

    async def fake_groq(word: str, context_sentence: str):
        norm_ctx = fm._clean_text(fm._dehyphenate_german_text(context_sentence))
        if word == "richtet" and "auf Krankheiten" in norm_ctx:
            return {
                "display_lemma": "sich richten auf + A",
                "lemma": "sich richten auf + A",
                "meaning_in_context": "يتركز على",
                "context_meaning_ar": "يتركز على",
                "other_meanings": ["يوجه نحو", "يضبط"],
                "other_meanings_ar": "يوجه نحو • يضبط",
            }
        if word == "richtet" and "ein." in norm_ctx:
            return {
                "display_lemma": "ein|richten",
                "lemma": "ein|richten",
                "meaning_in_context": "يُجهز / يؤثث",
                "context_meaning_ar": "يُجهز / يؤثث",
                "other_meanings": ["يؤسس"],
                "other_meanings_ar": "يؤسس",
            }
        if word in ("klicken", "an") and "Gesundheitsportale" in norm_ctx:
            return {
                "display_lemma": "an|klicken",
                "lemma": "an|klicken",
                "meaning_in_context": "ينقر على",
                "context_meaning_ar": "ينقر على",
                "other_meanings": ["يضغط"],
                "other_meanings_ar": "يضغط",
            }
        return None

    groq_mock = AsyncMock(side_effect=fake_groq)
    monkeypatch.setattr(fm, "_call_groq_context_meaning", groq_mock)

    try:
        # 1. Reflexive + prepositional frame
        r1 = c.post("/api/translate/quick", json={"text": "richtet", "context_sentence": sent_a})
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["display_lemma"] == "sich richten auf + A"
        assert d1["lemma"] == "sich richten auf + A"
        assert d1["meaning_in_context"] == "يتركز على"
        assert d1["other_meanings"] == ["يوجه نحو", "يضبط"]
        assert d1["cached"] is False

        # 2. Same word 'richtet' in different sentence MUST NOT collide in SQLite cache!
        r2 = c.post("/api/translate/quick", json={"text": "richtet", "context_sentence": sent_b})
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["display_lemma"] == "ein|richten"
        assert d2["meaning_in_context"] == "يُجهز / يؤثث"
        assert d2["cached"] is False
        assert groq_mock.await_count == 2

        # 3. Repeat sent_a -> hits SQLite cache with 0 extra Groq calls
        r1_hit = c.post("/api/translate/quick", json={"text": "richtet", "context_sentence": sent_a})
        assert r1_hit.status_code == 200
        d1_hit = r1_hit.json()
        assert d1_hit["cached"] is True
        assert d1_hit["display_lemma"] == "sich richten auf + A"
        assert d1_hit["other_meanings"] == ["يوجه نحو", "يضبط"]
        assert groq_mock.await_count == 2

        # 4. Dehyphenated context + separable prefix click
        r3 = c.post("/api/translate/quick", json={"text": "an", "context_sentence": sent_c})
        assert r3.status_code == 200
        d3 = r3.json()
        assert d3["display_lemma"] == "an|klicken"
        assert d3["meaning_in_context"] == "ينقر على"

        ck1, _, _ = context_translation_cache_key("richtet", sent_a)
        ck2, _, _ = context_translation_cache_key("richtet", sent_b)
        assert ck1 != ck2
    finally:
        with get_db() as conn:
            conn.execute("DELETE FROM context_word_translations")


def test_prepositional_verb_and_wo_da_symmetric_resolution_and_save_handoff(client, monkeypatch):
    from unittest.mock import AsyncMock
    from app.db import get_db
    from app.services import fast_media as fm
    from app.services.reader_service import resolve_contextual_german_target

    c, _ = client
    with get_db() as conn:
        conn.execute("DELETE FROM context_word_translations")

    # 1. Symmetric wo-/da- + prepositional verb resolution (clicking woran OR leiden)
    sent_diabetes = "Viele Menschen bekommen heute Diabetes, woran so viele junge Erwachsene leider leiden."
    res_woran = resolve_contextual_german_target("woran", sent_diabetes)
    res_leiden = resolve_contextual_german_target("leiden", sent_diabetes)
    for res, expected_surf in ((res_woran, "woran"), (res_leiden, "leiden")):
        assert res["matched"] is True
        assert res["save_word"] == "leiden an"
        assert res["case_tag"] == "+ D"
        assert res["pronominal_note"] == "Woran? / daran"
        assert res["display_lemma"] == "leiden an + D"
        assert res["surface_form"] == expected_surf

    # 2. Broad German prepositional & separable verbs symmetrically
    cases = [
        ("Worüber", "Worüber sprechen wir im Kurs?", "sprechen über", "+ A", "Worüber? / darüber"),
        ("sprechen", "Worüber sprechen wir im Kurs?", "sprechen über", "+ A", "Worüber? / darüber"),
        ("Wofür", "Wofür interessierst du dich besonders?", "sich interessieren für", "+ A", "Wofür? / dafür"),
        ("interessierst", "Wofür interessierst du dich besonders?", "sich interessieren für", "+ A", "Wofür? / dafür"),
        ("Womit", "Womit beschäftigst du dich am Abend?", "sich beschäftigen mit", "+ D", "Womit? / damit"),
        ("beschäftigst", "Womit beschäftigst du dich am Abend?", "sich beschäftigen mit", "+ D", "Womit? / damit"),
        ("davon", "Der Ausflug hängt davon ab, ob die Sonne scheint.", "abhängen von", "+ D", "Wovon? / davon"),
        ("hängt", "Der Ausflug hängt davon ab, ob die Sonne scheint.", "abhängen von", "+ D", "Wovon? / davon"),
        ("teil", "Ich nehme aktiv am Kurs teil.", "teilnehmen an", "+ D", ""),
        ("nehme", "Ich nehme aktiv am Kurs teil.", "teilnehmen an", "+ D", ""),
        ("klicken", "Viele Nutzer klicken Gesundheitsportale an.", "anklicken", "", ""),
        ("an", "Viele Nutzer klicken Gesundheitsportale an.", "anklicken", "", ""),
        ("Woran", "Woran denkst du gerade?", "denken an", "+ A", "Woran? / daran"),
    ]
    for clicked, sent, exp_word, exp_case, exp_pnote in cases:
        got = resolve_contextual_german_target(clicked, sent)
        assert got["matched"] is True, f"Expected match for {clicked!r} in {sent!r}"
        assert got["save_word"] == exp_word, (clicked, got)
        assert got["case_tag"] == exp_case, (clicked, got)
        if exp_pnote:
            assert got["pronominal_note"] == exp_pnote, (clicked, got)

    # 3. Strict false-positive guards (standalone woran/womit without governing prep verb, spatial/temporal adjuncts)
    for clicked, sent in (
        ("Woran", "Woran?"),
        ("Womit", "Womit schreibst du heute?"),
        ("auf", "Das Buch liegt auf dem Tisch."),
        ("liegt", "Das Buch liegt auf dem Tisch."),
        ("am", "Sie arbeitet am Montag im Büro."),
        ("arbeitet", "Sie arbeitet am Montag im Büro."),
    ):
        fp = resolve_contextual_german_target(clicked, sent)
        assert fp["matched"] is False, f"Unexpected false positive for {clicked!r} in {sent!r}: {fp}"

    # 4. End-to-end /api/translate/quick merges local wo-/da- resolution even if Groq returned bare 'woran'
    async def fake_groq_woran(word: str, context_sentence: str):
        return {
            "display_lemma": word,
            "lemma": word,
            "meaning_in_context": "يعاني من",
            "context_meaning_ar": "يعاني من",
            "other_meanings": ["يتألم من"],
            "other_meanings_ar": "يتألم من",
        }

    monkeypatch.setattr(fm, "_call_groq_context_meaning", AsyncMock(side_effect=fake_groq_woran))
    try:
        r_api = c.post("/api/translate/quick", json={"text": "woran", "context_sentence": sent_diabetes})
        assert r_api.status_code == 200
        d_api = r_api.json()
        assert d_api["save_word"] == "leiden an"
        assert d_api["case_tag"] == "+ D"
        assert d_api["pronominal_note"] == "Woran? / daran"
        assert d_api["surface_form"] == "woran"
        assert d_api["display_lemma"] == "leiden an + D"
    finally:
        with get_db() as conn:
            conn.execute("DELETE FROM context_word_translations")

    # 5. Reader.html popover preview, clean TTS ('leiden an'), and saveToCoachClips handoff (Node test)
    html = c.get("/reader/").text
    scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, re.DOTALL)
    main_script = scripts[-1]
    save_slice = main_script[
        main_script.index("async function saveToCoachClips(")
        : main_script.index("// PDF.js Lazy Loader")
    ]
    pop_slice = main_script[
        main_script.index("function closePopover(")
        : main_script.index("function hitTestPdfHighlight(")
    ]
    copy_slice = main_script[
        main_script.index("async function copyTextToClipboardSafe(")
        : main_script.index("async function jumpToExamHighlight(")
    ]
    click_slice = main_script[
        main_script.index("readerPopover.addEventListener('click',")
        : main_script.index("// Dismiss Popover on outside click")
    ]

    node_code = f"""
const assert = require('assert');
function dehyphenateGermanText(s) {{ return String(s || ''); }}
function isSingleGermanWord(s) {{ const c = String(s || '').trim(); return c && !/\\s/.test(c) ? c : ''; }}
const savedClipsStatusMap = new Map();
const wordTranslationCache = new Map();
const passageTranslationCache = new Map();
const READER_COLORS = [{{ key: 'yellow', hex: '#fde047', label: 'أصفر' }}];
function getColorEntry() {{ return READER_COLORS[0]; }}
function escHtml(v) {{ return String(v ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;'); }}
function computeWordRectsObj() {{ return []; }}
const spokenArgs = [];
function speakGermanText(t) {{ spokenArgs.push(t); }}
function stopAllAudio() {{}}
function showToast() {{}}
function isPdfCleanModeActive() {{ return false; }}
let currentDoc = {{ id: 7, title: 'B2 Buch', file_type: 'pdf' }};
let currentPage = 1;
let portalZoomScale = 1.0;
let autoTtsEnabled = false;
let popoverState = null;
let activeSelection = null;
const window = {{ innerWidth: 1280, innerHeight: 800, parent: null, location: {{ origin: 'http://127.0.0.1:8095' }} }};
const localStorage = {{ setItem: () => {{}} }};
function positionPopover() {{}}
const classSet = new Set(['hidden']);
const listeners = {{}};
const readerPopover = {{
  innerHTML: '',
  style: {{}},
  classList: {{
    add: (x) => classSet.add(x),
    remove: (x) => classSet.delete(x),
    toggle: (x, f) => (f ? classSet.add(x) : classSet.delete(x)),
    contains: (x) => classSet.has(x),
  }},
  addEventListener: (ev, fn) => {{ listeners[ev] = fn; }},
  querySelector: () => null,
}};
const postedClips = [];
let hlCalls = 0;
async function applyPopoverHighlight(snap, color) {{ hlCalls++; return {{ created: {{ id: 99, page_num: 1 }} }}; }}
async function fetch(url, opts) {{
  const body = opts && opts.body ? JSON.parse(opts.body) : null;
  if (url === '/api/translate/quick') {{
    return {{
      ok: true,
      status: 200,
      json: async () => ({{
        display_lemma: 'leiden an + D',
        lemma: 'leiden an + D',
        save_word: 'leiden an',
        case_tag: '+ D',
        pronominal_note: 'Woran? / daran',
        surface_form: 'woran',
        meaning_in_context: 'يعاني من',
        context_meaning_ar: 'يعاني من',
        other_meanings: ['يتحمل'],
        other_meanings_ar: 'يتحمل',
        provider: 'groq',
        cached: false,
      }}),
    }};
  }}
  if (url === '/api/clips') {{
    postedClips.push(body);
    return {{ ok: true, status: 200, json: async () => ({{ id: 200, text: body.text, surface_form: body.surface_form, is_special: false }}) }};
  }}
  throw new Error('Unexpected url: ' + url);
}}
{save_slice}
{pop_slice}
{copy_slice}
{click_slice}

(async () => {{
  openWordPopover({{
    word: 'woran',
    selectedText: 'woran',
    pageNum: 1,
    anchorRect: {{ left: 50, right: 100, top: 100, bottom: 120, width: 50, height: 20 }},
    contextSentence: 'Viele Menschen bekommen heute Diabetes, woran so viele junge Erwachsene leider leiden.',
    rectsObj: [],
  }});
  await popoverState.trPromise;

  assert(readerPopover.innerHTML.includes('leiden an + D'));
  assert(readerPopover.innerHTML.includes('pop-save-preview'));
  assert(readerPopover.innerHTML.includes('Woran? / daran'));

  // TTS button speaks clean 'leiden an' without '+ D'
  await listeners.click({{
    stopPropagation: () => {{}},
    target: {{ closest: (sel) => (sel === '[data-pop-tts]' ? {{}} : null) }},
  }});
  assert.strictEqual(spokenArgs[0], 'leiden an');

  // Clipboard save applies yellow highlight AND sends canonical 'leiden an' + '+ D' + 'woran' + context_sentence
  await listeners.click({{
    stopPropagation: () => {{}},
    target: {{ closest: (sel) => (sel === '[data-pop-clip]' ? {{ getAttribute: () => '0' }} : null) }},
  }});
  await new Promise((r) => setTimeout(r, 30));
  assert.strictEqual(hlCalls, 1);
  assert.strictEqual(postedClips.length, 1);
  assert.strictEqual(postedClips[0].text, 'leiden an');
  assert.strictEqual(postedClips[0].resolved_word, 'leiden an');
  assert.strictEqual(postedClips[0].case_tag, '+ D');
  assert.strictEqual(postedClips[0].pronominal_note, 'Woran? / daran');
  assert.strictEqual(postedClips[0].surface_form, 'woran');
  assert(postedClips[0].context_sentence.includes('Diabetes, woran'));
  console.log('READER_PREP_HANDOFF_OK');
}})().catch((e) => {{
  console.error(e);
  process.exit(1);
}});
"""
    run = subprocess.run(["node", "-"], input=node_code, text=True, capture_output=True)
    assert run.returncode == 0, f"Reader prep handoff Node test error:\n{run.stderr}"
    assert "READER_PREP_HANDOFF_OK" in run.stdout


def test_notebook_rich_html_sanitization_preserves_formatting_and_blocks_xss():
    from app.services import reader_notebook as rn_mod

    raw = (
        '<h2 dir="rtl" style="color: #4f46e5; text-align: right;">جدول القواعد</h2>'
        '<script>alert("xss")</script>'
        '<iframe src="https://evil.example"></iframe>'
        '<table border="1" style="border-collapse: collapse; width: 100%;">'
        '<thead><tr><th style="background-color: #fef08a; color: #1e293b;">الأداة</th></tr></thead>'
        '<tbody><tr><td onclick="evil()" style="color: #b91c1c; font-weight: bold;">'
        'obwohl <mark class="nb-word-hl" data-nb-hl="pink" style="--nb-hl-bg: rgba(249, 168, 212, 0.68); --nb-hl-border: #ec4899;">رغم أن</mark>'
        '</td></tr></tbody></table>'
        '<ul dir="ltr"><li><span style="background: url(javascript:alert(1)); color: green;">safe</span></li></ul>'
        '<img src="data:image/png;base64,iVBORw0KGgo=" onerror="alert(2)" alt="ok">'
        '<a href="javascript:alert(3)">bad</a>'
        '<a href="https://example.com/grammar">link</a>'
    )
    cleaned = rn_mod.sanitize_rich_notebook_html(raw)
    low = cleaned.lower()
    assert "<script" not in low
    assert "alert(" not in low
    assert "<iframe" not in low
    assert "onclick" not in low
    assert "onerror" not in low
    assert "javascript:" not in low
    assert "url(" not in low

    # Exact visual formatting MUST remain intact
    assert '<h2 dir="rtl"' in cleaned
    assert "color: #4f46e5" in cleaned
    assert "<table" in cleaned and "<thead>" in cleaned and "<tbody>" in cleaned
    assert "background-color: #fef08a" in cleaned
    assert "font-weight: bold" in cleaned
    assert 'class="nb-word-hl"' in cleaned
    assert 'data-nb-hl="pink"' in cleaned
    assert "--nb-hl-bg: rgba(249, 168, 212, 0.68)" in cleaned
    assert "--nb-hl-border: #ec4899" in cleaned
    assert '<ul dir="ltr">' in cleaned
    assert "color: green" in cleaned
    assert 'href="https://example.com/grammar"' in cleaned
    assert 'target="_blank"' in cleaned


def test_notebook_rules_and_notes_crud_dedup_search_filter_reorder_and_highlights(client):
    c, _reader_dir = client
    from app.db import get_db

    with get_db() as conn:
        conn.execute("DELETE FROM reader_notebook_drawings")
        conn.execute("DELETE FROM reader_lesen_rules")
        conn.execute("DELETE FROM reader_personal_notes")

    try:
        # 1. Create 3 Lesen rules with exact visual formatting & linked green/yellow evidence
        ev_html = (
            '<div class="lk-scan-row lk-scan-green"><span>🟢 النص:</span>'
            '<mark class="lk-green lk-soft-sentence">Man sollte <span class="inline-trig-green">keinesfalls</span> warten.</mark></div>'
            '<div class="lk-scan-row lk-scan-yellow"><span>🟡 الإجابة:</span>'
            '<mark class="lk-yellow lk-soft-sentence">Es ist <span class="inline-trig-yellow">verboten</span>.</mark></div>'
        )
        r1_res = c.post(
            "/api/reader/notebook/rules",
            json={
                "source_key": "analysis:10:q:14",
                "doc_id": 5,
                "doc_title": "Werkstatt B2",
                "analysis_id": 10,
                "q_num": 14,
                "modelltest_num": 2,
                "teil_tag": "Teil 2",
                "meta_label": "MT2 • Teil 2 • ص122 • س14",
                "reliability_tier": "trick_100",
                "rule_html": '<strong>🟣 القاعدة:</strong> <span>النفي القاطع <mark class="nb-word-hl" data-nb-hl="yellow" style="--nb-hl-bg: rgba(254, 240, 138, 0.72); --nb-hl-border: #eab308;">keinesfalls</mark> يحسم المنع</span>',
                "evidence_html": ev_html,
                "include_evidence": True,
                "personal_note_html": '<p dir="rtl">مثال: <strong>keineswegs</strong> نفس الفكرة</p>',
            },
        )
        assert r1_res.status_code == 200
        assert "no-store" in r1_res.headers.get("cache-control", "")
        r1 = r1_res.json()
        assert r1["already_saved"] is False
        assert r1["teil_tag"] == "Teil 2"
        assert "inline-trig-green" in r1["evidence_html"]
        assert "inline-trig-yellow" in r1["evidence_html"]
        assert 'class="nb-word-hl"' in r1["rule_html"]

        # Sensible deduplication: clicking twice on the same question's rule doesn't duplicate
        r1_dup = c.post(
            "/api/reader/notebook/rules",
            json={
                "source_key": "analysis:10:q:14",
                "doc_id": 5,
                "q_num": 14,
                "teil_tag": "Teil 2",
                "rule_html": "<strong>🟣 القاعدة:</strong> مكرر",
            },
        )
        assert r1_dup.status_code == 200
        assert r1_dup.json()["already_saved"] is True
        assert r1_dup.json()["id"] == r1["id"]

        r2 = c.post(
            "/api/reader/notebook/rules",
            json={
                "source_key": "analysis:11:q:3",
                "teil_tag": "Teil 1",
                "meta_label": "Teil 1 • ص10 • س3",
                "rule_html": "<strong>🟣 القاعدة:</strong> <span>راقب الضمير العائد</span>",
                "include_evidence": False,
            },
        ).json()
        r3 = c.post(
            "/api/reader/notebook/rules",
            json={
                "teil_tag": "Teil 2",
                "meta_label": "قاعدة يدوية",
                "rule_html": "<strong>🟣 القاعدة:</strong> <span>التضاد بـ jedoch</span>",
            },
        ).json()

        # Filter & search
        f_t2 = c.get("/api/reader/notebook/rules", params={"teil_tag": "Teil 2"}).json()
        assert f_t2["total"] == 2
        f_q = c.get("/api/reader/notebook/rules", params={"q": "keineswegs"}).json()
        assert f_q["total"] == 1 and f_q["items"][0]["id"] == r1["id"]

        # Update under-rule personal note & toggle evidence
        upd_r1 = c.patch(
            f"/api/reader/notebook/rules/{r1['id']}",
            json={
                "include_evidence": False,
                "personal_note_html": '<p>تحديث <mark class="nb-word-hl" data-nb-hl="green" style="--nb-hl-bg: rgba(134, 239, 172, 0.68); --nb-hl-border: #22c55e;">جديد</mark></p>',
            },
        )
        assert upd_r1.status_code == 200
        assert upd_r1.json()["include_evidence"] is False
        assert 'data-nb-hl="green"' in upd_r1.json()["personal_note_html"]

        # Drag-and-drop reorder persistence for rules
        reord_r = c.post(
            "/api/reader/notebook/rules/reorder",
            json={"ordered_ids": [r3["id"], r1["id"], r2["id"]]},
        )
        assert reord_r.status_code == 200
        listed_rules = c.get("/api/reader/notebook/rules").json()["items"]
        assert [x["id"] for x in listed_rules] == [r3["id"], r1["id"], r2["id"]]

        # 2. Personal Rich Notes CRUD + exact formatting + reorder
        n1 = c.post(
            "/api/reader/notebook/notes",
            json={
                "title": "أدوات الربط",
                "category_tag": "جرامر",
                "body_html": '<table><tr><td style="background-color:#dbeafe; color:#1e3a8a;">obwohl</td><td>رغم أن</td></tr></table>',
            },
        ).json()
        n2 = c.post(
            "/api/reader/notebook/notes",
            json={
                "title": "ملاحظات قراءة",
                "category_tag": "قراءة",
                "body_html": '<ul dir="rtl"><li><b>انتبه</b> للعناوين</li></ul>',
            },
        ).json()
        n3 = c.post(
            "/api/reader/notebook/notes",
            json={
                "title": "اختصارات",
                "category_tag": "تريكات",
                "body_html": '<p><mark class="nb-word-hl" data-nb-hl="blue" style="--nb-hl-bg: rgba(125, 211, 252, 0.68); --nb-hl-border: #0284c7;">wichtig</mark></p>',
            },
        ).json()

        assert "background-color:#dbeafe" in n1["body_html"] or "background-color: #dbeafe" in n1["body_html"]
        assert c.get("/api/reader/notebook/notes", params={"category_tag": "جرامر"}).json()["total"] == 1
        assert c.get("/api/reader/notebook/notes", params={"q": "obwohl"}).json()["total"] == 1

        # Reorder notes and verify exact persistence
        c.post("/api/reader/notebook/notes/reorder", json={"ordered_ids": [n2["id"], n3["id"], n1["id"]]})
        listed_notes = c.get("/api/reader/notebook/notes").json()["items"]
        assert [x["id"] for x in listed_notes] == [n2["id"], n3["id"], n1["id"]]

        # Summary counts
        summ = c.get("/api/reader/notebook/summary").json()
        assert summ == {"rules_count": 3, "notes_count": 3, "total_count": 6}

        # 3. Per-Card Freehand Drawings anchored to exact cards across reorder + cascade delete
        d_rule = c.post(
            "/api/reader/notebook/drawings",
            json={
                "target_type": "rule",
                "target_id": r1["id"],
                "tool": "pen",
                "color": "red",
                "stroke_width": 0.006,
                "opacity": 1.0,
                "points": [[0.1, 0.2], [0.4, 0.5]],
            },
        )
        assert d_rule.status_code == 200
        d_rule_id = d_rule.json()["id"]

        d_note = c.post(
            "/api/reader/notebook/drawings",
            json={
                "target_type": "note",
                "target_id": n1["id"],
                "tool": "ellipse",
                "color": "indigo",
                "stroke_width": 0.008,
                "opacity": 0.9,
                "points": [[0.2, 0.2], [0.7, 0.6]],
            },
        )
        assert d_note.status_code == 200
        d_note_id = d_note.json()["id"]

        # Reject invalid target_type / nonexistent target_id
        assert c.post(
            "/api/reader/notebook/drawings",
            json={"target_type": "invalid", "target_id": 1, "tool": "pen", "color": "red", "points": [[0.1, 0.1]]},
        ).status_code == 400
        assert c.post(
            "/api/reader/notebook/drawings",
            json={"target_type": "rule", "target_id": 999999, "tool": "pen", "color": "red", "points": [[0.1, 0.1]]},
        ).status_code == 404

        # Reorder rules & notes again and verify highlights AND drawings stay strictly attached to r1 and n1!
        c.post("/api/reader/notebook/rules/reorder", json={"ordered_ids": [r2["id"], r3["id"], r1["id"]]})
        c.post("/api/reader/notebook/notes/reorder", json={"ordered_ids": [n1["id"], n2["id"], n3["id"]]})

        rules_after = c.get("/api/reader/notebook/rules").json()["items"]
        assert [x["id"] for x in rules_after] == [r2["id"], r3["id"], r1["id"]]
        r1_after = [x for x in rules_after if x["id"] == r1["id"]][0]
        assert 'data-nb-hl="yellow"' in r1_after["rule_html"]
        assert 'data-nb-hl="green"' in r1_after["personal_note_html"]
        assert r1_after["drawings_count"] == 1

        draws_r1 = c.get("/api/reader/notebook/drawings", params={"target_type": "rule", "target_id": r1["id"]}).json()["items"]
        assert len(draws_r1) == 1 and draws_r1[0]["id"] == d_rule_id
        draws_n1 = c.get("/api/reader/notebook/drawings", params={"target_type": "note", "target_id": n1["id"]}).json()["items"]
        assert len(draws_n1) == 1 and draws_n1[0]["id"] == d_note_id

        # Clear note drawings via query endpoint
        clr_res = c.delete("/api/reader/notebook/drawings", params={"target_type": "note", "target_id": n1["id"]})
        assert clr_res.status_code == 200 and clr_res.json()["deleted"] == 1
        assert c.get("/api/reader/notebook/drawings", params={"target_type": "note", "target_id": n1["id"]}).json()["total"] == 0

        # Delete rule r1 -> cascade deletes its drawings
        assert c.delete(f"/api/reader/notebook/rules/{r1['id']}").status_code == 200
        assert c.get("/api/reader/notebook/drawings", params={"target_type": "rule", "target_id": r1["id"]}).json()["total"] == 0
    finally:
        with get_db() as conn:
            conn.execute("DELETE FROM reader_notebook_drawings")
            conn.execute("DELETE FROM reader_lesen_rules")
            conn.execute("DELETE FROM reader_personal_notes")


def test_reader_html_notebook_js_syntax_and_markup_contract(client):
    c, _reader_dir = client
    html = c.get("/reader/").text
    for marker in (
        'id="btn-notebook-hub"',
        'id="notebook-drawer"',
        'id="nb-hl-popover"',
        'id="btn-nb-tab-rules"',
        'id="btn-nb-tab-notes"',
        'id="nb-format-toolbar"',
        'id="nb-draw-bar"',
        'id="btn-nb-wide-toggle"',
        "captureLesenQuestionRuleToNotebook",
        "sanitizePastedRichHtmlClient",
        "applyNotebookWordHighlight",
        "removeNotebookWordHighlight",
        "reorderNotebookListIds",
        "commitNotebookDrawingStroke",
    ):
        assert marker in html, f"Missing Notebook Hub marker in reader.html: {marker}"

    scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, re.DOTALL)
    assert scripts
    for s in scripts:
        chk = subprocess.run(["node", "--check", "-"], input=s, text=True, capture_output=True)
        assert chk.returncode == 0, f"reader.html JS syntax error:\n{chk.stderr}"

    main_script = scripts[-1]
    css_san_start = main_script.index("const _NB_DROP_TAGS =")
    css_san_end = main_script.index("function sanitizeNodeIntoFragment(", css_san_start)
    css_san_slice = main_script[css_san_start:css_san_end]
    node_run = subprocess.run(
        [
            "node",
            "-",
        ],
        input=f"""
const assert = require('assert');
{css_san_slice}
assert.strictEqual(
  sanitizeInlineStyleClient('color: #4f46e5; background-color: #fef08a; background: url(javascript:alert(1)); font-weight: 800;'),
  'color: #4f46e5; background-color: #fef08a; font-weight: 800'
);
assert.strictEqual(
  sanitizeInlineStyleClient('--nb-hl-bg: rgba(254, 240, 138, 0.72); --nb-hl-border: #eab308;'),
  '--nb-hl-bg: rgba(254, 240, 138, 0.72); --nb-hl-border: #eab308'
);
console.log('NB_STYLE_SAN_OK');
""",
        text=True,
        capture_output=True,
    )
    assert node_run.returncode == 0, f"Node sanitizer test failed:\n{node_run.stderr}"
    assert "NB_STYLE_SAN_OK" in node_run.stdout

    # Portal Daftr shortcut hooks & count sync
    for sync_tok in (
        "de_coach_open_notebook_drawer",
        "de_coach_close_notebook_drawer",
        "de_coach_open_notebook_on_load",
        "de_coach_notebook_updated",
        "de_coach_notebook_mode_state",
        "notifyParentNotebookUpdated",
    ):
        assert sync_tok in html, f"Missing portal Daftr sync hook in reader.html: {sync_tok}"


def _build_rich_synthetic_docx_bytes() -> bytes:
    import io as _io
    import zipfile as _zipfile

    content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
  <Override PartName="/word/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>
</Types>"""
    root_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>"""
    doc_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rIdStyles" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
  <Relationship Id="rIdTheme" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="theme/theme1.xml"/>
</Relationships>"""
    theme_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="Office">
  <a:themeElements>
    <a:clrScheme name="Office">
      <a:dk1><a:srgbClr val="000000"/></a:dk1>
      <a:lt1><a:srgbClr val="FFFFFF"/></a:lt1>
      <a:accent1><a:srgbClr val="1F4E79"/></a:accent1>
      <a:accent2><a:srgbClr val="C55A11"/></a:accent2>
    </a:clrScheme>
  </a:themeElements>
</a:theme>"""
    styles_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:style w:type="paragraph" w:styleId="Heading1">
    <w:name w:val="heading 1"/>
    <w:rPr><w:b/><w:color w:val="1F4E79" w:themeColor="accent1"/><w:sz w:val="32"/></w:rPr>
  </w:style>
</w:styles>"""
    doc_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:body>
    <w:p>
      <w:pPr><w:pStyle w:val="Heading1"/><w:shd w:val="clear" w:fill="1E3A8A"/></w:pPr>
      <w:r><w:rPr><w:color w:val="FFFFFF"/></w:rPr><w:t>Kapitel 1: Wichtig</w:t></w:r>
    </w:p>
    <w:p>
      <w:pPr><w:bidi/><w:shd w:val="clear" w:fill="FEF3C7"/><w:pBdr><w:left w:val="single" w:sz="12" w:color="F59E0B"/></w:pBdr></w:pPr>
      <w:r><w:rPr><w:rtl/><w:color w:val="92400E"/></w:rPr><w:t>قاعدة مهمة: </w:t></w:r>
      <w:r><w:rPr><w:rtl w:val="0"/><w:highlight w:val="yellow"/><w:b/><w:color w:val="DC2626"/></w:rPr><w:t>Das Haus ist groß (B2).</w:t></w:r>
      <w:r><w:rPr><w:highlight w:val="cyan"/></w:rPr><w:t xml:space="preserve"> Merke!</w:t></w:r>
    </w:p>
    <w:tbl>
      <w:tblPr>
        <w:tblBorders>
          <w:top w:val="single" w:sz="6" w:color="334155"/>
          <w:bottom w:val="single" w:sz="6" w:color="334155"/>
          <w:insideH w:val="single" w:sz="4" w:color="CBD5E1"/>
          <w:insideV w:val="single" w:sz="4" w:color="CBD5E1"/>
        </w:tblBorders>
      </w:tblPr>
      <w:tr>
        <w:trPr><w:tblHeader/></w:trPr>
        <w:tc>
          <w:tcPr><w:gridSpan w:val="2"/><w:shd w:val="clear" w:fill="DCFCE7"/></w:tcPr>
          <w:p><w:r><w:rPr><w:b/><w:color w:val="166534"/></w:rPr><w:t>Zusammenfassung Header</w:t></w:r></w:p>
        </w:tc>
      </w:tr>
      <w:tr>
        <w:tc>
          <w:tcPr><w:vMerge w:val="restart"/></w:tcPr>
          <w:p><w:r><w:t>Wort</w:t></w:r></w:p>
        </w:tc>
        <w:tc><w:p><w:r><w:t>Beispiel</w:t></w:r></w:p></w:tc>
      </w:tr>
      <w:tr>
        <w:tc><w:tcPr><w:vMerge/></w:tcPr><w:p/></w:tc>
        <w:tc><w:p><w:r><w:t>Zweite Zeile</w:t></w:r></w:p></w:tc>
      </w:tr>
    </w:tbl>
    <w:sectPr/>
  </w:body>
</w:document>"""
    buf = _io.BytesIO()
    with _zipfile.ZipFile(buf, "w", _zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", root_rels)
        zf.writestr("word/_rels/document.xml.rels", doc_rels)
        zf.writestr("word/theme/theme1.xml", theme_xml)
        zf.writestr("word/styles.xml", styles_xml)
        zf.writestr("word/document.xml", doc_xml)
    return buf.getvalue()


def test_docx_never_uses_word_com_and_supports_libreoffice_or_html_fallback(client, tmp_path, monkeypatch):
    import ast as _ast
    import io as _io
    import shutil as _shutil
    from pypdf import PdfWriter as _PdfWriter
    from app.services import reader_docx as rdocx
    from app.services import reader_service as rs

    # Guarantee Microsoft Word COM is completely removed from source code
    for mod_path in (Path(rdocx.__file__), Path(rs.__file__)):
        src = mod_path.read_text(encoding="utf-8")
        lower_no_doc = re.sub(r'""".*?"""', "", src, flags=re.S).lower()
        assert "win32com" not in lower_no_doc
        assert "docx2pdf" not in lower_no_doc
        assert "comtypes" not in lower_no_doc
        tree = _ast.parse(src)
        for node in _ast.walk(tree):
            if isinstance(node, _ast.Import):
                assert all("win32" not in a.name and "docx2pdf" not in a.name for a in node.names)

    c, reader_dir = client
    docx_bytes = _build_rich_synthetic_docx_bytes()

    # 1) When LibreOffice is unavailable -> instant high-fidelity HTML path
    monkeypatch.setattr(rs, "try_convert_docx_to_pdf_libreoffice", lambda _p: None)
    up_html = c.post(
        "/api/reader/documents",
        files={"file": ("BiDi_Farben_Übung.docx", docx_bytes, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
    )
    assert up_html.status_code == 200, up_html.text
    doc_html = up_html.json()
    assert doc_html["file_type"] == "docx"
    assert doc_html["title"] == "BiDi_Farben_Übung"

    # 2) When LibreOffice succeeds cleanly -> stored as native PDF preserving original title
    sample_pdf_src = tmp_path / "lo_mock_out.pdf"
    pw = _PdfWriter()
    pw.add_blank_page(width=595, height=842)
    with open(sample_pdf_src, "wb") as fh:
        pw.write(fh)

    def _fake_lo(src_docx: Path):
        out_dir = tmp_path / "lo_temp_dir"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_pdf = out_dir / f"{src_docx.stem}.pdf"
        _shutil.copyfile(sample_pdf_src, out_pdf)
        return out_pdf

    monkeypatch.setattr(rs, "try_convert_docx_to_pdf_libreoffice", _fake_lo)
    up_pdf = c.post(
        "/api/reader/documents",
        files={"file": ("Prüfung_B2_Lösung.docx", docx_bytes, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
    )
    assert up_pdf.status_code == 200, up_pdf.text
    doc_pdf = up_pdf.json()
    assert doc_pdf["file_type"] == "pdf"
    assert doc_pdf["stored_filename"].endswith(".pdf")
    assert doc_pdf["title"] == "Prüfung_B2_Lösung"
    assert (reader_dir / doc_pdf["stored_filename"]).is_file()

    assert c.delete(f"/api/reader/documents/{doc_html['id']}").status_code == 200
    assert c.delete(f"/api/reader/documents/{doc_pdf['id']}").status_code == 200


def test_docx_ooxml_high_fidelity_highlights_colors_tables_bidi_and_legacy_upgrade(client, monkeypatch):
    from app.db import get_db
    from app.services import reader_docx as rdocx
    from app.services import reader_service as rs

    c, _reader_dir = client
    monkeypatch.setattr(rs, "try_convert_docx_to_pdf_libreoffice", lambda _p: None)
    docx_bytes = _build_rich_synthetic_docx_bytes()

    up = c.post(
        "/api/reader/documents",
        files={"file": ("Styled_Grammatik.docx", docx_bytes, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")},
    )
    assert up.status_code == 200
    doc_id = up.json()["id"]

    detail = c.get(f"/api/reader/documents/{doc_id}")
    assert detail.status_code == 200
    html_out = detail.json()["html_content"]
    for tok in (
        'data-docx-render="v2"',
        'data-docx-hl="yellow"',
        'data-docx-hl="cyan"',
        "#ffff00",
        "#00ffff",
        "#1e3a8a",
        "#fef3c7",
        "#dcfce7",
        "#dc2626",
        'colspan="2"',
        'rowspan="2"',
        'dir="rtl"',
        "unicode-bidi: isolate",
    ):
        assert tok in html_out, f"Expected styled token missing from DOCX HTML: {tok}"

    # Verify preserve_safe_styles=True still strips dangerous XSS attributes/URIs
    dirty = '<p onclick="evil()" style="color:#dc2626; background-image: url(javascript:alert(1)); expression(1)"><script>alert(1)</script><span style="color:#1e40af">OK</span></p>'
    cleaned_styled = rdocx.sanitize_docx_html(dirty, preserve_safe_styles=True)
    assert "script" not in cleaned_styled and "onclick" not in cleaned_styled and "javascript:" not in cleaned_styled
    assert "color: #dc2626" in cleaned_styled and "color: #1e40af" in cleaned_styled

    # Simulate legacy non-v2 row and verify non-destructive upgrade preserves existing highlights
    hl = c.post(
        f"/api/reader/documents/{doc_id}/highlights",
        json={"page_num": 1, "color": "green", "selected_text": "Kapitel 1", "rects_json": {"type": "docx", "block_index": 0, "start_offset": 0, "end_offset": 9}},
    )
    assert hl.status_code == 200
    with get_db() as conn:
        conn.execute("UPDATE reader_documents SET html_content = '<p>Old flat text</p>' WHERE id = ?", (doc_id,))

    refetched = c.get(f"/api/reader/documents/{doc_id}").json()
    assert 'data-docx-render="v2"' in refetched["html_content"]
    assert len(refetched["highlights"]) == 1
    assert c.delete(f"/api/reader/documents/{doc_id}").status_code == 200


def test_reader_text_edits_crud_validation_and_cascade_delete(client, tmp_path):
    import hashlib as _hashlib
    from pypdf import PdfWriter as _PdfWriter

    c, reader_dir = client
    pdf_buf_path = tmp_path / "two_page.pdf"
    pw = _PdfWriter()
    pw.add_blank_page(width=595, height=842)
    pw.add_blank_page(width=595, height=842)
    with open(pdf_buf_path, "wb") as fh:
        pw.write(fh)
    raw_pdf_bytes = pdf_buf_path.read_bytes()
    orig_sha = _hashlib.sha256(raw_pdf_bytes).hexdigest()

    up = c.post("/api/reader/documents", files={"file": ("EditTarget.pdf", raw_pdf_bytes, "application/pdf")})
    assert up.status_code == 200
    doc = up.json()
    doc_id = doc["id"]
    disk_file = reader_dir / doc["stored_filename"]

    list_0 = c.get(f"/api/reader/documents/{doc_id}/text-edits")
    assert list_0.status_code == 200
    assert "no-store" in (list_0.headers.get("cache-control") or "").lower()
    assert list_0.json() == {"items": [], "total": 0}

    # Create word replacement, region erasure, and custom multi-line addition
    r1 = c.post(
        f"/api/reader/documents/{doc_id}/text-edits",
        json={
            "page_num": 1,
            "edit_type": "replace",
            "x_norm": 0.12,
            "y_norm": 0.24,
            "w_norm": 0.18,
            "h_norm": 0.035,
            "original_text": "altes Wort",
            "new_text": "neues Wort",
            "font_size": 17,
            "font_weight": "bold",
            "text_color": "#1e40af",
            "bg_mode": "auto",
            "bg_color": "#ffffff",
            "text_dir": "ltr",
        },
    )
    assert r1.status_code == 200, r1.text
    e1 = r1.json()
    assert e1["edit_type"] == "replace" and e1["new_text"] == "neues Wort"

    r2 = c.post(
        f"/api/reader/documents/{doc_id}/text-edits",
        json={
            "page_num": 2,
            "edit_type": "erase",
            "x_norm": 0.05,
            "y_norm": 0.05,
            "w_norm": 0.85,
            "h_norm": 0.08,
            "bg_mode": "auto",
        },
    )
    assert r2.status_code == 200, r2.text
    assert r2.json()["new_text"] == ""

    r3 = c.post(
        f"/api/reader/documents/{doc_id}/text-edits",
        json={
            "page_num": 1,
            "edit_type": "add",
            "x_norm": 0.4,
            "y_norm": 0.5,
            "w_norm": 0.34,
            "h_norm": 0.09,
            "new_text": "Zeile 1\nملاحظة جديدة",
            "bg_mode": "transparent",
            "text_dir": "auto",
            "docx_anchor": {"mode": "inline", "block_index": 0, "start_offset": 1, "end_offset": 5, "quote": "Test"},
        },
    )
    assert r3.status_code == 200, r3.text
    e3 = r3.json()
    assert e3["docx_anchor"]["mode"] == "inline"

    # Drag/resize/style PATCH
    p1 = c.patch(
        f"/api/reader/text-edits/{e1['id']}",
        json={"x_norm": 0.25, "y_norm": 0.3, "w_norm": 0.22, "font_size": 21, "text_color": "#b91c1c", "bg_mode": "white"},
    )
    assert p1.status_code == 200
    assert "no-store" in (p1.headers.get("cache-control") or "").lower()
    assert abs(p1.json()["x_norm"] - 0.25) < 1e-4 and p1.json()["font_size"] == 21.0

    # Validation checks
    assert c.post(f"/api/reader/documents/{doc_id}/text-edits", json={"edit_type": "bad", "x_norm": 0.1, "y_norm": 0.1, "w_norm": 0.1, "h_norm": 0.1, "new_text": "x"}).status_code == 400
    assert c.post(f"/api/reader/documents/{doc_id}/text-edits", json={"edit_type": "add", "x_norm": 0.1, "y_norm": 0.1, "w_norm": 0.1, "h_norm": 0.1, "new_text": "   "}).status_code == 400
    assert c.post(f"/api/reader/documents/{doc_id}/text-edits", json={"edit_type": "erase", "x_norm": 1.5, "y_norm": 0.1, "w_norm": 0.1, "h_norm": 0.1}).status_code == 400
    assert c.post(f"/api/reader/documents/{doc_id}/text-edits", json={"edit_type": "erase", "x_norm": 0.1, "y_norm": 0.1, "w_norm": 0.1, "h_norm": 0.1, "text_color": "red;evil"}).status_code == 400

    # Restore original (DELETE single edit) & filter by page_num
    assert c.get(f"/api/reader/documents/{doc_id}/text-edits?page_num=2").json()["total"] == 1
    assert c.delete(f"/api/reader/text-edits/{e1['id']}").status_code == 200
    assert c.get(f"/api/reader/documents/{doc_id}/text-edits").json()["total"] == 2

    # Non-destructive guarantee: original uploaded file bytes untouched on disk!
    assert _hashlib.sha256(disk_file.read_bytes()).hexdigest() == orig_sha

    # Cascade delete when document is deleted
    assert c.delete(f"/api/reader/documents/{doc_id}").status_code == 200
    assert c.get(f"/api/reader/documents/{doc_id}/text-edits").status_code == 404
    assert c.get(f"/api/reader/text-edits/{e3['id']}").status_code != 200


def test_reader_html_text_edit_ui_and_theme_css_isolation(client):
    c, _reader_dir = client
    html = c.get("/reader/").text
    for tok in (
        'id="btn-text-edit-mode"',
        'id="text-edit-floating-bar"',
        'id="text-edit-inspector"',
        'id="docx-edits-overlay"',
        "text-edits-layer",
        "samplePdfCanvasBackgroundColor",
        "applyDocxTextEdits",
        "startTextEditDragOrResize",
        "saveDraftOrActiveTextEdit",
        "setTextEditModeActive",
        ".text-edit-item.is-erased",
        ".text-edit-item.has-live-text",
        ".docx-inline-erased",
        ".docx-inline-replaced",
    ):
        assert tok in html, f"Missing text edit token in reader.html: {tok}"

    scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, re.DOTALL)
    assert scripts
    for s in scripts:
        chk = subprocess.run(["node", "--check", "-"], input=s, text=True, capture_output=True)
        assert chk.returncode == 0, f"reader.html JS syntax error:\n{chk.stderr}"

    css_path = Path(__file__).resolve().parents[2] / "static" / "portal-theme.css"
    css_text = css_path.read_text(encoding="utf-8")
    css_no_comments = re.sub(r"/\*.*?\*/", "", css_text, flags=re.S)
    assert "invert(" not in css_no_comments
    assert ":not(.docx-paper *)" in css_text
    assert ":not([data-docx-bg])" in css_text
    assert "th:not([data-docx-bg])" in css_text


def test_reader_context_alternatives_endpoint_and_sqlite_cache(client, monkeypatch):
    import inspect
    from app.db import _ensure_reader_tables, get_db
    from app.services import reader_alternatives

    c, _reader_dir = client

    with get_db() as conn:
        _ensure_reader_tables(conn)
        conn.execute("DELETE FROM reader_context_alternatives_cache")

    # Zero Gemini guarantee in backend alternatives service
    src = inspect.getsource(reader_alternatives).lower()
    for forbidden in ("generativelanguage", "google.generativeai", "google.genai", "google_api_key", "gemini-"):
        assert forbidden not in src

    # Validation check: empty target_text -> 400 with Cache-Control: no-store
    bad = c.post(
        "/api/reader/context-alternatives",
        json={"target_text": "   ", "sentence_text": "Das ist ein Test."},
    )
    assert bad.status_code == 400
    assert "no-store" in (bad.headers.get("cache-control") or "").lower()

    # Missing GROQ_API_KEY -> clean 503 error (no unmocked network calls)
    monkeypatch.setattr(reader_alternatives, "_resolve_groq_api_key", lambda: "")
    no_key = c.post(
        "/api/reader/context-alternatives",
        json={"target_text": "stabilen", "sentence_text": "Ich habe einen stabilen Becher."},
    )
    assert no_key.status_code == 503
    assert "GROQ_API_KEY" in no_key.json()["detail"]

    monkeypatch.setattr(reader_alternatives, "_resolve_groq_api_key", lambda: "gsk-test-fake-key")

    calls = []

    def _fake_post_groq_chat_json(api_key, messages, **kwargs):
        calls.append({"messages": messages, "kwargs": kwargs})
        user_msg = messages[-1]["content"]
        target_hdr = user_msg.splitlines()[0] if user_msg else ""
        if "rate_limit_trigger" in target_hdr:
            raise reader_alternatives._GROQ_MOD.GroqCallError(
                "Rate limited",
                status_code=429,
                retry_after_sec=12.0,
                limit_type="tpm",
                model="openai/gpt-oss-120b",
            )
        if 'Target selection: "wegzuwerfen"' in target_hdr:
            return {
                "_model": "openai/gpt-oss-120b",
                "pos": "verb",
                "items": [
                    {
                        "replacement": "fortzuwerfen",
                        "lemma": "fortwerfen",
                        "meaning_ar": "أن يلقي بعيداً في هذا السياق",
                        "note_ar": "B2 طبيعي",
                        "gender_change": False,
                        "phrase_override": None,
                    },
                    {
                        "replacement": "zu entsorgen",
                        "lemma": "entsorgen",
                        "meaning_ar": "أن يتخلص منه (كنفايات)",
                        "note_ar": "رسمي أكتر",
                        "gender_change": False,
                        "phrase_override": None,
                    },
                    {
                        "replacement": "wegzuschmeißen",
                        "lemma": "wegschmeißen",
                        "meaning_ar": "أن يرميه (تعبير يومي)",
                        "note_ar": "عامي لطيف",
                        "gender_change": False,
                        "phrase_override": None,
                    },
                    {
                        "replacement": "wegzuwerfen",
                        "lemma": "wegwerfen",
                        "meaning_ar": "نفس الكلمة يجب استبعادها",
                        "note_ar": "",
                        "gender_change": False,
                        "phrase_override": None,
                    },
                ],
            }
        if 'Target selection: "Trinkflasche"' in target_hdr:
            return {
                "_model": "openai/gpt-oss-120b",
                "pos": "noun",
                "items": [
                    {
                        "replacement": "Thermobecher",
                        "lemma": "der Thermobecher",
                        "meaning_ar": "كوب حراري لحفظ المشروبات",
                        "note_ar": "تغيير جنس الاسم",
                        "gender_change": True,
                        "phrase_override": {
                            "original_span": "eine eigene, wiederverwendbare Trinkflasche",
                            "replacement_span": "einen eigenen, wiederverwendbaren Thermobecher",
                        },
                    },
                    {
                        "replacement": "Isolierkanne",
                        "lemma": "die Isolierkanne",
                        "meaning_ar": "ترمس/إبريق عازل للحرارة",
                        "note_ar": "B2 طبيعي",
                        "gender_change": False,
                        "phrase_override": {
                            "original_span": "nonexistent fabricated span Trinkflasche",
                            "replacement_span": "should be dropped safely",
                        },
                    },
                ],
            }
        if "(mode: sentence)" in target_hdr:
            return {
                "_model": "openai/gpt-oss-120b",
                "pos": "sentence",
                "items": [
                    {
                        "replacement": "Dadurch lässt sich im Alltag erheblich Abfall einsparen.",
                        "lemma": "Abfall einsparen",
                        "meaning_ar": "بهذه الطريقة يمكن توفير قدر كبير من النفايات يومياً",
                        "note_ar": "B2 طبيعي",
                        "gender_change": False,
                        "phrase_override": None,
                    },
                    {
                        "replacement": "So vermeiden wir tagtäglich unnötigen Müll.",
                        "lemma": "Müll vermeiden",
                        "meaning_ar": "هكذا نتجنب القمامة غير الضرورية كل يوم",
                        "note_ar": "أسهل للحفظ",
                        "gender_change": False,
                        "phrase_override": None,
                    },
                    {
                        "replacement": "Das trägt im täglichen Leben deutlich zur Abfallreduzierung bei.",
                        "lemma": "zur Abfallreduzierung beitragen",
                        "meaning_ar": "يسهم ذلك بوضوح في تقليل النفايات في الحياة اليومية",
                        "note_ar": "رسمي أكتر",
                        "gender_change": False,
                        "phrase_override": None,
                    },
                ],
            }
        return {
            "_model": "openai/gpt-oss-120b",
            "pos": "adjective",
            "items": [
                {
                    "replacement": "robusten" if len(calls) <= 2 else "widerstandsfähigen",
                    "lemma": "robust",
                    "meaning_ar": "قوي ومتين يتحمل الاستخدام",
                    "note_ar": "B2 طبيعي",
                    "gender_change": False,
                    "phrase_override": None,
                },
                {
                    "replacement": "hochwertigen",
                    "lemma": "hochwertig",
                    "meaning_ar": "عالي الجودة",
                    "note_ar": "رسمي أكتر",
                    "gender_change": False,
                    "phrase_override": None,
                },
                {
                    "replacement": "dichten",
                    "lemma": "dicht",
                    "meaning_ar": "محكم الإغلاق لا يسرّب",
                    "note_ar": "أدق في السياق",
                    "gender_change": False,
                    "phrase_override": None,
                },
            ],
        }

    monkeypatch.setattr(reader_alternatives._GROQ_MOD, "post_groq_chat_json", _fake_post_groq_chat_json)

    # 1. Single adjective declension + SQLite cache + force refresh
    adj_sent = "Man sollte immer einen stabilen Becher mitnehmen."
    r1 = c.post(
        "/api/reader/context-alternatives",
        json={"target_text": "stabilen", "sentence_text": adj_sent},
    )
    assert r1.status_code == 200
    assert "no-store" in (r1.headers.get("cache-control") or "").lower()
    d1 = r1.json()
    assert d1["mode"] == "word" and d1["pos"] == "adjective" and d1["cached"] is False
    assert d1["provider"] == "groq"
    assert [x["replacement"] for x in d1["items"]] == ["robusten", "hochwertigen", "dichten"]
    assert len(calls) == 1

    # Second identical call MUST hit SQLite cache with 0 Groq calls!
    r1_cached = c.post(
        "/api/reader/context-alternatives",
        json={"target_text": "stabilen", "sentence_text": adj_sent},
    )
    assert r1_cached.status_code == 200
    assert r1_cached.json()["cached"] is True
    assert r1_cached.json()["items"] == d1["items"]
    assert len(calls) == 1

    with get_db() as conn:
        cnt = conn.execute("SELECT COUNT(*) FROM reader_context_alternatives_cache").fetchone()[0]
        assert cnt == 1

    # force=True refreshes via Groq and updates cache
    r1_force = c.post(
        "/api/reader/context-alternatives",
        json={"target_text": "stabilen", "sentence_text": adj_sent, "force": True},
    )
    assert r1_force.status_code == 200
    assert r1_force.json()["cached"] is False
    assert len(calls) == 2

    # 2. Verb zu-infinitive inflection (exact inflected drop-in + dedup/exclude original)
    calls_before_verb = len(calls)
    r_verb = c.post(
        "/api/reader/context-alternatives",
        json={
            "target_text": "wegzuwerfen",
            "sentence_text": "Es ist besser, eigene Becher mitzubringen, statt sie ständig wegzuwerfen.",
        },
    )
    assert r_verb.status_code == 200
    dv = r_verb.json()
    assert dv["pos"] == "verb"
    repls_v = [x["replacement"] for x in dv["items"]]
    assert repls_v == ["fortzuwerfen", "zu entsorgen", "wegzuschmeißen"]
    assert len(calls) == calls_before_verb + 1
    assert "[[wegzuwerfen]]" in calls[-1]["messages"][-1]["content"]

    # 3. Noun gender change + verified phrase_override (invalid span dropped cleanly)
    r_noun = c.post(
        "/api/reader/context-alternatives",
        json={
            "target_text": "Trinkflasche",
            "sentence_text": "Im Zug habe ich immer eine eigene, wiederverwendbare Trinkflasche dabei.",
        },
    )
    assert r_noun.status_code == 200
    dn = r_noun.json()
    assert dn["pos"] == "noun"
    assert dn["items"][0]["gender_change"] is True
    assert dn["items"][0]["phrase_override"] == {
        "original_span": "eine eigene, wiederverwendbare Trinkflasche",
        "replacement_span": "einen eigenen, wiederverwendbaren Thermobecher",
    }
    assert dn["items"][1]["phrase_override"] is None

    # 4. Full sentence mode
    full_sent = "Das spart jeden Tag viel unnötigen Müll."
    r_sent = c.post(
        "/api/reader/context-alternatives",
        json={"target_text": full_sent, "sentence_text": full_sent},
    )
    assert r_sent.status_code == 200
    assert r_sent.json()["mode"] == "sentence"
    assert len(r_sent.json()["items"]) == 3

    # 5. Groq HTTP 429 cleanly propagates 429 + Retry-After + Arabic message
    r_429 = c.post(
        "/api/reader/context-alternatives",
        json={"target_text": "rate_limit_trigger", "sentence_text": "Das rate_limit_trigger hier."},
    )
    assert r_429.status_code == 429
    assert r_429.headers.get("retry-after") == "12"
    assert "429" in r_429.json()["detail"]


def test_reader_html_context_alternatives_ui_and_persistence_wiring(client):
    c, _reader_dir = client
    html = c.get("/reader/").text
    for tok in (
        'data-pop-fetch-alts="1"',
        "✨ بدائل في السياق",
        'data-pop-refresh-alts="1"',
        "↻ توليد تاني",
        "data-pop-alt-tts=",
        "data-pop-alt-replace=",
        "⇄ تبديل",
        "data-pop-alt-append=",
        "➕ جنبه",
        "data-pop-alt-clip=",
        "/api/reader/context-alternatives",
        "fetchContextAlternativesForPopover",
        "applyAlternativeToDocument",
        "findBestPhraseRangeInRoot",
        "computePdfHorizontalBoundsForRange",
        "pdf_mask_rects",
        "inherit_style",
        "↩ تراجع / استعادة الأصل",
        ".pop-alts-box",
        ".pop-alt-act-btn.is-replace",
        ".pop-alt-act-btn.is-append",
    ):
        assert tok in html, f"Missing alternatives UI/JS token in reader.html: {tok}"

    # Verify NO automatic call to fetchContextAlternativesForPopover on ordinary word click or highlight open
    open_word_slice = html[html.index("function openWordPopover(") : html.index("function hitTestPdfHighlight(")]
    assert "fetchWordTranslationForPopover(snap)" in open_word_slice
    assert "fetchContextAlternativesForPopover" not in open_word_slice

    scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, re.DOTALL)
    assert scripts
    for s in scripts:
        chk = subprocess.run(["node", "--check", "-"], input=s, text=True, capture_output=True)
        assert chk.returncode == 0, f"reader.html JS syntax error:\n{chk.stderr}"

    css_path = Path(__file__).resolve().parents[2] / "static" / "portal-theme.css"
    css_text = css_path.read_text(encoding="utf-8")
    css_no_comments = re.sub(r"/\*.*?\*/", "", css_text, flags=re.S)
    assert "invert(" not in css_no_comments
    for css_tok in (
        ".pop-btn.btn-alts",
        ".pop-btn.btn-delete-text",
        ".tb-btn.tb-te-undo-btn.has-undo",
        ".pop-alts-box",
        ".pop-alt-row",
        ".pop-alt-act-btn.is-replace",
        ".pop-alt-act-btn.is-append",
        ".toast-action-btn",
    ):
        assert css_tok in css_text, f"Missing 5-theme token {css_tok} in portal-theme.css"


def test_reader_quick_delete_undo_ui_and_5_theme_contrast(client):
    c, _reader_dir = client
    res = c.get("/reader/")
    assert res.status_code == 200
    assert "no-store" in (res.headers.get("cache-control") or "").lower()
    html = res.text

    # 1. Quick delete & toolbar undo markup + compact non-overflowing CSS
    for tok in (
        'id="btn-text-edit-undo"',
        'id="btn-collapsed-text-undo"',
        "↩ تراجع",
        "data-pop-delete-text",
        "🗑 حذف",
        ".pop-btn.btn-delete-text",
        ".tb-btn.tb-te-undo-btn",
        ".docx-inline-block-erased",
        "quickDeleteFromPopover",
        "undoLastTextEdit",
        "undoSpecificTextEditEntry",
        "expandDocxDeleteOffsetsCleanly",
        "removeSubstringCleanly",
        "applyInlineEditToBlockRange",
        "syncTextEditUndoUI",
        "pushTextEditUndoEntry",
    ):
        assert tok in html, f"Missing quick-delete/undo token in reader.html: {tok}"

    # Toolbar remains 38px single-row; popover action row wraps cleanly without overflow
    tb_block = html[html.index(".reader-toolbar {") : html.index(".reader-toolbar::-webkit-scrollbar")]
    assert "height: 38px;" in tb_block
    assert "flex-wrap: nowrap;" in tb_block
    pop_act_block = html[html.index(".pop-actions {") : html.index(".pop-btn:hover:not(:disabled)")]
    assert "flex-wrap: wrap;" in pop_act_block
    assert "max-width: 100%;" in pop_act_block
    assert "overflow: hidden;" in pop_act_block

    # 2. Verify '✨ بدائل في السياق' button & header contrast across ALL 5 Eye-Comfort Themes
    css_path = Path(__file__).resolve().parents[2] / "static" / "portal-theme.css"
    css_text = css_path.read_text(encoding="utf-8")

    alts_section = css_text[css_text.index(".pop-btn.btn-alts") : css_text.index(".pop-alts-box")]
    assert "color: var(--pt-text) !important;" in alts_section
    assert "background: var(--pt-accent-soft) !important;" in alts_section
    assert "color: var(--pt-accent-text)" not in alts_section.split(":hover")[0]

    head_left_block = css_text[css_text.index(".pop-alts-head-left") : css_text.index(".pop-alts-refresh-btn")]
    assert "color: var(--pt-text) !important;" in head_left_block
    assert "--pt-accent-text" not in head_left_block

    tag_block = css_text[css_text.index(".pop-alt-tag") : css_text.index(".pop-alt-gender-warn")]
    assert "color: var(--pt-text) !important;" in tag_block
    assert "--pt-accent-text" not in tag_block

    append_block = css_text[css_text.index(".pop-alt-act-btn.is-append") : css_text.index(".reader-toast.has-action")]
    assert "color: var(--pt-der-text) !important;" in append_block
    assert "--pt-accent-text" not in append_block

    # Programmatic WCAG contrast ratio check (>= 4.5:1) on default + all 4 theme tokens
    def _rel_lum(hex_str: str) -> float:
        h = hex_str.lstrip("#")
        rgb = []
        for idx in (0, 2, 4):
            ch = int(h[idx : idx + 2], 16) / 255.0
            rgb.append(ch / 12.92 if ch <= 0.03928 else ((ch + 0.055) / 1.055) ** 2.4)
        return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]

    def _contrast(c1: str, c2: str) -> float:
        l1, l2 = _rel_lum(c1), _rel_lum(c2)
        hi, lo = max(l1, l2), min(l1, l2)
        return (hi + 0.05) / (lo + 0.05)

    # Default theme: #eef2ff on #312e81..#4338ca
    assert _contrast("#eef2ff", "#4338ca") >= 4.5
    # All 4 non-default themes: --pt-text on --pt-surface (tinted by --pt-accent-soft)
    for theme_id, surface_hex, text_hex, accent_hex, accent_text_hex in (
        ("warm-paper", "#faf3e3", "#2e2318", "#9a5b13", "#fefaf0"),
        ("soft-dark", "#1d2432", "#e2e8f0", "#38bdf8", "#0b1220"),
        ("warm-night", "#231c16", "#efe2cf", "#eab308", "#1c140c"),
        ("eink", "#f0eee8", "#242320", "#3d3b36", "#f5f3ed"),
    ):
        assert f'html[data-portal-theme="{theme_id}"]' in css_text
        assert _contrast(text_hex, surface_hex) >= 7.0, f"Low contrast for {theme_id} normal state"
        assert _contrast(accent_text_hex, accent_hex) >= 4.5, f"Low contrast for {theme_id} hover state"


def test_reader_quick_delete_and_multi_step_undo_js_engine(client):
    c, _reader_dir = client
    html = c.get("/reader/").text
    scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, re.DOTALL)
    assert scripts
    main_script = scripts[-1]

    pop_js = main_script[
        main_script.index("function normalizeHighlightMatchText(")
        : main_script.index("function fetchWordTranslationForPopover(")
    ]
    te_js = main_script[
        main_script.index("function syncTextEditUndoUI(")
        : main_script.index("function handleTextEditDocumentMouseUp(")
    ]
    keydown_js = main_script[
        main_script.index("// Keyboard navigation & Drawing Undo (Ctrl+Z)")
        : main_script.index("// Cross-tab & Portal Sync")
    ]

    node_harness = f"""
const READER_COLORS = [
  {{ key: 'yellow', hex: '#fde047', hlBg: 'rgba(254, 240, 138, 0.72)', label: 'أصفر' }},
  {{ key: 'green', hex: '#4ade80', hlBg: 'rgba(134, 239, 172, 0.68)', label: 'أخضر' }},
  {{ key: 'pink', hex: '#f472b6', hlBg: 'rgba(249, 168, 212, 0.68)', label: 'وردي' }},
  {{ key: 'blue', hex: '#38bdf8', hlBg: 'rgba(125, 211, 252, 0.68)', label: 'أزرق سماوي' }},
];
function getColorEntry(k) {{ return READER_COLORS.find((x) => x.key === k) || READER_COLORS[0]; }}
function escHtml(s) {{
  return String(s == null ? '' : s)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}}

function makeBtnStub() {{
  const cls = new Set(['hidden']);
  return {{
    disabled: true,
    title: '',
    classList: {{
      add: (x) => cls.add(x),
      remove: (x) => cls.delete(x),
      toggle: (x, f) => (f === undefined ? (cls.has(x) ? cls.delete(x) : cls.add(x)) : (f ? cls.add(x) : cls.delete(x))),
      contains: (x) => cls.has(x),
    }},
    _cls: cls,
  }};
}}

const btnTextEditUndo = makeBtnStub();
const btnCollapsedTextUndo = makeBtnStub();
const savedClipsStatusMap = new Map();
const lesenDrawingsMap = new Map();
let highlightsList = [];
let textEditsList = [];
let textEditUndoStack = [];
let textEditUndoBusy = false;
let textEditModeActive = false;
let activeTextEditId = null;
let draftTextEdit = null;
let toolbarCollapsed = false;
let drawModeActive = false;
let activeNoteTool = '';
let lesenDrawModeActive = false;
let activeLesenDrawStrokeState = null;
let activeDrawStrokeState = null;
let activeNoteCreationState = null;
let editingNoteId = null;
let currentZoom = 1.0;
let portalZoomScale = 1.0;
let currentPage = 1;
let currentDoc = {{ id: 77, file_type: 'docx', page_count: 1 }};
let activeSelection = null;
let popoverState = null;
let cleanCardsMap = new Map();
let pageSlotsMap = new Map();
let docxEditsOverlay = null;
let cleanContent = null;
let lesenResultsArea = null;
let lesenDrawer = null;
const libraryOverlay = {{ classList: {{ contains: () => true }} }};
const readerPopover = {{
  innerHTML: '',
  style: {{}},
  classList: {{ add: () => {{}}, remove: () => {{}}, toggle: () => {{}}, contains: () => false }},
}};

const listeners = {{}};
const document = {{
  addEventListener: (ev, fn) => {{ (listeners[ev] = listeners[ev] || []).push(fn); }},
  createElement: (tag) => ({{
    tagName: tag.toUpperCase(),
    attributes: {{}},
    style: {{}},
    children: [],
    className: '',
    textContent: '',
    setAttribute(k, v) {{ this.attributes[k] = String(v); }},
    getAttribute(k) {{ return this.attributes[k] || null; }},
    appendChild(ch) {{ this.children.push(ch); }},
  }}),
}};
const window = {{ getSelection: () => ({{ removeAllRanges: () => {{}} }}) }};

const toasts = [];
let popoverClosedCount = 0;
let renderAllCalls = 0;
function showToast(msg, dur, act) {{ toasts.push({{ msg, dur, hasAct: Boolean(act && act.label) }}); }}
function closePopover() {{ popoverState = null; activeSelection = null; popoverClosedCount += 1; }}
function closeAllDropdownMenus() {{}}
function closeColorPickerPopover() {{}}
function hideDrawClearConfirm() {{}}
function closeSearchPopover() {{}}
function closeBatchPopover() {{}}
function closeTextEditInspector() {{ activeTextEditId = null; draftTextEdit = null; }}
function resetTextLayerSelectionTrap() {{}}
function positionPopover() {{}}
function syncTextEditToolbarUI() {{ syncTextEditUndoUI(); }}
function syncTextEditInspectorUI() {{}}
function isPdfCleanModeActive() {{ return false; }}
function computeWordRectsObj() {{ return []; }}
function getTextEditContainerForPage() {{ return null; }}
function getTextEditContainerRect() {{ return {{ left: 0, top: 0, width: 800, height: 1000 }}; }}
function resolveTextEditEffectiveBg() {{ return '#ffffff'; }}
function getPdfPageContentRect() {{ return {{ left: 0, top: 0, width: 600, height: 800 }}; }}
function applyDocxHighlights() {{}}
function indexDocxBlocks() {{
  return [
    {{ textContent: 'Die Verantwortung liegt bei uns.', _blkIdx: 0 }},
    {{ textContent: 'Haus / Wohnung ist sehr schön.', _blkIdx: 1 }},
  ];
}}
const docxContent = {{
  contains: () => true,
  querySelectorAll: () => [],
}};
let fakeBlocks = indexDocxBlocks();
function findBestPhraseRangeInRoot(_root, phrase) {{
  for (let i = 0; i < fakeBlocks.length; i++) {{
    const idx = fakeBlocks[i].textContent.indexOf(phrase);
    if (idx >= 0) {{
      return {{
        _blkIdx: i,
        _start: idx,
        _end: idx + phrase.length,
        startContainer: {{ nodeType: 1, closest: () => null }},
        endContainer: {{ nodeType: 1, closest: () => null }},
        cloneRange() {{ return this; }},
        getBoundingClientRect() {{ return {{ left: 20, top: 30, width: 90, height: 18 }}; }},
      }};
    }}
  }}
  return null;
}}
function extractDocxAnchorFromRange(r, sel) {{
  return {{ type: 'docx', block_index: r._blkIdx, start_offset: r._start, end_offset: r._end, quote: sel }};
}}
function extractNormalizedPdfRectsFromRange() {{ return []; }}
function matchOcrPageRectsForPhrase() {{ return []; }}
function extractBlockAnchorFromRange() {{ return {{}}; }}

let nextId = 101;
const dbRows = [];
const fetchCalls = [];
async function fetch(url, opts = {{}}) {{
  const method = (opts.method || 'GET').toUpperCase();
  const body = opts.body ? JSON.parse(opts.body) : null;
  fetchCalls.push({{ url, method, body }});
  if (method === 'POST' && url.endsWith('/text-edits')) {{
    const row = {{
      id: nextId++,
      doc_id: currentDoc.id,
      page_num: body.page_num || 1,
      edit_type: body.edit_type,
      x_norm: body.x_norm,
      y_norm: body.y_norm,
      w_norm: body.w_norm,
      h_norm: body.h_norm,
      original_text: body.original_text || '',
      new_text: body.new_text || '',
      font_size: body.font_size || 16,
      font_weight: body.font_weight || 'normal',
      text_color: body.text_color || '#111827',
      bg_mode: body.bg_mode || 'auto',
      bg_color: body.bg_color || '#ffffff',
      text_dir: body.text_dir || 'auto',
      docx_anchor: body.docx_anchor || {{}},
    }};
    dbRows.push(row);
    return {{ ok: true, status: 200, json: async () => row }};
  }}
  if (method === 'PATCH' && url.includes('/text-edits/')) {{
    const id = parseInt(url.split('/').pop(), 10);
    const row = dbRows.find((r) => r.id === id);
    Object.assign(row, body);
    return {{ ok: true, status: 200, json: async () => ({{ ...row }}) }};
  }}
  if (method === 'DELETE' && url.includes('/text-edits/')) {{
    const id = parseInt(url.split('/').pop(), 10);
    const idx = dbRows.findIndex((r) => r.id === id);
    if (idx >= 0) dbRows.splice(idx, 1);
    return {{ ok: true, status: 200, json: async () => ({{ deleted: true, id }}) }};
  }}
  return {{ ok: false, status: 404, json: async () => ({{}}) }};
}}

{pop_js}
{te_js}
function renderAllTextEdits() {{ renderAllCalls += 1; }}
{keydown_js}

(async () => {{
  // 1. Popover renders '🗑 حذف' in word & passage modes (not in lesen_drawer)
  popoverState = {{ mode: 'word', sourceType: 'document', word: 'Verantwortung', pageNum: 1, trStatus: 'done', trData: {{ meaning_ar: 'المسؤولية' }}, anchorRect: {{ left: 10, right: 80, top: 10, bottom: 30, width: 70, height: 20 }} }};
  renderPopover();
  const wordPopHtml = readerPopover.innerHTML;

  popoverState = {{ mode: 'passage', sourceType: 'document', selectedText: 'bei uns', pageNum: 1, trStatus: 'idle', anchorRect: {{ left: 10, right: 80, top: 10, bottom: 30, width: 70, height: 20 }} }};
  renderPopover();
  const passagePopHtml = readerPopover.innerHTML;

  popoverState = {{ mode: 'word', sourceType: 'lesen_drawer', word: 'Verantwortung', trStatus: 'done', trData: {{ meaning_ar: 'المسؤولية' }}, anchorRect: {{ left: 10, right: 80, top: 10, bottom: 30, width: 70, height: 20 }} }};
  renderPopover();
  const lesenPopHtml = readerPopover.innerHTML;

  // 2. Clean spacing tests (avoiding double spaces on word or / alternative deletion)
  const applyCleanExp = (txt, sub) => {{
    const i = txt.indexOf(sub);
    const exp = expandDocxDeleteOffsetsCleanly(txt, i, i + sub.length);
    return txt.slice(0, exp.s) + txt.slice(exp.e);
  }};
  const spacingResults = {{
    middleWord: applyCleanExp('Die Verantwortung liegt bei uns.', 'Verantwortung'),
    firstWord: applyCleanExp('Die Verantwortung liegt bei uns.', 'Die'),
    beforePunct: applyCleanExp('Das ist gut, oder?', 'gut'),
    slashAltNoSpace: applyCleanExp('Haus / Wohnung ist schön.', '/ Wohnung'),
    slashAltWithLead: applyCleanExp('Haus / Wohnung ist schön.', ' / Wohnung'),
    slashAltWithBoth: applyCleanExp('Haus / Wohnung ist schön.', ' / Wohnung '),
    subTrim: removeSubstringCleanly('großes / starkes', '/ starkes'),
  }};

  // 3. DOCX quick delete (word + existing replace trim) & Multi-step Undo + Ctrl+Z
  await quickDeleteFromPopover({{ mode: 'word', sourceType: 'document', word: 'Verantwortung', selectedText: 'Verantwortung', pageNum: 1 }});
  const afterDocxDel1 = {{
    popoverIsNull: popoverState === null,
    dbCount: dbRows.length,
    editType: dbRows[0].edit_type,
    quote: dbRows[0].docx_anchor.quote,
    undoEnabled: !btnTextEditUndo.disabled && btnTextEditUndo.classList.contains('has-undo'),
    stackLen: textEditUndoStack.length,
  }};

  // Existing replace edit ('großes / starkes') -> 1-click delete '/ starkes' patches to 'großes'
  const liveRow = {{
    id: 500, doc_id: 77, page_num: 1, edit_type: 'replace',
    x_norm: 0.1, y_norm: 0.2, w_norm: 0.2, h_norm: 0.03,
    original_text: 'großes', new_text: 'großes / starkes',
    font_size: 16, font_weight: 'normal', text_color: '#111827', bg_mode: 'transparent', bg_color: '#ffffff', text_dir: 'auto',
    docx_anchor: {{ mode: 'inline', block_index: 0, start_offset: 0, end_offset: 6, quote: 'großes' }},
  }};
  dbRows.push(liveRow);
  textEditsList.push(liveRow);
  await quickDeleteFromPopover({{ mode: 'passage', sourceType: 'document', selectedText: '/ starkes', pageNum: 1, activeLiveTextEditId: 500 }});
  const afterLiveTrim = {{
    newText: dbRows.find((r) => r.id === 500).new_text,
    stackLen: textEditUndoStack.length,
  }};

  // 4. PDF multi-line quick delete creates background-auto mask with pdf_mask_rects
  currentDoc = {{ id: 88, file_type: 'pdf', page_count: 3 }};
  const pdfRects = [
    {{ x: 0.45, y: 0.20, w: 0.40, h: 0.02 }},
    {{ x: 0.10, y: 0.23, w: 0.35, h: 0.02 }},
  ];
  await quickDeleteFromPopover({{
    mode: 'passage', sourceType: 'document', selectedText: 'übermäßigen Verbrauch im Alltag', pageNum: 2,
    rects: pdfRects,
  }});
  const pdfEraseRow = dbRows.find((r) => r.doc_id === 88);
  const afterPdfDel = {{
    editType: pdfEraseRow.edit_type,
    bgMode: pdfEraseRow.bg_mode,
    maskCount: pdfEraseRow.docx_anchor.pdf_mask_rects.length,
    stackLen: textEditUndoStack.length,
  }};

  // 5. Ctrl+Z ignored inside <textarea>, works outside inputs, reverses multi-step stack cleanly!
  let preventedInInput = false;
  const keydownHandler = listeners['keydown'][0];
  keydownHandler({{ key: 'z', ctrlKey: true, shiftKey: false, altKey: false, target: {{ tagName: 'TEXTAREA' }}, preventDefault: () => {{ preventedInInput = true; }} }});
  const afterInputCtrlZ = textEditUndoStack.length;

  let preventedOutside = false;
  keydownHandler({{ key: 'z', ctrlKey: true, shiftKey: false, altKey: false, target: {{ tagName: 'DIV' }}, preventDefault: () => {{ preventedOutside = true; }} }});
  await new Promise((r) => setTimeout(r, 20));
  const afterUndo1 = {{ stackLen: textEditUndoStack.length, pdfStillExists: dbRows.some((r) => r.id === pdfEraseRow.id) }};

  // Undo step 2 (restore 'großes / starkes' on liveRow; switch currentDoc back to 77 as docId matches)
  currentDoc = {{ id: 77, file_type: 'docx', page_count: 1 }};
  await undoLastTextEdit();
  const afterUndo2 = {{ newText: dbRows.find((r) => r.id === 500).new_text, stackLen: textEditUndoStack.length }};

  // Undo step 3 (delete initial docx quick delete)
  await undoLastTextEdit();
  const afterUndo3 = {{
    dbCount: dbRows.length,
    stackLen: textEditUndoStack.length,
    undoDisabled: btnTextEditUndo.disabled && !btnTextEditUndo.classList.contains('has-undo'),
  }};

  console.log(JSON.stringify({{
    wordHasDelBtn: wordPopHtml.includes('data-pop-delete-text="1"') && wordPopHtml.includes('🗑 حذف'),
    passageHasDelBtn: passagePopHtml.includes('data-pop-delete-text="1"') && passagePopHtml.includes('🗑 حذف'),
    lesenNoDelBtn: !lesenPopHtml.includes('data-pop-delete-text'),
    spacingResults,
    afterDocxDel1,
    afterLiveTrim,
    afterPdfDel,
    preventedInInput,
    afterInputCtrlZ,
    preventedOutside,
    afterUndo1,
    afterUndo2,
    afterUndo3,
    popoverClosedCount,
  }}));
}})();
"""
    run = subprocess.run(["node", "-"], input=node_harness, text=True, capture_output=True)
    assert run.returncode == 0, f"Node quick-delete harness failed:\n{run.stderr}"
    out = json.loads(run.stdout)

    assert out["wordHasDelBtn"] is True
    assert out["passageHasDelBtn"] is True
    assert out["lesenNoDelBtn"] is True
    assert out["spacingResults"] == {
        "middleWord": "Die liegt bei uns.",
        "firstWord": "Verantwortung liegt bei uns.",
        "beforePunct": "Das ist, oder?",
        "slashAltNoSpace": "Haus ist schön.",
        "slashAltWithLead": "Haus ist schön.",
        "slashAltWithBoth": "Haus ist schön.",
        "subTrim": "großes",
    }
    assert out["afterDocxDel1"] == {
        "popoverIsNull": True,
        "dbCount": 1,
        "editType": "erase",
        "quote": "Verantwortung ",
        "undoEnabled": True,
        "stackLen": 1,
    }
    assert out["afterLiveTrim"] == {"newText": "großes", "stackLen": 2}
    assert out["afterPdfDel"] == {
        "editType": "erase",
        "bgMode": "auto",
        "maskCount": 2,
        "stackLen": 3,
    }
    assert out["preventedInInput"] is False
    assert out["afterInputCtrlZ"] == 3
    assert out["preventedOutside"] is True
    assert out["afterUndo1"] == {"stackLen": 2, "pdfStillExists": False}
    assert out["afterUndo2"] == {"newText": "großes / starkes", "stackLen": 1}
    assert out["afterUndo3"] == {"dbCount": 1, "stackLen": 0, "undoDisabled": True}
    assert out["popoverClosedCount"] >= 4


def test_reader_quick_delete_sqlite_persistence_and_undo_docx_and_pdf(client):
    import hashlib as _hashlib

    c, reader_dir = client

    # 1. Upload DOCX & PDF and record original file hashes (must NEVER change!)
    docx_bytes = _build_valid_docx_bytes()
    pdf_bytes = _build_valid_pdf_bytes(num_pages=2)
    docx_sha = _hashlib.sha256(docx_bytes).hexdigest()
    pdf_sha = _hashlib.sha256(pdf_bytes).hexdigest()

    up_docx = c.post(
        "/api/reader/documents",
        data={"title": "Quick Delete Word"},
        files={
            "file": (
                "qd.docx",
                docx_bytes,
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert up_docx.status_code == 200
    docx_doc = up_docx.json()
    docx_id = docx_doc["id"]
    docx_disk = reader_dir / docx_doc["stored_filename"]

    up_pdf = c.post(
        "/api/reader/documents",
        data={"title": "Quick Delete PDF"},
        files={"file": ("qd.pdf", pdf_bytes, "application/pdf")},
    )
    assert up_pdf.status_code == 200
    pdf_doc = up_pdf.json()
    pdf_id = pdf_doc["id"]
    pdf_disk = reader_dir / pdf_doc["stored_filename"]

    # 2. Persist DOCX inline deletion -> survives document reload while original HTML & disk file stay intact
    d_edit = c.post(
        f"/api/reader/documents/{docx_id}/text-edits",
        json={
            "page_num": 1,
            "edit_type": "erase",
            "x_norm": 0.1,
            "y_norm": 0.2,
            "w_norm": 0.2,
            "h_norm": 0.04,
            "original_text": "Verantwortung ",
            "new_text": "",
            "bg_mode": "transparent",
            "docx_anchor": {
                "mode": "inline",
                "type": "docx_quick_delete",
                "block_index": 1,
                "start_offset": 4,
                "end_offset": 18,
                "quote": "Verantwortung ",
                "display_quote": "Verantwortung",
            },
        },
    )
    assert d_edit.status_code == 200
    d_edit_obj = d_edit.json()
    assert d_edit_obj["edit_type"] == "erase"
    assert d_edit_obj["docx_anchor"]["mode"] == "inline"

    reloaded_docx = c.get(f"/api/reader/documents/{docx_id}").json()
    assert "Die Verantwortung liegt bei uns allen." in reloaded_docx["html_content"]
    reloaded_docx_edits = c.get(f"/api/reader/documents/{docx_id}/text-edits").json()["items"]
    assert len(reloaded_docx_edits) == 1
    assert reloaded_docx_edits[0]["id"] == d_edit_obj["id"]

    # 3. Undo DOCX deletion -> synced to SQLite on reload
    assert c.delete(f"/api/reader/text-edits/{d_edit_obj['id']}").status_code == 200
    assert c.get(f"/api/reader/documents/{docx_id}/text-edits").json()["total"] == 0

    # 4. Persist PDF background-matched erase mask (with multi-line pdf_mask_rects) & undo
    p_edit = c.post(
        f"/api/reader/documents/{pdf_id}/text-edits",
        json={
            "page_num": 2,
            "edit_type": "erase",
            "x_norm": 0.1,
            "y_norm": 0.2,
            "w_norm": 0.75,
            "h_norm": 0.05,
            "original_text": "unwanted phrase across lines",
            "new_text": "",
            "bg_mode": "auto",
            "docx_anchor": {
                "type": "pdf_quick_delete",
                "mode": "pdf_box",
                "pdf_mask_rects": [
                    {"x": 0.45, "y": 0.2, "w": 0.4, "h": 0.02},
                    {"x": 0.1, "y": 0.23, "w": 0.35, "h": 0.02},
                ],
            },
        },
    )
    assert p_edit.status_code == 200
    p_edit_obj = p_edit.json()
    assert p_edit_obj["edit_type"] == "erase"
    assert p_edit_obj["bg_mode"] == "auto"
    assert len(p_edit_obj["docx_anchor"]["pdf_mask_rects"]) == 2

    assert c.get(f"/api/reader/documents/{pdf_id}/text-edits?page_num=2").json()["total"] == 1
    assert c.delete(f"/api/reader/text-edits/{p_edit_obj['id']}").status_code == 200
    assert c.get(f"/api/reader/documents/{pdf_id}/text-edits").json()["total"] == 0

    # Original files on disk untouched!
    assert _hashlib.sha256(docx_disk.read_bytes()).hexdigest() == docx_sha
    assert _hashlib.sha256(pdf_disk.read_bytes()).hexdigest() == pdf_sha

    # Clean up test docs
    assert c.delete(f"/api/reader/documents/{docx_id}").status_code == 200
    assert c.delete(f"/api/reader/documents/{pdf_id}").status_code == 200


def test_reader_high_range_zoom_docx_pdf_shortcuts_persistence_and_clamping(client):
    c, _reader_dir = client
    res = c.get("/reader/")
    assert res.status_code == 200
    html = res.text

    # 1. Verify UI controls, CSS fluid docx width, overflow prevention & slim 38px toolbar
    for tok in (
        'id="reader-zoom-group"',
        'id="btn-tb-zoom-out"',
        'id="btn-tb-zoom-reset"',
        'id="btn-tb-zoom-in"',
        'id="btn-zoom-out"',
        'id="zoom-pct-label"',
        'id="btn-zoom-in"',
        'id="btn-fit-width"',
        "READER_ZOOM_STORAGE_KEY",
        "READER_DOCX_ZOOM_STORAGE_KEY",
        "READER_PDF_ZOOM_STORAGE_KEY",
        "READER_MAX_ZOOM = 3.0",
        "prepareDocxZoomableElements",
        "applyDocxZoomChange",
        "handleReaderZoomStep",
        "handleReaderZoomReset",
        "handleReaderFitWidthToggle",
        "calc(17px * var(--docx-zoom, 1))",
        "overflow-x: clip;",
        "overflow-wrap: break-word;",
        "overflow-wrap: anywhere;",
    ):
        assert tok in html, f"Missing zoom token in reader.html: {tok}"

    tb_block = html[html.index(".reader-toolbar {") : html.index(".reader-toolbar::-webkit-scrollbar")]
    assert "height: 38px;" in tb_block
    assert "flex-wrap: nowrap;" in tb_block

    docx_stage_css = html[html.index("/* DOCX Stage */") : html.index("@media (max-width: 640px)")]
    assert "max-width: 840px;" not in docx_stage_css
    assert "max-width: 100%;" in docx_stage_css

    scripts = re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, re.DOTALL)
    assert scripts
    for idx, s in enumerate(scripts):
        chk = subprocess.run(["node", "--check", "-"], input=s, text=True, capture_output=True)
        assert chk.returncode == 0, f"reader.html script #{idx} syntax error:\n{chk.stderr}"

    main_script = scripts[-1]

    # Extract actual reader.html functions to execute in Node
    portal_zoom_js = main_script[
        main_script.index("let portalZoomScale = 1.0;")
        : main_script.index("function syncAutoTtsUI()")
    ]
    compute_pdf_js = main_script[
        main_script.index("function computePdfScaleForPage(")
        : main_script.index("const INK_LUT_CACHE = {")
    ]
    zoom_helpers_js = main_script[
        main_script.index("function saveReaderZoomToStorage(")
        : main_script.index("function extractNativePdfParagraphs(")
    ]
    pdf_zoom_js = main_script[
        main_script.index("function applyPdfZoomChange(")
        : main_script.index("async function renderActivePdfPage(")
    ]
    pop_pos_js = main_script[
        main_script.index("function positionPopover(")
        : main_script.index("function normalizeHighlightMatchText(")
    ]
    wheel_js = main_script[
        main_script.index("// Ctrl + Mouse Wheel smooth zoom")
        : main_script.index("// Document Reading Surface Listeners")
    ]
    keydown_js = main_script[
        main_script.index("// Keyboard navigation & Drawing Undo (Ctrl+Z)")
        : main_script.index("// Cross-tab & Portal Sync")
    ]
    insp_pos_js = main_script[
        main_script.index("function positionTextEditInspectorNearRect(")
        : main_script.index("function getCurrentEditedObj(")
    ]

    node_harness = f"""
const assert = require('assert');
const store = {{}};
const localStorage = {{
  getItem: (k) => (k in store ? store[k] : null),
  setItem: (k, v) => {{ store[k] = String(v); }},
  removeItem: (k) => {{ delete store[k]; }},
}};

const DOCX_MIN_ZOOM = 0.7;
const PDF_MIN_ZOOM = 0.5;
const READER_MAX_ZOOM = 3.0;
const READER_ZOOM_STORAGE_KEY = 'reader_zoom_v1';
const READER_DOCX_ZOOM_STORAGE_KEY = 'reader_docx_zoom_v1';
const READER_PDF_ZOOM_STORAGE_KEY = 'reader_pdf_zoom_v1';
const READER_DOCX_FLUID_STORAGE_KEY = 'reader_docx_fluid_width_v1';
const CLEAN_FONT_STORAGE_KEY = 'reader_clean_font_px_v1';

let currentDoc = {{ id: 10, file_type: 'docx', last_zoom: 1.0, page_count: 1 }};
let currentPage = 1;
let currentZoom = 1.0;
let fitWidthActive = false;
let docxFluidWidth = true;
let readerViewMode = 'original';
let cleanFontSizePx = 18;
let pdfDefaultBaseWidth = 595;
let pdfDefaultBaseHeight = 842;
let renderGeneration = 0;
let wheelZoomRenderTimer = null;
let drawModeActive = false;
let activeNoteTool = '';
let lesenDrawModeActive = false;
let activeLesenDrawStrokeState = null;
let activeDrawStrokeState = null;
let activeNoteCreationState = null;
let editingNoteId = null;
let popoverState = {{ mode: 'word' }};
let activeTextEditId = null;
let draftTextEdit = null;
let textEditModeActive = false;
let textEditUndoStack = [];
let lesenDrawer = null;
let cleanContent = null;
let pdfViewerRoot = null;
const toasts = [];
let saveStateCalls = 0;
let pdfPumpCalls = 0;
let examRenderCalls = 0;
let notesRenderCalls = 0;
let textEditsRenderCalls = 0;
const pageSlotsMap = new Map();

function mkClassList(init = []) {{
  const s = new Set(init);
  return {{
    add: (x) => s.add(x),
    remove: (x) => s.delete(x),
    toggle: (x, f) => (f === undefined ? (s.has(x) ? s.delete(x) : s.add(x)) : (f ? s.add(x) : s.delete(x))),
    contains: (x) => s.has(x),
    _s: s,
  }};
}}

function mkStyle() {{
  const props = {{}};
  return {{
    setProperty: (k, v) => {{ props[k] = String(v); }},
    getPropertyValue: (k) => props[k] || '',
    _props: props,
  }};
}}

function mkStyledEl(tagName, styleObj = {{}}) {{
  const attrs = {{}};
  return {{
    tagName,
    style: Object.assign(mkStyle(), styleObj),
    classList: mkClassList(),
    setAttribute: (k, v) => {{ attrs[k] = String(v); }},
    getAttribute: (k) => (k in attrs ? attrs[k] : null),
  }};
}}

const docListeners = {{}};
const vpListeners = {{}};
const window = {{ innerWidth: 680, innerHeight: 740, addEventListener: () => {{}} }};
const document = {{
  documentElement: {{ style: mkStyle() }},
  addEventListener: (ev, fn) => {{ (docListeners[ev] = docListeners[ev] || []).push(fn); }},
}};

const zoomPctLabel = {{ textContent: '100%' }};
const btnTbZoomReset = {{ textContent: '100%' }};
const btnFitWidth = {{ classList: mkClassList() }};
const libraryOverlay = {{ classList: mkClassList(['hidden']) }};
const readerPopover = {{
  style: mkStyle(),
  classList: mkClassList(),
  offsetWidth: 284,
  offsetHeight: 150,
  querySelector: () => null,
}};
const textEditInspector = {{
  style: mkStyle(),
  offsetWidth: 318,
  offsetHeight: 205,
}};

const spanPt = mkStyledEl('SPAN', {{ fontSize: '11pt' }});
const spanHeadPt = mkStyledEl('SPAN', {{ fontSize: '18.5pt' }});
const spanEm = mkStyledEl('SPAN', {{ fontSize: '1.2em' }});
const imgWord = mkStyledEl('IMG', {{ width: '480px' }});
const floatTxt = mkStyledEl('DIV', {{ fontSize: '16px' }});
floatTxt.setAttribute('data-base-font-size', '16');

const docxStage = {{ classList: mkClassList() }};
const docxContent = {{
  style: mkStyle(),
  querySelectorAll: (sel) => (sel === '[style]' ? [spanPt, spanHeadPt, spanEm, imgWord] : []),
}};
const docxEditsOverlay = {{
  querySelectorAll: (sel) => (sel === '.text-edit-text[data-base-font-size]' ? [floatTxt] : []),
}};
const readerViewport = {{
  clientWidth: 1200,
  clientHeight: 760,
  scrollTop: 0,
  addEventListener: (ev, fn) => {{ (vpListeners[ev] = vpListeners[ev] || []).push(fn); }},
}};

function isPdfCleanModeActive() {{ return currentDoc && currentDoc.file_type === 'pdf' && readerViewMode === 'clean'; }}
function syncCleanFontUI() {{}}
function scheduleSaveDocState() {{ saveStateCalls += 1; }}
function showToast(m) {{ toasts.push(m); }}
function schedulePdfRenderPump() {{ pdfPumpCalls += 1; }}
function renderPdfExamHighlights() {{ examRenderCalls += 1; }}
function renderPdfPageNotes() {{ notesRenderCalls += 1; }}
function renderPdfPageTextEdits() {{ textEditsRenderCalls += 1; }}
function rescaleOcrTextOverlay() {{}}
function closePopover() {{}}
function closeAllDropdownMenus() {{}}
function closeColorPickerPopover() {{}}
function hideDrawClearConfirm() {{}}
function closeSearchPopover() {{}}
function closeBatchPopover() {{}}
function resetTextLayerSelectionTrap() {{}}
function goToPdfPage() {{}}

{portal_zoom_js}
{compute_pdf_js}
{zoom_helpers_js}
{pdf_zoom_js}
{pop_pos_js}
{wheel_js}
{keydown_js}
{insp_pos_js}

// 1. Portal zoom unlocks 220%
applyPortalZoom(220);
assert.strictEqual(portalZoomScale, 2.2);
assert.strictEqual(document.documentElement.style.zoom, '2.2');

// 2. DOCX inline pt font scaling + img scaling + relative em preservation
prepareDocxZoomableElements(docxContent);
assert.strictEqual(spanPt.getAttribute('data-docx-base-fs'), '11pt');
assert.strictEqual(spanPt.style.fontSize, 'calc(11pt * var(--docx-zoom, 1))');
assert.strictEqual(spanHeadPt.style.fontSize, 'calc(18.5pt * var(--docx-zoom, 1))');
assert.strictEqual(spanEm.style.fontSize, '1.2em', 'Relative em must inherit instead of compounding');
assert.strictEqual(imgWord.style.width, 'min(100%, calc(480px * var(--docx-zoom, 1)))');
assert.strictEqual(imgWord.style.maxWidth, '100%');

// 3. DOCX zooms smoothly up to 300% via step, wheel, and keyboard + persists in localStorage
applyDocxZoomChange(2.6, true);
assert.strictEqual(currentZoom, 2.6);
assert.strictEqual(docxContent.style.getPropertyValue('--docx-zoom'), '2.6');
assert.strictEqual(zoomPctLabel.textContent, '260%');
assert.strictEqual(btnTbZoomReset.textContent, '260%');
assert.strictEqual(floatTxt.style.fontSize, '41.60px');
assert.strictEqual(store[READER_DOCX_ZOOM_STORAGE_KEY], '2.6');

// Ctrl + Wheel zoom in reaches 300% ceiling
let wheelPrevented = false;
vpListeners.wheel[0]({{ ctrlKey: true, deltaY: -120, preventDefault: () => {{ wheelPrevented = true; }} }});
assert.strictEqual(wheelPrevented, true);
assert.strictEqual(currentZoom, 2.86);
vpListeners.wheel[0]({{ ctrlKey: true, deltaY: -120, preventDefault: () => {{}} }});
assert.strictEqual(currentZoom, 3.0);
assert.strictEqual(btnTbZoomReset.textContent, '300%');

// Ctrl + 0 resets DOCX zoom to 100%
let k0Prevented = false;
docListeners.keydown[0]({{ ctrlKey: true, key: '0', preventDefault: () => {{ k0Prevented = true; }}, target: {{ tagName: 'BODY' }} }});
assert.strictEqual(k0Prevented, true);
assert.strictEqual(currentZoom, 1.0);
assert.strictEqual(btnTbZoomReset.textContent, '100%');

// Ctrl + + steps up, Ctrl + - steps down to 70% min
docListeners.keydown[0]({{ ctrlKey: true, key: '+', preventDefault: () => {{}}, target: {{ tagName: 'BODY' }} }});
assert.strictEqual(currentZoom, 1.15);
for (let i = 0; i < 6; i++) {{
  docListeners.keydown[0]({{ ctrlKey: true, key: '-', preventDefault: () => {{}}, target: {{ tagName: 'BODY' }} }});
}}
assert.strictEqual(currentZoom, 0.7);
assert.strictEqual(store[READER_DOCX_ZOOM_STORAGE_KEY], '0.7');

// Restore DOCX zoom from localStorage even on fresh doc with last_zoom = 1.0
applyDocxZoomChange(2.45, true);
const restoredDocx = loadSavedZoomForDoc({{ id: 99, file_type: 'docx', last_zoom: 1.0 }});
assert.strictEqual(restoredDocx.zoom, 2.45);
assert.strictEqual(restoredDocx.fitWidth, false);

// Toggle fluid width option
assert.strictEqual(docxStage.classList.contains('docx-compact-width'), false);
handleReaderFitWidthToggle();
assert.strictEqual(docxFluidWidth, false);
assert.strictEqual(docxStage.classList.contains('docx-compact-width'), true);
handleReaderFitWidthToggle();
assert.strictEqual(docxFluidWidth, true);
assert.strictEqual(docxStage.classList.contains('docx-compact-width'), false);

// 4. PDF zoom parity up to 300% + overlay re-renders + localStorage persistence
currentDoc = {{ id: 20, file_type: 'pdf', last_zoom: 1.0, page_count: 5 }};
const mockSlot = {{
  pageNum: 1,
  baseWidth: 595,
  baseHeight: 842,
  aspectRatio: 842 / 595,
  renderedKey: 'k',
  slotEl: {{ offsetTop: 0, offsetHeight: 842, style: mkStyle() }},
  wrapperEl: {{ querySelector: () => null }},
  textLayerEl: {{ style: mkStyle(), querySelector: () => null }},
}};
pageSlotsMap.set(1, mockSlot);
applyPdfZoomChange(2.85, false, false);
assert.strictEqual(currentZoom, 2.85);
assert.strictEqual(btnTbZoomReset.textContent, '285%');
assert.strictEqual(zoomPctLabel.textContent, '285%');
assert.ok(textEditsRenderCalls >= 1 && notesRenderCalls >= 1 && examRenderCalls >= 1);
docListeners.keydown[0]({{ ctrlKey: true, key: '+', preventDefault: () => {{}}, target: {{ tagName: 'BODY' }} }});
assert.strictEqual(currentZoom, 3.0);
const restoredPdf = loadSavedZoomForDoc({{ id: 20, file_type: 'pdf', last_zoom: 1.0 }});
assert.strictEqual(restoredPdf.zoom, 3.0);
assert.strictEqual(restoredPdf.fitWidth, false);

// 5. High-zoom split-screen popover & inspector viewport clamping (portal 220%, narrow 460x600)
window.innerWidth = 460;
window.innerHeight = 600;
applyPortalZoom(220);
positionPopover({{ left: 410, right: 455, top: 550, bottom: 590, width: 45, height: 40 }});
const z = portalZoomScale;
const vw = window.innerWidth / z;
const vh = window.innerHeight / z;
const pLeft = parseInt(readerPopover.style.left, 10);
const pTop = parseInt(readerPopover.style.top, 10);
const pMaxW = parseInt(readerPopover.style.maxWidth, 10);
const pMaxH = parseInt(readerPopover.style.maxHeight, 10);
assert.ok(pMaxW <= vw - 16 + 1, `maxWidth ${{pMaxW}} exceeded vw ${{vw}}`);
assert.ok(pMaxH <= vh - 16 + 1, `maxHeight ${{pMaxH}} exceeded vh ${{vh}}`);
assert.ok(pLeft >= 8 && pLeft + Math.min(pMaxW, readerPopover.offsetWidth) <= vw - 7, 'Popover horizontally out of bounds');
assert.ok(pTop >= 8 && pTop + Math.min(pMaxH, readerPopover.offsetHeight) <= vh - 7, 'Popover vertically out of bounds');

positionTextEditInspectorNearRect({{ left: 420, right: 455, top: 560, bottom: 590, width: 35, height: 30 }});
const inspMaxW = parseInt(textEditInspector.style.maxWidth, 10);
assert.ok(inspMaxW <= vw - 20 + 1, 'Inspector maxWidth must fit high-zoom narrow viewport');
console.log('READER_ZOOM_DOCX_PDF_300_OK');
"""
    run_res = subprocess.run(["node", "-e", node_harness], text=True, capture_output=True)
    assert run_res.returncode == 0, f"Reader zoom harness failed:\n{run_res.stderr}\n{run_res.stdout}"
    assert "READER_ZOOM_DOCX_PDF_300_OK" in run_res.stdout


def test_reader_b2_expander_endpoint_cache_more_zero_slash_and_429(client, monkeypatch):
    import inspect
    from app.db import _ensure_reader_tables, get_db
    from app.services import reader_b2_expander

    c, _reader_dir = client

    with get_db() as conn:
        _ensure_reader_tables(conn)
        conn.execute("DELETE FROM reader_b2_expansion_cache")

    # Zero Gemini guarantee in B2 Expander backend
    src = inspect.getsource(reader_b2_expander).lower()
    for forbidden in ("generativelanguage", "google.generativeai", "google.genai", "google_api_key", "gemini-"):
        assert forbidden not in src

    # Empty / missing Groq key -> 503
    monkeypatch.setattr(reader_b2_expander, "_resolve_groq_api_key", lambda: "")
    no_key_res = c.post(
        "/api/reader/b2-expand",
        json={
            "selected_text": "Man kann doppelseitig drucken.",
            "topic_title": "1. Umweltschutz & Müll vermeiden",
            "option_title": "4) Papier sparen",
        },
    )
    assert no_key_res.status_code == 503
    assert "no-store" in (no_key_res.headers.get("cache-control") or "").lower()

    # Whitespace-only input -> 400
    monkeypatch.setattr(reader_b2_expander, "_resolve_groq_api_key", lambda: "test-groq-key")
    bad_inp = c.post(
        "/api/reader/b2-expand",
        json={"selected_text": "   ", "topic_title": "1. Umweltschutz"},
    )
    assert bad_inp.status_code == 400

    # Mock Groq unified 4-tab generation + per-section generate-more + 429
    calls = []

    def _fake_groq(api_key, messages, **kwargs):
        calls.append({"messages": messages, "kwargs": kwargs})
        user_msg = "\n".join(str(m.get("content") or "") for m in messages if m.get("role") == "user")
        if "rate_limit_case" in user_msg:
            raise reader_b2_expander._GROQ_MOD.GroqCallError(
                "rate limit reached",
                status_code=429,
                retry_after_sec=11.0,
                limit_type="tpm",
            )
        if "Target Section:" in user_msg:
            return {
                "_model": "openai/gpt-oss-120b",
                "items": [
                    {
                        "de": "Man kann im Büro oder zu Hause doppelseitig drucken.",
                        "ar": "يمكن الطباعة على الوجهين في المكتب أو البيت.",
                    },
                    {
                        "de": "Außerdem lassen sich digitale Notizen und / oder Belege direkt speichern, damit man weniger Papier verbraucht.",
                        "ar": "كما يمكن حفظ الملاحظات والإيصالات رقمياً لتقليل استهلاك الورق.",
                    },
                    {
                        "de": "Dadurch schont man den Wald / die Umwelt, weil weniger Bäume gefällt werden.",
                        "ar": "وبذلك نحافظ على الغابات لأن عدداً أقل من الأشجار يُقطع.",
                    },
                ],
            }
        return {
            "_model": "openai/gpt-oss-120b",
            "sections": {
                "clarification": [
                    {
                        "de": "Damit meine ich, dass wir im Büro / Zuhause beide Seiten eines Blattes nutzen.",
                        "ar": "أقصد بذلك أن نستخدم وجهي الورقة.",
                    },
                    {
                        "de": "Konkret bedeutet das, dass man Rechnungen lieber digital statt gedruckt liest.",
                        "ar": "عملياً يعني هذا قراءة الفواتير رقمياً بدل طباعتها.",
                    },
                ],
                "everyday": [
                    {
                        "de": "Im Alltag funktioniert das ganz einfach, indem man den Drucker standardmäßig auf Duplexdruck stellt.",
                        "ar": "في الحياة اليومية يتم ذلك بضبط الطابعة على الوجهين.",
                    }
                ],
                "example": [
                    {
                        "de": "Ein gutes Beispiel aus dem Alltag ist der Kauf eines Bahntickets über das Smartphone, weil man kein Papierticket mehr braucht.",
                        "ar": "مثال جيد هو شراء تذكرة القطار عبر الهاتف.",
                    }
                ],
                "advantages": [
                    {
                        "angle": "ميزة 1: حماية البيئة",
                        "sentences": [
                            {
                                "de": "Ein großer Vorteil ist, dass weniger Bäume gefällt werden und weniger Müll entsteht.",
                                "ar": "الميزة الكبرى هي تقليل قطع الأشجار والنفايات.",
                            }
                        ],
                    }
                ],
                "disadvantages": [
                    {
                        "angle": "عيب 1: الاعتماد على الشاشات",
                        "sentences": [
                            {
                                "de": "Ein Problem ist, dass manche Menschen lange Texte ungern auf dem Bildschirm lesen.",
                                "ar": "المشكلة أن البعض لا يفضل قراءة النصوص الطويلة على الشاشة.",
                            }
                        ],
                    }
                ],
                "evaluation": [
                    {
                        "de": "Trotzdem überwiegen die Vorteile, weil man mit wenig Aufwand viel Papier sparen kann.",
                        "ar": "مع ذلك تغلب المميزات لأن توفير الورق سهل وبجهد بسيط.",
                    }
                ],
                "questions": [
                    {
                        "question_de": "Wie könnte man ältere Menschen beim digitalen Sparen unterstützen?",
                        "question_ar": "كيف نساعد كبار السن في التوفير الرقمي؟",
                        "answer_de": "Man könnte kurze Kurse anbieten, damit ältere Menschen digitale Alternativen sicher nutzen können.",
                        "answer_ar": "يمكن تقديم دورات قصيرة لتمكينهم من استخدام البدائل الرقمية بأمان.",
                    }
                ],
            },
        }

    monkeypatch.setattr(reader_b2_expander._GROQ_MOD, "post_groq_chat_json", _fake_groq)

    # 1. Initial call: generates via Groq + removes '/' clutter + saves in SQLite
    res1 = c.post(
        "/api/reader/b2-expand",
        json={
            "selected_text": "Man kann im Büro doppelseitig drucken.",
            "topic_title": "1. Umweltschutz & Müll vermeiden",
            "option_title": "4) Papier sparen",
            "doc_title": "B2 Sprechen Thema 1",
        },
    )
    assert res1.status_code == 200
    assert "no-store" in (res1.headers.get("cache-control") or "").lower()
    d1 = res1.json()
    assert d1["cached"] is False
    assert d1["provider"] == "groq"
    assert d1["topic_title"] == "1. Umweltschutz & Müll vermeiden"
    assert d1["option_title"] == "4) Papier sparen"
    assert len(calls) == 1
    sec = d1["sections"]
    for req_sec in ("clarification", "everyday", "example", "advantages", "disadvantages", "evaluation", "questions"):
        assert len(sec[req_sec]) >= 1
    # Verify deterministic '/' sanitization across every generated German line
    for s_name in ("clarification", "everyday", "example", "advantages", "disadvantages", "evaluation"):
        for item in sec[s_name]:
            assert "/" not in item["de"], f"Unexpected '/' in {s_name}: {item['de']}"
            assert item["id"]
    for q_item in sec["questions"]:
        assert "/" not in q_item["question_de"]
        assert "/" not in q_item["answer_de"]
    assert "im Büro beide Seiten" in sec["clarification"][0]["de"]

    # 2. Second identical call: loads instantaneously offline from SQLite cache (0 Groq calls!)
    monkeypatch.setattr(reader_b2_expander, "_resolve_groq_api_key", lambda: "")
    res2 = c.post(
        "/api/reader/b2-expand",
        json={
            "selected_text": "Man kann im Büro doppelseitig drucken.",
            "topic_title": "1. Umweltschutz & Müll vermeiden",
            "option_title": "4) Papier sparen",
        },
    )
    assert res2.status_code == 200
    assert res2.json()["cached"] is True
    assert len(calls) == 1

    # 3. force_refresh=True bypasses cache and calls Groq again
    monkeypatch.setattr(reader_b2_expander, "_resolve_groq_api_key", lambda: "test-groq-key")
    res_refresh = c.post(
        "/api/reader/b2-expand",
        json={
            "selected_text": "Man kann im Büro doppelseitig drucken.",
            "topic_title": "1. Umweltschutz & Müll vermeiden",
            "option_title": "4) Papier sparen",
            "force_refresh": True,
        },
    )
    assert res_refresh.status_code == 200
    assert res_refresh.json()["cached"] is False
    assert len(calls) == 2

    # 4. Per-section generate-more passes exclude_sentences, deduplicates, appends, updates cache
    existing_dup = "Man kann im Büro oder zu Hause doppelseitig drucken."
    more_res = c.post(
        "/api/reader/b2-expand/more",
        json={
            "selected_text": "Man kann im Büro doppelseitig drucken.",
            "topic_title": "1. Umweltschutz & Müll vermeiden",
            "option_title": "4) Papier sparen",
            "section": "clarification",
            "exclude_sentences": [existing_dup, sec["clarification"][0]["de"]],
        },
    )
    assert more_res.status_code == 200
    assert "no-store" in (more_res.headers.get("cache-control") or "").lower()
    more_data = more_res.json()
    assert more_data["cache_updated"] is True
    assert len(calls) == 3
    sent_prompt = "\n".join(str(m.get("content") or "") for m in calls[-1]["messages"])
    assert existing_dup in sent_prompt
    new_des = [x["de"] for x in more_data["new_items"]]
    assert existing_dup not in new_des
    assert len(new_des) == 2
    for nd in new_des:
        assert "/" not in nd

    # Reopening from SQLite cache preserves appended items
    reopen = c.post(
        "/api/reader/b2-expand",
        json={
            "selected_text": "Man kann im Büro doppelseitig drucken.",
            "topic_title": "1. Umweltschutz & Müll vermeiden",
            "option_title": "4) Papier sparen",
        },
    )
    assert reopen.status_code == 200
    assert reopen.json()["cached"] is True
    assert len(reopen.json()["sections"]["clarification"]) == 4

    # 5. Invalid section in /more -> 400
    bad_sec = c.post(
        "/api/reader/b2-expand/more",
        json={
            "selected_text": "Man kann im Büro doppelseitig drucken.",
            "section": "invalid_sec",
        },
    )
    assert bad_sec.status_code == 400

    # 6. Live in-card item update syncs SQLite cache before insertion
    upd_res = c.post(
        "/api/reader/b2-expand/update-item",
        json={
            "selected_text": "Man kann im Büro doppelseitig drucken.",
            "topic_title": "1. Umweltschutz & Müll vermeiden",
            "option_title": "4) Papier sparen",
            "section": "clarification",
            "item_index": 0,
            "field": "de",
            "new_text": "Damit meine ich, dass wir konsequent beide Seiten nutzen.",
        },
    )
    assert upd_res.status_code == 200
    assert upd_res.json()["updated"] is True
    recheck = c.post(
        "/api/reader/b2-expand",
        json={
            "selected_text": "Man kann im Büro doppelseitig drucken.",
            "topic_title": "1. Umweltschutz & Müll vermeiden",
            "option_title": "4) Papier sparen",
        },
    )
    assert recheck.json()["sections"]["clarification"][0]["de"] == "Damit meine ich, dass wir konsequent beide Seiten nutzen."

    # 7. Clean 429 + Retry-After handling
    rl_res = c.post(
        "/api/reader/b2-expand",
        json={
            "selected_text": "rate_limit_case sentence",
            "topic_title": "2. Energie sparen",
            "option_title": "1) Licht ausschalten",
        },
    )
    assert rl_res.status_code == 429
    assert rl_res.headers.get("retry-after") == "11"
    assert "no-store" in (rl_res.headers.get("cache-control") or "").lower()


def test_reader_b2_expander_ui_js_docx_insertion_and_live_card_edit(client):
    import re
    import subprocess
    from pathlib import Path

    c, _reader_dir = client
    html = c.get("/reader/").text
    assert 'id="b2-expander-drawer"' in html
    assert 'id="b2-resize-handle"' in html
    assert 'id="btn-b2-wide-toggle"' in html
    assert 'id="btn-b2-refresh"' in html
    assert 'data-pop-b2-expand="1"' in html
    assert "🎯 تفصيل B2" in html
    for tab_label in ("الشرح والمثال", "المميزات", "العيوب والتقييم", "أسئلة بعد العرض"):
        assert tab_label in html
    assert "➕ توليد أفكار أخرى" in html

    # Zero toolbar bloat: reader-toolbar header must NOT contain B2 trigger button
    tb_html = html[html.index('<header id="reader-toolbar"') : html.index("</header>")]
    assert "btn-b2" not in tb_html and "تفصيل B2" not in tb_html

    # Popover z-index (950) strictly above B2 drawer z-index (62 / 80)
    pop_z = int(re.search(r"\.reader-popover\s*\{[^}]*z-index:\s*(\d+)", html).group(1))
    b2_z = int(re.search(r"\.b2-expander-drawer\s*\{[^}]*z-index:\s*(\d+)", html).group(1))
    assert pop_z > b2_z

    # Portal theme CSS overrides present cleanly
    theme_css = (Path(__file__).resolve().parents[2] / "static" / "portal-theme.css").read_text(encoding="utf-8")
    for sel in (".pop-btn.btn-b2-expand", ".b2-expander-drawer", ".b2-docx-group-box", ".b2-docx-line", ".b2-add-btn.is-added"):
        assert sel in theme_css

    scripts = [s for s in re.findall(r"<script(?:\s+[^>]*)?>(.*?)</script>", html, re.S) if s.strip()]
    assert len(scripts) >= 1
    for i, s in enumerate(scripts):
        chk = subprocess.run(["node", "--check", "-"], input=s, text=True, encoding="utf-8", capture_output=True)
        assert chk.returncode == 0, f"reader.html script #{i} syntax error:\n{chk.stderr}"

    main_script = scripts[-1]

    # Slice self-contained pure B2 helpers + DOCX insertion + context detection
    b2_start = main_script.index("// Goethe-Zertifikat B2 Sprechen Option Expander")
    b2_end = main_script.index("// Wire B2 Expander Drawer Controls", b2_start)
    b2_module_code = main_script[b2_start:b2_end]

    undo_start = main_script.index("async function executeTextEditUndoOp(")
    undo_end = main_script.index("async function undoLastTextEdit(", undo_start)
    undo_code = main_script[undo_start:undo_end]

    node_harness = f"""
const assert = require('assert');
const STORAGE = {{}};
const localStorage = {{
  getItem: (k) => (k in STORAGE ? STORAGE[k] : null),
  setItem: (k, v) => {{ STORAGE[k] = String(v); }},
}};
function escHtml(s) {{
  return String(s == null ? '' : s)
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
}}
let toastMsgs = [];
function showToast(m) {{ toastMsgs.push(String(m)); }}
function closePopover() {{ popoverState = null; }}
let currentDoc = {{ id: 42, file_type: 'docx', title: 'Sprechen_B2.docx' }};
let currentPage = 1;
let popoverState = null;
let textEditsList = [];
let activeTextEditId = null;
let textEditUndoStack = [];
let fetchCalls = [];
function cloneTextEditSnapshot(o) {{ return JSON.parse(JSON.stringify(o)); }}
function pushTextEditUndoEntry(op) {{ const full = {{ docId: currentDoc ? Number(currentDoc.id) : null, ...op }}; textEditUndoStack.push(full); return full; }}
function closeTextEditInspector() {{}}
function syncTextEditUndoUI() {{}}
function syncTextEditToolbarUI() {{}}
function renderDocxFloatingTextEdits() {{}}
function applyHighlightsToLeafBlocks() {{}}
function wrapBlockRangeWithMark() {{ return true; }}
function getOffsetInsideBlock() {{ return 0; }}
function matchOcrPageRectsForPhrase() {{ return []; }}

function mkEl(tag, text = '') {{
  const el = {{
    tagName: tag.toUpperCase(),
    _text: text,
    className: '',
    style: {{}},
    attrs: {{}},
    children: [],
    parentElement: null,
    parentNode: null,
    innerHTML: '',
    scrollTop: 0,
    classList: {{
      add(c) {{ el.className = Array.from(new Set([...el.className.split(/\\s+/).filter(Boolean), c])).join(' '); }},
      remove(c) {{ el.className = el.className.split(/\\s+/).filter((x) => x && x !== c).join(' '); }},
      toggle(c, f) {{ if (f === undefined) f = !el.classList.contains(c); f ? el.classList.add(c) : el.classList.remove(c); }},
      contains(c) {{ return el.className.split(/\\s+/).includes(c); }},
    }},
    setAttribute(k, v) {{ el.attrs[k] = String(v); }},
    getAttribute(k) {{ return k in el.attrs ? el.attrs[k] : null; }},
    hasAttribute(k) {{ return k in el.attrs; }},
    removeAttribute(k) {{ delete el.attrs[k]; }},
    appendChild(child) {{ child.parentElement = el; child.parentNode = el; el.children.push(child); return child; }},
    remove() {{
      if (el.parentNode && Array.isArray(el.parentNode.children)) {{
        const i = el.parentNode.children.indexOf(el);
        if (i >= 0) el.parentNode.children.splice(i, 1);
      }}
      el.parentNode = null;
      el.parentElement = null;
    }},
    insertAdjacentElement(pos, newEl) {{
      if (pos === 'afterend' && el.parentNode) {{
        const p = el.parentNode;
        const idx = p.children.indexOf(el);
        newEl.parentNode = p;
        newEl.parentElement = p;
        p.children.splice(idx + 1, 0, newEl);
      }}
      return newEl;
    }},
    contains(target) {{
      let cur = target;
      while (cur) {{ if (cur === el) return true; cur = cur.parentElement; }}
      return false;
    }},
    closest(sel) {{
      const parts = sel.split(',').map((s) => s.trim());
      let cur = el;
      while (cur) {{
        for (const p of parts) {{
          if (p === 'table' && cur.tagName === 'TABLE') return cur;
          if (p === 'tr' && cur.tagName === 'TR') return cur;
          if (p === '[data-block-idx]' && cur.hasAttribute('data-block-idx')) return cur;
          if (p === '.b2-docx-group-box' && cur.classList.contains('b2-docx-group-box')) return cur;
          if (p.startsWith('.') && cur.classList.contains(p.slice(1).split('[')[0])) return cur;
        }}
        cur = cur.parentElement;
      }}
      return null;
    }},
    querySelectorAll(sel) {{
      const out = [];
      const parts = sel.split(',').map((s) => s.trim());
      function matchOne(n, p) {{
        if (!n) return false;
        if (p === '.b2-docx-group-box') return n.classList.contains('b2-docx-group-box');
        if (p === 'table') return n.tagName === 'TABLE';
        if (p === 'tr') return n.tagName === 'TR';
        if (p === '[data-block-idx]') return n.hasAttribute('data-block-idx');
        if (['p','h1','h2','h3','h4','h5','h6','li','td','th','blockquote','pre'].includes(p)) {{
          return n.tagName === p.toUpperCase();
        }}
        return false;
      }}
      function walk(n) {{
        for (const ch of n.children) {{
          if (parts.some((p) => matchOne(ch, p))) out.push(ch);
          walk(ch);
        }}
      }}
      walk(el);
      return out;
    }},
    querySelector(sel) {{ return el.querySelectorAll(sel)[0] || null; }},
    get textContent() {{
      if (el._text) return el._text;
      return el.children.map((c) => c.textContent).join(' ');
    }},
    set textContent(v) {{ el._text = String(v); }},
  }};
  return el;
}}

const document = {{
  createElement: (tag) => mkEl(tag),
  querySelectorAll: () => [],
  querySelector: () => null,
}};

const docxContent = mkEl('div');
const pThema = mkEl('p', 'THEMA 1 VON 5');
const hTopic = mkEl('h2', '1. Umweltschutz & Müll vermeiden');
const pBoilerplate = mkEl('p', '2. VERSCHIEDENE MÖGLICHKEITEN');
const tbl = mkEl('table');
const tbody = mkEl('tbody');
const tr = mkEl('tr');
const td = mkEl('td');
const pOpt = mkEl('p', '4) Papier sparen | توفير الورق');
const pSent = mkEl('p', 'Man kann doppelseitig drucken, damit man weniger Papier verbraucht.');
td.appendChild(pOpt);
td.appendChild(pSent);
tr.appendChild(td);
tbody.appendChild(tr);
tbl.appendChild(tbody);
docxContent.appendChild(pThema);
docxContent.appendChild(hTopic);
docxContent.appendChild(pBoilerplate);
docxContent.appendChild(tbl);

function indexDocxBlocks() {{
  const sel = 'p, h1, h2, h3, h4, h5, h6, li, td, th, blockquote, pre';
  const cands = docxContent.querySelectorAll(sel);
  const leaves = cands.filter((el) => !el.closest('.b2-docx-group-box') && !el.querySelector(sel));
  leaves.forEach((el, i) => el.setAttribute('data-block-idx', String(i)));
  return leaves;
}}
const b2ExpanderDrawer = mkEl('aside');
const b2DrawerBody = mkEl('div');
const b2SourcePill = mkEl('span');
const b2TopicPill = mkEl('span');
const b2OptionPill = mkEl('span');
const b2SelectedQuoteEl = mkEl('div');
const b2BatchBar = mkEl('div');
const b2BatchCountEl = mkEl('span');
const btnB2InsertSelected = mkEl('button');
const btnB2WideToggle = mkEl('button');
const btnToggleHighlights = mkEl('button');
const highlightsDrawer = mkEl('aside');
highlightsDrawer.classList.add('hidden');
const lesenDrawer = null, notebookDrawer = null;
const B2_WIDE_STORAGE_KEY = 'w', B2_WIDTH_STORAGE_KEY = 'x';
const b2ExpanderCache = new Map();
let b2ExpanderState = {{
  open: true, loading: false, error: '', activeTab: 'genauer',
  topicTitle: '', optionTitle: '', selectedText: '', docTitle: '',
  docId: 42, docFileType: 'docx', cacheKey: 'k1',
  anchorInfo: null, data: null, selectedIds: new Set(), busySections: new Set(),
}};
let nextEditId = 100;
async function fetch(url, opts) {{
  fetchCalls.push({{ url, opts }});
  if (url === '/api/reader/b2-expand/update-item') {{
    return {{ ok: true, json: async () => ({{ updated: true }}) }};
  }}
  return {{ ok: true, json: async () => ({{}}) }};
}}
async function createTextEditApi(payload) {{
  const ed = {{ id: nextEditId++, ...payload }};
  textEditsList.push(ed);
  return ed;
}}
async function patchTextEditApi(id, patch) {{
  const ed = textEditsList.find((x) => Number(x.id) === Number(id));
  if (ed) Object.assign(ed, patch);
  return ed;
}}
async function deleteTextEditApi(id) {{
  textEditsList = textEditsList.filter((x) => Number(x.id) !== Number(id));
}}
function renderAllTextEdits() {{
  renderB2DocxInsertedGroups(indexDocxBlocks());
  syncB2DrawerInsertedUI();
}}

{b2_module_code}
{undo_code}

(async () => {{
  // 1. Verify B2 connectors bolding and zero slash stripping
  const htmlConn = renderB2ConnectorsHtml('Man spart Papier, weil man weniger ausdruckt.');
  assert.ok(htmlConn.includes('<b class="b2-conn">weil</b>'));
  assert.strictEqual(stripB2GermanSlashes('im Büro / Zuhause oder schnell / sicher'), 'im Büro oder schnell');

  // 2. Verify automatic parent-topic & option subheading extraction (ignoring exam template boilerplate)
  const ctx = extractB2ContextFromDocx({{
    selectedText: 'Man kann doppelseitig drucken.',
    selectionRange: {{ startContainer: pSent }},
  }});
  assert.strictEqual(ctx.topicTitle, '1. Umweltschutz & Müll vermeiden');
  assert.strictEqual(ctx.optionTitle, '4) Papier sparen');
  assert.strictEqual(ctx.anchorInfo.anchorKind, 'after_table');
  assert.strictEqual(ctx.anchorInfo.tableIndex, 0);

  // 3. Verify live in-card word replacement BEFORE adding -> updates card + syncs SQLite cache
  b2ExpanderState.topicTitle = ctx.topicTitle;
  b2ExpanderState.optionTitle = ctx.optionTitle;
  b2ExpanderState.selectedText = ctx.selectedText;
  b2ExpanderState.anchorInfo = ctx.anchorInfo;
  b2ExpanderState.data = {{
    cache_key: 'k1',
    sections: {{
      clarification: [{{ id: 'clar_1', de: 'Damit meine ich doppelseitig drucken.', ar: 'أعني الطباعة على الوجهين.' }}],
      everyday: [],
      example: [],
      advantages: [{{ id: 'adv_1', de: 'Ein großer Vorteil ist, dass man Kosten senkt.', ar: 'ميزة كبيرة هي خفض التكاليف.' }}],
      disadvantages: [],
      evaluation: [{{ id: 'eval_1', de: 'Trotzdem lohnt sich Papier sparen sehr.', ar: 'ومع ذلك يستحق توفير الورق جداً.' }}],
      questions: [],
    }},
  }};

  await applyB2CardAlternativeLive(
    {{ sourceType: 'b2_drawer', b2CardMeta: {{ section: 'clarification', itemIndex: 0, field: 'de', itemId: 'clar_1' }} }},
    {{ replacement: 'beidseitig' }},
    'replace',
    'Damit meine ich beidseitig drucken.'
  );
  assert.strictEqual(b2ExpanderState.data.sections.clarification[0].de, 'Damit meine ich beidseitig drucken.');
  assert.ok(fetchCalls.some((c) => c.url === '/api/reader/b2-expand/update-item'));

  // 4. Verify 1-click insertion out-of-order -> automatically grouped canonically below <table>
  await toggleB2ItemInsertIntoDocx('advantages', 0);
  await toggleB2ItemInsertIntoDocx('clarification', 0);
  await toggleB2ItemInsertIntoDocx('evaluation', 0);
  assert.strictEqual(textEditsList.length, 3);
  assert.strictEqual(textEditsList[1].new_text, 'Damit meine ich beidseitig drucken.');

  // Group box sits directly after <table> and keeps canonical section order
  const tblPos = docxContent.children.indexOf(tbl);
  const boxEl = docxContent.children[tblPos + 1];
  assert.ok(boxEl && boxEl.classList.contains('b2-docx-group-box'));
  const subSecs = boxEl.children.filter((ch) => ch.classList.contains('b2-docx-subsec'));
  assert.deepStrictEqual(subSecs.map((s) => s.getAttribute('data-b2-docx-section')), ['clarification', 'advantages', 'evaluation']);

  // Base leaf block indices must remain intact (unchanged inside <table>)
  const leavesAfter = indexDocxBlocks();
  assert.strictEqual(leavesAfter.length, 5); // pThema, hTopic, pBoilerplate, pOpt, pSent

  // Duplicate prevention: clicking toggle on already-added item removes it
  await toggleB2ItemInsertIntoDocx('advantages', 0);
  assert.strictEqual(textEditsList.length, 2);

  // Batch multi-select insertion + undo (b2_batch_create)
  b2ExpanderState.selectedIds.add('adv_1');
  textEditsList = [];
  b2ExpanderState.selectedIds.add('clar_1');
  b2ExpanderState.selectedIds.add('adv_1');
  await insertOrSaveSelectedB2Items();
  assert.strictEqual(textEditsList.length, 2);
  const batchUndo = textEditUndoStack[textEditUndoStack.length - 1];
  assert.strictEqual(batchUndo.action, 'b2_batch_create');
  const undone = await executeTextEditUndoOp(batchUndo);
  assert.strictEqual(undone, true);
  assert.strictEqual(textEditsList.length, 0);

  console.log('B2_EXPANDER_UI_JS_HARNESS_OK');
}})();
"""
    res = subprocess.run(["node", "-"], input=node_harness, text=True, encoding="utf-8", capture_output=True)
    assert res.returncode == 0, f"B2 Expander JS harness failed:\n{res.stderr}\n{res.stdout}"
    assert "B2_EXPANDER_UI_JS_HARNESS_OK" in res.stdout


def test_reader_b2_expander_full_script_dom_click_e2e(client, tmp_path):
    """Executes the ENTIRE reader.html <script> in Node VM with real DOM event dispatch & click lifecycle."""
    import json
    import re
    import subprocess

    c, _reader_dir = client
    html = c.get("/reader/").text
    scripts = [s for s in re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, re.S) if s.strip()]
    assert len(scripts) >= 1
    main_script = scripts[-1]

    script_file = tmp_path / "reader_full_main.js"
    script_file.write_text(main_script, encoding="utf-8")

    # Collect every id="..." declared in reader.html so getElementById matches the live HTML DOM
    all_ids = sorted(set(re.findall(r'\bid="([^"]+)"', html)))
    ids_json = json.dumps(all_ids)
    script_path_json = json.dumps(str(script_file))

    node_runner = f"""
const assert = require('assert');
const fs = require('fs');
const vm = require('vm');

const KNOWN_IDS = {ids_json};
const SCRIPT_SRC = fs.readFileSync({script_path_json}, 'utf8');

const consoleErrors = [];
const consoleWarns = [];

const STORAGE = {{
  reader_last_doc_id_v1: '77',
  videos1_zoom_pct_v1: '110',
  reader_docx_zoom_v1: '1.04',
}};
const localStorage = {{
  getItem: (k) => (k in STORAGE ? STORAGE[k] : null),
  setItem: (k, v) => {{ STORAGE[k] = String(v); }},
  removeItem: (k) => {{ delete STORAGE[k]; }},
}};
const SESSION = {{}};
const sessionStorage = {{
  getItem: (k) => (k in SESSION ? SESSION[k] : null),
  setItem: (k, v) => {{ SESSION[k] = String(v); }},
  removeItem: (k) => {{ delete SESSION[k]; }},
}};

function mkStyle() {{
  const props = {{}};
  return new Proxy(props, {{
    get(target, prop) {{
      if (prop === 'setProperty') return (k, v) => {{ target[k] = String(v); }};
      if (prop === 'getPropertyValue') return (k) => target[k] || '';
      return target[prop] || '';
    }},
    set(target, prop, val) {{
      target[prop] = String(val);
      return true;
    }},
  }});
}}

function matchSimpleSelector(el, sel) {{
  if (!el || el.nodeType !== 1) return false;
  sel = sel.trim();
  if (!sel) return false;
  // Support basic compound selectors like button[data-b2-tab], p.b2-docx-line[data-b2-insert="1"], #id, .cls, [attr="v"]
  let rest = sel;
  const idM = rest.match(/#([A-Za-z0-9_-]+)/g);
  if (idM) {{
    for (const tok of idM) {{
      if ((el.id || '') !== tok.slice(1)) return false;
      rest = rest.replace(tok, '');
    }}
  }}
  const attrMs = [...rest.matchAll(/\\[([^\\]=]+)(?:="([^"]*)")?\\]/g)];
  for (const am of attrMs) {{
    const k = am[1].trim();
    const v = am[2];
    if (!(k in el.attrs)) return false;
    if (v !== undefined && String(el.attrs[k]) !== v) return false;
  }}
  rest = rest.replace(/\\[[^\\]]+\\]/g, '');
  const clsMs = [...rest.matchAll(/\\.([A-Za-z0-9_-]+)/g)];
  for (const cm of clsMs) {{
    if (!el.classList.contains(cm[1])) return false;
  }}
  rest = rest.replace(/\\.[A-Za-z0-9_-]+/g, '').trim();
  if (rest && rest !== '*') {{
    if (el.tagName.toLowerCase() !== rest.toLowerCase()) return false;
  }}
  return true;
}}

function matchesSelector(el, selectorList) {{
  if (!el || el.nodeType !== 1) return false;
  const parts = selectorList.split(',').map((s) => s.trim()).filter(Boolean);
  for (const part of parts) {{
    const tokens = part.split(/\\s+/).filter(Boolean);
    if (tokens.length === 1) {{
      if (matchSimpleSelector(el, tokens[0])) return true;
    }} else if (tokens.length > 1) {{
      if (!matchSimpleSelector(el, tokens[tokens.length - 1])) continue;
      let cur = el.parentElement;
      let idx = tokens.length - 2;
      while (cur && idx >= 0) {{
        if (matchSimpleSelector(cur, tokens[idx])) idx -= 1;
        cur = cur.parentElement;
      }}
      if (idx < 0) return true;
    }}
  }}
  return false;
}}

function parseAttrs(attrStr) {{
  const attrs = {{}};
  const re = /([A-Za-z0-9_:-]+)(?:\\s*=\\s*"([^"]*)")?/g;
  let m;
  while ((m = re.exec(attrStr)) !== null) {{
    attrs[m[1]] = m[2] !== undefined ? m[2] : '';
  }}
  return attrs;
}}

const VOID_TAGS = new Set(['br', 'hr', 'img', 'input', 'col', 'meta', 'link']);

function decodeEntities(s) {{
  return String(s || '')
    .replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/&amp;/g, '&');
}}

function setElementInnerHTML(root, html) {{
  root.children = [];
  root._rawHtml = String(html || '');
  const stack = [root];
  const tokenRe = /<(\\/?)([A-Za-z0-9]+)([^>]*)>|([^<]+)/g;
  let m;
  while ((m = tokenRe.exec(root._rawHtml)) !== null) {{
    const parent = stack[stack.length - 1] || root;
    if (m[4] !== undefined) {{
      const txt = decodeEntities(m[4]);
      if (txt) parent.appendChild(mkTextNode(txt));
    }} else if (m[1] === '/') {{
      const closeTag = m[2].toUpperCase();
      for (let i = stack.length - 1; i >= 1; i--) {{
        if (stack[i].tagName === closeTag) {{
          stack.length = i;
          break;
        }}
      }}
    }} else {{
      const tag = m[2].toLowerCase();
      const el = mkEl(tag);
      const attrs = parseAttrs(m[3] || '');
      for (const [k, v] of Object.entries(attrs)) {{
        if (k === 'class') {{
          v.split(/\\s+/).filter(Boolean).forEach((c) => el.classList.add(c));
        }} else if (k === 'id') {{
          el.id = v;
          el.attrs.id = v;
          ID_MAP.set(v, el);
        }} else {{
          el.setAttribute(k, v);
        }}
      }}
      parent.appendChild(el);
      if (!VOID_TAGS.has(tag) && !String(m[3] || '').trim().endsWith('/')) {{
        stack.push(el);
      }}
    }}
  }}
}}

function serializeInnerHtml(el) {{
  return el.children.map((ch) => {{
    if (ch.nodeType === 3) return ch.nodeValue || '';
    const attrStr = Object.entries(ch.attrs).map(([k, v]) => ` ${{k}}="${{String(v)}}" `).join('');
    const cls = ch.className ? ` class="${{ch.className}}"` : '';
    return `<${{ch.tagName.toLowerCase()}}${{cls}}${{attrStr}}>${{serializeInnerHtml(ch)}}</${{ch.tagName.toLowerCase()}}>`;
  }}).join('');
}}

function mkTextNode(val) {{
  const tn = {{
    nodeType: 3,
    nodeValue: String(val || ''),
    parentElement: null,
    parentNode: null,
    get textContent() {{ return tn.nodeValue; }},
    set textContent(v) {{ tn.nodeValue = String(v || ''); }},
    get childNodes() {{ return []; }},
  }};
  return tn;
}}

const ID_MAP = new Map();
const docListeners = {{ cap: {{}}, bub: {{}} }};
const winListeners = {{}};

function mkEl(tag, idVal = '') {{
  const el = {{
    nodeType: 1,
    tagName: String(tag || 'div').toUpperCase(),
    id: idVal || '',
    attrs: {{}},
    className: '',
    style: mkStyle(),
    dataset: {{}},
    children: [],
    parentElement: null,
    parentNode: null,
    _listeners: {{ cap: {{}}, bub: {{}} }},
    scrollTop: 0,
    clientWidth: 1100,
    clientHeight: 760,
    offsetWidth: 320,
    offsetHeight: 160,
    disabled: false,
    checked: false,
    value: '',
    isConnected: true,
    classList: {{
      add(...cs) {{
        const cur = new Set(el.className.split(/\\s+/).filter(Boolean));
        cs.forEach((c) => {{ if (c) cur.add(c); }});
        el.className = Array.from(cur).join(' ');
      }},
      remove(...cs) {{
        const rm = new Set(cs);
        el.className = el.className.split(/\\s+/).filter((x) => x && !rm.has(x)).join(' ');
      }},
      toggle(c, f) {{
        if (f === undefined) f = !el.classList.contains(c);
        f ? el.classList.add(c) : el.classList.remove(c);
        return f;
      }},
      contains(c) {{ return el.className.split(/\\s+/).filter(Boolean).includes(c); }},
    }},
    setAttribute(k, v) {{
      if (k === 'id') {{ el.id = String(v); ID_MAP.set(el.id, el); }}
      if (k === 'class') {{ el.className = String(v); return; }}
      el.attrs[k] = String(v);
    }},
    getAttribute(k) {{
      if (k === 'id') return el.id || null;
      if (k === 'class') return el.className;
      return k in el.attrs ? el.attrs[k] : null;
    }},
    hasAttribute(k) {{ return k in el.attrs || (k === 'id' && Boolean(el.id)); }},
    removeAttribute(k) {{ delete el.attrs[k]; }},
    get childNodes() {{ return el.children; }},
    get firstChild() {{ return el.children[0] || null; }},
    get lastElementChild() {{
      const els = el.children.filter((c) => c.nodeType === 1);
      return els[els.length - 1] || null;
    }},
    get nextSibling() {{
      if (!el.parentNode) return null;
      const idx = el.parentNode.children.indexOf(el);
      return idx >= 0 ? (el.parentNode.children[idx + 1] || null) : null;
    }},
    get previousSibling() {{
      if (!el.parentNode) return null;
      const idx = el.parentNode.children.indexOf(el);
      return idx > 0 ? el.parentNode.children[idx - 1] : null;
    }},
    appendChild(child) {{
      if (child.parentNode && Array.isArray(child.parentNode.children)) {{
        const oi = child.parentNode.children.indexOf(child);
        if (oi >= 0) child.parentNode.children.splice(oi, 1);
      }}
      child.parentElement = el;
      child.parentNode = el;
      el.children.push(child);
      return child;
    }},
    insertBefore(newNode, refNode) {{
      if (!refNode) return el.appendChild(newNode);
      const idx = el.children.indexOf(refNode);
      if (idx < 0) return el.appendChild(newNode);
      newNode.parentElement = el;
      newNode.parentNode = el;
      el.children.splice(idx, 0, newNode);
      return newNode;
    }},
    replaceChild(newChild, oldChild) {{
      const idx = el.children.indexOf(oldChild);
      if (idx >= 0) {{
        newChild.parentElement = el;
        newChild.parentNode = el;
        oldChild.parentElement = null;
        oldChild.parentNode = null;
        el.children.splice(idx, 1, newChild);
      }}
      return oldChild;
    }},
    remove() {{
      if (el.parentNode && Array.isArray(el.parentNode.children)) {{
        const i = el.parentNode.children.indexOf(el);
        if (i >= 0) el.parentNode.children.splice(i, 1);
      }}
      el.parentNode = null;
      el.parentElement = null;
    }},
    insertAdjacentElement(pos, newEl) {{
      if (pos === 'afterend' && el.parentNode) {{
        const p = el.parentNode;
        const idx = p.children.indexOf(el);
        newEl.parentNode = p;
        newEl.parentElement = p;
        p.children.splice(idx + 1, 0, newEl);
      }}
      return newEl;
    }},
    contains(target) {{
      let cur = target;
      while (cur) {{
        if (cur === el) return true;
        cur = cur.parentNode || cur.parentElement;
      }}
      return false;
    }},
    closest(sel) {{
      let cur = el;
      while (cur && cur.nodeType === 1) {{
        if (matchesSelector(cur, sel)) return cur;
        cur = cur.parentElement;
      }}
      return null;
    }},
    querySelectorAll(sel) {{
      const out = [];
      function walk(node) {{
        for (const ch of node.children) {{
          if (ch.nodeType === 1) {{
            if (matchesSelector(ch, sel)) out.push(ch);
            walk(ch);
          }}
        }}
      }}
      walk(el);
      return out;
    }},
    querySelector(sel) {{ return el.querySelectorAll(sel)[0] || null; }},
    get innerHTML() {{ return serializeInnerHtml(el); }},
    set innerHTML(v) {{ setElementInnerHTML(el, v); }},
    get textContent() {{
      return el.children.map((c) => c.textContent).join('');
    }},
    set textContent(v) {{
      el.children = [];
      if (v !== '' && v != null) el.appendChild(mkTextNode(String(v)));
    }},
    getBoundingClientRect() {{
      return {{ left: 120, top: 140, right: 420, bottom: 165, width: 300, height: 25 }};
    }},
    focus() {{}},
    select() {{}},
    normalize() {{}},
    addEventListener(type, fn, useCap = false) {{
      const bag = useCap ? el._listeners.cap : el._listeners.bub;
      if (!bag[type]) bag[type] = [];
      bag[type].push(fn);
    }},
    removeEventListener(type, fn, useCap = false) {{
      const bag = useCap ? el._listeners.cap : el._listeners.bub;
      if (bag[type]) bag[type] = bag[type].filter((x) => x !== fn);
    }},
  }};
  if (idVal) {{
    el.attrs.id = idVal;
    ID_MAP.set(idVal, el);
  }}
  return el;
}}

const bodyEl = mkEl('body');
const docEl = mkEl('html');
docEl.appendChild(bodyEl);

for (const id of KNOWN_IDS) {{
  const tag = id.startsWith('btn-') ? 'button' : (id.includes('drawer') ? 'aside' : 'div');
  const node = mkEl(tag, id);
  if (id.includes('drawer') || id === 'reader-popover' || id === 'reader-toast' || id === 'b2-batch-bar') {{
    node.classList.add('hidden');
  }}
  bodyEl.appendChild(node);
}}

// Wire key DOM hierarchy relationships matching reader.html
const readerViewport = ID_MAP.get('reader-viewport');
const docxStage = ID_MAP.get('docx-stage');
const docxContent = ID_MAP.get('docx-content');
const docxEditsOverlay = ID_MAP.get('docx-edits-overlay');
docxStage.appendChild(docxContent);
docxStage.appendChild(docxEditsOverlay);
readerViewport.appendChild(docxStage);

const b2Drawer = ID_MAP.get('b2-expander-drawer');
const b2TabsBar = ID_MAP.get('b2-tabs-bar');
for (const t of ['genauer', 'vorteile', 'nachteile', 'nachfragen']) {{
  const b = mkEl('button');
  b.classList.add('b2-tab-btn');
  if (t === 'genauer') b.classList.add('active');
  b.setAttribute('data-b2-tab', t);
  b.textContent = t;
  b2TabsBar.appendChild(b);
}}
b2Drawer.appendChild(b2TabsBar);
b2Drawer.appendChild(ID_MAP.get('b2-expander-body'));

const readerPopover = ID_MAP.get('reader-popover');
const b2DrawerBody = ID_MAP.get('b2-expander-body');
const btnTextEditUndo = ID_MAP.get('btn-text-edit-undo');

function dispatchDomEvent(target, type, extra = {{}}) {{
  const chain = [];
  let cur = target && target.nodeType === 3 ? target.parentElement : target;
  while (cur) {{
    chain.push(cur);
    cur = cur.parentElement;
  }}
  let stopped = false;
  let defaultPrevented = false;
  const ev = {{
    type,
    target,
    currentTarget: null,
    clientX: extra.clientX ?? 200,
    clientY: extra.clientY ?? 150,
    button: extra.button ?? 0,
    detail: extra.detail ?? 1,
    ctrlKey: Boolean(extra.ctrlKey),
    metaKey: Boolean(extra.metaKey),
    shiftKey: Boolean(extra.shiftKey),
    altKey: Boolean(extra.altKey),
    key: extra.key || '',
    stopPropagation() {{ stopped = true; }},
    preventDefault() {{ defaultPrevented = true; }},
    get defaultPrevented() {{ return defaultPrevented; }},
    composedPath() {{ return [...chain, document, window]; }},
  }};
  // Capture phase: document -> ancestors -> target
  for (const fn of (docListeners.cap[type] || [])) {{
    ev.currentTarget = document;
    fn(ev);
    if (stopped) return ev;
  }}
  for (let i = chain.length - 1; i >= 0; i--) {{
    const node = chain[i];
    for (const fn of (node._listeners.cap[type] || [])) {{
      ev.currentTarget = node;
      fn(ev);
      if (stopped) return ev;
    }}
  }}
  // Bubble phase: target -> ancestors -> document
  for (let i = 0; i < chain.length; i++) {{
    const node = chain[i];
    for (const fn of (node._listeners.bub[type] || [])) {{
      ev.currentTarget = node;
      fn(ev);
      if (stopped) return ev;
    }}
  }}
  for (const fn of (docListeners.bub[type] || [])) {{
    ev.currentTarget = document;
    fn(ev);
    if (stopped) return ev;
  }}
  return ev;
}}

let activeSelectionObj = {{
  ranges: [],
  get rangeCount() {{ return this.ranges.length; }},
  get isCollapsed() {{ return this.ranges.length === 0 || (this.ranges[0].startContainer === this.ranges[0].endContainer && this.ranges[0].startOffset === this.ranges[0].endOffset); }},
  get anchorNode() {{ return this.ranges[0] ? this.ranges[0].startContainer : null; }},
  get focusNode() {{ return this.ranges[0] ? this.ranges[0].endContainer : null; }},
  get anchorOffset() {{ return this.ranges[0] ? this.ranges[0].startOffset : 0; }},
  get focusOffset() {{ return this.ranges[0] ? this.ranges[0].endOffset : 0; }},
  getRangeAt(i) {{ return this.ranges[i]; }},
  removeAllRanges() {{ this.ranges = []; }},
  addRange(r) {{ this.ranges = [r]; }},
  toString() {{ return this.ranges[0] ? this.ranges[0].toString() : ''; }},
}};

function mkRange(sc = null, so = 0, ec = null, eo = 0) {{
  const r = {{
    startContainer: sc,
    startOffset: so,
    endContainer: ec || sc,
    endOffset: eo,
    setStart(n, o) {{ r.startContainer = n; r.startOffset = o; }},
    setEnd(n, o) {{ r.endContainer = n; r.endOffset = o; }},
    cloneRange() {{ return mkRange(r.startContainer, r.startOffset, r.endContainer, r.endOffset); }},
    getBoundingClientRect() {{ return {{ left: 100, top: 180, right: 420, bottom: 204, width: 320, height: 24 }}; }},
    getClientRects() {{ return [r.getBoundingClientRect()]; }},
    toString() {{
      if (!r.startContainer) return '';
      if (r.startContainer === r.endContainer && r.startContainer.nodeType === 3) {{
        return (r.startContainer.nodeValue || '').slice(r.startOffset, r.endOffset);
      }}
      return r.startContainer.textContent || '';
    }},
  }};
  return r;
}}

let caretOverride = null;
const document = {{
  documentElement: docEl,
  body: bodyEl,
  activeElement: null,
  getElementById: (id) => ID_MAP.get(id) || null,
  querySelectorAll: (sel) => bodyEl.querySelectorAll(sel),
  querySelector: (sel) => bodyEl.querySelector(sel),
  createElement: (tag) => mkEl(tag),
  createTextNode: (t) => mkTextNode(t),
  createRange: () => mkRange(),
  createTreeWalker(root, what) {{
    const list = [];
    function walk(n) {{
      for (const ch of n.children) {{
        if (ch.nodeType === 3 && (what & 4)) list.push(ch);
        if (ch.nodeType === 1) walk(ch);
      }}
    }}
    walk(root);
    let idx = -1;
    return {{
      nextNode() {{
        idx += 1;
        return idx < list.length ? list[idx] : null;
      }},
    }};
  }},
  caretRangeFromPoint(x, y) {{
    return caretOverride ? caretOverride(x, y) : null;
  }},
  addEventListener(type, fn, useCap = false) {{
    const bag = useCap ? docListeners.cap : docListeners.bub;
    if (!bag[type]) bag[type] = [];
    bag[type].push(fn);
  }},
  removeEventListener(type, fn, useCap = false) {{
    const bag = useCap ? docListeners.cap : docListeners.bub;
    if (bag[type]) bag[type] = bag[type].filter((x) => x !== fn);
  }},
}};

const window = {{
  innerWidth: 1280,
  innerHeight: 820,
  location: {{ origin: 'http://127.0.0.1:8095' }},
  parent: null,
  getSelection: () => activeSelectionObj,
  getComputedStyle: () => ({{ fontSize: '16px', fontWeight: '400' }}),
  addEventListener(type, fn) {{
    if (!winListeners[type]) winListeners[type] = [];
    winListeners[type].push(fn);
  }},
  removeEventListener(type, fn) {{
    if (winListeners[type]) winListeners[type] = winListeners[type].filter((x) => x !== fn);
  }},
}};
window.parent = window;

// Controllable async fetch mock (so we can verify immediate spinner BEFORE b2-expand resolves AND mid-click translation!)
const SENTENCE_1 = '1. der eigene / persönliche / wiederverwendbare Thermobecher, den man morgens mit zum Bäcker nimmt, statt jeden Tag einen Pappbecher wegzuwerfen.';
const DOCX_HTML = `
  <div data-docx-render="v2">
    <p>THEMA 1 VON 5</p>
    <h2>1. Umweltschutz &amp; Müll vermeiden</h2>
    <p>2. VERSCHIEDENE MÖGLICHKEITEN</p>
    <table><tbody><tr><td>
      <p>1) Mehrweg statt Einweg | إعادة الاستخدام</p>
      <p>${{SENTENCE_1}}</p>
    </td></tr></tbody></table>
  </div>
`;

let pendingPassageResolvers = [];
let pendingB2Resolvers = [];
let b2MoreCalls = [];
let b2NextMode = 'ok'; // 'ok' | '429'
let textEditsDb = [];
let nextEditId = 500;
const fetchCalls = [];

function makeB2Payload(body) {{
  return {{
    cache_key: 'v1::mockhash',
    topic_title: body.topic_title,
    option_title: body.option_title,
    selected_text: body.selected_text,
    provider: 'groq',
    model: 'openai/gpt-oss-120b',
    cached: false,
    sections: {{
      clarification: [{{ id: 'clar_1', de: 'Damit meine ich, dass man seinen eigenen Thermobecher mitbringt.', ar: 'أقصد بذلك إحضار الكوب الخاص بك.' }}],
      everyday: [{{ id: 'ev_1', de: 'Im Alltag stecke ich morgens meinen Becher einfach in die Tasche.', ar: 'في اليوم العادي أضع الكوب في الحقيبة صباحاً.' }}],
      example: [{{ id: 'ex_1', de: 'Ein gutes Beispiel ist der Kaffee auf dem Weg zur Arbeit, weil man keinen Pappbecher braucht.', ar: 'مثال جيد هو القهوة في الطريق للعمل.' }}],
      advantages: [{{ id: 'adv_1', angle: 'ميزة 1: تقليل القمامة', de: 'Ein großer Vorteil ist, dass viel weniger Müll entsteht.', ar: 'الميزة الكبرى هي تقليل النفايات.' }}],
      disadvantages: [{{ id: 'dis_1', angle: 'عيب 1: الغسيل اليومي', de: 'Ein Problem ist, dass man den Becher jeden Abend abwaschen muss.', ar: 'المشكلة أنك تحتاج لغسل الكوب يومياً.' }}],
      evaluation: [{{ id: 'eval_1', de: 'Trotzdem überwiegen die Vorteile, weil man die Umwelt schont.', ar: 'مع ذلك تغلب المميزات لأننا نحمي البيئة.' }}],
      questions: [{{ id: 'q_1', question_de: 'Wie oft nutzen Sie Ihren Thermobecher?', question_ar: 'كم مرة تستخدم كوبك؟', answer_de: 'Ich nutze ihn fast jeden Tag auf dem Weg zur Arbeit.', answer_ar: 'أستخدمه كل يوم تقريباً.' }}],
    }},
  }};
}}

async function fetch(url, opts = {{}}) {{
  const method = String((opts && opts.method) || 'GET').toUpperCase();
  const body = opts && opts.body ? JSON.parse(opts.body) : null;
  fetchCalls.push({{ url, method, body }});

  if (url === '/api/reader/documents') {{
    return {{ ok: true, status: 200, json: async () => ({{ items: [{{ id: 77, title: 'Sprechen B2', file_type: 'docx', page_count: 1, last_page: 1, last_zoom: 1.04, updated_at: '2026-12-28' }}] }}) }};
  }}
  if (url === '/api/reader/documents/77') {{
    return {{ ok: true, status: 200, json: async () => ({{ id: 77, title: 'Sprechen B2', file_type: 'docx', page_count: 1, last_page: 1, last_zoom: 1.04, html_content: DOCX_HTML, highlights: [] }}) }};
  }}
  if (url === '/api/reader/documents/77/text-edits' && method === 'GET') {{
    return {{ ok: true, status: 200, json: async () => ({{ items: textEditsDb.map((x) => ({{ ...x }})) }}) }};
  }}
  if (url === '/api/reader/documents/77/text-edits' && method === 'POST') {{
    const created = {{ id: nextEditId++, doc_id: 77, ...body }};
    textEditsDb.push(created);
    return {{ ok: true, status: 200, json: async () => ({{ ...created }}) }};
  }}
  if (url.startsWith('/api/reader/text-edits/') && method === 'DELETE') {{
    const delId = parseInt(url.split('/').pop(), 10);
    textEditsDb = textEditsDb.filter((x) => Number(x.id) !== delId);
    return {{ ok: true, status: 200, json: async () => ({{ deleted: true }}) }};
  }}
  if (url === '/api/clips' || url === '/api/reader/notebook/rules' || url === '/api/reader/notebook/notes' || url === '/api/reader/notebook/drawings') {{
    return {{ ok: true, status: 200, json: async () => ({{ items: [] }}) }};
  }}
  if (url === '/api/translate/quick') {{
    return {{ ok: true, status: 200, json: async () => ({{ meaning_ar: 'كوب حراري', meaning_in_context: 'كوب حراري', provider: 'groq', cached: false }}) }};
  }}
  if (url === '/api/reader/translate-passage') {{
    return await new Promise((resolve) => {{
      pendingPassageResolvers.push(() => resolve({{
        ok: true,
        status: 200,
        json: async () => ({{ translation_ar: '1. الكوب الحراري الشخصي القابل لإعادة الاستخدام...', provider: 'groq', cached: false }}),
      }}));
    }});
  }}
  if (url === '/api/reader/b2-expand') {{
    return await new Promise((resolve) => {{
      pendingB2Resolvers.push(() => {{
        if (b2NextMode === '429') {{
          resolve({{ ok: false, status: 429, json: async () => ({{ detail: 'تم الوصول للحد المؤقت لطلبات Groq (HTTP 429).' }}) }});
        }} else {{
          resolve({{ ok: true, status: 200, json: async () => makeB2Payload(body) }});
        }}
      }});
    }});
  }}
  if (url === '/api/reader/b2-expand/more') {{
    b2MoreCalls.push(body);
    return {{
      ok: true,
      status: 200,
      json: async () => ({{
        section: body.section,
        new_items: [{{ id: 'clar_more_1', de: 'Genauer gesagt spart man damit pro Woche mehrere Becher.', ar: 'بشكل أدق نوفر بذلك عدة أكواب أسبوعياً.' }}],
        cache_updated: true,
      }}),
    }};
  }}
  return {{ ok: true, status: 200, json: async () => ({{}}) }};
}}

const sandbox = {{
  window,
  document,
  localStorage,
  sessionStorage,
  fetch,
  Node: {{ TEXT_NODE: 3, ELEMENT_NODE: 1, DOCUMENT_POSITION_FOLLOWING: 4, DOCUMENT_POSITION_PRECEDING: 2 }},
  NodeFilter: {{ SHOW_TEXT: 4 }},
  navigator: {{ clipboard: {{ writeText: async () => {{}} }} }},
  ResizeObserver: class {{ observe() {{}} disconnect() {{}} }},
  IntersectionObserver: class {{ observe() {{}} disconnect() {{}} }},
  requestAnimationFrame: (fn) => setTimeout(fn, 0),
  setTimeout,
  clearTimeout,
  setInterval,
  clearInterval,
  console: {{
    log: (...a) => {{}},
    warn: (...a) => consoleWarns.push(a.join(' ')),
    error: (...a) => consoleErrors.push(a.join(' ')),
  }},
}};
sandbox.globalThis = sandbox;
vm.createContext(sandbox);
vm.runInContext(SCRIPT_SRC, sandbox, {{ filename: 'reader.html' }});

(async () => {{
  // Wait for startup init() to load document #77
  for (let i = 0; i < 15; i++) {{
    await new Promise((r) => setTimeout(r, 5));
    if (docxContent.querySelectorAll('p').length >= 4) break;
  }}
  const sentP = docxContent.querySelectorAll('p').find((p) => p.textContent.includes('Thermobecher'));
  assert.ok(sentP && sentP.firstChild, 'Sentence #1 paragraph must be rendered in DOCX');
  const txtNode = sentP.firstChild;

  // Scenario A: Drag-select sentence #1 -> Popover opens in loading state ->
  // Click 🎯 تفصيل B2 WHILE translation is loading AND resolve translation MID-CLICK!
  const selRange = mkRange(txtNode, 0, txtNode, txtNode.nodeValue.length);
  activeSelectionObj.addRange(selRange);
  dispatchDomEvent(docxContent, 'mouseup');

  assert.strictEqual(readerPopover.classList.contains('hidden'), false, 'Popover must open on drag-selection');
  const b2Btn1 = readerPopover.querySelector('[data-pop-b2-expand="1"]');
  assert.ok(b2Btn1, '🎯 تفصيل B2 button must be rendered while translation is loading');

  // Simulate mousedown clearing live selection + translation resolving mid-click before click event fires
  dispatchDomEvent(b2Btn1, 'pointerdown');
  dispatchDomEvent(b2Btn1, 'mousedown');
  activeSelectionObj.removeAllRanges();
  assert.strictEqual(pendingPassageResolvers.length, 1);
  pendingPassageResolvers.shift()();
  await new Promise((r) => setTimeout(r, 5));

  // Verify the button element is STILL the same connected node inside readerPopover!
  assert.strictEqual(readerPopover.querySelector('[data-pop-b2-expand="1"]'), b2Btn1, 'In-place translation update must NOT destroy 🎯 تفصيل B2 mid-click');

  dispatchDomEvent(b2Btn1, 'click');
  // Synchronously BEFORE /api/reader/b2-expand resolves, drawer MUST ALREADY be visible with spinner!
  assert.strictEqual(b2Drawer.classList.contains('hidden'), false, 'Drawer must open IMMEDIATELY on click');
  assert.ok(b2DrawerBody.textContent.includes('جاري توليد تفصيل B2'), 'Drawer must immediately show loading spinner');
  assert.strictEqual(readerPopover.classList.contains('hidden'), true, 'Popover closes when drawer opens');

  // Wait for /api/reader/b2-expand call to be issued, then resolve it
  await new Promise((r) => setTimeout(r, 5));
  assert.strictEqual(pendingB2Resolvers.length, 1);
  const expandCall1 = fetchCalls.find((c) => c.url === '/api/reader/b2-expand');
  assert.strictEqual(expandCall1.body.selected_text, SENTENCE_1);
  assert.strictEqual(expandCall1.body.topic_title, '1. Umweltschutz & Müll vermeiden');
  assert.strictEqual(expandCall1.body.option_title, '1) Mehrweg statt Einweg');

  pendingB2Resolvers.shift()();
  await new Promise((r) => setTimeout(r, 10));

  // Verify Tab 1 rendered
  assert.ok(b2DrawerBody.textContent.includes('Thermobecher mitbringt'));

  // Verify all 4 tabs switch cleanly
  for (const tabName of ['vorteile', 'nachteile', 'nachfragen', 'genauer']) {{
    const tabBtn = b2TabsBar.querySelector(`[data-b2-tab="${{tabName}}"]`);
    assert.ok(tabBtn);
    dispatchDomEvent(tabBtn, 'click');
  }}
  assert.ok(b2DrawerBody.textContent.includes('Thermobecher mitbringt'));

  // Verify per-section ➕ توليد أفكار أخرى
  const moreBtn = b2DrawerBody.querySelector('[data-b2-more-section="clarification"]');
  assert.ok(moreBtn);
  dispatchDomEvent(moreBtn, 'click');
  await new Promise((r) => setTimeout(r, 10));
  assert.strictEqual(b2MoreCalls.length, 1);
  assert.ok(b2DrawerBody.textContent.includes('mehrere Becher'));

  // Verify clicking a German word inside a suggestion card opens standard popover above drawer
  const cardDe = b2DrawerBody.querySelector('.b2-card-de-text');
  assert.ok(cardDe);
  const wWalker = document.createTreeWalker(cardDe, 4);
  const cardTxtNode = wWalker.nextNode();
  assert.ok(cardTxtNode && cardTxtNode.nodeType === 3 && (cardTxtNode.nodeValue || '').trim().length > 0);
  caretOverride = () => mkRange(cardTxtNode, 2, cardTxtNode, 2);
  dispatchDomEvent(cardDe, 'click', {{ clientX: 150, clientY: 190 }});
  await new Promise((r) => setTimeout(r, 10));
  assert.strictEqual(readerPopover.classList.contains('hidden'), false, 'Word popover must open when clicking a German word inside B2 card');
  assert.ok(readerPopover.textContent.includes('كوب حراري'));

  // Verify 1-click ➕ إضافة inserts live line into .docx AND ↩ تراجع removes it
  const addBtn = b2DrawerBody.querySelector('[data-b2-toggle-insert="1"]');
  assert.ok(addBtn);
  dispatchDomEvent(addBtn, 'click');
  await new Promise((r) => setTimeout(r, 10));
  assert.ok(docxContent.querySelector('.b2-docx-group-box'), '1-click ➕ إضافة must insert live group into .docx');
  assert.strictEqual(textEditsDb.length, 1, 'Expected 1 inserted text edit, got: ' + JSON.stringify(textEditsDb));
  assert.strictEqual(btnTextEditUndo.disabled, false, 'Toolbar ↩ تراجع must be enabled');
  dispatchDomEvent(btnTextEditUndo, 'click');
  await new Promise((r) => setTimeout(r, 10));
  assert.strictEqual(textEditsDb.length, 0, '↩ تراجع must remove inserted B2 line');
  assert.strictEqual(docxContent.querySelector('.b2-docx-group-box'), null);

  // Verify error state + Retry button inside drawer (429 -> Retry -> OK)
  b2NextMode = '429';
  const refreshBtn = ID_MAP.get('btn-b2-refresh');
  dispatchDomEvent(refreshBtn, 'click');
  await new Promise((r) => setTimeout(r, 5));
  assert.strictEqual(pendingB2Resolvers.length, 1);
  pendingB2Resolvers.shift()();
  await new Promise((r) => setTimeout(r, 10));
  assert.ok(b2DrawerBody.textContent.includes('HTTP 429'), 'Error message must appear inside drawer');
  const retryBtn = ID_MAP.get('btn-b2-retry-load');
  assert.ok(retryBtn, 'Retry button must appear on error');
  b2NextMode = 'ok';
  dispatchDomEvent(retryBtn, 'click');
  await new Promise((r) => setTimeout(r, 5));
  assert.strictEqual(pendingB2Resolvers.length, 1);
  pendingB2Resolvers.shift()();
  await new Promise((r) => setTimeout(r, 10));
  assert.ok(b2DrawerBody.textContent.includes('Thermobecher mitbringt'));

  assert.strictEqual(consoleErrors.length, 0, 'Zero console errors allowed: ' + consoleErrors.join('; '));
  console.log('READER_B2_FULL_SCRIPT_DOM_E2E_OK');
}})().catch((err) => {{
  console.error(err && err.stack ? err.stack : String(err));
  process.exit(1);
}});
"""
    res = subprocess.run(["node", "-"], input=node_runner, text=True, encoding="utf-8", capture_output=True)
    assert res.returncode == 0, f"Full-script B2 DOM E2E failed:\n{res.stderr}\n{res.stdout}"
    assert "READER_B2_FULL_SCRIPT_DOM_E2E_OK" in res.stdout


def test_reader_b2_pinned_starters_crud_grammar_check_and_syntax_binding(client, monkeypatch):
    from app.services import reader_b2_expander

    c, _reader_dir = client

    # 1. Deterministic starter syntax classifier & attachment checks across all 4 grammar frames
    assert reader_b2_expander.classify_starter_syntax("Ein großer Vorteil ist, dass")["rule_code"] == "nebensatz_verb_end"
    assert reader_b2_expander.classify_starter_syntax("In der Praxis kann man")["rule_code"] == "modal_infinitive"
    assert reader_b2_expander.classify_starter_syntax("Ein gutes Beispiel dafür ist")["rule_code"] == "noun_phrase"
    assert reader_b2_expander.classify_starter_syntax("Im Alltag funktioniert das ganz einfach:")["rule_code"] == "hauptsatz_verb_pos2"

    attached_dass = reader_b2_expander.ensure_starter_attachment(
        "Man spart viel Zeit im Alltag.",
        "Ein großer Vorteil ist, dass ...",
    )
    assert attached_dass.startswith("Ein großer Vorteil ist, dass man")
    assert "/" not in attached_dass

    # 2. Grammar checker catches broken German starter ('Die Vorteile ist') and accepts valid ones
    monkeypatch.setattr(reader_b2_expander, "_resolve_groq_api_key", lambda: "test-groq-key")
    calls = []

    def _fake_groq(api_key, messages, **kwargs):
        calls.append({"messages": messages, "kwargs": kwargs})
        user_msg = "\n".join(str(m.get("content") or "") for m in messages if m.get("role") == "user")
        if "rate_limit_check" in user_msg:
            raise reader_b2_expander._GROQ_MOD.GroqCallError(
                "rate limit", status_code=429, retry_after_sec=9.0, limit_type="tpm"
            )
        if "Candidate Starter:" in user_msg:
            if "Die Vorteile ist" in user_msg:
                return {
                    "_model": "openai/gpt-oss-120b",
                    "is_valid": False,
                    "issue_ar": "جمع Vorteile يأخذ sind وليس ist، ويفضل صياغتها بوضوح.",
                    "suggestions": [
                        "Ein großer Vorteil ist, dass ...",
                        "Wenn wir über die Vorteile sprechen, lässt sich sagen, dass ...",
                    ],
                }
            return {
                "_model": "openai/gpt-oss-120b",
                "is_valid": True,
                "issue_ar": "",
                "suggestions": [],
            }
        if "Target Section:" in user_msg:
            return {
                "_model": "openai/gpt-oss-120b",
                "items": [
                    {
                        "de": "Ein weiterer Pluspunkt ist, dass man morgens ruhiger in den Tag startet.",
                        "ar": "ميزة إضافية هي بدء اليوم بهدوء أكثر.",
                    }
                ],
            }
        return {
            "_model": "openai/gpt-oss-120b",
            "sections": {
                "clarification": [{"de": "Damit meine ich, dass man nachhaltig handelt.", "ar": "أقصد التصرف باستدامة."}],
                "everyday": [{"de": "Im Alltag nimmt man einen eigenen Becher mit.", "ar": "نأخذ كوبنا الخاص يومياً."}],
                "example": [{"de": "Ein Beispiel ist der Kaffee im Zug, weil man Müll vermeidet.", "ar": "مثال قهوة القطار."}],
                "advantages": [
                    {
                        "angle": "ميزة 1: التوفير",
                        "sentences": [
                            {
                                "de": "man dadurch viel Plastikmüll vermeidet.",
                                "ar": "نتجنب بذلك الكثير من نفايات البلاستيك.",
                            }
                        ],
                    }
                ],
                "disadvantages": [{"angle": "عيب 1: التنظيف", "sentences": [{"de": "Ein Problem ist das Abwaschen.", "ar": "مشكلة الغسيل."}]}],
                "evaluation": [{"de": "Trotzdem lohnt sich das sehr.", "ar": "رغم ذلك الأمر يستحق."}],
                "questions": [{"question_de": "Wie oft nutzen Sie das?", "question_ar": "كم مرة؟", "answer_de": "Jeden Tag.", "answer_ar": "كل يوم."}],
            },
        }

    monkeypatch.setattr(reader_b2_expander._GROQ_MOD, "post_groq_chat_json", _fake_groq)

    chk_bad = c.post(
        "/api/reader/b2-starters/check",
        json={"section": "advantages", "starter_text": "Die Vorteile ist und..."},
    )
    assert chk_bad.status_code == 200
    assert "no-store" in (chk_bad.headers.get("cache-control") or "").lower()
    bad_data = chk_bad.json()
    assert bad_data["is_valid"] is False
    assert bad_data["verdict"] == "needs_fix"
    assert len(bad_data["suggestions"]) == 2
    assert "Ein großer Vorteil ist, dass ..." in bad_data["suggestions"]

    chk_ok = c.post(
        "/api/reader/b2-starters/check",
        json={"section": "advantages", "starter_text": "Ein großer Vorteil ist, dass ..."},
    )
    assert chk_ok.status_code == 200
    assert chk_ok.json()["is_valid"] is True
    assert chk_ok.json()["syntax_rule"] == "nebensatz_verb_end"

    chk_rl = c.post(
        "/api/reader/b2-starters/check",
        json={"section": "advantages", "starter_text": "rate_limit_check"},
    )
    assert chk_rl.status_code == 429
    assert chk_rl.headers.get("retry-after") == "9"

    # 3. Full SQLite CRUD + multi-starter selection + alias normalization
    # Ensure clean slate for test starter sections in shared session DB
    for pre in c.get("/api/reader/b2-starters").json()["items"]:
        c.delete(f"/api/reader/b2-starters/{pre['id']}")

    s1 = c.post(
        "/api/reader/b2-starters",
        json={"section": "advantages", "starter_text": "Ein großer Vorteil ist, dass ..."},
    )
    assert s1.status_code == 200
    assert "no-store" in (s1.headers.get("cache-control") or "").lower()
    id1 = s1.json()["id"]
    assert s1.json()["is_active"] is True

    s2 = c.post(
        "/api/reader/b2-starters",
        json={"section": "advantages", "starter_text": "Ein weiterer Pluspunkt ist, dass ..."},
    )
    assert s2.status_code == 200
    id2 = s2.json()["id"]
    assert s2.json()["is_active"] is True

    # Alias normalization (explanations -> clarification, options -> options, bewertung -> evaluation)
    s_opt = c.post(
        "/api/reader/b2-starters",
        json={"section": "options", "starter_text": "Eine gute Möglichkeit besteht darin, ..."},
    )
    assert s_opt.status_code == 200
    assert s_opt.json()["section"] == "options"

    s_exp = c.post(
        "/api/reader/b2-starters",
        json={"section": "explanations", "starter_text": "Konkret bedeutet das, dass ..."},
    )
    assert s_exp.status_code == 200
    assert s_exp.json()["section"] == "clarification"

    lst = c.get("/api/reader/b2-starters")
    assert lst.status_code == 200
    assert "no-store" in (lst.headers.get("cache-control") or "").lower()
    adv_items = [x for x in lst.json()["items"] if x["section"] == "advantages"]
    assert len(adv_items) == 2
    assert lst.json()["active_by_section"]["advantages"] == "Ein weiterer Pluspunkt ist, dass ..."

    # Switch active chip back to id1
    sw = c.patch(f"/api/reader/b2-starters/{id1}", json={"is_active": True})
    assert sw.status_code == 200
    assert sw.json()["is_active"] is True
    lst2 = c.get("/api/reader/b2-starters?section=advantages").json()
    assert lst2["active_by_section"]["advantages"] == "Ein großer Vorteil ist, dass ..."

    # Update text & clear active ('تلقائي / بدون قيد') & delete
    upd = c.patch(f"/api/reader/b2-starters/{id2}", json={"starter_text": "Außerdem lässt sich"})
    assert upd.status_code == 200
    assert upd.json()["starter_text"] == "Außerdem lässt sich"

    clr = c.post("/api/reader/b2-starters/clear-active", json={"section": "advantages"})
    assert clr.status_code == 200
    assert clr.json()["active_starter"] == ""
    assert "advantages" not in c.get("/api/reader/b2-starters").json()["active_by_section"]

    del_res = c.delete(f"/api/reader/b2-starters/{id2}")
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] is True

    # 4. b2-expand & b2-expand/more forward active_starter into prompt & cache_key and attach cleanly
    import uuid
    uniq_topic = f"1. Umwelt {uuid.uuid4().hex[:8]}"
    exp_no_st = c.post(
        "/api/reader/b2-expand",
        json={"selected_text": "Mehrwegbecher nutzen", "topic_title": uniq_topic, "option_title": "1) Becher"},
    ).json()
    exp_with_st = c.post(
        "/api/reader/b2-expand",
        json={
            "selected_text": "Mehrwegbecher nutzen",
            "topic_title": uniq_topic,
            "option_title": "1) Becher",
            "active_starters": {"advantages": "Ein großer Vorteil ist, dass ..."},
        },
    ).json()
    assert exp_with_st["cache_key"] != exp_no_st["cache_key"]
    assert exp_with_st["cached"] is False
    adv_de = exp_with_st["sections"]["advantages"][0]["de"]
    assert adv_de.startswith("Ein großer Vorteil ist, dass man dadurch viel Plastikmüll vermeidet.")
    assert "nebensatz" in "\n".join(str(m.get("content") or "") for m in calls[-1]["messages"]).lower()

    more_st = c.post(
        "/api/reader/b2-expand/more",
        json={
            "selected_text": "Mehrwegbecher nutzen",
            "topic_title": uniq_topic,
            "option_title": "1) Becher",
            "section": "advantages",
            "active_starter": "Ein weiterer Pluspunkt ist, dass ...",
            "cache_key": exp_with_st["cache_key"],
        },
    )
    assert more_st.status_code == 200
    more_prompt = "\n".join(str(m.get("content") or "") for m in calls[-1]["messages"])
    assert "Ein weiterer Pluspunkt ist, dass" in more_prompt
    assert more_st.json()["new_items"][0]["de"].startswith("Ein weiterer Pluspunkt ist, dass")


def test_reader_b2_improvisation_de_ar_starter_binding_and_429(client, monkeypatch):
    from app.services import reader_b2_expander

    c, _reader_dir = client
    monkeypatch.setattr(reader_b2_expander, "_resolve_groq_api_key", lambda: "test-groq-key")
    captured = []

    def _fake_groq(api_key, messages, **kwargs):
        captured.append({"messages": messages, "kwargs": kwargs})
        user_msg = "\n".join(str(m.get("content") or "") for m in messages)
        if "rate_limit_improv" in user_msg:
            raise reader_b2_expander._GROQ_MOD.GroqCallError(
                "rate limit", status_code=429, retry_after_sec=12.0, limit_type="tpm"
            )
        if "INPUT LANGUAGE: EGYPTIAN / ARABIC" in user_msg:
            return {
                "_model": "openai/gpt-oss-120b",
                "evaluation": {
                    "verdict": "from_arabic",
                    "verdict_label_ar": "✅ تم بناء جملة B2 من فكرتك بالعربي",
                    "corrected_user_de": "",
                    "mistakes_ar": [],
                },
                "b2_standard": {
                    "de": "Im Alltag funktioniert das ganz einfach: Ich nehme meine Flasche zur Arbeit mit, sodass ich kein Plastik kaufe.",
                    "ar": "في اليوم العادي آخذ زجاجتي للعمل فلا أشتري بلاستيكاً.",
                    "connector_used": "sodass",
                    "connector_why_ar": "💡 أضفنا sodass لربط الفعل بالنتيجة المباشرة.",
                },
                "b2_stronger": {
                    "de": "Im Alltag funktioniert das ganz einfach: Man steckt morgens eine Trinkflasche ein, sodass man im Büro auf Einwegplastik verzichten kann.",
                    "ar": "عملياً يأخذ المرء زجاجة صباحاً فيستغني عن البلاستيك أحادي الاستخدام.",
                    "upgrade_note_ar": "✨ استخدمنا verzichten auf لإعطاء أسلوب B2 أقوى.",
                },
            }
        return {
            "_model": "openai/gpt-oss-120b",
            "evaluation": {
                "verdict": "minor_fixes",
                "verdict_label_ar": "🟡 مفهومة وتحتاج تصحيح بسيط",
                "corrected_user_de": "Man spart Geld und braucht keine Plastikflasche.",
                "mistakes_ar": ["في الألمانية نقول keine Plastikflasche (مؤنث) وليس kein."],
            },
            "b2_standard": {
                "de": "man Geld spart, sodass man keine Plastikflasche kaufen muss.",
                "ar": "بأننا نوفر المال فلا نضطر لشراء زجاجة بلاستيك.",
                "connector_used": "sodass",
                "connector_why_ar": "💡 أضفنا sodass للنتيجة عشان نربط توفير المال بعدم شراء البلاستيك.",
            },
            "b2_stronger": {
                "de": "Ein großer Vorteil ist, dass man langfristig Geld spart, sodass man auf Einwegflaschen verzichtet.",
                "ar": "الميزة الكبرى توفير المال على المدى الطويل والاستغناء عن الزجاجات.",
                "upgrade_note_ar": "✨ أضفنا langfristig و verzichten لتقوية أسلوب B2.",
            },
        }

    monkeypatch.setattr(reader_b2_expander._GROQ_MOD, "post_groq_chat_json", _fake_groq)

    # 1. German improvisation bound to 'dass' starter (auto-attaches starter cleanly)
    import uuid
    uniq_opt = f"2) Eigene Flasche {uuid.uuid4().hex[:8]}"
    res_de = c.post(
        "/api/reader/b2-improvise",
        json={
            "user_input": "Man spart Geld und braucht kein Plastikflasche.",
            "input_lang": "de",
            "topic_title": "1. Umweltschutz",
            "option_title": uniq_opt,
            "selected_text": "Eigene Flasche mitnehmen.",
            "section": "advantages",
            "active_starter": "Ein großer Vorteil ist, dass ...",
        },
    )
    assert res_de.status_code == 200
    assert "no-store" in (res_de.headers.get("cache-control") or "").lower()
    d_de = res_de.json()
    assert d_de["evaluation"]["verdict"] == "minor_fixes"
    assert d_de["evaluation"]["corrected_user_de"] == "Man spart Geld und braucht keine Plastikflasche."
    assert len(d_de["evaluation"]["mistakes_ar"]) == 1
    assert d_de["b2_standard"]["de"].startswith("Ein großer Vorteil ist, dass man Geld spart")
    assert d_de["b2_standard"]["connector_used"] == "sodass"
    assert "/" not in d_de["b2_standard"]["de"]
    assert d_de["b2_stronger"]["de"].startswith("Ein großer Vorteil ist, dass")

    # 2. Arabic improvisation builds German onto active starter
    res_ar = c.post(
        "/api/reader/b2-improvise",
        json={
            "user_input": "باخد ازازتي الشغل عشان مشتريش بلاستيك",
            "input_lang": "ar",
            "topic_title": "1. Umweltschutz",
            "option_title": uniq_opt,
            "selected_text": "Eigene Flasche mitnehmen.",
            "section": "daily_life",
            "active_starter": "Im Alltag funktioniert das ganz einfach:",
        },
    )
    assert res_ar.status_code == 200
    d_ar = res_ar.json()
    assert d_ar["section"] == "everyday"
    assert d_ar["evaluation"]["verdict"] == "from_arabic"
    assert d_ar["evaluation"]["mistakes_ar"] == []
    assert d_ar["b2_standard"]["de"].startswith("Im Alltag funktioniert das ganz einfach:")

    # 3. Persisted in SQLite history
    hist = c.get(
        "/api/reader/b2-improvise/history",
        params={
            "selected_text": "Eigene Flasche mitnehmen.",
            "topic_title": "1. Umweltschutz",
            "option_title": uniq_opt,
        },
    )
    assert hist.status_code == 200
    assert hist.json()["total"] == 2

    # 4. 429 handling
    rl = c.post(
        "/api/reader/b2-improvise",
        json={"user_input": "rate_limit_improv", "input_lang": "de", "section": "advantages"},
    )
    assert rl.status_code == 429
    assert rl.headers.get("retry-after") == "12"
    assert "no-store" in (rl.headers.get("cache-control") or "").lower()

    # 5. Groq Whisper STT fallback endpoint (/api/reader/b2-stt)
    class _FakeResp:
        def __init__(self, code, data):
            self.status_code = code
            self._data = data
            self.headers = {}

        def json(self):
            return self._data

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, *args, **kwargs):
            return _FakeResp(200, {"text": "Ich nehme meinen Becher mit."})

    monkeypatch.setattr(reader_b2_expander.httpx, "AsyncClient", _FakeAsyncClient)
    stt_res = c.post(
        "/api/reader/b2-stt",
        files={"file": ("improv.webm", b"OggS" + b"\x00" * 400, "audio/webm")},
        data={"language": "de"},
    )
    assert stt_res.status_code == 200
    assert stt_res.json()["text"] == "Ich nehme meinen Becher mit."
    assert stt_res.json()["engine"] == "groq-whisper"


def test_reader_b2_starters_and_improvise_full_script_dom_e2e(client, tmp_path):
    """Full-script Node VM DOM E2E verifying pinned starters, grammar check, DE/EG mic, 3-layer cards, word popover & DOCX insert."""
    import json
    import re
    import subprocess
    from pathlib import Path

    c, _reader_dir = client
    html = c.get("/reader/").text
    for tok in (
        "b2-options-starter-bar",
        "مقدماتي المثبتة",
        "ارتجل جملتك",
        "🎙️ DE ألماني",
        "🎙️ EG عربي",
        "✨ ظبّطها B2",
    ):
        assert tok in html

    theme_css = (Path(__file__).resolve().parents[2] / "static" / "portal-theme.css").read_text(encoding="utf-8")
    for sel in (".b2-starters-bar", ".b2-starter-chip.active", ".b2-improv-box", ".b2-improv-layer.is-recommended", ".b2-pinned-prefix"):
        assert sel in theme_css

    scripts = [s for s in re.findall(r"<script(?![^>]*\bsrc=)[^>]*>(.*?)</script>", html, re.S) if s.strip()]
    for i, s in enumerate(scripts):
        chk = subprocess.run(["node", "-c", "-"], input=s, text=True, encoding="utf-8", capture_output=True)
        assert chk.returncode == 0, f"Script #{i} syntax error:\n{chk.stderr}"

    main_script = scripts[-1]
    script_file = tmp_path / "reader_full_starters_improv.js"
    script_file.write_text(main_script, encoding="utf-8")
    all_ids = sorted(set(re.findall(r'\bid="([^"]+)"', html)))

    node_runner = f"""
const assert = require('assert');
const fs = require('fs');
const vm = require('vm');

const KNOWN_IDS = {json.dumps(all_ids)};
const SCRIPT_SRC = fs.readFileSync({json.dumps(str(script_file))}, 'utf8');
const consoleErrors = [];
const STORAGE = {{ reader_last_doc_id_v1: '77', videos1_zoom_pct_v1: '150', reader_docx_zoom_v1: '1.0' }};
const localStorage = {{ getItem: (k) => (k in STORAGE ? STORAGE[k] : null), setItem: (k, v) => {{ STORAGE[k] = String(v); }}, removeItem: (k) => {{ delete STORAGE[k]; }} }};
const sessionStorage = {{ getItem: () => null, setItem: () => {{}}, removeItem: () => {{}} }};

function mkStyle() {{
  const props = {{}};
  return new Proxy(props, {{
    get: (t, p) => p === 'setProperty' ? ((k, v) => {{ t[k] = String(v); }}) : (p === 'getPropertyValue' ? ((k) => t[k] || '') : (t[p] || '')),
    set: (t, p, v) => {{ t[p] = String(v); return true; }},
  }});
}}
function matchSimpleSelector(el, sel) {{
  if (!el || el.nodeType !== 1) return false;
  let rest = sel.trim();
  const idM = rest.match(/#([A-Za-z0-9_-]+)/g);
  if (idM) {{ for (const tok of idM) {{ if ((el.id || '') !== tok.slice(1)) return false; rest = rest.replace(tok, ''); }} }}
  for (const am of [...rest.matchAll(/\\[([^\\]=]+)(?:="([^"]*)")?\\]/g)]) {{
    const k = am[1].trim(), v = am[2];
    if (!(k in el.attrs)) return false;
    if (v !== undefined && String(el.attrs[k]) !== v) return false;
  }}
  rest = rest.replace(/\\[[^\\]]+\\]/g, '');
  for (const cm of [...rest.matchAll(/\\.([A-Za-z0-9_-]+)/g)]) {{
    if (!el.classList.contains(cm[1])) return false;
  }}
  rest = rest.replace(/\\.[A-Za-z0-9_-]+/g, '').trim();
  if (rest && rest !== '*' && el.tagName.toLowerCase() !== rest.toLowerCase()) return false;
  return true;
}}
function matchesSelector(el, selectorList) {{
  if (!el || el.nodeType !== 1) return false;
  return selectorList.split(',').map((s) => s.trim()).filter(Boolean).some((part) => {{
    const tokens = part.split(/\\s+/).filter(Boolean);
    if (tokens.length === 1) return matchSimpleSelector(el, tokens[0]);
    if (!matchSimpleSelector(el, tokens[tokens.length - 1])) return false;
    let cur = el.parentElement, idx = tokens.length - 2;
    while (cur && idx >= 0) {{ if (matchSimpleSelector(cur, tokens[idx])) idx -= 1; cur = cur.parentElement; }}
    return idx < 0;
  }});
}}
function parseAttrs(attrStr) {{
  const attrs = {{}};
  const re = /([A-Za-z0-9_:-]+)(?:\\s*=\\s*"([^"]*)")?/g;
  let m;
  while ((m = re.exec(attrStr)) !== null) attrs[m[1]] = m[2] !== undefined ? m[2] : '';
  return attrs;
}}
const VOID_TAGS = new Set(['br', 'hr', 'img', 'input', 'col', 'meta', 'link']);
function decodeEntities(s) {{
  return String(s || '').replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&quot;/g, '"').replace(/&#39;/g, "'").replace(/&amp;/g, '&');
}}
function setElementInnerHTML(root, html) {{
  root.children = [];
  const stack = [root];
  const tokenRe = /<(\\/?)([A-Za-z0-9]+)([^>]*)>|([^<]+)/g;
  let m;
  while ((m = tokenRe.exec(String(html || ''))) !== null) {{
    const parent = stack[stack.length - 1] || root;
    if (m[4] !== undefined) {{
      const txt = decodeEntities(m[4]);
      if (txt) parent.appendChild(mkTextNode(txt));
    }} else if (m[1] === '/') {{
      const closeTag = m[2].toUpperCase();
      for (let i = stack.length - 1; i >= 1; i--) {{ if (stack[i].tagName === closeTag) {{ stack.length = i; break; }} }}
    }} else {{
      const tag = m[2].toLowerCase(), el = mkEl(tag), attrs = parseAttrs(m[3] || '');
      for (const [k, v] of Object.entries(attrs)) {{
        if (k === 'class') v.split(/\\s+/).filter(Boolean).forEach((c) => el.classList.add(c));
        else if (k === 'id') {{ el.id = v; el.attrs.id = v; ID_MAP.set(v, el); }}
        else if (k === 'value') {{ el.value = v; el.setAttribute(k, v); }}
        else el.setAttribute(k, v);
      }}
      parent.appendChild(el);
      if (!VOID_TAGS.has(tag) && !String(m[3] || '').trim().endsWith('/')) stack.push(el);
    }}
  }}
  // For textarea, propagate textContent into .value cleanly
  root.querySelectorAll('textarea').forEach((ta) => {{ ta.value = ta.textContent; }});
}}
function serializeInnerHtml(el) {{
  return el.children.map((ch) => {{
    if (ch.nodeType === 3) return ch.nodeValue || '';
    const attrStr = Object.entries(ch.attrs).map(([k, v]) => ` ${{k}}="${{String(v)}}" `).join('');
    const cls = ch.className ? ` class="${{ch.className}}"` : '';
    return `<${{ch.tagName.toLowerCase()}}${{cls}}${{attrStr}}>${{serializeInnerHtml(ch)}}</${{ch.tagName.toLowerCase()}}>`;
  }}).join('');
}}
function mkTextNode(val) {{
  const tn = {{ nodeType: 3, nodeValue: String(val || ''), parentElement: null, parentNode: null,
    get textContent() {{ return tn.nodeValue; }}, set textContent(v) {{ tn.nodeValue = String(v || ''); }}, get childNodes() {{ return []; }} }};
  return tn;
}}
const ID_MAP = new Map(), docListeners = {{ cap: {{}}, bub: {{}} }}, winListeners = {{}};
function mkEl(tag, idVal = '') {{
  const el = {{
    nodeType: 1, tagName: String(tag || 'div').toUpperCase(), id: idVal || '', attrs: {{}}, className: '', style: mkStyle(),
    dataset: {{}}, children: [], parentElement: null, parentNode: null, _listeners: {{ cap: {{}}, bub: {{}} }},
    scrollTop: 0, clientWidth: 1100, clientHeight: 760, offsetWidth: 320, offsetHeight: 160, disabled: false, checked: false, value: '', isConnected: true,
    classList: {{
      add(...cs) {{ const s = new Set(el.className.split(/\\s+/).filter(Boolean)); cs.forEach((c) => c && s.add(c)); el.className = Array.from(s).join(' '); }},
      remove(...cs) {{ const rm = new Set(cs); el.className = el.className.split(/\\s+/).filter((x) => x && !rm.has(x)).join(' '); }},
      toggle(c, f) {{ if (f === undefined) f = !el.classList.contains(c); f ? el.classList.add(c) : el.classList.remove(c); return f; }},
      contains(c) {{ return el.className.split(/\\s+/).filter(Boolean).includes(c); }},
    }},
    setAttribute(k, v) {{ if (k === 'id') {{ el.id = String(v); ID_MAP.set(el.id, el); }} if (k === 'class') {{ el.className = String(v); return; }} el.attrs[k] = String(v); }},
    getAttribute(k) {{ if (k === 'id') return el.id || null; if (k === 'class') return el.className; return k in el.attrs ? el.attrs[k] : null; }},
    hasAttribute(k) {{ return k in el.attrs || (k === 'id' && Boolean(el.id)); }},
    removeAttribute(k) {{ delete el.attrs[k]; }},
    get childNodes() {{ return el.children; }},
    get firstChild() {{ return el.children[0] || null; }},
    get lastElementChild() {{ const els = el.children.filter((c) => c.nodeType === 1); return els[els.length - 1] || null; }},
    get nextSibling() {{ if (!el.parentNode) return null; const i = el.parentNode.children.indexOf(el); return i >= 0 ? (el.parentNode.children[i + 1] || null) : null; }},
    get previousSibling() {{ if (!el.parentNode) return null; const i = el.parentNode.children.indexOf(el); return i > 0 ? el.parentNode.children[i - 1] : null; }},
    appendChild(c) {{ if (c.parentNode && Array.isArray(c.parentNode.children)) {{ const oi = c.parentNode.children.indexOf(c); if (oi >= 0) c.parentNode.children.splice(oi, 1); }} c.parentElement = el; c.parentNode = el; el.children.push(c); return c; }},
    insertBefore(n, r) {{ if (!r) return el.appendChild(n); const i = el.children.indexOf(r); if (i < 0) return el.appendChild(n); n.parentElement = el; n.parentNode = el; el.children.splice(i, 0, n); return n; }},
    replaceChild(nc, oc) {{ const i = el.children.indexOf(oc); if (i >= 0) {{ nc.parentElement = el; nc.parentNode = el; oc.parentElement = null; oc.parentNode = null; el.children.splice(i, 1, nc); }} return oc; }},
    remove() {{ if (el.parentNode && Array.isArray(el.parentNode.children)) {{ const i = el.parentNode.children.indexOf(el); if (i >= 0) el.parentNode.children.splice(i, 1); }} el.parentNode = null; el.parentElement = null; }},
    insertAdjacentElement(pos, ne) {{ if (pos === 'afterend' && el.parentNode) {{ const p = el.parentNode; const i = p.children.indexOf(el); ne.parentNode = p; ne.parentElement = p; p.children.splice(i + 1, 0, ne); }} return ne; }},
    contains(t) {{ let cur = t; while (cur) {{ if (cur === el) return true; cur = cur.parentNode || cur.parentElement; }} return false; }},
    closest(sel) {{ let cur = el; while (cur && cur.nodeType === 1) {{ if (matchesSelector(cur, sel)) return cur; cur = cur.parentElement; }} return null; }},
    querySelectorAll(sel) {{ const out = []; (function walk(n) {{ for (const ch of n.children) {{ if (ch.nodeType === 1) {{ if (matchesSelector(ch, sel)) out.push(ch); walk(ch); }} }} }})(el); return out; }},
    querySelector(sel) {{ return el.querySelectorAll(sel)[0] || null; }},
    get innerHTML() {{ return serializeInnerHtml(el); }}, set innerHTML(v) {{ setElementInnerHTML(el, v); }},
    get textContent() {{ return el.children.map((c) => c.textContent).join(''); }},
    set textContent(v) {{ el.children = []; if (v !== '' && v != null) el.appendChild(mkTextNode(String(v))); }},
    getBoundingClientRect() {{ return {{ left: 120, top: 140, right: 420, bottom: 165, width: 300, height: 25 }}; }},
    focus() {{}}, select() {{}}, normalize() {{}},
    addEventListener(type, fn, cap = false) {{ const b = cap ? el._listeners.cap : el._listeners.bub; (b[type] ||= []).push(fn); }},
    removeEventListener(type, fn, cap = false) {{ const b = cap ? el._listeners.cap : el._listeners.bub; if (b[type]) b[type] = b[type].filter((x) => x !== fn); }},
  }};
  if (idVal) {{ el.attrs.id = idVal; ID_MAP.set(idVal, el); }}
  return el;
}}
const bodyEl = mkEl('body'), docEl = mkEl('html'); docEl.appendChild(bodyEl);
for (const id of KNOWN_IDS) {{
  const tag = id.startsWith('btn-') ? 'button' : (id.includes('drawer') ? 'aside' : 'div');
  const n = mkEl(tag, id);
  if (id.includes('drawer') || id === 'reader-popover' || id === 'reader-toast' || id === 'b2-batch-bar') n.classList.add('hidden');
  bodyEl.appendChild(n);
}}
const readerViewport = ID_MAP.get('reader-viewport'), docxStage = ID_MAP.get('docx-stage'), docxContent = ID_MAP.get('docx-content'), docxEditsOverlay = ID_MAP.get('docx-edits-overlay');
docxStage.appendChild(docxContent); docxStage.appendChild(docxEditsOverlay); readerViewport.appendChild(docxStage);
const b2Drawer = ID_MAP.get('b2-expander-drawer'), b2TabsBar = ID_MAP.get('b2-tabs-bar'), b2ContextBar = ID_MAP.get('b2-context-bar');
for (const t of ['genauer', 'vorteile', 'nachteile', 'nachfragen']) {{
  const b = mkEl('button'); b.classList.add('b2-tab-btn'); if (t === 'genauer') b.classList.add('active'); b.setAttribute('data-b2-tab', t); b.textContent = t; b2TabsBar.appendChild(b);
}}
b2Drawer.appendChild(b2ContextBar); b2Drawer.appendChild(b2TabsBar); b2Drawer.appendChild(ID_MAP.get('b2-expander-body'));
const readerPopover = ID_MAP.get('reader-popover'), b2DrawerBody = ID_MAP.get('b2-expander-body'), btnTextEditUndo = ID_MAP.get('btn-text-edit-undo');

function dispatchDomEvent(target, type, extra = {{}}) {{
  const chain = []; let cur = target && target.nodeType === 3 ? target.parentElement : target;
  while (cur) {{ chain.push(cur); cur = cur.parentElement; }}
  let stopped = false;
  const ev = {{ type, target, currentTarget: null, clientX: extra.clientX ?? 200, clientY: extra.clientY ?? 150, button: 0, detail: 1, key: extra.key || '', ctrlKey: Boolean(extra.ctrlKey),
    stopPropagation() {{ stopped = true; }}, preventDefault() {{}}, composedPath() {{ return [...chain, document, window]; }} }};
  for (const fn of (docListeners.cap[type] || [])) {{ ev.currentTarget = document; fn(ev); if (stopped) return ev; }}
  for (let i = chain.length - 1; i >= 0; i--) {{ for (const fn of (chain[i]._listeners.cap[type] || [])) {{ ev.currentTarget = chain[i]; fn(ev); if (stopped) return ev; }} }}
  for (let i = 0; i < chain.length; i++) {{ for (const fn of (chain[i]._listeners.bub[type] || [])) {{ ev.currentTarget = chain[i]; fn(ev); if (stopped) return ev; }} }}
  for (const fn of (docListeners.bub[type] || [])) {{ ev.currentTarget = document; fn(ev); if (stopped) return ev; }}
  return ev;
}}

let activeSelectionObj = {{
  ranges: [],
  get rangeCount() {{ return this.ranges.length; }},
  get isCollapsed() {{ return this.ranges.length === 0 || (this.ranges[0].startContainer === this.ranges[0].endContainer && this.ranges[0].startOffset === this.ranges[0].endOffset); }},
  get anchorNode() {{ return this.ranges[0] ? this.ranges[0].startContainer : null; }},
  get focusNode() {{ return this.ranges[0] ? this.ranges[0].endContainer : null; }},
  get anchorOffset() {{ return this.ranges[0] ? this.ranges[0].startOffset : 0; }},
  get focusOffset() {{ return this.ranges[0] ? this.ranges[0].endOffset : 0; }},
  getRangeAt(i) {{ return this.ranges[i]; }}, removeAllRanges() {{ this.ranges = []; }}, addRange(r) {{ this.ranges = [r]; }},
  toString() {{ return this.ranges[0] ? this.ranges[0].toString() : ''; }},
}};
function mkRange(sc = null, so = 0, ec = null, eo = 0) {{
  const r = {{ startContainer: sc, startOffset: so, endContainer: ec || sc, endOffset: eo,
    setStart(n, o) {{ r.startContainer = n; r.startOffset = o; }}, setEnd(n, o) {{ r.endContainer = n; r.endOffset = o; }},
    cloneRange() {{ return mkRange(r.startContainer, r.startOffset, r.endContainer, r.endOffset); }},
    getBoundingClientRect() {{ return {{ left: 100, top: 180, right: 420, bottom: 204, width: 320, height: 24 }}; }},
    getClientRects() {{ return [r.getBoundingClientRect()]; }},
    toString() {{ if (!r.startContainer) return ''; if (r.startContainer === r.endContainer && r.startContainer.nodeType === 3) return (r.startContainer.nodeValue || '').slice(r.startOffset, r.endOffset); return r.startContainer.textContent || ''; }},
  }};
  return r;
}}
let caretOverride = null;
const document = {{
  documentElement: docEl, body: bodyEl, activeElement: null,
  getElementById: (id) => ID_MAP.get(id) || null,
  querySelectorAll: (sel) => bodyEl.querySelectorAll(sel),
  querySelector: (sel) => bodyEl.querySelector(sel),
  createElement: (tag) => mkEl(tag), createTextNode: (t) => mkTextNode(t), createRange: () => mkRange(),
  createTreeWalker(root, what) {{
    const list = []; (function walk(n) {{ for (const ch of n.children) {{ if (ch.nodeType === 3 && (what & 4)) list.push(ch); if (ch.nodeType === 1) walk(ch); }} }})(root);
    let idx = -1; return {{ nextNode() {{ idx += 1; return idx < list.length ? list[idx] : null; }} }};
  }},
  caretRangeFromPoint: (x, y) => (caretOverride ? caretOverride(x, y) : null),
  addEventListener(type, fn, cap = false) {{ (cap ? docListeners.cap : docListeners.bub)[type] ||= []; (cap ? docListeners.cap : docListeners.bub)[type].push(fn); }},
  removeEventListener(type, fn, cap = false) {{ const b = cap ? docListeners.cap : docListeners.bub; if (b[type]) b[type] = b[type].filter((x) => x !== fn); }},
}};

// Mock proven Web Speech API (SpeechRecognition) to test DE and EG mic flow inside desktop window
const speechInstances = [];
class MockSpeechRecognition {{
  constructor() {{ this.continuous = false; this.interimResults = false; this.lang = 'de-DE'; speechInstances.push(this); }}
  start() {{ if (this.onstart) this.onstart(); }}
  stop() {{ if (this.onend) this.onend(); }}
  emitResult(transcript, isFinal = true) {{
    if (this.onresult) this.onresult({{ resultIndex: 0, results: [Object.assign([{{ transcript }}], {{ isFinal }})] }});
  }}
}}

const window = {{
  innerWidth: 1280, innerHeight: 820, isSecureContext: true, location: {{ origin: 'http://127.0.0.1:8095', hostname: '127.0.0.1' }},
  parent: null, SpeechRecognition: MockSpeechRecognition,
  getSelection: () => activeSelectionObj, getComputedStyle: () => ({{ fontSize: '16px', fontWeight: '400' }}),
  addEventListener(t, fn) {{ (winListeners[t] ||= []).push(fn); }}, removeEventListener(t, fn) {{ if (winListeners[t]) winListeners[t] = winListeners[t].filter((x) => x !== fn); }},
}};
window.parent = window;

const SENTENCE_1 = '1. eigene Flasche mitnehmen';
const DOCX_HTML = `<div data-docx-render="v2"><h2>1. Umweltschutz</h2><table><tbody><tr><td><p>1) Mehrweg</p><p>${{SENTENCE_1}}</p></td></tr></tbody></table></div>`;
let startersDb = []; let nextStarterId = 1; let textEditsDb = []; let nextEditId = 200;
const improviseCalls = [];

async function fetch(url, opts = {{}}) {{
  const method = String((opts && opts.method) || 'GET').toUpperCase();
  const body = opts && opts.body ? JSON.parse(opts.body) : null;
  if (url === '/api/reader/documents') return {{ ok: true, status: 200, json: async () => ({{ items: [{{ id: 77, title: 'Sprechen B2', file_type: 'docx', page_count: 1, last_page: 1, last_zoom: 1.0, updated_at: '2026-12-28' }}] }}) }};
  if (url === '/api/reader/documents/77') return {{ ok: true, status: 200, json: async () => ({{ id: 77, title: 'Sprechen B2', file_type: 'docx', page_count: 1, last_page: 1, last_zoom: 1.0, html_content: DOCX_HTML, highlights: [] }}) }};
  if (url === '/api/reader/documents/77/text-edits' && method === 'GET') return {{ ok: true, status: 200, json: async () => ({{ items: textEditsDb.map((x) => ({{ ...x }})) }}) }};
  if (url === '/api/reader/documents/77/text-edits' && method === 'POST') {{ const cr = {{ id: nextEditId++, doc_id: 77, ...body }}; textEditsDb.push(cr); return {{ ok: true, status: 200, json: async () => ({{ ...cr }}) }}; }}
  if (url.startsWith('/api/reader/text-edits/') && method === 'DELETE') {{ const id = parseInt(url.split('/').pop(), 10); textEditsDb = textEditsDb.filter((x) => Number(x.id) !== id); return {{ ok: true, status: 200, json: async () => ({{ deleted: true }}) }}; }}
  if (url === '/api/reader/b2-starters' && method === 'GET') {{
    const activeBySec = {{}}; startersDb.forEach((s) => {{ if (s.is_active) activeBySec[s.section] = s.starter_text; }});
    return {{ ok: true, status: 200, json: async () => ({{ items: startersDb.map((x) => ({{ ...x }})), active_by_section: activeBySec, total: startersDb.length }}) }};
  }}
  if (url === '/api/reader/b2-starters/check' && method === 'POST') {{
    if (body.starter_text.includes('Die Vorteile ist')) {{
      return {{ ok: true, status: 200, json: async () => ({{ section: body.section, starter_text: body.starter_text, is_valid: false, verdict: 'needs_fix', issue_ar: 'Die Vorteile تأخذ sind وليس ist', suggestions: ['Ein großer Vorteil ist, dass ...'] }}) }};
    }}
    return {{ ok: true, status: 200, json: async () => ({{ section: body.section, starter_text: body.starter_text, is_valid: true, verdict: 'ok', suggestions: [] }}) }};
  }}
  if (url === '/api/reader/b2-starters' && method === 'POST') {{
    if (body.is_active) startersDb.forEach((s) => {{ if (s.section === body.section) s.is_active = false; }});
    const item = {{ id: nextStarterId++, section: body.section, starter_text: body.starter_text, is_active: Boolean(body.is_active) }};
    startersDb.push(item);
    return {{ ok: true, status: 200, json: async () => ({{ ...item }}) }};
  }}
  if (url.startsWith('/api/reader/b2-starters/') && method === 'PATCH') {{
    const sid = parseInt(url.split('/').pop(), 10);
    const hit = startersDb.find((s) => s.id === sid);
    if (hit && body.is_active) startersDb.forEach((s) => {{ if (s.section === hit.section) s.is_active = false; }});
    if (hit) Object.assign(hit, body);
    return {{ ok: true, status: 200, json: async () => ({{ ...hit }}) }};
  }}
  if (url === '/api/reader/b2-starters/clear-active' && method === 'POST') {{
    startersDb.forEach((s) => {{ if (s.section === body.section) s.is_active = false; }});
    return {{ ok: true, status: 200, json: async () => ({{ section: body.section, active_starter: '' }}) }};
  }}
  if (url === '/api/reader/b2-expand') {{
    return {{ ok: true, status: 200, json: async () => ({{
      cache_key: 'v1::k', topic_title: body.topic_title, option_title: body.option_title, selected_text: body.selected_text, provider: 'groq', cached: false,
      sections: {{
        clarification: [{{ id: 'c1', de: 'Damit meine ich eigene Flaschen.', ar: 'أعني زجاجات خاصة.' }}],
        everyday: [], example: [],
        advantages: [{{ id: 'a1', de: 'Ein großer Vorteil ist, dass man Müll spart.', ar: 'توفير القمامة.' }}],
        disadvantages: [], evaluation: [], questions: [],
      }},
    }}) }};
  }}
  if (url === '/api/reader/b2-improvise') {{
    improviseCalls.push(body);
    return {{ ok: true, status: 200, json: async () => ({{
      id: 90 + improviseCalls.length, section: body.section, input_lang: body.input_lang, user_input: body.user_input,
      active_starter: body.active_starter, starter_prefix: body.active_starter,
      evaluation: {{ verdict: body.input_lang === 'ar' ? 'from_arabic' : 'minor_fixes', verdict_label_ar: '🟡 تصحيح بسيط', corrected_user_de: body.input_lang === 'de' ? 'Man spart viel Geld.' : '', mistakes_ar: body.input_lang === 'de' ? ['ملاحظة بسيطة'] : [] }},
      b2_standard: {{ id: `imp_std_${{improviseCalls.length}}`, de: `${{body.active_starter ? body.active_starter.replace(/\\.{3}$/, '').trim() + ' ' : ''}}man viel Geld spart, sodass man weniger Plastik kauft.`, ar: 'نوفر المال فلا نشتري بلاستيكاً.', connector_used: 'sodass', connector_why_ar: '💡 أضفنا sodass للنتيجة', starter_prefix: body.active_starter }},
      b2_stronger: {{ id: `imp_str_${{improviseCalls.length}}`, de: `${{body.active_starter ? body.active_starter.replace(/\\.{3}$/, '').trim() + ' ' : ''}}man Kosten senkt, sodass man auf Plastik verzichtet.`, ar: 'نخفض التكاليف ونستغني عن البلاستيك.', upgrade_note_ar: '✨ مستوى أقوى', starter_prefix: body.active_starter }},
    }}) }};
  }}
  if (url.startsWith('/api/reader/b2-improvise/history')) return {{ ok: true, status: 200, json: async () => ({{ items: [], total: 0 }}) }};
  if (url === '/api/translate/quick') return {{ ok: true, status: 200, json: async () => ({{ meaning_ar: 'يوفر', meaning_in_context: 'يوفر', provider: 'groq' }}) }};
  if (url === '/api/reader/context-alternatives') return {{ ok: true, status: 200, json: async () => ({{ items: [{{ replacement: 'einspart', lemma: 'einsparen', meaning_ar: 'يدخر', note_ar: 'أقوى B2' }}], provider: 'groq' }}) }};
  if (url === '/api/reader/translate-passage') return {{ ok: true, status: 200, json: async () => ({{ translation_ar: 'أخذ زجاجة', provider: 'groq' }}) }};
  return {{ ok: true, status: 200, json: async () => ({{ items: [] }}) }};
}}

const sandbox = {{ window, document, localStorage, sessionStorage, fetch, URLSearchParams,
  Node: {{ TEXT_NODE: 3, ELEMENT_NODE: 1, DOCUMENT_POSITION_FOLLOWING: 4, DOCUMENT_POSITION_PRECEDING: 2 }}, NodeFilter: {{ SHOW_TEXT: 4 }},
  navigator: {{ clipboard: {{ writeText: async () => {{}} }} }},
  ResizeObserver: class {{ observe() {{}} disconnect() {{}} }}, IntersectionObserver: class {{ observe() {{}} disconnect() {{}} }},
  requestAnimationFrame: (fn) => setTimeout(fn, 0), setTimeout, clearTimeout, setInterval, clearInterval,
  console: {{ log: () => {{}}, warn: () => {{}}, error: (...a) => consoleErrors.push(a.join(' ')) }},
}};
sandbox.globalThis = sandbox;
vm.createContext(sandbox);
vm.runInContext(SCRIPT_SRC, sandbox, {{ filename: 'reader.html' }});

(async () => {{
  for (let i = 0; i < 15; i++) {{ await new Promise((r) => setTimeout(r, 5)); if (docxContent.querySelectorAll('p').length >= 2) break; }}
  const sentP = docxContent.querySelectorAll('p').find((p) => p.textContent.includes('Flasche'));
  const selRange = mkRange(sentP.firstChild, 0, sentP.firstChild, sentP.firstChild.nodeValue.length);
  activeSelectionObj.addRange(selRange);
  dispatchDomEvent(docxContent, 'mouseup');
  const b2Btn = readerPopover.querySelector('[data-pop-b2-expand="1"]');
  assert.ok(b2Btn);
  dispatchDomEvent(b2Btn, 'click');
  await new Promise((r) => setTimeout(r, 20));
  assert.strictEqual(b2Drawer.classList.contains('hidden'), false);

  // Switch to Vorteile tab, open + تثبيت مقدمة, test broken starter -> accept suggested fix!
  dispatchDomEvent(b2TabsBar.querySelector('[data-b2-tab="vorteile"]'), 'click');
  await new Promise((r) => setTimeout(r, 5));
  const toggleAddBtn = b2DrawerBody.querySelector('[data-b2-starter-toggle-add="advantages"]');
  assert.ok(toggleAddBtn);
  dispatchDomEvent(toggleAddBtn, 'click');
  const stInp = b2DrawerBody.querySelector('[data-b2-starter-input="advantages"]');
  assert.ok(stInp);
  stInp.value = 'Die Vorteile ist';
  dispatchDomEvent(stInp, 'input');
  dispatchDomEvent(b2DrawerBody.querySelector('[data-b2-starter-pin="advantages"]'), 'click');
  await new Promise((r) => setTimeout(r, 15));
  const acceptBtn = b2DrawerBody.querySelector('[data-b2-starter-accept-sug="advantages"]');
  assert.ok(acceptBtn, 'Grammar check card must suggest corrected starter');
  dispatchDomEvent(acceptBtn, 'click');
  await new Promise((r) => setTimeout(r, 15));
  assert.strictEqual(startersDb.length, 1);
  assert.strictEqual(startersDb[0].starter_text, 'Ein großer Vorteil ist, dass ...');
  assert.ok(b2DrawerBody.textContent.includes('Ein großer Vorteil ist, dass'));

  // Test DE Mic -> live transcript -> Stop -> Submit ✨ ظبّطها B2
  const micDeBtn = b2DrawerBody.querySelector('[data-b2-mic="de-DE"]');
  assert.ok(micDeBtn);
  dispatchDomEvent(micDeBtn, 'click');
  assert.strictEqual(speechInstances.length, 1);
  speechInstances[0].emitResult('man viel Geld spart', true);
  const stopBtn = b2DrawerBody.querySelector('[data-b2-mic-stop="1"]');
  assert.ok(stopBtn, 'Stop mic button must be visible while recording');
  dispatchDomEvent(stopBtn, 'click');
  dispatchDomEvent(b2DrawerBody.querySelector('[data-b2-improv-submit="1"]'), 'click');
  await new Promise((r) => setTimeout(r, 20));
  assert.strictEqual(improviseCalls.length, 1);
  assert.strictEqual(improviseCalls[0].active_starter, 'Ein großer Vorteil ist, dass ...');
  assert.strictEqual(improviseCalls[0].input_lang, 'de');
  assert.ok(b2DrawerBody.textContent.includes('1️⃣ التقييم والتصحيح'));
  assert.ok(b2DrawerBody.textContent.includes('2️⃣ جملتك بمستوى B2'));
  assert.ok(b2DrawerBody.textContent.includes('3️⃣ نسخة B2 أقوى'));
  assert.ok(b2DrawerBody.querySelector('.b2-pinned-prefix'));

  // Click a German word inside Layer 2 card -> opens word popover -> ✨ بدائل في السياق -> ⇄ تبديل updates card live BEFORE inserting!
  const stdTextEl = b2DrawerBody.querySelector('[data-b2-improv-layer="b2_standard"]');
  assert.ok(stdTextEl);
  const tw = document.createTreeWalker(stdTextEl, 4);
  let node = null, spartNode = null;
  while ((node = tw.nextNode())) {{ if ((node.nodeValue || '').includes('spart')) {{ spartNode = node; break; }} }}
  assert.ok(spartNode);
  const spartIdx = spartNode.nodeValue.indexOf('spart');
  caretOverride = () => mkRange(spartNode, spartIdx + 1, spartNode, spartIdx + 1);
  activeSelectionObj.removeAllRanges();
  dispatchDomEvent(stdTextEl, 'click', {{ clientX: 160, clientY: 180 }});
  await new Promise((r) => setTimeout(r, 15));
  assert.strictEqual(readerPopover.classList.contains('hidden'), false, 'Word popover must open above drawer');
  dispatchDomEvent(readerPopover.querySelector('[data-pop-fetch-alts="1"]'), 'click');
  await new Promise((r) => setTimeout(r, 15));
  dispatchDomEvent(readerPopover.querySelector('[data-pop-alt-replace="0"]'), 'click');
  await new Promise((r) => setTimeout(r, 15));
  assert.ok(b2DrawerBody.textContent.includes('einspart'), '⇄ تبديل must update improvised Layer 2 card live');

  // 1-click ➕ إضافة inserts improvised sentence into .docx under advantages + ↩ تراجع removes it!
  dispatchDomEvent(b2DrawerBody.querySelector('[data-b2-improv-insert="b2_standard"]'), 'click');
  await new Promise((r) => setTimeout(r, 15));
  assert.strictEqual(textEditsDb.length, 1);
  assert.strictEqual(textEditsDb[0].docx_anchor.section, 'advantages');
  assert.ok(textEditsDb[0].new_text.includes('einspart'));
  assert.ok(docxContent.querySelector('.b2-docx-group-box [data-b2-docx-section="advantages"]'));
  dispatchDomEvent(btnTextEditUndo, 'click');
  await new Promise((r) => setTimeout(r, 15));
  assert.strictEqual(textEditsDb.length, 0);

  // Switch tabs -> improvised result stays visible across tabs within same option!
  dispatchDomEvent(b2TabsBar.querySelector('[data-b2-tab="genauer"]'), 'click');
  await new Promise((r) => setTimeout(r, 5));
  assert.ok(b2DrawerBody.textContent.includes('einspart'));

  // Test EG Arabic Mic -> builds B2 German sentence onto active starter
  const micEgBtn = b2DrawerBody.querySelector('[data-b2-mic="ar-EG"]');
  dispatchDomEvent(micEgBtn, 'click');
  speechInstances[1].emitResult('عشان نوفر فلوس ومش نشتري بلاستيك', true);
  dispatchDomEvent(b2DrawerBody.querySelector('[data-b2-mic-stop="1"]'), 'click');
  dispatchDomEvent(b2DrawerBody.querySelector('[data-b2-improv-submit="1"]'), 'click');
  await new Promise((r) => setTimeout(r, 15));
  assert.strictEqual(improviseCalls.length, 2);
  assert.strictEqual(improviseCalls[1].input_lang, 'ar');

  assert.strictEqual(consoleErrors.length, 0, 'Zero console errors: ' + consoleErrors.join('; '));
  console.log('READER_B2_STARTERS_IMPROVISE_DOM_E2E_OK');
}})().catch((err) => {{ console.error(err && err.stack ? err.stack : String(err)); process.exit(1); }});
"""
    res = subprocess.run(["node", "-"], input=node_runner, text=True, encoding="utf-8", capture_output=True)
    assert res.returncode == 0, f"B2 starters/improvisation DOM E2E failed:\n{res.stderr}\n{res.stdout}"
    assert "READER_B2_STARTERS_IMPROVISE_DOM_E2E_OK" in res.stdout














