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
    c, _ = client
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
