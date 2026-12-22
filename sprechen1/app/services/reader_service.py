"""Interactive PDF & DOCX Document Reader Engine (Zero Gemini)."""

from __future__ import annotations

import asyncio
import hashlib
import html
import json
import logging
import math
import os
import re
import shutil
import uuid
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import mammoth
from pypdf import PdfReader

from app import config as app_config
from app.db import _ensure_reader_tables, get_db
from app.services.german_clause_resolver import (
    PRONOMINAL_ADVERB_PREPS,
    parse_canonical_lemma_fields,
    resolve_contextual_german_target,
)
from app.services.fast_media import (
    GROQ_CHAT_URL,
    MYMEMORY_SAFE_MAX_BYTES,
    _decode_and_validate_mymemory,
    _dehyphenate_german_text,
    _resolve_groq_api_key,
    _strip_json_response,
    _translate_via_mymemory,
    split_text_utf8_chunks,
)

logger = logging.getLogger("reader_service")

MAX_READER_UPLOAD_BYTES = 500 * 1024 * 1024  # 500 MB
UPLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MB streaming chunks
ALLOWED_READER_EXTENSIONS = {".pdf", ".docx"}
READER_COLOR_PALETTE: Dict[str, str] = {
    "yellow": "#fde047",
    "green": "#4ade80",
    "pink": "#f472b6",
    "blue": "#38bdf8",
    "orange": "#fb923c",
    "red": "#ef4444",
    "purple": "#a855f7",
    "teal": "#14b8a6",
    "lime": "#a3e635",
    "indigo": "#6366f1",
    "amber": "#f59e0b",
    "coral": "#fb7185",
    "cyan": "#22d3ee",
    "brown": "#a16207",
    "black": "#1f2937",
}
ALLOWED_HIGHLIGHT_COLORS = frozenset(READER_COLOR_PALETTE.keys())
ALLOWED_DRAWING_TOOLS = frozenset({"pen", "highlighter", "line", "rect", "ellipse"})
ALLOWED_NOTE_TYPES = frozenset({"callout", "text", "word_note"})
MAX_NOTE_BODY_CHARS = 2000
_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")
ALLOWED_INK_MODES = {"original", "ink_dark", "ink_strong"}
ALLOWED_VIEW_MODES = {"original", "clean"}
MAX_PASSAGE_CHARS = 2000

GROQ_PASSAGE_MODELS = [
    m
    for m in dict.fromkeys(
        [
            os.getenv("GROQ_PASSAGE_TRANSLATE_MODEL", "").strip(),
            "llama-3.3-70b-versatile",
            "qwen/qwen3.8-27b",
            "openai/gpt-oss-120b",
        ]
    )
    if m
]

_VOID_TAGS = frozenset({"br", "hr", "img", "col"})
_DROP_WITH_BODY_TAGS = frozenset(
    {
        "script",
        "style",
        "iframe",
        "object",
        "embed",
        "svg",
        "math",
        "form",
        "input",
        "button",
        "textarea",
        "select",
        "meta",
        "link",
        "base",
        "noscript",
    }
)
_ALLOWED_HTML_TAGS = frozenset(
    {
        "p",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "ul",
        "ol",
        "li",
        "table",
        "thead",
        "tbody",
        "tfoot",
        "tr",
        "th",
        "td",
        "caption",
        "colgroup",
        "col",
        "blockquote",
        "pre",
        "code",
        "strong",
        "b",
        "em",
        "i",
        "u",
        "s",
        "del",
        "ins",
        "sub",
        "sup",
        "br",
        "hr",
        "a",
        "img",
        "span",
        "div",
        "section",
        "article",
    }
)
_SAFE_IMG_DATA_RE = re.compile(
    r"^data:image/(?:png|jpeg|jpg|gif|webp);base64,[A-Za-z0-9+/=\s]+$",
    re.IGNORECASE,
)
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,80}$")


def get_reader_files_dir() -> Path:
    """Returns local storage directory for uploaded PDF/DOCX files (overridable for tests)."""
    override = os.getenv("READER_FILES_DIR", "").strip()
    base = Path(override) if override else (Path(app_config.BASE_DIR) / "data" / "reader_files")
    base.mkdir(parents=True, exist_ok=True)
    return base


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class _SafeDocxHTMLSanitizer(HTMLParser):
    """Allow-list HTML sanitizer stripping scripts, event handlers, and unsafe URIs."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self._out: List[str] = []
        self._drop_depth = 0

    def _clean_attrs(self, tag: str, attrs: List[tuple[str, Optional[str]]]) -> List[tuple[str, str]]:
        cleaned: List[tuple[str, str]] = []
        is_ext_link = False
        for raw_name, raw_val in attrs:
            name = (raw_name or "").strip().lower()
            if not name or name.startswith("on") or name in ("style", "srcdoc", "formaction"):
                continue
            val = "" if raw_val is None else str(raw_val).strip()

            if name == "id" and _SAFE_ID_RE.match(val):
                cleaned.append(("id", val))
            elif tag == "a" and name == "href":
                low = val.lower()
                if low.startswith(("http://", "https://")):
                    cleaned.append(("href", val))
                    is_ext_link = True
                elif low.startswith(("#", "/")):
                    cleaned.append(("href", val))
            elif tag == "img" and name == "src":
                low = val.lower()
                if low.startswith(("http://", "https://")) or _SAFE_IMG_DATA_RE.match(val):
                    cleaned.append(("src", val))
            elif tag == "img" and name in ("alt", "title"):
                cleaned.append((name, val[:200]))
            elif tag in ("td", "th") and name in ("colspan", "rowspan") and val.isdigit():
                cleaned.append((name, val))
        if is_ext_link:
            cleaned.append(("target", "_blank"))
            cleaned.append(("rel", "noopener noreferrer"))
        return cleaned

    def handle_starttag(self, tag: str, attrs: List[tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if t in _DROP_WITH_BODY_TAGS:
            self._drop_depth += 1
            return
        if self._drop_depth > 0 or t not in _ALLOWED_HTML_TAGS:
            return
        attr_str = "".join(
            f' {k}="{html.escape(v, quote=True)}"' for k, v in self._clean_attrs(t, attrs)
        )
        self._out.append(f"<{t}{attr_str}>")

    def handle_startendtag(self, tag: str, attrs: List[tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if self._drop_depth > 0 or t in _DROP_WITH_BODY_TAGS or t not in _ALLOWED_HTML_TAGS:
            return
        attr_str = "".join(
            f' {k}="{html.escape(v, quote=True)}"' for k, v in self._clean_attrs(t, attrs)
        )
        self._out.append(f"<{t}{attr_str}>")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in _DROP_WITH_BODY_TAGS:
            if self._drop_depth > 0:
                self._drop_depth -= 1
            return
        if self._drop_depth > 0 or t not in _ALLOWED_HTML_TAGS or t in _VOID_TAGS:
            return
        self._out.append(f"</{t}>")

    def handle_data(self, data: str) -> None:
        if self._drop_depth == 0:
            self._out.append(html.escape(data, quote=False))

    def handle_entityref(self, name: str) -> None:
        if self._drop_depth == 0:
            self._out.append(f"&{name};")

    def handle_charref(self, name: str) -> None:
        if self._drop_depth == 0:
            self._out.append(f"&#{name};")

    def get_html(self) -> str:
        return "".join(self._out).strip()


def sanitize_docx_html(raw_html: str) -> str:
    """Strips dangerous tags/attributes from mammoth HTML while keeping semantic elements & images."""
    parser = _SafeDocxHTMLSanitizer()
    parser.feed(raw_html or "")
    parser.close()
    return parser.get_html()


def convert_docx_to_safe_html(file_path: Path) -> str:
    """Converts a .docx file to sanitized semantic HTML via mammoth."""
    try:
        with open(file_path, "rb") as docx_file:
            result = mammoth.convert_to_html(docx_file)
    except Exception as exc:
        logger.warning("mammoth conversion failed for %s: %s", file_path.name, exc)
        raise ValueError("تعذر قراءة ملف Word (.docx). تأكد من أن الملف سليم وغير تالف.") from exc
    return sanitize_docx_html(result.value or "")


def inspect_pdf_page_count(file_path: Path) -> int:
    """Validates PDF magic header and reads page count quickly without dumping full-book text."""
    with open(file_path, "rb") as fh:
        head = fh.read(1024)
    if b"%PDF-" not in head:
        raise ValueError("الملف المرفوع ليس ملف PDF صالحاً.")
    try:
        reader = PdfReader(str(file_path), strict=False)
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception:
                return 1
        return max(1, len(reader.pages))
    except Exception as exc:
        logger.warning("pypdf metadata fallback for %s: %s", file_path.name, exc)
        return 1


def _row_to_doc_dict(row: Any, include_html: bool = False) -> Dict[str, Any]:
    keys = row.keys()
    raw_ink = str(row["ink_mode"] or "original") if "ink_mode" in keys else "original"
    ink_mode = raw_ink if raw_ink in ALLOWED_INK_MODES else "original"
    raw_view = str(row["view_mode"] or "original") if "view_mode" in keys else "original"
    view_mode = raw_view if raw_view in ALLOWED_VIEW_MODES else "original"
    item: Dict[str, Any] = {
        "id": int(row["id"]),
        "title": str(row["title"]),
        "file_type": str(row["file_type"]),
        "original_filename": str(row["original_filename"]),
        "stored_filename": str(row["stored_filename"]),
        "file_size_bytes": int(row["file_size_bytes"]),
        "page_count": int(row["page_count"]),
        "last_page": int(row["last_page"]),
        "last_zoom": float(row["last_zoom"]),
        "clarity_boost": int(row["clarity_boost"] or 0) if "clarity_boost" in keys else 0,
        "ink_mode": ink_mode,
        "warm_paper": int(row["warm_paper"] or 0) if "warm_paper" in keys else 0,
        "view_mode": view_mode,
        "highlights_count": int(row["highlights_count"]) if "highlights_count" in keys else 0,
        "drawings_count": int(row["drawings_count"]) if "drawings_count" in keys else 0,
        "created_at": str(row["created_at"]),
        "updated_at": str(row["updated_at"]),
    }
    if include_html:
        item["html_content"] = str(row["html_content"] or "")
    return item


def _validate_reader_color(color: Optional[str], default: Optional[str] = None) -> str:
    """Validates one of the 15 named palette keys or a #RRGGBB hex string."""
    raw = (color or "").strip().lower()
    if not raw:
        if default is not None:
            return default
        raise ValueError("يرجى تحديد لون صالح.")
    if raw in ALLOWED_HIGHLIGHT_COLORS or _HEX_COLOR_RE.match(raw):
        return raw
    raise ValueError("اللون غير مدعوم. اختر أحد الألوان الـ 15 المتاحة أو صيغة #RRGGBB.")


def _row_to_drawing_dict(row: Any) -> Dict[str, Any]:
    raw_points = str(row["points_json"] or "[]")
    try:
        parsed_points = json.loads(raw_points)
        if not isinstance(parsed_points, list):
            parsed_points = []
    except Exception:
        parsed_points = []
    return {
        "id": int(row["id"]),
        "doc_id": int(row["doc_id"]),
        "page_num": int(row["page_num"]),
        "tool": str(row["tool"]),
        "color": str(row["color"]),
        "stroke_width": float(row["stroke_width"]),
        "opacity": float(row["opacity"]),
        "points": parsed_points,
        "created_at": str(row["created_at"]),
    }


def _row_to_highlight_dict(row: Any) -> Dict[str, Any]:
    raw_rects = str(row["rects_json"] or "[]")
    try:
        parsed_rects = json.loads(raw_rects)
    except Exception:
        parsed_rects = []
    return {
        "id": int(row["id"]),
        "doc_id": int(row["doc_id"]),
        "page_num": int(row["page_num"]),
        "color": str(row["color"]),
        "selected_text": str(row["selected_text"]),
        "rects_json": raw_rects,
        "rects": parsed_rects,
        "note": str(row["note"] or ""),
        "created_at": str(row["created_at"]),
    }


def save_uploaded_reader_document(
    temp_path: Path,
    original_filename: str,
    file_size_bytes: int,
    title: str = "",
) -> Dict[str, Any]:
    """Processes a streamed upload on disk, converts DOCX or inspects PDF, and inserts SQLite record."""
    ext = Path(original_filename or "").suffix.lower()
    if ext not in ALLOWED_READER_EXTENSIONS:
        raise ValueError("يرجى رفع ملف PDF أو Word بصيغة .docx فقط")

    file_type = "pdf" if ext == ".pdf" else "docx"
    html_content = ""
    page_count = 1
    if file_type == "pdf":
        page_count = inspect_pdf_page_count(temp_path)
    else:
        html_content = convert_docx_to_safe_html(temp_path)

    clean_title = " ".join((title or "").split()).strip()
    if not clean_title:
        clean_title = Path(original_filename).stem or f"مستند {file_type.upper()}"

    stored_filename = f"doc_{uuid.uuid4().hex[:12]}{ext}"
    final_path = get_reader_files_dir() / stored_filename
    shutil.move(str(temp_path), str(final_path))

    now = _utc_now_iso()
    try:
        with get_db() as conn:
            _ensure_reader_tables(conn)
            cur = conn.execute(
                """
                INSERT INTO reader_documents (
                    title, file_type, original_filename, stored_filename,
                    file_size_bytes, page_count, last_page, last_zoom,
                    html_content, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 1, 1.0, ?, ?, ?)
                """,
                (
                    clean_title[:240],
                    file_type,
                    original_filename,
                    stored_filename,
                    int(file_size_bytes),
                    int(page_count),
                    html_content,
                    now,
                    now,
                ),
            )
            doc_id = int(cur.lastrowid)
            row = conn.execute(
                """
                SELECT d.*, 0 AS highlights_count, 0 AS drawings_count
                FROM reader_documents d
                WHERE d.id = ?
                """,
                (doc_id,),
            ).fetchone()
            return _row_to_doc_dict(row, include_html=False)
    except Exception:
        final_path.unlink(missing_ok=True)
        raise


def list_reader_documents() -> List[Dict[str, Any]]:
    """Lists all reader documents newest-first without returning large html_content blobs."""
    with get_db() as conn:
        _ensure_reader_tables(conn)
        rows = conn.execute(
            """
            SELECT
                d.id, d.title, d.file_type, d.original_filename, d.stored_filename,
                d.file_size_bytes, d.page_count, d.last_page, d.last_zoom,
                d.clarity_boost, d.ink_mode, d.warm_paper, d.view_mode,
                d.created_at, d.updated_at,
                (SELECT COUNT(*) FROM reader_highlights h WHERE h.doc_id = d.id) AS highlights_count,
                (SELECT COUNT(*) FROM reader_drawings dr WHERE dr.doc_id = d.id) AS drawings_count
            FROM reader_documents d
            ORDER BY d.updated_at DESC, d.id DESC
            """
        ).fetchall()
        return [_row_to_doc_dict(r, include_html=False) for r in rows]


def get_reader_document(doc_id: int) -> Optional[Dict[str, Any]]:
    """Returns full document details (including html_content if docx) and all saved highlights."""
    with get_db() as conn:
        _ensure_reader_tables(conn)
        row = conn.execute(
            """
            SELECT
                d.*,
                (SELECT COUNT(*) FROM reader_highlights h WHERE h.doc_id = d.id) AS highlights_count,
                (SELECT COUNT(*) FROM reader_drawings dr WHERE dr.doc_id = d.id) AS drawings_count
            FROM reader_documents d
            WHERE d.id = ?
            """,
            (doc_id,),
        ).fetchone()
        if not row:
            return None
        doc = _row_to_doc_dict(row, include_html=True)
        if doc["file_type"] != "docx":
            doc["html_content"] = ""
        hl_rows = conn.execute(
            """
            SELECT id, doc_id, page_num, color, selected_text, rects_json, note, created_at
            FROM reader_highlights
            WHERE doc_id = ?
            ORDER BY page_num ASC, id ASC
            """,
            (doc_id,),
        ).fetchall()
        doc["highlights"] = [_row_to_highlight_dict(r) for r in hl_rows]
        return doc


def get_reader_document_file(doc_id: int) -> Optional[tuple[Path, str, str]]:
    """Returns (disk_path, media_type, original_filename) for streaming file responses."""
    with get_db() as conn:
        _ensure_reader_tables(conn)
        row = conn.execute(
            "SELECT file_type, original_filename, stored_filename FROM reader_documents WHERE id = ?",
            (doc_id,),
        ).fetchone()
        if not row:
            return None
    disk_path = get_reader_files_dir() / str(row["stored_filename"])
    if not disk_path.is_file():
        return None
    media_type = (
        "application/pdf"
        if row["file_type"] == "pdf"
        else "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    )
    return disk_path, media_type, str(row["original_filename"])


def update_reader_document_state(
    doc_id: int,
    last_page: Optional[int] = None,
    last_zoom: Optional[float] = None,
    clarity_boost: Optional[int | bool] = None,
    ink_mode: Optional[str] = None,
    warm_paper: Optional[int | bool] = None,
    view_mode: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Persists reading page, zoom, ink mode, paper warmth, and view mode cleanly."""
    clean_ink: Optional[str] = None
    if ink_mode is not None:
        clean_ink = str(ink_mode).strip().lower()
        if clean_ink not in ALLOWED_INK_MODES:
            raise ValueError("وضع الحبر غير صالح.")

    clean_view: Optional[str] = None
    if view_mode is not None:
        clean_view = str(view_mode).strip().lower()
        if clean_view not in ALLOWED_VIEW_MODES:
            raise ValueError("وضع العرض غير صالح.")

    with get_db() as conn:
        _ensure_reader_tables(conn)
        row = conn.execute(
            """
            SELECT id, page_count, last_page, last_zoom, clarity_boost, ink_mode, warm_paper, view_mode
            FROM reader_documents
            WHERE id = ?
            """,
            (doc_id,),
        ).fetchone()
        if not row:
            return None
        max_page = max(1, int(row["page_count"]))
        next_page = int(row["last_page"])
        if last_page is not None:
            next_page = max(1, min(max_page, int(last_page)))
        next_zoom = float(row["last_zoom"])
        if last_zoom is not None:
            next_zoom = round(max(0.25, min(4.0, float(last_zoom))), 3)
        next_clarity = (
            int(bool(clarity_boost))
            if clarity_boost is not None
            else int(row["clarity_boost"] or 0)
        )
        raw_existing_ink = str(row["ink_mode"] or "original")
        next_ink = (
            clean_ink
            if clean_ink is not None
            else (raw_existing_ink if raw_existing_ink in ALLOWED_INK_MODES else "original")
        )
        next_warm = (
            int(bool(warm_paper))
            if warm_paper is not None
            else int(row["warm_paper"] or 0)
        )
        raw_existing_view = str(row["view_mode"] or "original")
        next_view = (
            clean_view
            if clean_view is not None
            else (raw_existing_view if raw_existing_view in ALLOWED_VIEW_MODES else "original")
        )
        now = _utc_now_iso()
        conn.execute(
            """
            UPDATE reader_documents
            SET last_page = ?, last_zoom = ?, clarity_boost = ?, ink_mode = ?,
                warm_paper = ?, view_mode = ?, updated_at = ?
            WHERE id = ?
            """,
            (next_page, next_zoom, next_clarity, next_ink, next_warm, next_view, now, doc_id),
        )
        return {
            "id": doc_id,
            "last_page": next_page,
            "last_zoom": next_zoom,
            "clarity_boost": next_clarity,
            "ink_mode": next_ink,
            "warm_paper": next_warm,
            "view_mode": next_view,
            "updated_at": now,
        }


def _collect_search_snippets(
    text: str,
    needle_lower: str,
    needle_len: int,
    page_num: int,
    matches: List[Dict[str, Any]],
    limit: int,
) -> None:
    if len(matches) >= limit:
        return
    clean = " ".join((text or "").split()).strip()
    if not clean:
        return
    hay = clean.casefold()
    cursor = 0
    while len(matches) < limit:
        idx = hay.find(needle_lower, cursor)
        if idx < 0:
            break
        start = max(0, idx - 55)
        end = min(len(clean), idx + needle_len + 85)
        prefix = "..." if start > 0 else ""
        suffix = "..." if end < len(clean) else ""
        matches.append(
            {
                "page_num": int(page_num),
                "snippet": f"{prefix}{clean[start:end].strip()}{suffix}",
            }
        )
        cursor = idx + max(1, needle_len)


def search_reader_document(doc_id: int, query: str, limit: int = 50) -> Optional[Dict[str, Any]]:
    """Case-insensitive search across cached OCR pages (PDF) or HTML text (DOCX)."""
    needle = " ".join((query or "").split()).strip()
    safe_limit = max(1, min(50, int(limit or 50)))
    with get_db() as conn:
        _ensure_reader_tables(conn)
        doc_row = conn.execute(
            "SELECT id, file_type, html_content FROM reader_documents WHERE id = ?",
            (doc_id,),
        ).fetchone()
        if not doc_row:
            return None
        if not needle:
            return {"doc_id": doc_id, "query": "", "matches": [], "total": 0}

        needle_lower = needle.casefold()
        needle_len = len(needle)
        matches: List[Dict[str, Any]] = []
        file_type = str(doc_row["file_type"] or "")

        if file_type == "pdf":
            ocr_rows = conn.execute(
                """
                SELECT page_num, clean_paragraphs_json, cleaned_ai_paragraphs_json
                FROM reader_ocr_pages
                WHERE doc_id = ?
                ORDER BY page_num ASC
                """,
                (doc_id,),
            ).fetchall()
            for row in ocr_rows:
                if len(matches) >= safe_limit:
                    break
                raw_ai = str(row["cleaned_ai_paragraphs_json"] or "").strip()
                raw_clean = str(row["clean_paragraphs_json"] or "").strip()
                paragraphs: List[Any] = []
                for candidate in (raw_ai, raw_clean):
                    if not candidate:
                        continue
                    try:
                        parsed = json.loads(candidate)
                        if isinstance(parsed, list) and parsed:
                            paragraphs = parsed
                            break
                    except Exception:
                        continue
                page_text_parts = []
                for p in paragraphs:
                    if isinstance(p, dict):
                        txt = str(p.get("text") or "").strip()
                    else:
                        txt = str(p or "").strip()
                    if txt:
                        page_text_parts.append(txt)
                if page_text_parts:
                    _collect_search_snippets(
                        " ".join(page_text_parts),
                        needle_lower,
                        needle_len,
                        int(row["page_num"]),
                        matches,
                        safe_limit,
                    )
        else:
            raw_html = str(doc_row["html_content"] or "")
            plain = html.unescape(re.sub(r"<[^>]+>", " ", raw_html))
            _collect_search_snippets(
                plain,
                needle_lower,
                needle_len,
                1,
                matches,
                safe_limit,
            )

        return {
            "doc_id": doc_id,
            "query": needle,
            "matches": matches,
            "total": len(matches),
        }


def delete_reader_document(doc_id: int) -> bool:
    """Deletes document row, all highlights, and the stored file from disk."""
    stored_filename = ""
    with get_db() as conn:
        _ensure_reader_tables(conn)
        row = conn.execute(
            "SELECT stored_filename FROM reader_documents WHERE id = ?",
            (doc_id,),
        ).fetchone()
        if not row:
            return False
        stored_filename = str(row["stored_filename"] or "")
        conn.execute("DELETE FROM reader_lesen_card_notes WHERE doc_id = ?", (doc_id,))
        conn.execute("DELETE FROM reader_lesen_drawings WHERE doc_id = ?", (doc_id,))
        conn.execute("DELETE FROM reader_lesen_mistakes WHERE doc_id = ?", (doc_id,))
        conn.execute("DELETE FROM reader_lesen_analyses WHERE doc_id = ?", (doc_id,))
        conn.execute("DELETE FROM reader_answer_keys WHERE doc_id = ?", (doc_id,))
        conn.execute("DELETE FROM reader_ocr_pages WHERE doc_id = ?", (doc_id,))
        conn.execute("DELETE FROM reader_notes WHERE doc_id = ?", (doc_id,))
        conn.execute("DELETE FROM reader_drawings WHERE doc_id = ?", (doc_id,))
        conn.execute("DELETE FROM reader_highlights WHERE doc_id = ?", (doc_id,))
        conn.execute("DELETE FROM reader_documents WHERE id = ?", (doc_id,))
    if stored_filename:
        (get_reader_files_dir() / stored_filename).unlink(missing_ok=True)
    return True


def list_reader_highlights(doc_id: int, page_num: Optional[int] = None) -> Optional[List[Dict[str, Any]]]:
    """Lists highlights for a document, optionally filtered by page_num."""
    with get_db() as conn:
        _ensure_reader_tables(conn)
        exists = conn.execute("SELECT 1 FROM reader_documents WHERE id = ?", (doc_id,)).fetchone()
        if not exists:
            return None
        if page_num is not None:
            rows = conn.execute(
                """
                SELECT id, doc_id, page_num, color, selected_text, rects_json, note, created_at
                FROM reader_highlights
                WHERE doc_id = ? AND page_num = ?
                ORDER BY id ASC
                """,
                (doc_id, int(page_num)),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, doc_id, page_num, color, selected_text, rects_json, note, created_at
                FROM reader_highlights
                WHERE doc_id = ?
                ORDER BY page_num ASC, id ASC
                """,
                (doc_id,),
            ).fetchall()
        return [_row_to_highlight_dict(r) for r in rows]


def _normalize_rects_json(rects_json: Any) -> str:
    if isinstance(rects_json, str):
        raw = rects_json.strip() or "[]"
        try:
            parsed = json.loads(raw)
        except Exception as exc:
            raise ValueError("صيغة إحداثيات التظليل غير صالحة.") from exc
        return json.dumps(parsed, ensure_ascii=False)
    return json.dumps(rects_json if rects_json is not None else [], ensure_ascii=False)


def create_reader_highlight(
    doc_id: int,
    page_num: int,
    color: str,
    selected_text: str,
    rects_json: Any,
    note: str = "",
) -> Optional[Dict[str, Any]]:
    clean_color = _validate_reader_color(color, default="yellow")
    clean_text = " ".join((selected_text or "").split()).strip()
    if not clean_text:
        raise ValueError("النص المحدد للتظليل فارغ.")
    serialized_rects = _normalize_rects_json(rects_json)
    clean_note = (note or "").strip()[:1000]
    now = _utc_now_iso()

    with get_db() as conn:
        _ensure_reader_tables(conn)
        doc = conn.execute(
            "SELECT id, page_count FROM reader_documents WHERE id = ?",
            (doc_id,),
        ).fetchone()
        if not doc:
            return None
        safe_page = max(1, min(max(1, int(doc["page_count"])), int(page_num or 1)))
        cur = conn.execute(
            """
            INSERT INTO reader_highlights (
                doc_id, page_num, color, selected_text, rects_json, note, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (doc_id, safe_page, clean_color, clean_text, serialized_rects, clean_note, now),
        )
        hl_id = int(cur.lastrowid)
        conn.execute(
            "UPDATE reader_documents SET updated_at = ? WHERE id = ?",
            (now, doc_id),
        )
        row = conn.execute(
            """
            SELECT id, doc_id, page_num, color, selected_text, rects_json, note, created_at
            FROM reader_highlights
            WHERE id = ?
            """,
            (hl_id,),
        ).fetchone()
        return _row_to_highlight_dict(row)


def update_reader_highlight(
    highlight_id: int,
    color: Optional[str] = None,
    note: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    updates: List[str] = []
    params: List[Any] = []
    if color is not None:
        clean_color = _validate_reader_color(color)
        updates.append("color = ?")
        params.append(clean_color)
    if note is not None:
        updates.append("note = ?")
        params.append(note.strip()[:1000])

    with get_db() as conn:
        _ensure_reader_tables(conn)
        row = conn.execute(
            "SELECT id, doc_id, page_num, color, selected_text, rects_json, note, created_at FROM reader_highlights WHERE id = ?",
            (highlight_id,),
        ).fetchone()
        if not row:
            return None
        if updates:
            params.append(highlight_id)
            conn.execute(
                f"UPDATE reader_highlights SET {', '.join(updates)} WHERE id = ?",
                params,
            )
            row = conn.execute(
                "SELECT id, doc_id, page_num, color, selected_text, rects_json, note, created_at FROM reader_highlights WHERE id = ?",
                (highlight_id,),
            ).fetchone()
        return _row_to_highlight_dict(row)


def delete_reader_highlight(highlight_id: int) -> bool:
    with get_db() as conn:
        _ensure_reader_tables(conn)
        cur = conn.execute("DELETE FROM reader_highlights WHERE id = ?", (highlight_id,))
        return cur.rowcount > 0


def _validate_and_normalize_drawing_points(tool: str, points: Any) -> List[List[float]]:
    """Validates non-empty normalized [x, y] pairs in [0.0, 1.0] for drawing strokes/shapes."""
    parsed = points
    if isinstance(points, str):
        try:
            parsed = json.loads(points.strip())
        except Exception as exc:
            raise ValueError("صيغة نقاط الرسم غير صالحة.") from exc
    if not isinstance(parsed, list) or len(parsed) == 0:
        raise ValueError("يجب أن يحتوي الرسم على نقاط إحداثية غير فارغة.")
    if len(parsed) > 20000:
        raise ValueError("عدد نقاط الرسم يتجاوز الحد المسموح.")
    if tool in ("line", "rect", "ellipse") and len(parsed) != 2:
        raise ValueError("الأشكال الهندسية تتطلب نقطتين [بداية، نهاية].")

    normalized: List[List[float]] = []
    for pt in parsed:
        if not isinstance(pt, (list, tuple)) or len(pt) < 2:
            raise ValueError("كل نقطة يجب أن تكون بصيغة [x, y].")
        raw_x, raw_y = pt[0], pt[1]
        if isinstance(raw_x, bool) or isinstance(raw_y, bool):
            raise ValueError("إحداثيات النقاط يجب أن تكون أرقاماً.")
        try:
            fx = float(raw_x)
            fy = float(raw_y)
        except (TypeError, ValueError) as exc:
            raise ValueError("إحداثيات النقاط يجب أن تكون أرقاماً صالحة.") from exc
        if not (math.isfinite(fx) and math.isfinite(fy)):
            raise ValueError("إحداثيات النقاط غير صالحة.")
        if fx < 0.0 or fx > 1.0 or fy < 0.0 or fy > 1.0:
            raise ValueError("إحداثيات الرسم يجب أن تكون مطبّعة بين 0.0 و 1.0.")
        normalized.append([round(fx, 5), round(fy, 5)])
    return normalized


def list_reader_drawings(doc_id: int, page_num: Optional[int] = None) -> Optional[List[Dict[str, Any]]]:
    """Lists saved vector drawings for a document ordered by id ASC, optionally filtered by page_num."""
    with get_db() as conn:
        _ensure_reader_tables(conn)
        exists = conn.execute("SELECT 1 FROM reader_documents WHERE id = ?", (doc_id,)).fetchone()
        if not exists:
            return None
        if page_num is not None:
            rows = conn.execute(
                """
                SELECT id, doc_id, page_num, tool, color, stroke_width, opacity, points_json, created_at
                FROM reader_drawings
                WHERE doc_id = ? AND page_num = ?
                ORDER BY id ASC
                """,
                (doc_id, int(page_num)),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, doc_id, page_num, tool, color, stroke_width, opacity, points_json, created_at
                FROM reader_drawings
                WHERE doc_id = ?
                ORDER BY id ASC
                """,
                (doc_id,),
            ).fetchall()
        return [_row_to_drawing_dict(r) for r in rows]


def validate_drawing_payload(
    tool: str,
    color: str,
    stroke_width: float = 0.004,
    opacity: float = 1.0,
    points: Any = None,
    max_stroke_width: float = 0.08,
) -> tuple[str, str, float, float, List[List[float]], str]:
    """Validates drawing tool, color, stroke width, opacity, and normalized points."""
    clean_tool = (tool or "").strip().lower()
    if clean_tool not in ALLOWED_DRAWING_TOOLS:
        raise ValueError("أداة الرسم غير صالحة. الأدوات المتاحة: pen, highlighter, line, rect, ellipse")

    clean_color = _validate_reader_color(color)

    if isinstance(stroke_width, bool):
        raise ValueError("سمك الخط غير صالح.")
    try:
        sw = float(stroke_width)
    except (TypeError, ValueError) as exc:
        raise ValueError("سمك الخط غير صالح.") from exc
    if not math.isfinite(sw) or sw < 0.001 or sw > max_stroke_width:
        raise ValueError(f"سمك الخط يجب أن يكون بين 0.001 و {max_stroke_width}.")

    if isinstance(opacity, bool):
        raise ValueError("شفافية الرسم غير صالحة.")
    try:
        op = float(opacity)
    except (TypeError, ValueError) as exc:
        raise ValueError("شفافية الرسم غير صالحة.") from exc
    if not math.isfinite(op) or op < 0.1 or op > 1.0:
        raise ValueError("شفافية الرسم يجب أن تكون بين 0.1 و 1.0.")

    norm_points = _validate_and_normalize_drawing_points(clean_tool, points)
    points_json = json.dumps(norm_points, separators=(",", ":"))
    return clean_tool, clean_color, round(sw, 5), round(op, 4), norm_points, points_json


def create_reader_drawing(
    doc_id: int,
    page_num: int,
    tool: str,
    color: str,
    stroke_width: float = 0.004,
    opacity: float = 1.0,
    points: Any = None,
) -> Optional[Dict[str, Any]]:
    """Validates and inserts a zoom-safe vector drawing stroke or shape into SQLite."""
    if int(page_num or 0) < 1:
        raise ValueError("رقم الصفحة غير صالح.")

    clean_tool, clean_color, sw, op, _norm_points, points_json = validate_drawing_payload(
        tool=tool,
        color=color,
        stroke_width=stroke_width,
        opacity=opacity,
        points=points,
        max_stroke_width=0.08,
    )
    now = _utc_now_iso()

    with get_db() as conn:
        _ensure_reader_tables(conn)
        doc = conn.execute(
            "SELECT id, page_count FROM reader_documents WHERE id = ?",
            (doc_id,),
        ).fetchone()
        if not doc:
            return None
        safe_page = max(1, min(max(1, int(doc["page_count"])), int(page_num)))
        cur = conn.execute(
            """
            INSERT INTO reader_drawings (
                doc_id, page_num, tool, color, stroke_width, opacity, points_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (doc_id, safe_page, clean_tool, clean_color, sw, op, points_json, now),
        )
        drawing_id = int(cur.lastrowid)
        conn.execute(
            "UPDATE reader_documents SET updated_at = ? WHERE id = ?",
            (now, doc_id),
        )
        row = conn.execute(
            """
            SELECT id, doc_id, page_num, tool, color, stroke_width, opacity, points_json, created_at
            FROM reader_drawings
            WHERE id = ?
            """,
            (drawing_id,),
        ).fetchone()
        return _row_to_drawing_dict(row)


def delete_reader_drawing(drawing_id: int) -> bool:
    with get_db() as conn:
        _ensure_reader_tables(conn)
        cur = conn.execute("DELETE FROM reader_drawings WHERE id = ?", (drawing_id,))
        return cur.rowcount > 0


def clear_reader_page_drawings(doc_id: int, page_num: int) -> Optional[int]:
    if int(page_num or 0) < 1:
        raise ValueError("رقم الصفحة غير صالح.")
    with get_db() as conn:
        _ensure_reader_tables(conn)
        exists = conn.execute("SELECT 1 FROM reader_documents WHERE id = ?", (doc_id,)).fetchone()
        if not exists:
            return None
        cur = conn.execute(
            "DELETE FROM reader_drawings WHERE doc_id = ? AND page_num = ?",
            (doc_id, int(page_num)),
        )
        return int(cur.rowcount)


def _validate_norm_coord(val: Any, label: str = "coordinate") -> float:
    """Validates a finite float coordinate normalized to [0.0, 1.0]."""
    if isinstance(val, bool):
        raise ValueError(f"إحداثي غير صالح ({label}).")
    try:
        fval = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"إحداثي غير صالح ({label}).") from exc
    if not math.isfinite(fval) or fval < 0.0 or fval > 1.0:
        raise ValueError(f"الإحداثيات يجب أن تكون بين 0.0 و 1.0 ({label}).")
    return round(fval, 5)


def _row_to_note_dict(row: Any) -> Dict[str, Any]:
    return {
        "id": int(row["id"]),
        "doc_id": int(row["doc_id"]),
        "page_num": int(row["page_num"]),
        "note_type": str(row["note_type"]),
        "anchor_x": float(row["anchor_x"]),
        "anchor_y": float(row["anchor_y"]),
        "box_x": float(row["box_x"]),
        "box_y": float(row["box_y"]),
        "color": str(row["color"]),
        "word_text": str(row["word_text"] or ""),
        "body": str(row["body"] or ""),
        "created_at": str(row["created_at"]),
        "updated_at": str(row["updated_at"]),
    }


def list_reader_notes(doc_id: int, page_num: Optional[int] = None) -> Optional[List[Dict[str, Any]]]:
    """Lists saved page notes & callouts for a document ordered by id ASC."""
    with get_db() as conn:
        _ensure_reader_tables(conn)
        exists = conn.execute("SELECT 1 FROM reader_documents WHERE id = ?", (doc_id,)).fetchone()
        if not exists:
            return None
        if page_num is not None:
            rows = conn.execute(
                """
                SELECT id, doc_id, page_num, note_type, anchor_x, anchor_y, box_x, box_y,
                       color, word_text, body, created_at, updated_at
                FROM reader_notes
                WHERE doc_id = ? AND page_num = ?
                ORDER BY id ASC
                """,
                (doc_id, int(page_num)),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, doc_id, page_num, note_type, anchor_x, anchor_y, box_x, box_y,
                       color, word_text, body, created_at, updated_at
                FROM reader_notes
                WHERE doc_id = ?
                ORDER BY id ASC
                """,
                (doc_id,),
            ).fetchall()
        return [_row_to_note_dict(r) for r in rows]


def create_reader_note(
    doc_id: int,
    page_num: int,
    note_type: str,
    anchor_x: float,
    anchor_y: float,
    box_x: float,
    box_y: float,
    color: str = "amber",
    word_text: str = "",
    body: str = "",
) -> Optional[Dict[str, Any]]:
    """Validates and inserts a zoom-safe page note or arrow callout into SQLite."""
    clean_type = (note_type or "callout").strip().lower()
    if clean_type not in ALLOWED_NOTE_TYPES:
        raise ValueError("نوع الملحوظة غير صالح. الأنواع المتاحة: callout, text, word_note")
    if int(page_num or 0) < 1:
        raise ValueError("رقم الصفحة غير صالح.")

    ax = _validate_norm_coord(anchor_x, "anchor_x")
    ay = _validate_norm_coord(anchor_y, "anchor_y")
    bx = _validate_norm_coord(box_x, "box_x")
    by = _validate_norm_coord(box_y, "box_y")
    clean_color = _validate_reader_color(color, default="amber")
    clean_word = " ".join((word_text or "").split()).strip()[:240]
    clean_body = (body or "").strip()[:MAX_NOTE_BODY_CHARS]
    if not clean_body:
        raise ValueError("نص الملحوظة لا يمكن أن يكون فارغاً.")

    now = _utc_now_iso()
    with get_db() as conn:
        _ensure_reader_tables(conn)
        doc = conn.execute(
            "SELECT id, page_count FROM reader_documents WHERE id = ?",
            (doc_id,),
        ).fetchone()
        if not doc:
            return None
        safe_page = max(1, min(max(1, int(doc["page_count"])), int(page_num)))
        cur = conn.execute(
            """
            INSERT INTO reader_notes (
                doc_id, page_num, note_type, anchor_x, anchor_y, box_x, box_y,
                color, word_text, body, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                doc_id,
                safe_page,
                clean_type,
                ax,
                ay,
                bx,
                by,
                clean_color,
                clean_word,
                clean_body,
                now,
                now,
            ),
        )
        note_id = int(cur.lastrowid)
        conn.execute(
            "UPDATE reader_documents SET updated_at = ? WHERE id = ?",
            (now, doc_id),
        )
        row = conn.execute(
            """
            SELECT id, doc_id, page_num, note_type, anchor_x, anchor_y, box_x, box_y,
                   color, word_text, body, created_at, updated_at
            FROM reader_notes
            WHERE id = ?
            """,
            (note_id,),
        ).fetchone()
        return _row_to_note_dict(row)


def update_reader_note(
    note_id: int,
    body: Optional[str] = None,
    color: Optional[str] = None,
    box_x: Optional[float] = None,
    box_y: Optional[float] = None,
    anchor_x: Optional[float] = None,
    anchor_y: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """Updates note text, color, or normalized coordinates cleanly."""
    updates: List[str] = []
    params: List[Any] = []

    if body is not None:
        clean_body = str(body).strip()[:MAX_NOTE_BODY_CHARS]
        if not clean_body:
            raise ValueError("نص الملحوظة لا يمكن أن يكون فارغاً.")
        updates.append("body = ?")
        params.append(clean_body)
    if color is not None:
        updates.append("color = ?")
        params.append(_validate_reader_color(color))
    if box_x is not None:
        updates.append("box_x = ?")
        params.append(_validate_norm_coord(box_x, "box_x"))
    if box_y is not None:
        updates.append("box_y = ?")
        params.append(_validate_norm_coord(box_y, "box_y"))
    if anchor_x is not None:
        updates.append("anchor_x = ?")
        params.append(_validate_norm_coord(anchor_x, "anchor_x"))
    if anchor_y is not None:
        updates.append("anchor_y = ?")
        params.append(_validate_norm_coord(anchor_y, "anchor_y"))

    with get_db() as conn:
        _ensure_reader_tables(conn)
        row = conn.execute(
            """
            SELECT id, doc_id, page_num, note_type, anchor_x, anchor_y, box_x, box_y,
                   color, word_text, body, created_at, updated_at
            FROM reader_notes
            WHERE id = ?
            """,
            (note_id,),
        ).fetchone()
        if not row:
            return None
        if updates:
            now = _utc_now_iso()
            updates.append("updated_at = ?")
            params.append(now)
            params.append(note_id)
            conn.execute(
                f"UPDATE reader_notes SET {', '.join(updates)} WHERE id = ?",
                params,
            )
            conn.execute(
                "UPDATE reader_documents SET updated_at = ? WHERE id = ?",
                (now, int(row["doc_id"])),
            )
            row = conn.execute(
                """
                SELECT id, doc_id, page_num, note_type, anchor_x, anchor_y, box_x, box_y,
                       color, word_text, body, created_at, updated_at
                FROM reader_notes
                WHERE id = ?
                """,
                (note_id,),
            ).fetchone()
        return _row_to_note_dict(row)


def delete_reader_note(note_id: int) -> bool:
    with get_db() as conn:
        _ensure_reader_tables(conn)
        cur = conn.execute("DELETE FROM reader_notes WHERE id = ?", (note_id,))
        return cur.rowcount > 0


def _get_cached_passage_translation(passage_hash: str) -> Optional[Dict[str, str]]:
    with get_db() as conn:
        _ensure_reader_tables(conn)
        row = conn.execute(
            """
            SELECT translation_ar, provider
            FROM reader_passage_translations
            WHERE passage_hash = ?
            """,
            (passage_hash,),
        ).fetchone()
        if row and row["translation_ar"]:
            return {
                "translation_ar": str(row["translation_ar"]).strip(),
                "provider": str(row["provider"] or "groq").strip(),
            }
        return None


def _save_cached_passage_translation(
    passage_hash: str,
    text_de: str,
    translation_ar: str,
    provider: str,
) -> None:
    now = _utc_now_iso()
    with get_db() as conn:
        _ensure_reader_tables(conn)
        conn.execute(
            """
            INSERT INTO reader_passage_translations (
                passage_hash, text_de, translation_ar, provider, created_at
            ) VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(passage_hash) DO UPDATE SET
                translation_ar = excluded.translation_ar,
                provider = excluded.provider,
                created_at = excluded.created_at
            """,
            (passage_hash, text_de, translation_ar, provider, now),
        )


async def _call_groq_passage_translate(text_de: str, context_de: str = "") -> Optional[str]:
    """Groq-only contextual German-to-Arabic passage translator (ZERO Gemini)."""
    api_key = _resolve_groq_api_key()
    if not api_key:
        return None

    ctx_block = ""
    clean_ctx = " ".join((context_de or "").split()).strip()
    if clean_ctx and clean_ctx != text_de:
        ctx_block = f'\nSurrounding context for disambiguation:\n"{clean_ctx[:600]}"\n'

    system_prompt = (
        "You are a precise German-to-Arabic translator for German textbooks and literature. "
        "Translate accurately into clear, natural Arabic preserving the exact meaning and tone. "
        "Respond ONLY with valid JSON: {\"translation_ar\": \"...\"}."
    )
    user_prompt = (
        f'German passage to translate:\n"{text_de}"\n'
        f"{ctx_block}\n"
        "Return ONLY valid JSON with key \"translation_ar\"."
    )

    async with httpx.AsyncClient(timeout=httpx.Timeout(12.0, connect=3.0)) as client:
        for model in GROQ_PASSAGE_MODELS:
            try:
                resp = await client.post(
                    GROQ_CHAT_URL,
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": model,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        "temperature": 0.15,
                        "response_format": {"type": "json_object"},
                    },
                )
                if resp.status_code != 200:
                    logger.debug("Groq passage model %s returned HTTP %s", model, resp.status_code)
                    continue
                body = resp.json()
                raw_content = (
                    body.get("choices", [{}])[0]
                    .get("message", {})
                    .get("content", "")
                )
                cleaned = _strip_json_response(raw_content)
                try:
                    parsed = json.loads(cleaned)
                    if isinstance(parsed, dict):
                        val = " ".join(str(parsed.get("translation_ar") or "").split()).strip()
                        if val:
                            return val
                except Exception:
                    if cleaned and not cleaned.startswith("{"):
                        return " ".join(cleaned.split()).strip()
            except Exception as exc:
                logger.debug("Groq passage translate model %s failed: %s", model, exc)
                continue
    return None


async def _translate_passage_free_fallback(text_de: str) -> str:
    """Zero-Gemini free HTTP fallback (Google gtx -> clients5 -> MyMemory chunked)."""
    chunks = split_text_utf8_chunks(text_de, max_bytes=800) or [text_de]
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(6.0, connect=2.5),
        headers={"User-Agent": "Mozilla/5.0"},
    ) as client:
        # 1. Google Translate gtx
        gtx_parts: List[str] = []
        gtx_ok = True
        for ch in chunks:
            try:
                resp = await client.get(
                    "https://translate.googleapis.com/translate_a/single",
                    params={"client": "gtx", "sl": "de", "tl": "ar", "dt": "t", "q": ch},
                )
                if resp.status_code == 200:
                    data = resp.json()
                    if isinstance(data, list) and data and isinstance(data[0], list):
                        seg_text = "".join(
                            seg[0] for seg in data[0] if isinstance(seg, list) and seg and isinstance(seg[0], str)
                        )
                        cand = " ".join(html.unescape(seg_text).split()).strip()
                        if cand:
                            gtx_parts.append(cand)
                            continue
                gtx_ok = False
                break
            except Exception:
                gtx_ok = False
                break
        if gtx_ok and gtx_parts:
            return " ".join(gtx_parts).strip()

        # 2. Google clients5
        c5_parts: List[str] = []
        c5_ok = True
        for ch in chunks:
            try:
                resp = await client.get(
                    "https://clients5.google.com/translate_a/t",
                    params={"client": "dict-chrome-ex", "sl": "de", "tl": "ar", "q": ch},
                )
                if resp.status_code == 200:
                    data = resp.json()
                    cand = ""
                    if isinstance(data, list) and data and isinstance(data[0], str):
                        cand = " ".join(html.unescape(data[0]).split()).strip()
                    elif isinstance(data, dict) and isinstance(data.get("sentences"), list):
                        cand = " ".join(
                            html.unescape(
                                "".join(str(s.get("trans") or "") for s in data["sentences"] if isinstance(s, dict))
                            ).split()
                        ).strip()
                    if cand:
                        c5_parts.append(cand)
                        continue
                c5_ok = False
                break
            except Exception:
                c5_ok = False
                break
        if c5_ok and c5_parts:
            return " ".join(c5_parts).strip()

        # 3. MyMemory chunked
        try:
            mm_email = (getattr(app_config, "MYMEMORY_EMAIL", "") or "").strip()
            mm_res = await _translate_via_mymemory(client, text_de, "de", "ar", mm_email)
            if mm_res:
                return mm_res
        except Exception:
            pass
    return ""


async def translate_reader_passage(text_de: str, context_de: str = "") -> Dict[str, Any]:
    """
    Zero-Gemini German->Arabic passage translation:
    1) SQLite `reader_passage_translations` cache (0ms)
    2) Groq (`llama-3.3-70b-versatile`)
    3) Free translator HTTP fallback
    """
    clean_text = " ".join(_dehyphenate_german_text(text_de or "").split()).strip()
    if not clean_text:
        raise ValueError("النص المحدد للترجمة فارغ.")
    if len(clean_text) > MAX_PASSAGE_CHARS:
        clean_text = clean_text[:MAX_PASSAGE_CHARS].rsplit(" ", 1)[0].strip() or clean_text[:MAX_PASSAGE_CHARS]

    clean_ctx = " ".join(_dehyphenate_german_text(context_de or "").split()).strip()[:800]
    cache_material = f"{clean_text}::{clean_ctx.lower()}" if (clean_ctx and clean_ctx.lower() != clean_text.lower()) else clean_text
    passage_hash = hashlib.sha256(cache_material.encode("utf-8")).hexdigest()
    cached = await asyncio.to_thread(_get_cached_passage_translation, passage_hash)
    if cached:
        return {
            "translation_ar": cached["translation_ar"],
            "provider": cached["provider"],
            "cached": True,
        }

    provider = "groq"
    translated = await _call_groq_passage_translate(clean_text, context_de=clean_ctx)
    if not translated:
        provider = "fallback"
        translated = await _translate_passage_free_fallback(clean_text)

    if not translated:
        raise RuntimeError("تعذر ترجمة القطعة حالياً. حاول مرة أخرى بعد قليل.")

    await asyncio.to_thread(
        _save_cached_passage_translation,
        passage_hash,
        clean_text,
        translated,
        provider,
    )
    return {
        "translation_ar": translated,
        "provider": provider,
        "cached": False,
    }
