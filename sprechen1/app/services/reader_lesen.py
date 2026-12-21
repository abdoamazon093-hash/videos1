"""Goethe-Institut B2 Lesen Exam Coach & JSON Bridge Engine (Zero Gemini)."""

from __future__ import annotations

import asyncio
import difflib
import json
import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
import pymupdf

from app.db import _ensure_reader_tables, get_db
from app.services.fast_media import (
    GROQ_CHAT_URL,
    _resolve_groq_api_key,
    _strip_json_response,
)
from app.services.reader_ocr import (
    _load_cached_ocr_row,
    build_clean_paragraphs_from_words,
    get_ocr_readiness,
    run_single_page_ocr_sync,
)

logger = logging.getLogger("reader_lesen")

MAX_LESEN_PAGE_SPAN = 4  # inclusive: page_end - page_start <= 3
ALLOWED_RELIABILITY_TIERS = {
    "trick_100",
    "hint_50",
    "comprehension",
    # Legacy tiers preserved for 100% backwards compatibility with existing SQLite rows:
    "guaranteed",
    "medium",
    "trap_warning",
}
ROLE_COLOR_MAP = {
    "question_key": "blue",
    "evidence": "green",
    "trap": "red",
    "evidence_trigger": "green",
    "question_trigger": "yellow",
    "trap_trigger": "red",
}

_TRIGGER_STOPWORDS = frozenset(
    {
        "der", "die", "das", "den", "dem", "des",
        "ein", "eine", "einen", "einem", "einer", "eines",
        "und", "oder", "ist", "sind", "war", "waren",
        "hat", "haben", "wird", "werden", "wurde", "wurden",
        "zu", "zum", "zur",
        "in", "im", "an", "am", "auf", "mit", "von", "vom",
        "bei", "nach", "aus", "als", "wie", "es", "man", "sich",
        "ich", "du", "wir", "ihr", "er", "sie", "ihm", "ihn", "ihnen",
        "fuer", "fur", "vor", "uber", "ueber", "unter", "durch", "um",
        "auch", "schon", "noch", "so", "da", "dann", "bereits", "etwa",
        "sehr", "viel", "mehr", "b2", "teil", "dass", "zahl",
    }
)

_DECISIVE_TRIGGER_MARKERS = frozenset(
    {
        "keinesfalls", "keinerlei", "keineswegs", "nicht", "kein", "keine", "keinen", "keinem", "keiner",
        "nie", "niemals", "doch", "jedoch", "allerdings", "dennoch", "trotzdem",
        "deswegen", "deshalb", "darum", "daher", "dagegen", "dafuer", "dafur", "hingegen",
        "vielmehr", "obwohl", "obgleich", "weil", "denn", "naemlich", "namlich", "wegen",
        "trotz", "sondern", "weder", "nur", "erst",
        "kaum", "wenig", "selten", "immer", "meistens", "hoechstens", "hochstens",
        "mindestens", "sogar", "zwar", "ueberhaupt", "uberhaupt",
    }
)

_SECTION_KEY_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")

GROQ_LESEN_QA_MODEL = (
    os.getenv("GROQ_LESEN_QA_MODEL", "qwen/qwen3.8-27b").strip()
    or "qwen/qwen3.8-27b"
)
MAX_LESEN_QA_HISTORY = 6
MAX_LESEN_QA_PAGE_TEXT_CHARS = 18000

GROQ_LESEN_MODELS = [
    m
    for m in dict.fromkeys(
        [
            GROQ_LESEN_QA_MODEL,
            "qwen/qwen3.8-27b",
            "openai/gpt-oss-120b",
            "llama-3.3-70b-versatile",
            "openai/gpt-oss-20b",
        ]
    )
    if m
]


class LesenCoachServiceError(RuntimeError):
    """Structured error for grounded Lesen AI Q&A preserving HTTP status."""

    def __init__(self, message: str, status_code: int = 503) -> None:
        super().__init__(message)
        self.status_code = int(status_code)

_CYRILLIC_LOOKALIKES = str.maketrans(
    {
        "\u0430": "a",
        "\u0410": "A",
        "\u0435": "e",
        "\u0415": "E",
        "\u043e": "o",
        "\u041e": "O",
        "\u0441": "c",
        "\u0421": "C",
        "\u0440": "p",
        "\u0420": "P",
        "\u0445": "x",
        "\u0425": "X",
        "\u00a0": " ",
        "\u200b": "",
    }
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _get_doc_meta(doc_id: int) -> Optional[Dict[str, Any]]:
    with get_db() as conn:
        _ensure_reader_tables(conn)
        row = conn.execute(
            "SELECT id, title, file_type, original_filename, stored_filename, page_count FROM reader_documents WHERE id = ?",
            (doc_id,),
        ).fetchone()
        if not row:
            return None
        return {
            "id": int(row["id"]),
            "title": str(row["title"]),
            "file_type": str(row["file_type"]),
            "original_filename": str(row["original_filename"]),
            "stored_filename": str(row["stored_filename"]),
            "page_count": max(1, int(row["page_count"] or 1)),
        }


# ============================================================================
# 1. Deterministic Lösungen PDF & Manual Answer-Key Parser (Zero LLM Calls)
# ============================================================================


def _infer_b2_teil_from_qnum(q_num: int) -> int:
    if q_num <= 9:
        return 1
    if q_num <= 15:
        return 2
    if q_num <= 21:
        return 3
    if q_num <= 27:
        return 4
    return 5


def _extract_pairs_from_segment(seg_text: str) -> Dict[str, str]:
    pairs: Dict[str, str] = {}
    pat = re.compile(
        r"(?<![A-Za-z0-9ÄÖÜäöüß])(\d{1,2})\s*(?:[.):\-–]\s*)?([a-jA-J])(?![A-Za-zÄÖÜäöüß])"
    )
    for m in pat.finditer(seg_text):
        q_val = int(m.group(1))
        if 1 <= q_val <= 45:
            pairs[str(q_val)] = m.group(2).lower()
    return pairs


def _parse_lesen_teile(lesen_slice: str) -> Dict[str, Dict[str, str]]:
    """Extracts Teil 1..5 -> {q_num_str: answer_letter} from a LESEN answer slice."""
    teil_matches = list(re.finditer(r"(?i)\bTeil\s*([1-5])\b", lesen_slice))
    out: Dict[str, Dict[str, str]] = {}
    if teil_matches:
        for idx, tm in enumerate(teil_matches):
            t_num = str(int(tm.group(1)))
            start = tm.end()
            end = teil_matches[idx + 1].start() if idx + 1 < len(teil_matches) else len(lesen_slice)
            seg = lesen_slice[start:end]
            parsed = _extract_pairs_from_segment(seg)
            if parsed:
                out.setdefault(t_num, {}).update(parsed)
        return out

    # No explicit Teil labels -> infer from B2 question numbering
    raw_pairs = _extract_pairs_from_segment(lesen_slice)
    for q_str, ans in raw_pairs.items():
        t_num = str(_infer_b2_teil_from_qnum(int(q_str)))
        out.setdefault(t_num, {})[q_str] = ans
    return out


def parse_loesungen_text(raw_text: str) -> Dict[str, Any]:
    """
    Deterministic parser for Goethe B2 Lösungen texts/PDFs.
    Detects `Modelltest <N>`, focuses on `LESEN` section (stops before HÖREN/SCHREIBEN/SPRECHEN),
    normalizes Cyrillic lookalikes (а -> a), and extracts Teil 1..5 answers.
    """
    clean_text = (raw_text or "").replace("\r\n", "\n").replace("\r", "\n").translate(_CYRILLIC_LOOKALIKES)
    if not clean_text.strip():
        return {"tests": {}, "tests_count": 0, "available_tests": []}

    mt_headers = list(re.finditer(r"(?i)\bModelltest\s+(\d{1,2})\b", clean_text))
    tests_map: Dict[str, Dict[str, Dict[str, str]]] = {}

    if mt_headers:
        for idx, mh in enumerate(mt_headers):
            mt_num = str(int(mh.group(1)))
            block_start = mh.end()
            block_end = mt_headers[idx + 1].start() if idx + 1 < len(mt_headers) else len(clean_text)
            block = clean_text[block_start:block_end]

            # Narrow to LESEN section if labeled, stopping before HÖREN / SCHREIBEN / SPRECHEN
            lesen_hdr = re.search(r"(?i)\b(?:LESEN|Leseverstehen)\b", block)
            if lesen_hdr:
                after_lesen = block[lesen_hdr.end() :]
            else:
                # Skip blocks that only mention HÖREN/SCHREIBEN without LESEN or any Teil
                if re.search(r"(?i)\b(?:HÖREN|HOEREN|Hörverstehen)\b", block) and not re.search(r"(?i)\bTeil\s*[1-5]\b", block):
                    continue
                after_lesen = block

            stop_m = re.search(
                r"(?i)\b(?:HÖREN|HOEREN|Hörverstehen|SCHREIBEN|Schriftlicher|SPRECHEN|Mündlicher|Transkription)\b",
                after_lesen,
            )
            lesen_slice = after_lesen[: stop_m.start()] if stop_m else after_lesen

            parsed_teile = _parse_lesen_teile(lesen_slice)
            if parsed_teile:
                tgt = tests_map.setdefault(mt_num, {})
                for t_key, q_map in parsed_teile.items():
                    tgt.setdefault(t_key, {}).update(q_map)
    else:
        stop_m = re.search(
            r"(?i)\b(?:HÖREN|Hörverstehen|SCHREIBEN|Schriftlicher|SPRECHEN|Mündlicher)\b",
            clean_text,
        )
        lesen_slice = clean_text[: stop_m.start()] if stop_m else clean_text
        parsed_teile = _parse_lesen_teile(lesen_slice)
        if parsed_teile:
            tests_map["1"] = parsed_teile

    available_tests = sorted((int(k) for k in tests_map.keys()), key=int)
    return {
        "tests": tests_map,
        "tests_count": len(available_tests),
        "available_tests": available_tests,
    }


def _extract_text_from_loesungen_pdf(pdf_bytes: bytes) -> str:
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        chunks = []
        for idx in range(len(doc)):
            page = doc.load_page(idx)
            txt = page.get_text("text", sort=True) or page.get_text("text") or ""
            if txt.strip():
                chunks.append(txt)
        return "\n".join(chunks)
    finally:
        doc.close()


def save_answer_key_for_document(
    doc_id: int,
    source_name: str = "",
    pdf_bytes: Optional[bytes] = None,
    manual_text: str = "",
) -> Dict[str, Any]:
    meta = _get_doc_meta(doc_id)
    if not meta:
        raise KeyError("المستند غير موجود.")

    raw_text = (manual_text or "").strip()
    clean_source = (source_name or "").strip()
    if pdf_bytes is not None:
        raw_text = _extract_text_from_loesungen_pdf(pdf_bytes)
        clean_source = clean_source or "Lösungen.pdf"
    elif not clean_source:
        clean_source = "إدخال يدوي للمفاتيح"

    if not raw_text.strip():
        raise ValueError("ملف الحلول أو النص المدخل فارغ.")

    parsed = parse_loesungen_text(raw_text)
    if parsed["tests_count"] == 0:
        raise ValueError(
            "لم يتم العثور على إجابات LESEN صالحة داخل ملف الحلول. تأكد من وجود رقم السؤال وحرف الإجابة مثل 1b, 2c."
        )

    now = _utc_now_iso()
    payload_str = json.dumps(parsed["tests"], ensure_ascii=False)
    with get_db() as conn:
        _ensure_reader_tables(conn)
        conn.execute("DELETE FROM reader_answer_keys WHERE doc_id = ?", (doc_id,))
        cur = conn.execute(
            """
            INSERT INTO reader_answer_keys (doc_id, source_name, answers_json, tests_count, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (doc_id, clean_source, payload_str, parsed["tests_count"], now),
        )
        key_id = int(cur.lastrowid)

    return {
        "attached": True,
        "id": key_id,
        "doc_id": doc_id,
        "source_name": clean_source,
        "tests_count": parsed["tests_count"],
        "available_tests": parsed["available_tests"],
        "answers_by_test": parsed["tests"],
        "created_at": now,
    }


def get_answer_key_for_document(doc_id: int) -> Dict[str, Any]:
    meta = _get_doc_meta(doc_id)
    if not meta:
        raise KeyError("المستند غير موجود.")
    with get_db() as conn:
        _ensure_reader_tables(conn)
        row = conn.execute(
            """
            SELECT id, source_name, answers_json, tests_count, created_at
            FROM reader_answer_keys
            WHERE doc_id = ?
            ORDER BY id DESC
            LIMIT 1
            """,
            (doc_id,),
        ).fetchone()
    if not row:
        return {
            "attached": False,
            "id": None,
            "doc_id": doc_id,
            "source_name": "",
            "tests_count": 0,
            "available_tests": [],
            "answers_by_test": {},
            "created_at": "",
        }
    try:
        tests_map = json.loads(row["answers_json"] or "{}")
        if not isinstance(tests_map, dict):
            tests_map = {}
    except Exception:
        tests_map = {}
    avail = sorted((int(k) for k in tests_map.keys() if str(k).isdigit()), key=int)
    return {
        "attached": True,
        "id": int(row["id"]),
        "doc_id": doc_id,
        "source_name": str(row["source_name"] or ""),
        "tests_count": len(avail),
        "available_tests": avail,
        "answers_by_test": tests_map,
        "created_at": str(row["created_at"] or ""),
    }


def _resolve_official_answers_map(
    doc_id: int,
    modelltest_num: Optional[int],
    teil_num: int,
    manual_answers: Optional[Dict[str, str]] = None,
) -> Tuple[Dict[int, str], bool]:
    merged: Dict[int, str] = {}
    if modelltest_num and modelltest_num > 0:
        key_info = get_answer_key_for_document(doc_id)
        tests_map = key_info.get("answers_by_test") or {}
        mt_dict = tests_map.get(str(int(modelltest_num))) or {}
        teil_dict = mt_dict.get(str(int(teil_num))) or {}
        for q_k, ans_v in teil_dict.items():
            try:
                q_int = int(str(q_k).strip())
                a_str = str(ans_v or "").strip().translate(_CYRILLIC_LOOKALIKES).lower()
                if q_int >= 1 and a_str:
                    merged[q_int] = a_str
            except Exception:
                continue

    if isinstance(manual_answers, dict):
        for q_k, ans_v in manual_answers.items():
            try:
                q_int = int(str(q_k).strip())
                a_str = str(ans_v or "").strip().translate(_CYRILLIC_LOOKALIKES).lower()
                if q_int >= 1 and a_str:
                    merged[q_int] = a_str
            except Exception:
                continue

    ordered = {k: merged[k] for k in sorted(merged.keys())}
    return ordered, bool(ordered)


# ============================================================================
# 2. Shared Page Text & Normalized Word-Box Loader (Native PyMuPDF + OCR)
# ============================================================================


def _extract_native_page_words_and_text(
    pdf_path: Path,
    page_num: int,
) -> Tuple[List[Dict[str, Any]], str]:
    doc = pymupdf.open(str(pdf_path))
    try:
        if page_num < 1 or page_num > len(doc):
            return [], ""
        page = doc.load_page(page_num - 1)
        rect = page.rect
        pw = max(1.0, float(rect.width))
        ph = max(1.0, float(rect.height))
        raw_words = page.get_text("words") or []
        norm_words: List[Dict[str, Any]] = []
        for idx, item in enumerate(raw_words):
            x0, y0, x1, y1, txt, blk, ln, _wno = item
            clean_tok = str(txt or "").strip()
            if not clean_tok:
                continue
            nx = round(max(0.0, min(1.0, float(x0) / pw)), 5)
            ny = round(max(0.0, min(1.0, float(y0) / ph)), 5)
            nw = round(max(0.001, min(1.0 - nx, float(x1 - x0) / pw)), 5)
            nh = round(max(0.001, min(1.0 - ny, float(y1 - y0) / ph)), 5)
            norm_words.append(
                {
                    "i": len(norm_words),
                    "text": clean_tok,
                    "x": nx,
                    "y": ny,
                    "w": nw,
                    "h": nh,
                    "block": int(blk),
                    "par": 1,
                    "line": int(ln),
                }
            )
        if len(norm_words) < 15:
            return [], ""
        paragraphs = build_clean_paragraphs_from_words(norm_words)
        plain = "\n\n".join(p["text"] for p in paragraphs if p.get("text"))
        return norm_words, plain
    finally:
        doc.close()


def _load_page_words_and_text(
    doc_id: int,
    pdf_path: Path,
    page_num: int,
    allow_auto_ocr: bool = True,
) -> Dict[str, Any]:
    native_words, native_text = _extract_native_page_words_and_text(pdf_path, page_num)
    if len(native_words) >= 15 and native_text.strip():
        return {
            "page_num": page_num,
            "has_text": True,
            "source": "native_pdf",
            "words": native_words,
            "plain_text": native_text,
        }

    cached_ocr = _load_cached_ocr_row(doc_id, page_num)
    if not cached_ocr and allow_auto_ocr:
        readiness = get_ocr_readiness()
        if readiness.get("tesseract_ready"):
            try:
                res = run_single_page_ocr_sync(doc_id, page_num, force=False)
                cached_ocr = {
                    "words": res.get("words") or [],
                    "paragraphs": res.get("paragraphs") or [],
                    "cleaned_paragraphs": res.get("cleaned_paragraphs") or [],
                }
            except Exception as exc:
                logger.warning("Auto-OCR failed for doc=%s page=%s: %s", doc_id, page_num, exc)
                cached_ocr = None

    if cached_ocr:
        words = cached_ocr.get("words") or []
        paras = cached_ocr.get("cleaned_paragraphs") or cached_ocr.get("paragraphs") or []
        plain = "\n\n".join(
            str(p.get("text") or "").strip() for p in paras if isinstance(p, dict) and str(p.get("text") or "").strip()
        )
        if not plain and words:
            plain = " ".join(str(w.get("text") or "").strip() for w in words if str(w.get("text") or "").strip())
        if words or plain:
            return {
                "page_num": page_num,
                "has_text": True,
                "source": "ocr_cache",
                "words": words,
                "plain_text": plain,
            }

    return {
        "page_num": page_num,
        "has_text": False,
        "source": "missing",
        "words": [],
        "plain_text": "",
    }


def _validate_teil_and_range(
    doc_id: int,
    teil_num: int,
    page_start: int,
    page_end: int,
) -> Dict[str, Any]:
    from app.services.reader_service import get_reader_files_dir

    meta = _get_doc_meta(doc_id)
    if not meta:
        raise KeyError("المستند غير موجود.")
    if meta["file_type"] != "pdf":
        raise ValueError("مدرب Lesen متاح لملفات الكتب بصيغة PDF فقط.")
    if teil_num < 1 or teil_num > 5:
        raise ValueError("رقم الجزء (Teil) يجب أن يكون بين 1 و 5.")
    if page_start < 1 or page_end < page_start or page_end > meta["page_count"]:
        raise ValueError(f"نطاق الصفحات غير صالح (المتاح في الكتاب: 1 إلى {meta['page_count']}).")
    if (page_end - page_start) > (MAX_LESEN_PAGE_SPAN - 1):
        raise ValueError(f"الحد الأقصى للتحليل دفعة واحدة هو {MAX_LESEN_PAGE_SPAN} صفحات لكل Teil.")

    pdf_path = get_reader_files_dir() / meta["stored_filename"]
    if not pdf_path.is_file():
        raise FileNotFoundError("ملف الـ PDF غير موجود على القرص.")
    return {**meta, "pdf_path": pdf_path}


# ============================================================================
# 3. Super-Prompt Builder for External LLM JSON Bridge (Zero LLM Calls)
# ============================================================================


def build_lesen_prompt(
    doc_id: int,
    teil_num: int,
    page_start: int,
    page_end: int,
    modelltest_num: Optional[int] = None,
    manual_answers: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    meta = _validate_teil_and_range(doc_id, teil_num, page_start, page_end)
    official_answers, has_official_key = _resolve_official_answers_map(
        doc_id, modelltest_num, teil_num, manual_answers
    )

    pages_with_text = 0
    pages_missing_text: List[int] = []
    page_sections: List[str] = []

    for pg in range(page_start, page_end + 1):
        loaded = _load_page_words_and_text(doc_id, meta["pdf_path"], pg, allow_auto_ocr=True)
        if loaded["has_text"] and loaded["plain_text"].strip():
            pages_with_text += 1
            page_sections.append(f"=== صفحة {pg} ===\n{loaded['plain_text']}")
        else:
            pages_missing_text.append(pg)
            page_sections.append(
                f"=== صفحة {pg} ===\n"
                "[ملاحظة: نص هذه الصفحة غير مستخرج بـ OCR — أرفق لقطة شاشة للصفحة مع هذا البرومبت]"
            )

    if has_official_key:
        answers_lines = "\n".join(f"- سؤال {q}: الإجابة الرسمية = \"{a}\"" for q, a in official_answers.items())
        key_section = (
            "### الإجابات الرسمية المعتمدة (LOCKED OFFICIAL ANSWER KEY):\n"
            f"{answers_lines}\n"
            "تعليمات صارمة: التزم بهذه الحروف حرفياً داخل حقل \"answer\" ولا تغيّر أي إجابة رسمية إطلاقاً، واشرح بوضوح لماذا هذه الإجابة هي الصحيحة ولماذا البدائل الأخرى فخ."
        )
    else:
        key_section = (
            "### ملاحظة مفتاح الحل:\n"
            "لم يُرفق مفتاح حل رسمي لهذا الجزء؛ استنتج أدق إجابة حسب معايير معهد جوته B2 مع ذكر الدليل الحرفي من النص."
        )

    mt_label = f"Modelltest {modelltest_num} — " if modelltest_num and modelltest_num > 0 else ""
    schema_example = {
        "schema_version": "lesen_bridge_v1",
        "modelltest_num": modelltest_num or 0,
        "teil_num": teil_num,
        "teil_strategy": {
            "summary_ar": "خلاصة استراتيجية حل هذا الجزء في جملتين بالعامية المصرية البسيطة...",
            "guaranteed_methods": ["فقط لو توجد تركة 100% ميكانيكية حقيقية في هذا الجزء (وإلا اتركها [])"],
            "medium_methods": ["طرق التقريب 50% مثل متابعة التضاد أو تضييق المعنى..."],
            "common_traps": ["أشهر فخ حقيقي في هذا الجزء إن وُجد (وإلا [])"],
        },
        "items": [
            {
                "q_num": 1,
                "answer": "b",
                "reliability_tier": "trick_100",
                "question_key_quote": "عبارة ألمانية مركّزة جداً وحرفية من السؤال/الاختيار (2 إلى 7 كلمات حاسمة فقط بدون ...)",
                "question_key_page": page_start,
                "question_triggers": ["1 إلى 2 كلمة حاسمة حرفياً (أو [])"],
                "evidence_quote": "عبارة ألمانية مركّزة جداً وحرفية من النص تثبت الحل (2 إلى 7 كلمات حاسمة فقط بدون ...)",
                "evidence_page": page_end,
                "evidence_triggers": ["1 إلى 2 كلمة حاسمة حرفياً (أو [])"],
                "trap_quote": "",
                "trap_page": page_end,
                "trap_triggers": [],
                "why_correct_ar": "جملة واحدة مباشرة بالعامية المصرية (بحد أقصى ~20 كلمة) توضح سبب الحل.",
                "distractor_trap_ar": "",
                "reusable_trick_ar": "القاعدة الميكانيكية الدقيقة القابلة للتكرار فقط (أو \"\" لو غير موجودة).",
            },
            {
                "q_num": 2,
                "answer": "c",
                "reliability_tier": "comprehension",
                "question_key_quote": "عبارة ألمانية مركّزة جداً وحرفية من الاختيار (2 إلى 7 كلمات حاسمة فقط)",
                "question_key_page": page_start,
                "question_triggers": [],
                "evidence_quote": "عبارة ألمانية مركّزة جداً وحرفية من النص (2 إلى 7 كلمات حاسمة فقط)",
                "evidence_page": page_end,
                "evidence_triggers": [],
                "trap_quote": "",
                "trap_page": page_end,
                "trap_triggers": [],
                "why_correct_ar": "جملة واحدة مباشرة بالعامية المصرية تشرح المعنى الصحيح (بحد أقصى ~20 كلمة).",
                "distractor_trap_ar": "",
                "reusable_trick_ar": "",
            },
        ],
    }

    prompt_text = (
        f"أنت خبير ومدرب امتحان معهد جوته الألماني (Goethe-Institut B2 Lesen Exam Coach).\n"
        f"المطلوب تحليل أمين ومركّز لـ: {meta['title']} ({mt_label}Teil {teil_num} — الصفحات {page_start} إلى {page_end}).\n\n"
        "قواعد الأمانة العلمية الصارمة والتحليل (ANTI-BS RULES):\n"
        "1. اشرح بالعامية المصرية البسيطة والمباشرة، واكتب المصطلحات الألمانية بحروفها الدقيقة.\n"
        "2. صنّف كل سؤال بأمانة صارمة داخل `reliability_tier` إلى واحدة فقط من 3 قيم:\n"
        "   - \"trick_100\" (🟢 تركة 100%): فقط عندما تحسم إشارة ميكانيكية أو نحوية الإجابة بشكل شبه رياضي (مثل علامة الترقيم `:`، تطابق قاطع في جنس/جمع الضمير، أو قاعدة نفي/استثناء صارمة).\n"
        "   - \"hint_50\" (🟡 تقريب 50%): إشارة تساعد في تضييق الاختيارات (مثل أداة تضاد، إعادة صياغة/مرادف، أو حقل دلالي)، لكنها ما زالت تحتاج تأكيد المعنى والسياق.\n"
        "   - \"comprehension\" (⚪ فهم سياق): لا توجد أي تركة ميكانيكية — يُحل بفهم معنى الفقرة أو استبعاد الاختيارات الخاطئة فقط.\n"
        "3. قواعد صارمة ضد التأليف والهلوسة:\n"
        "   - **ممنوع تماماً** اختراع قاعدة وهمية بعد معرفة الإجابة (مثلاً: ممنوع ادعاء أن أي مفارقة تعني دائماً `Wegen` أو تأليف قاعدة عامة لسؤال فهم عادي).\n"
        "   - في أسئلة `\"comprehension\"`: يجب أن تكون `reusable_trick_ar` عبارة عن `\"\"` (نص فارغ تماماً)، ويجب أن تكون `evidence_triggers` و `question_triggers` قوائم فارغة `[]` — لا تجبر نفسك على اختراع كلمات تركة وهمية أبداً!\n"
        "   - في أسئلة `\"trick_100\"` و `\"hint_50\"`: ضع في `evidence_triggers` و `question_triggers` أهم **1 إلى 2 كلمة ألمانية حاسمة ومنسوخة حرفياً فقط** (ممنوع تماماً وضع كلمات الحشو أو الأدوات/حروف الجر مثل: `schon`, `auch`, `ein`, `eine`, `einem`, `einen`, `der`, `die`, `das`, `und`, `ist`, `sind` لوحدها، `in`, `an`, `zu`, `für`, `mit`, `von`, `auf`, `im`, `am`, `als`, `bei`, `aus`, `nach`, `vor`, `über`, `unter`, `Zahl`).\n"
        "4. الاقتباسات الألمانية (`question_key_quote`, `evidence_quote`, `trap_quote`) يجب أن تكون منسوخة **حرفياً بالنص** (Verbatim) بدون علامات `...` وبطول **مركّز جداً من 2 إلى 7 كلمات حاسمة فقط** لتلوين الموضع على صفحة الكتاب.\n"
        "5. اجعل `why_correct_ar` **جملة واحدة مباشرة بالعامية المصرية** (بحد أقصى ~20 كلمة، بدون حشو أو مقدمات).\n"
        "6. اترك `distractor_trap_ar` فارغاً `\"\"` (وكذلك `trap_quote: \"\"` و `trap_triggers: []`) إلا إذا كان هناك فخ خطير ومضلل حقيقي.\n"
        "7. حقل `paraphrase_bridge` **اختياري تماماً** (لا تكتبه في أسئلة الفهم أو عندما لا يضيف قيمة حقيقية).\n"
        f"8. أرقام الصفحات (`question_key_page`, `evidence_page`, `trap_page`) يجب أن تكون أرقاماً صحيحة بين {page_start} و {page_end}.\n"
        "9. أعد النتيجة حصراً في **كتلة كود JSON واحدة صالحة فقط** (` ```json ... ``` `) مطابقاً للـ Schema (`lesen_bridge_v1`) أعلاه بدون أي كلام خارج الكتلة:\n\n"
        f"```json\n{json.dumps(schema_example, ensure_ascii=False, indent=2)}\n```\n\n"
        f"{key_section}\n\n"
        "### نص صفحات الامتحان:\n"
        + "\n\n".join(page_sections)
    )

    return {
        "doc_id": doc_id,
        "modelltest_num": modelltest_num or 0,
        "teil_num": teil_num,
        "page_start": page_start,
        "page_end": page_end,
        "prompt_text": prompt_text,
        "has_official_key": has_official_key,
        "official_answers": {str(k): v for k, v in official_answers.items()},
        "pages_with_text": pages_with_text,
        "pages_missing_text": pages_missing_text,
    }


# ============================================================================
# 4. Forgiving External JSON Extractor & Fuzzy Quote-to-Page Coordinate Matcher
# ============================================================================


def _extract_json_block_text(raw_json: str) -> str:
    txt = (raw_json or "").strip().lstrip("\ufeff")
    if not txt:
        raise ValueError("النص الملصوق فارغ. الصق رد الـ JSON القادم من Gemini أولاً.")

    fence_matches = re.findall(r"```(?:json)?\s*([\s\S]*?)```", txt, flags=re.IGNORECASE)
    for block in fence_matches:
        candidate = block.strip()
        if "{" in candidate and "}" in candidate:
            txt = candidate
            break

    first_brace = txt.find("{")
    last_brace = txt.rfind("}")
    if first_brace < 0 or last_brace <= first_brace:
        raise ValueError("لم يتم العثور على كائن JSON صالح يبدأ بـ { وينتهي بـ }.")
    return txt[first_brace : last_brace + 1]


def _replace_smart_delimiters_carefully(json_str: str) -> str:
    # Remove trailing commas before closing } or ] outside quotes safely by simple regex retries
    cleaned = re.sub(r",(\s*[}\]])", r"\1", json_str)
    # If smart quotes are wrapping JSON keys/values around colons/braces, normalize carefully
    cleaned = cleaned.replace("\u201c", '"').replace("\u201d", '"').replace("\u2018", "'").replace("\u2019", "'")
    return cleaned


def parse_external_lesen_json(raw_json: str) -> Dict[str, Any]:
    """Safely extracts & validates external LLM JSON with helpful Arabic errors."""
    candidate = _extract_json_block_text(raw_json)
    parsed: Any = None
    last_err: Optional[Exception] = None

    for attempt in (
        candidate,
        re.sub(r",(\s*[}\]])", r"\1", candidate),
        _replace_smart_delimiters_carefully(candidate),
    ):
        try:
            parsed = json.loads(attempt)
            break
        except json.JSONDecodeError as exc:
            last_err = exc
            continue

    if not isinstance(parsed, dict):
        err_hint = f" (سطر {last_err.lineno}، عمود {last_err.colno})" if isinstance(last_err, json.JSONDecodeError) else ""
        raise ValueError(f"صيغة الـ JSON غير صالحة{err_hint}. تأكد من نسخ كتلة الـ JSON كاملة بدون نقص.")

    items = parsed.get("items")
    if not isinstance(items, list) or len(items) == 0:
        raise ValueError("حقل 'items' غير موجود أو فارغ داخل الـ JSON.")

    normalized_items: List[Dict[str, Any]] = []
    for idx, raw_item in enumerate(items, start=1):
        if not isinstance(raw_item, dict):
            raise ValueError(f"العنصر رقم {idx} داخل 'items' ليس كائن JSON صالحاً.")

        q_raw = raw_item.get("q_num")
        try:
            q_num = int(str(q_raw).strip())
        except Exception as exc:
            raise ValueError(f"العنصر رقم {idx} ينقصه رقم سؤال صحيح في 'q_num'.") from exc

        answer = str(raw_item.get("answer") or "").strip().translate(_CYRILLIC_LOOKALIKES).lower()
        if not answer:
            raise ValueError(f"السؤال رقم {q_num} ينقصه حقل 'answer'.")

        why_correct_ar = str(raw_item.get("why_correct_ar") or "").strip()
        if not why_correct_ar:
            raise ValueError(f"السؤال رقم {q_num} ينقصه الشرح المطلوب في 'why_correct_ar'.")

        tier = str(raw_item.get("reliability_tier") or "comprehension").strip().lower()
        if tier not in ALLOWED_RELIABILITY_TIERS:
            tier = "comprehension"

        bridge_raw = raw_item.get("paraphrase_bridge")
        if not isinstance(bridge_raw, dict):
            bridge_raw = {}

        def _opt_int(val: Any) -> Optional[int]:
            try:
                v = int(val)
                return v if v >= 1 else None
            except Exception:
                return None

        def _opt_str_list(val: Any, max_items: int = 3) -> Optional[List[str]]:
            if not isinstance(val, list):
                return None
            out_list: List[str] = []
            seen_lower = set()
            for entry in val:
                s = " ".join(str(entry or "").split()).strip(" \t\r\n.,;!?\"'„“")
                if not s or s.lower() in seen_lower:
                    continue
                if not _is_meaningful_trigger_tokens(_tokenize_for_fuzzy(s), s):
                    continue
                seen_lower.add(s.lower())
                out_list.append(s)
                if len(out_list) >= max_items:
                    break
            return out_list

        item_dict: Dict[str, Any] = {
            "q_num": q_num,
            "answer": answer,
            "reliability_tier": tier,
            "question_key_quote": str(raw_item.get("question_key_quote") or "").strip(),
            "question_key_page": _opt_int(raw_item.get("question_key_page")),
            "question_triggers": _opt_str_list(raw_item.get("question_triggers"), 3),
            "evidence_quote": str(raw_item.get("evidence_quote") or "").strip(),
            "evidence_page": _opt_int(raw_item.get("evidence_page")),
            "evidence_triggers": _opt_str_list(raw_item.get("evidence_triggers"), 3),
            "trap_quote": str(raw_item.get("trap_quote") or "").strip(),
            "trap_page": _opt_int(raw_item.get("trap_page")),
            "trap_triggers": _opt_str_list(raw_item.get("trap_triggers"), 2),
            "paraphrase_bridge": {
                "question_de": str(bridge_raw.get("question_de") or "").strip(),
                "text_de": str(bridge_raw.get("text_de") or "").strip(),
                "relation_ar": str(bridge_raw.get("relation_ar") or "").strip(),
            },
            "why_correct_ar": why_correct_ar,
            "distractor_trap_ar": str(raw_item.get("distractor_trap_ar") or "").strip(),
            "reusable_trick_ar": str(raw_item.get("reusable_trick_ar") or "").strip(),
        }
        populate_item_triggers(item_dict)
        normalized_items.append(item_dict)

    strat_raw = parsed.get("teil_strategy")
    if not isinstance(strat_raw, dict):
        strat_raw = {}

    def _str_list(v: Any) -> List[str]:
        if not isinstance(v, list):
            return []
        return [str(x).strip() for x in v if str(x).strip()]

    return {
        "schema_version": str(parsed.get("schema_version") or "lesen_bridge_v1"),
        "teil_strategy": {
            "summary_ar": str(strat_raw.get("summary_ar") or "").strip(),
            "guaranteed_methods": _str_list(strat_raw.get("guaranteed_methods")),
            "medium_methods": _str_list(strat_raw.get("medium_methods")),
            "common_traps": _str_list(strat_raw.get("common_traps")),
        },
        "items": normalized_items,
    }


def _fuzzy_norm_token(tok: str) -> str:
    t = (tok or "").lower()
    t = t.replace("ä", "a").replace("ö", "o").replace("ü", "u").replace("ß", "ss")
    t = re.sub(r"[\W_]+", "", t, flags=re.UNICODE)
    return t


def _tokenize_for_fuzzy(text: str) -> List[str]:
    clean = re.sub(r"\.\.\.|…", " ", text or "")
    out = []
    for raw in clean.split():
        n = _fuzzy_norm_token(raw)
        if n:
            out.append(n)
    return out


def _quote_word_tokens(quote: str) -> Tuple[List[str], List[str]]:
    """Returns parallel lists of (raw_surface_words, normalized_tokens) for a quote."""
    raw_words: List[str] = []
    norm_tokens: List[str] = []
    for raw in (quote or "").split():
        n = _fuzzy_norm_token(raw)
        if n:
            cleaned_surface = raw.strip(".,;!?\"'„“‚‘()[]{}")
            raw_words.append(cleaned_surface or raw)
            norm_tokens.append(n)
    return raw_words, norm_tokens


def _find_token_span_in_quote(cand_tokens: List[str], quote_norm_tokens: List[str]) -> Optional[Tuple[int, int]]:
    k = len(cand_tokens)
    n = len(quote_norm_tokens)
    if k == 0 or n == 0 or k > n:
        return None
    for i in range(n - k + 1):
        ok = True
        for offset in range(k):
            ct = cand_tokens[offset]
            qt = quote_norm_tokens[i + offset]
            if ct != qt and difflib.SequenceMatcher(None, ct, qt).ratio() < 0.86:
                ok = False
                break
        if ok:
            return i, i + k
    return None


def _is_meaningful_trigger_tokens(cand_tokens: List[str], raw_cand: str) -> bool:
    if not cand_tokens or len(cand_tokens) > 4:
        return False
    if not re.search(r"[A-Za-zÄÖÜäöüß]", raw_cand or ""):
        return False
    if len(cand_tokens) == 1:
        tok = cand_tokens[0]
        if len(tok) <= 1:
            return False
        if tok in _TRIGGER_STOPWORDS:
            return False
        return True
    if all(tok in _TRIGGER_STOPWORDS for tok in cand_tokens):
        # Preserve genuine plural/agreement pronoun+verb cues like "Sie sind"
        if len(cand_tokens) == 2 and cand_tokens[0] == "sie" and cand_tokens[1] in {"sind", "haben", "werden", "waren"}:
            return True
        return False
    return True


def _extract_salient_tokens_from_chunk(
    chunk_text: str,
    quote_raw_words: List[str],
    quote_norm_tokens: List[str],
    limit: int = 2,
) -> List[str]:
    """Picks 1-2 decisive/content words from a longer German chunk that appear in quote."""
    scored: List[Tuple[int, int, str]] = []
    for raw in chunk_text.split():
        n = _fuzzy_norm_token(raw)
        if not n or len(n) <= 2 or n in _TRIGGER_STOPWORDS:
            continue
        if not re.search(r"[A-Za-zÄÖÜäöüß]", raw):
            continue
        span = _find_token_span_in_quote([n], quote_norm_tokens)
        if not span:
            continue
        idx = span[0]
        surface = quote_raw_words[idx]
        if n in _DECISIVE_TRIGGER_MARKERS:
            prio = 300 + len(n)
        elif surface[:1].isupper() and len(n) >= 4:
            prio = 200 + len(n)
        elif len(n) >= 5:
            prio = 100 + len(n)
        else:
            prio = len(n)
        scored.append((prio, idx, surface))
    scored.sort(key=lambda x: (-x[0], x[1]))
    picked: List[str] = []
    used = set()
    for _prio, idx, surface in scored:
        if idx in used:
            continue
        used.add(idx)
        picked.append(surface)
        if len(picked) >= limit:
            break
    return picked


def _extract_triggers_for_quote(
    quote: str,
    bridge_text: str,
    ar_texts: List[str],
    existing: Optional[List[str]] = None,
    max_count: int = 3,
    allow_fallback: bool = True,
) -> List[str]:
    """
    Matches explicit trigger phrases cleanly (filtering out stopwords/fillers) or,
    when legacy JSON lacks *_triggers keys (`existing is None`), extracts decisive
    triggers deterministically without filler stopwords.
    Explicit `existing=[]` (e.g. comprehension items) always emits ZERO triggers.
    """
    clean_quote = (quote or "").strip()
    if not clean_quote:
        return []

    if isinstance(existing, list):
        deduped: List[str] = []
        seen = set()
        for x in existing:
            s = " ".join(str(x or "").split()).strip(" \t\r\n.,;!?\"'„“")
            if not s:
                continue
            toks = _tokenize_for_fuzzy(s)
            if not _is_meaningful_trigger_tokens(toks, s):
                continue
            if s.lower() not in seen:
                seen.add(s.lower())
                deduped.append(s)
            if len(deduped) >= max_count:
                break
        return deduped

    if not allow_fallback:
        return []

    q_raw, q_norm = _quote_word_tokens(clean_quote)
    if not q_norm:
        return []

    candidates: List[str] = []
    # 1. Parenthesized German words/phrases inside Arabic explanations
    for txt in ar_texts:
        if not txt:
            continue
        for inside in re.findall(r"\(([^()]{1,100})\)", txt):
            for piece in re.split(r"[/,;|،]+|\bأو\b", inside):
                p = piece.strip(" \t\r\n.,;!?\"'„“:")
                if p:
                    candidates.append(p)

    # 2. Paraphrase bridge chunks split on '...' / '…'
    if bridge_text:
        for chunk in re.split(r"\.\.\.|…|➔|->", bridge_text):
            c = chunk.strip(" \t\r\n.,;!?\"'„“")
            if not c:
                continue
            c_toks = _tokenize_for_fuzzy(c)
            if 1 <= len(c_toks) <= 4:
                candidates.append(c)
            elif len(c_toks) > 4:
                candidates.extend(_extract_salient_tokens_from_chunk(c, q_raw, q_norm, limit=2))

    # 3. Unparenthesized German runs inside Arabic explanations
    for txt in ar_texts:
        if not txt:
            continue
        for m in re.finditer(r"[A-Za-zÄÖÜäöüß][A-Za-zÄÖÜäöüß0-9:-]*(?:\s+[A-Za-zÄÖÜäöüß0-9:-]+){0,3}", txt):
            cand = m.group(0).strip(" \t\r\n.,;!?\"'„“:")
            if cand:
                candidates.append(cand)

    accepted: List[str] = []
    covered_indices = set()
    seen_surface = set()

    for cand in candidates:
        c_toks = _tokenize_for_fuzzy(cand)
        if not _is_meaningful_trigger_tokens(c_toks, cand):
            continue
        span = _find_token_span_in_quote(c_toks, q_norm)
        if not span:
            continue
        s_idx, e_idx = span
        span_set = set(range(s_idx, e_idx))
        if span_set & covered_indices:
            continue
        surface = " ".join(q_raw[s_idx:e_idx]).strip()
        if not surface or surface.lower() in seen_surface:
            continue
        seen_surface.add(surface.lower())
        covered_indices.update(span_set)
        accepted.append(surface)
        if len(accepted) >= max_count:
            return accepted

    # 4. Salient content-word fallback for minimal/older JSON without bridge or parens
    if not accepted:
        fallback_picked = _extract_salient_tokens_from_chunk(clean_quote, q_raw, q_norm, limit=min(2, max_count))
        for tok_surf in fallback_picked:
            if tok_surf.lower() not in seen_surface:
                seen_surface.add(tok_surf.lower())
                accepted.append(tok_surf)
            if len(accepted) >= max_count:
                break

    return accepted


def extract_fallback_triggers_for_item(item: Dict[str, Any]) -> Dict[str, List[str]]:
    """Computes evidence/question/trap triggers for an item using explicit values or deterministic fallback."""
    bridge = item.get("paraphrase_bridge") if isinstance(item.get("paraphrase_bridge"), dict) else {}
    why_ar = str(item.get("why_correct_ar") or "")
    trap_ar = str(item.get("distractor_trap_ar") or "")
    trick_ar = str(item.get("reusable_trick_ar") or "")
    rel_ar = str(bridge.get("relation_ar") or "")
    tier = str(item.get("reliability_tier") or "").strip().lower()
    allow_fallback = tier != "comprehension"

    return {
        "evidence_triggers": _extract_triggers_for_quote(
            quote=str(item.get("evidence_quote") or ""),
            bridge_text=str(bridge.get("text_de") or ""),
            ar_texts=[why_ar, rel_ar, trick_ar],
            existing=item.get("evidence_triggers"),
            max_count=3,
            allow_fallback=allow_fallback,
        ),
        "question_triggers": _extract_triggers_for_quote(
            quote=str(item.get("question_key_quote") or ""),
            bridge_text=str(bridge.get("question_de") or ""),
            ar_texts=[why_ar, rel_ar, trick_ar],
            existing=item.get("question_triggers"),
            max_count=3,
            allow_fallback=allow_fallback,
        ),
        "trap_triggers": _extract_triggers_for_quote(
            quote=str(item.get("trap_quote") or ""),
            bridge_text="",
            ar_texts=[trap_ar, trick_ar],
            existing=item.get("trap_triggers"),
            max_count=2,
            allow_fallback=True,
        ),
    }


def populate_item_triggers(item: Dict[str, Any]) -> Dict[str, Any]:
    extracted = extract_fallback_triggers_for_item(item)
    item["evidence_triggers"] = extracted["evidence_triggers"]
    item["question_triggers"] = extracted["question_triggers"]
    item["trap_triggers"] = extracted["trap_triggers"]
    return item


def _merge_words_into_line_rects(matched_words: List[Dict[str, Any]]) -> List[Dict[str, float]]:
    """Groups matched words by visual line (|y1 - y2| < 0.015) into tight 0..1 bounding rects."""
    if not matched_words:
        return []

    by_y = sorted(matched_words, key=lambda w: (float(w["y"]), float(w["x"])))
    line_clusters: List[List[Dict[str, Any]]] = []
    for w in by_y:
        wy = float(w["y"])
        if not line_clusters:
            line_clusters.append([w])
            continue
        ref_y = float(line_clusters[-1][0]["y"])
        if abs(wy - ref_y) < 0.015:
            line_clusters[-1].append(w)
        else:
            line_clusters.append([w])

    rects: List[Dict[str, float]] = []
    for cluster in line_clusters:
        cluster.sort(key=lambda w: float(w["x"]))
        cur_box: Optional[List[float]] = None  # [x0, y0, x1, y1]
        for w in cluster:
            wx0 = max(0.0, min(1.0, float(w["x"])))
            wy0 = max(0.0, min(1.0, float(w["y"])))
            wx1 = max(wx0 + 0.002, min(1.0, wx0 + float(w["w"])))
            wy1 = max(wy0 + 0.002, min(1.0, wy0 + float(w["h"])))
            if cur_box is None:
                cur_box = [wx0, wy0, wx1, wy1]
            elif wx0 <= cur_box[2] + 0.075:
                cur_box[0] = min(cur_box[0], wx0)
                cur_box[1] = min(cur_box[1], wy0)
                cur_box[2] = max(cur_box[2], wx1)
                cur_box[3] = max(cur_box[3], wy1)
            else:
                rects.append(
                    {
                        "x": round(cur_box[0], 5),
                        "y": round(cur_box[1], 5),
                        "w": round(max(0.002, cur_box[2] - cur_box[0]), 5),
                        "h": round(max(0.002, cur_box[3] - cur_box[1]), 5),
                    }
                )
                cur_box = [wx0, wy0, wx1, wy1]
        if cur_box is not None:
            rects.append(
                {
                    "x": round(cur_box[0], 5),
                    "y": round(cur_box[1], 5),
                    "w": round(max(0.002, cur_box[2] - cur_box[0]), 5),
                    "h": round(max(0.002, cur_box[3] - cur_box[1]), 5),
                }
            )
    return rects


def _best_window_match_on_page(
    quote_tokens: List[str],
    page_words: List[Dict[str, Any]],
    min_score: float = 0.60,
) -> Tuple[float, List[Dict[str, Any]]]:
    if not quote_tokens or not page_words:
        return 0.0, []

    valid_pairs: List[Tuple[str, Dict[str, Any]]] = []
    for w in page_words:
        nt = _fuzzy_norm_token(str(w.get("text") or ""))
        if nt:
            valid_pairs.append((nt, w))
    if not valid_pairs:
        return 0.0, []

    p_norms = [p[0] for p in valid_pairs]
    n = len(p_norms)
    k = len(quote_tokens)
    q_str = " ".join(quote_tokens)

    if k == 1:
        q0 = quote_tokens[0]
        best_s = 0.0
        best_w = None
        min_single = max(0.72, min_score)
        for idx, tok in enumerate(p_norms):
            if tok == q0:
                return 1.0, [valid_pairs[idx][1]]
            s = difflib.SequenceMatcher(None, tok, q0).ratio()
            if s > best_s:
                best_s = s
                best_w = valid_pairs[idx][1]
        return (best_s, [best_w]) if (best_s >= min_single and best_w) else (0.0, [])

    q_set = set(quote_tokens)
    q_first = quote_tokens[0]
    best_score = 0.0
    best_span: Tuple[int, int] = (0, 0)

    win_min = max(1, k - 1)
    win_max = min(n, k + 2)

    for i in range(n):
        # Quick anchor relevance check across plausible end range to keep scanning tiny
        look_end = min(n, i + win_max)
        window_slice = p_norms[i:look_end]
        exact_hits = sum(1 for t in window_slice if t in q_set)
        if exact_hits == 0 and difflib.SequenceMatcher(None, p_norms[i], q_first).ratio() < 0.72:
            continue

        for length in range(win_min, win_max + 1):
            j = i + length
            if j > n:
                break
            win_tokens = p_norms[i:j]
            w_str = " ".join(win_tokens)
            if w_str == q_str:
                return 1.0, [valid_pairs[idx][1] for idx in range(i, j)]
            tok_ratio = difflib.SequenceMatcher(None, quote_tokens, win_tokens).ratio()
            char_ratio = difflib.SequenceMatcher(None, q_str, w_str).ratio()
            score = max(tok_ratio, char_ratio)
            # Small bonus when first and last tokens agree closely so tight spans beat padded spans
            if win_tokens[0] == quote_tokens[0]:
                score += 0.02
            if win_tokens[-1] == quote_tokens[-1]:
                score += 0.02
            score = min(0.999, score)
            if score > best_score:
                best_score = score
                best_span = (i, j)

    if best_score < min_score or best_span[1] <= best_span[0]:
        return 0.0, []
    return best_score, [valid_pairs[idx][1] for idx in range(best_span[0], best_span[1])]


def _match_quote_to_page_words(
    quote_text: str,
    preferred_page: int,
    page_words_map: Dict[int, List[Dict[str, Any]]],
    page_start: int,
    page_end: int,
    min_score: float = 0.60,
) -> Dict[str, Any]:
    clean_q = (quote_text or "").strip()
    if not clean_q:
        return {"matched": False, "page_num": preferred_page, "rects": [], "matched_words": [], "score": 0.0}

    q_tokens = _tokenize_for_fuzzy(clean_q)
    if not q_tokens:
        return {"matched": False, "page_num": preferred_page, "rects": [], "matched_words": [], "score": 0.0}

    pref = preferred_page if page_start <= preferred_page <= page_end else page_start
    ordered_pages = [pref] + [p for p in range(page_start, page_end + 1) if p != pref]

    best_overall_score = 0.0
    best_page = pref
    best_words: List[Dict[str, Any]] = []

    for pg in ordered_pages:
        p_words = page_words_map.get(pg) or []
        if not p_words:
            continue
        score, matched_words = _best_window_match_on_page(q_tokens, p_words, min_score=min_score)
        if score >= 0.88 and pg == pref:
            rects = _merge_words_into_line_rects(matched_words)
            if rects:
                return {
                    "matched": True,
                    "page_num": pg,
                    "rects": rects,
                    "matched_words": matched_words,
                    "score": round(score, 3),
                }
        if score > best_overall_score:
            best_overall_score = score
            best_page = pg
            best_words = matched_words

    if best_overall_score >= min_score and best_words:
        rects = _merge_words_into_line_rects(best_words)
        if rects:
            return {
                "matched": True,
                "page_num": best_page,
                "rects": rects,
                "matched_words": best_words,
                "score": round(best_overall_score, 3),
            }
    return {"matched": False, "page_num": pref, "rects": [], "matched_words": [], "score": 0.0}


def match_quote_to_page_rects(
    quote_text: str,
    preferred_page: int,
    page_words_map: Dict[int, List[Dict[str, Any]]],
    page_start: int,
    page_end: int,
) -> Dict[str, Any]:
    """
    Fuzzy-matches an external LLM quote onto normalized 0..1 page bounding boxes.
    Prefers `preferred_page`, falls back across `page_start..page_end`, and returns
    `matched: False` gracefully if no >=0.60 match exists (NEVER throws).
    """
    res = _match_quote_to_page_words(
        quote_text=quote_text,
        preferred_page=preferred_page,
        page_words_map=page_words_map,
        page_start=page_start,
        page_end=page_end,
        min_score=0.60,
    )
    return {
        "matched": res["matched"],
        "page_num": res["page_num"],
        "rects": res["rects"],
        "score": res["score"],
    }


def _match_trigger_phrase_rects(
    trigger_text: str,
    parent_match: Dict[str, Any],
    preferred_page: int,
    page_words_map: Dict[int, List[Dict[str, Any]]],
    page_start: int,
    page_end: int,
) -> Optional[Dict[str, Any]]:
    """Matches a decisive trigger word/phrase inside parent sentence span first, else page word boxes."""
    t_tokens = _tokenize_for_fuzzy(trigger_text)
    if not t_tokens:
        return None
    if parent_match.get("matched") and parent_match.get("matched_words"):
        score, matched_words = _best_window_match_on_page(
            t_tokens,
            parent_match["matched_words"],
            min_score=0.72,
        )
        if score >= 0.72 and matched_words:
            rects = _merge_words_into_line_rects(matched_words)
            if rects:
                return {"page_num": int(parent_match["page_num"]), "rects": rects}
        return None

    page_res = _match_quote_to_page_words(
        quote_text=trigger_text,
        preferred_page=preferred_page,
        page_words_map=page_words_map,
        page_start=page_start,
        page_end=page_end,
        min_score=0.75,
    )
    if page_res["matched"] and page_res["rects"]:
        return {"page_num": int(page_res["page_num"]), "rects": page_res["rects"]}
    return None


def _build_highlights_for_analysis(
    doc_id: int,
    page_start: int,
    page_end: int,
    parsed_analysis: Dict[str, Any],
    pdf_path: Path,
    official_answers: Optional[Dict[int, str]] = None,
) -> Tuple[List[Dict[str, Any]], int, int]:
    page_words_map: Dict[int, List[Dict[str, Any]]] = {}
    for pg in range(page_start, page_end + 1):
        loaded = _load_page_words_and_text(doc_id, pdf_path, pg, allow_auto_ocr=True)
        page_words_map[pg] = loaded["words"]

    highlights: List[Dict[str, Any]] = []
    matched_quotes_count = 0
    total_quotes_count = 0
    quote_specs = [
        ("question_key", "question_key_quote", "question_key_page", "question_triggers", "question_trigger"),
        ("evidence", "evidence_quote", "evidence_page", "evidence_triggers", "evidence_trigger"),
        ("trap", "trap_quote", "trap_page", "trap_triggers", "trap_trigger"),
    ]

    for item in parsed_analysis.get("items") or []:
        if not isinstance(item, dict):
            continue
        q_num = int(item["q_num"])
        if official_answers and q_num in official_answers:
            item["answer"] = official_answers[q_num]
        populate_item_triggers(item)

        for role, quote_field, page_field, trig_field, trig_role in quote_specs:
            q_txt = str(item.get(quote_field) or "").strip()
            if not q_txt:
                continue
            total_quotes_count += 1
            pref_pg = int(item.get(page_field) or page_start)
            match_res = _match_quote_to_page_words(
                quote_text=q_txt,
                preferred_page=pref_pg,
                page_words_map=page_words_map,
                page_start=page_start,
                page_end=page_end,
                min_score=0.60,
            )
            if match_res["matched"]:
                matched_quotes_count += 1
            highlights.append(
                {
                    "q_num": q_num,
                    "role": role,
                    "color": ROLE_COLOR_MAP[role],
                    "page_num": match_res["page_num"],
                    "quote": q_txt,
                    "matched": bool(match_res["matched"]),
                    "rects": match_res["rects"],
                }
            )
            for trig_txt in (item.get(trig_field) or []):
                trig_hit = _match_trigger_phrase_rects(
                    trigger_text=trig_txt,
                    parent_match=match_res,
                    preferred_page=int(match_res["page_num"] or pref_pg),
                    page_words_map=page_words_map,
                    page_start=page_start,
                    page_end=page_end,
                )
                if trig_hit:
                    highlights.append(
                        {
                            "q_num": q_num,
                            "role": trig_role,
                            "color": ROLE_COLOR_MAP[trig_role],
                            "page_num": trig_hit["page_num"],
                            "quote": trig_txt,
                            "matched": True,
                            "rects": trig_hit["rects"],
                        }
                    )

    return highlights, matched_quotes_count, total_quotes_count


def _save_and_build_lesen_response(
    doc_id: int,
    modelltest_num: int,
    teil_num: int,
    page_start: int,
    page_end: int,
    parsed_analysis: Dict[str, Any],
    provider: str,
    pdf_path: Path,
) -> Dict[str, Any]:
    official_answers, has_official_key = _resolve_official_answers_map(
        doc_id, modelltest_num if modelltest_num > 0 else None, teil_num
    )

    highlights, matched_quotes_count, total_quotes_count = _build_highlights_for_analysis(
        doc_id=doc_id,
        page_start=page_start,
        page_end=page_end,
        parsed_analysis=parsed_analysis,
        pdf_path=pdf_path,
        official_answers=official_answers,
    )

    now = _utc_now_iso()
    analysis_str = json.dumps(parsed_analysis, ensure_ascii=False)
    highlights_str = json.dumps(highlights, ensure_ascii=False)
    used_key_int = 1 if has_official_key else 0

    with get_db() as conn:
        _ensure_reader_tables(conn)
        conn.execute(
            """
            INSERT INTO reader_lesen_analyses (
                doc_id, modelltest_num, teil_num, page_start, page_end,
                used_answer_key, analysis_json, highlights_json, provider, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(doc_id, teil_num, page_start, page_end) DO UPDATE SET
                modelltest_num = excluded.modelltest_num,
                used_answer_key = excluded.used_answer_key,
                analysis_json = excluded.analysis_json,
                highlights_json = excluded.highlights_json,
                provider = excluded.provider,
                created_at = excluded.created_at
            """,
            (
                doc_id,
                int(modelltest_num or 0),
                int(teil_num),
                int(page_start),
                int(page_end),
                used_key_int,
                analysis_str,
                highlights_str,
                provider,
                now,
            ),
        )
        row = conn.execute(
            """
            SELECT id FROM reader_lesen_analyses
            WHERE doc_id = ? AND teil_num = ? AND page_start = ? AND page_end = ?
            """,
            (doc_id, int(teil_num), int(page_start), int(page_end)),
        ).fetchone()
        analysis_id = int(row["id"]) if row else 0

    return {
        "id": analysis_id,
        "doc_id": doc_id,
        "modelltest_num": int(modelltest_num or 0),
        "teil_num": int(teil_num),
        "page_start": int(page_start),
        "page_end": int(page_end),
        "cached": False,
        "provider": provider,
        "used_answer_key": bool(has_official_key),
        "analysis": parsed_analysis,
        "highlights": highlights,
        "matched_highlights_count": matched_quotes_count,
        "total_quotes_count": total_quotes_count,
        "created_at": now,
    }


def import_lesen_json(
    doc_id: int,
    teil_num: int,
    page_start: int,
    page_end: int,
    raw_json: str,
    modelltest_num: Optional[int] = None,
) -> Dict[str, Any]:
    """Zero-API importer validating external JSON, matching German quotes to PDF boxes, and saving."""
    meta = _validate_teil_and_range(doc_id, teil_num, page_start, page_end)
    parsed = parse_external_lesen_json(raw_json)
    return _save_and_build_lesen_response(
        doc_id=doc_id,
        modelltest_num=int(modelltest_num or 0),
        teil_num=teil_num,
        page_start=page_start,
        page_end=page_end,
        parsed_analysis=parsed,
        provider="external_json_bridge",
        pdf_path=meta["pdf_path"],
    )


def list_lesen_analyses(doc_id: int) -> List[Dict[str, Any]]:
    meta = _get_doc_meta(doc_id)
    if not meta:
        raise KeyError("المستند غير موجود.")
    with get_db() as conn:
        _ensure_reader_tables(conn)
        rows = conn.execute(
            """
            SELECT id, doc_id, modelltest_num, teil_num, page_start, page_end,
                   used_answer_key, analysis_json, highlights_json, provider, created_at
            FROM reader_lesen_analyses
            WHERE doc_id = ?
            ORDER BY page_start ASC, teil_num ASC, id DESC
            """,
            (doc_id,),
        ).fetchall()

    items: List[Dict[str, Any]] = []
    for r in rows:
        try:
            analysis_obj = json.loads(r["analysis_json"] or "{}")
        except Exception:
            analysis_obj = {}
        try:
            hl_list = json.loads(r["highlights_json"] or "[]")
            if not isinstance(hl_list, list):
                hl_list = []
        except Exception:
            hl_list = []
        matched_cnt = sum(1 for h in hl_list if isinstance(h, dict) and h.get("matched"))
        items.append(
            {
                "id": int(r["id"]),
                "doc_id": int(r["doc_id"]),
                "modelltest_num": int(r["modelltest_num"] or 0),
                "teil_num": int(r["teil_num"]),
                "page_start": int(r["page_start"]),
                "page_end": int(r["page_end"]),
                "cached": True,
                "used_answer_key": bool(r["used_answer_key"]),
                "provider": str(r["provider"] or "external_json_bridge"),
                "analysis": analysis_obj,
                "highlights": hl_list,
                "matched_highlights_count": matched_cnt,
                "total_quotes_count": len(hl_list),
                "created_at": str(r["created_at"] or ""),
            }
        )
    return items


def delete_lesen_analysis(analysis_id: int) -> bool:
    with get_db() as conn:
        _ensure_reader_tables(conn)
        conn.execute("DELETE FROM reader_lesen_card_notes WHERE analysis_id = ?", (int(analysis_id),))
        conn.execute("DELETE FROM reader_lesen_drawings WHERE analysis_id = ?", (int(analysis_id),))
        conn.execute("DELETE FROM reader_lesen_mistakes WHERE analysis_id = ?", (int(analysis_id),))
        cur = conn.execute("DELETE FROM reader_lesen_analyses WHERE id = ?", (int(analysis_id),))
        return cur.rowcount > 0


def refresh_lesen_analysis_triggers(analysis_id: int) -> Dict[str, Any]:
    """Re-extracts triggers (including fallback for older saved JSONs) and refreshes trigger highlight boxes."""
    with get_db() as conn:
        _ensure_reader_tables(conn)
        row = conn.execute(
            """
            SELECT id, doc_id, modelltest_num, teil_num, page_start, page_end,
                   used_answer_key, analysis_json, provider, created_at
            FROM reader_lesen_analyses
            WHERE id = ?
            """,
            (int(analysis_id),),
        ).fetchone()
    if not row:
        raise KeyError("تحليل الجزء غير موجود.")

    doc_id = int(row["doc_id"])
    modelltest_num = int(row["modelltest_num"] or 0)
    teil_num = int(row["teil_num"])
    page_start = int(row["page_start"])
    page_end = int(row["page_end"])
    meta = _validate_teil_and_range(doc_id, teil_num, page_start, page_end)

    try:
        analysis_obj = json.loads(row["analysis_json"] or "{}")
    except Exception as exc:
        raise ValueError("بيانات التحليل المحفوظة غير صالحة.") from exc
    if not isinstance(analysis_obj, dict) or not isinstance(analysis_obj.get("items"), list):
        raise ValueError("بيانات التحليل المحفوظة تفتقد قائمة الأسئلة.")

    highlights, matched_cnt, total_cnt = _build_highlights_for_analysis(
        doc_id=doc_id,
        page_start=page_start,
        page_end=page_end,
        parsed_analysis=analysis_obj,
        pdf_path=meta["pdf_path"],
    )
    analysis_str = json.dumps(analysis_obj, ensure_ascii=False)
    highlights_str = json.dumps(highlights, ensure_ascii=False)

    with get_db() as conn:
        _ensure_reader_tables(conn)
        conn.execute(
            """
            UPDATE reader_lesen_analyses
            SET analysis_json = ?, highlights_json = ?
            WHERE id = ?
            """,
            (analysis_str, highlights_str, int(analysis_id)),
        )

    return {
        "id": int(analysis_id),
        "doc_id": doc_id,
        "modelltest_num": modelltest_num,
        "teil_num": teil_num,
        "page_start": page_start,
        "page_end": page_end,
        "cached": True,
        "used_answer_key": bool(row["used_answer_key"]),
        "provider": str(row["provider"] or "external_json_bridge"),
        "analysis": analysis_obj,
        "highlights": highlights,
        "matched_highlights_count": matched_cnt,
        "total_quotes_count": total_cnt,
        "created_at": str(row["created_at"] or ""),
    }


def _validate_section_key(section_key: str) -> str:
    clean = (section_key or "").strip()
    if not _SECTION_KEY_RE.match(clean):
        raise ValueError("معرف قسم الرسم غير صالح (section_key).")
    return clean


def _row_to_lesen_drawing_dict(row: Any) -> Dict[str, Any]:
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
        "analysis_id": int(row["analysis_id"]),
        "section_key": str(row["section_key"]),
        "tool": str(row["tool"]),
        "color": str(row["color"]),
        "stroke_width": float(row["stroke_width"]),
        "opacity": float(row["opacity"]),
        "points": parsed_points,
        "created_at": str(row["created_at"]),
    }


def list_lesen_drawings(
    analysis_id: int,
    section_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Lists all vector drawings anchored to a Lesen analysis, optionally filtered by section_key."""
    with get_db() as conn:
        _ensure_reader_tables(conn)
        ana = conn.execute(
            "SELECT id, doc_id FROM reader_lesen_analyses WHERE id = ?",
            (int(analysis_id),),
        ).fetchone()
        if not ana:
            raise KeyError("تحليل الجزء غير موجود.")
        if section_key is not None and section_key.strip():
            clean_sec = _validate_section_key(section_key)
            rows = conn.execute(
                """
                SELECT id, doc_id, analysis_id, section_key, tool, color, stroke_width, opacity, points_json, created_at
                FROM reader_lesen_drawings
                WHERE analysis_id = ? AND section_key = ?
                ORDER BY id ASC
                """,
                (int(analysis_id), clean_sec),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, doc_id, analysis_id, section_key, tool, color, stroke_width, opacity, points_json, created_at
                FROM reader_lesen_drawings
                WHERE analysis_id = ?
                ORDER BY id ASC
                """,
                (int(analysis_id),),
            ).fetchall()
    items = [_row_to_lesen_drawing_dict(r) for r in rows]
    return {
        "analysis_id": int(analysis_id),
        "doc_id": int(ana["doc_id"]),
        "items": items,
        "total": len(items),
    }


def create_lesen_drawing(
    analysis_id: int,
    section_key: str,
    tool: str,
    color: str,
    stroke_width: float = 0.006,
    opacity: float = 1.0,
    points: Any = None,
) -> Dict[str, Any]:
    """Validates and inserts a vector drawing or highlight anchored to a Lesen card/section."""
    from app.services.reader_service import validate_drawing_payload

    clean_sec = _validate_section_key(section_key)
    clean_tool, clean_color, sw, op, _norm_points, points_json = validate_drawing_payload(
        tool=tool,
        color=color,
        stroke_width=stroke_width,
        opacity=opacity,
        points=points,
        max_stroke_width=0.12,
    )
    now = _utc_now_iso()

    with get_db() as conn:
        _ensure_reader_tables(conn)
        ana = conn.execute(
            "SELECT id, doc_id FROM reader_lesen_analyses WHERE id = ?",
            (int(analysis_id),),
        ).fetchone()
        if not ana:
            raise KeyError("تحليل الجزء غير موجود.")
        doc_id = int(ana["doc_id"])
        cur = conn.execute(
            """
            INSERT INTO reader_lesen_drawings (
                doc_id, analysis_id, section_key, tool, color, stroke_width, opacity, points_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (doc_id, int(analysis_id), clean_sec, clean_tool, clean_color, sw, op, points_json, now),
        )
        drawing_id = int(cur.lastrowid)
        row = conn.execute(
            """
            SELECT id, doc_id, analysis_id, section_key, tool, color, stroke_width, opacity, points_json, created_at
            FROM reader_lesen_drawings
            WHERE id = ?
            """,
            (drawing_id,),
        ).fetchone()
    return _row_to_lesen_drawing_dict(row)


def delete_lesen_drawing(drawing_id: int) -> bool:
    with get_db() as conn:
        _ensure_reader_tables(conn)
        cur = conn.execute("DELETE FROM reader_lesen_drawings WHERE id = ?", (int(drawing_id),))
        return cur.rowcount > 0


def clear_lesen_drawings(
    analysis_id: int,
    section_key: Optional[str] = None,
) -> int:
    with get_db() as conn:
        _ensure_reader_tables(conn)
        ana = conn.execute(
            "SELECT id FROM reader_lesen_analyses WHERE id = ?",
            (int(analysis_id),),
        ).fetchone()
        if not ana:
            raise KeyError("تحليل الجزء غير موجود.")
        if section_key is not None and section_key.strip():
            clean_sec = _validate_section_key(section_key)
            cur = conn.execute(
                "DELETE FROM reader_lesen_drawings WHERE analysis_id = ? AND section_key = ?",
                (int(analysis_id), clean_sec),
            )
        else:
            cur = conn.execute(
                "DELETE FROM reader_lesen_drawings WHERE analysis_id = ?",
                (int(analysis_id),),
            )
        return int(cur.rowcount)


def list_lesen_mistakes(doc_id: int) -> List[Dict[str, Any]]:
    """Lists all bookmarked mistake questions across a document."""
    meta = _get_doc_meta(doc_id)
    if not meta:
        raise KeyError("المستند غير موجود.")
    with get_db() as conn:
        _ensure_reader_tables(conn)
        rows = conn.execute(
            """
            SELECT
                m.id, m.doc_id, m.analysis_id, m.q_num, m.created_at,
                COALESCE(a.modelltest_num, 0) AS modelltest_num,
                COALESCE(a.teil_num, 0) AS teil_num,
                COALESCE(a.page_start, 1) AS page_start,
                COALESCE(a.page_end, 1) AS page_end
            FROM reader_lesen_mistakes m
            LEFT JOIN reader_lesen_analyses a ON a.id = m.analysis_id
            WHERE m.doc_id = ?
            ORDER BY m.id ASC
            """,
            (doc_id,),
        ).fetchall()
    return [
        {
            "id": int(r["id"]),
            "doc_id": int(r["doc_id"]),
            "analysis_id": int(r["analysis_id"]),
            "q_num": int(r["q_num"]),
            "modelltest_num": int(r["modelltest_num"] or 0),
            "teil_num": int(r["teil_num"] or 0),
            "page_start": int(r["page_start"] or 1),
            "page_end": int(r["page_end"] or 1),
            "created_at": str(r["created_at"] or ""),
        }
        for r in rows
    ]


def toggle_lesen_mistake(doc_id: int, analysis_id: int, q_num: int) -> Dict[str, Any]:
    """Toggles a question mistake bookmark in SQLite for quick mistake review."""
    meta = _get_doc_meta(doc_id)
    if not meta:
        raise KeyError("المستند غير موجود.")
    if int(q_num or 0) < 1:
        raise ValueError("رقم السؤال غير صالح.")

    now = _utc_now_iso()
    with get_db() as conn:
        _ensure_reader_tables(conn)
        ana = conn.execute(
            "SELECT id FROM reader_lesen_analyses WHERE id = ? AND doc_id = ?",
            (int(analysis_id), doc_id),
        ).fetchone()
        if not ana:
            raise KeyError("تحليل الجزء غير موجود.")

        existing = conn.execute(
            """
            SELECT id FROM reader_lesen_mistakes
            WHERE doc_id = ? AND analysis_id = ? AND q_num = ?
            """,
            (doc_id, int(analysis_id), int(q_num)),
        ).fetchone()
        if existing:
            conn.execute("DELETE FROM reader_lesen_mistakes WHERE id = ?", (int(existing["id"]),))
            marked = False
        else:
            conn.execute(
                """
                INSERT INTO reader_lesen_mistakes (doc_id, analysis_id, q_num, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (doc_id, int(analysis_id), int(q_num), now),
            )
            marked = True

        total = conn.execute(
            "SELECT COUNT(*) FROM reader_lesen_mistakes WHERE doc_id = ?",
            (doc_id,),
        ).fetchone()[0]
    return {
        "doc_id": doc_id,
        "analysis_id": int(analysis_id),
        "q_num": int(q_num),
        "marked": marked,
        "total_mistakes": int(total),
    }


# ============================================================================
# 5. Secondary Optional Groq Fallback Analyzer (ZERO Gemini!)
# ============================================================================


async def _call_groq_lesen_analysis(prompt_text: str) -> Optional[str]:
    api_key = _resolve_groq_api_key()
    if not api_key:
        return None
    async with httpx.AsyncClient(timeout=httpx.Timeout(45.0, connect=5.0)) as client:
        for model in GROQ_LESEN_MODELS:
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
                            {
                                "role": "system",
                                "content": "You are an elite Goethe-Institut B2 Lesen Exam Coach. Respond ONLY with valid JSON matching schema lesen_bridge_v1.",
                            },
                            {"role": "user", "content": prompt_text},
                        ],
                        "temperature": 0.15,
                        "response_format": {"type": "json_object"},
                    },
                )
                if resp.status_code != 200:
                    continue
                body = resp.json()
                raw_content = (
                    body.get("choices", [{}])[0]
                    .get("message", {})
                    .get("content", "")
                )
                cleaned = _strip_json_response(raw_content)
                if cleaned.strip():
                    return cleaned
            except Exception as exc:
                logger.debug("Groq Lesen fallback model %s failed: %s", model, exc)
                continue
    return None


async def analyze_lesen_with_groq(
    doc_id: int,
    teil_num: int,
    page_start: int,
    page_end: int,
    modelltest_num: Optional[int] = None,
    manual_answers: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Optional Groq-only quick fallback analyzer (ZERO Gemini!)."""
    prompt_info = await asyncio.to_thread(
        build_lesen_prompt,
        doc_id,
        teil_num,
        page_start,
        page_end,
        modelltest_num,
        manual_answers,
    )
    if prompt_info["pages_with_text"] == 0:
        raise ValueError(
            "لا يوجد نص مقروء في هذه الصفحات لتشغيل التحليل السريع. استخدم زر نسخ البرومبت والصقه مع صور الصفحات في Gemini."
        )

    raw_json = await _call_groq_lesen_analysis(prompt_info["prompt_text"])
    if not raw_json:
        raise RuntimeError(
            "تعذر التحليل التلقائي عبر Groq حالياً. استخدم وضع JSON Bridge المجاني عبر نسخ البرومبت."
        )

    meta = _validate_teil_and_range(doc_id, teil_num, page_start, page_end)
    parsed = parse_external_lesen_json(raw_json)
    return await asyncio.to_thread(
        _save_and_build_lesen_response,
        doc_id,
        int(modelltest_num or 0),
        teil_num,
        page_start,
        page_end,
        parsed,
        "groq",
        meta["pdf_path"],
    )


# ============================================================================
# 6. Grounded Per-Question AI Q&A (Groq llama-3.3-70b-versatile, ZERO Gemini)
#    & Persistent Pinned Card Notes CRUD
# ============================================================================


def _load_lesen_pages_verbatim_text(
    doc_id: int,
    page_start: int,
    page_end: int,
) -> str:
    """Loads verbatim German page text across page_start..page_end via PyMuPDF or cached OCR."""
    from app.services.reader_service import get_reader_files_dir

    meta = _get_doc_meta(doc_id)
    pdf_path: Optional[Path] = None
    if meta and meta.get("stored_filename"):
        cand = get_reader_files_dir() / str(meta["stored_filename"])
        if cand.is_file():
            pdf_path = cand

    page_sections: List[str] = []
    for pg in range(int(page_start), int(page_end) + 1):
        plain = ""
        if pdf_path is not None:
            try:
                loaded = _load_page_words_and_text(doc_id, pdf_path, pg, allow_auto_ocr=True)
                plain = str(loaded.get("plain_text") or "").strip()
            except Exception as exc:
                logger.debug("Page text load fallback doc=%s page=%s: %s", doc_id, pg, exc)
                plain = ""
        if not plain:
            cached = _load_cached_ocr_row(doc_id, pg)
            if cached:
                paras = cached.get("cleaned_paragraphs") or cached.get("paragraphs") or []
                plain = "\n\n".join(
                    str(p.get("text") or "").strip()
                    for p in paras
                    if isinstance(p, dict) and str(p.get("text") or "").strip()
                )
                if not plain and cached.get("words"):
                    plain = " ".join(
                        str(w.get("text") or "").strip()
                        for w in cached["words"]
                        if str(w.get("text") or "").strip()
                    )
        if plain:
            page_sections.append(f"=== Seite {pg} ===\n{plain}")

    combined = "\n\n".join(page_sections).strip()
    if len(combined) > MAX_LESEN_QA_PAGE_TEXT_CHARS:
        combined = combined[:MAX_LESEN_QA_PAGE_TEXT_CHARS].rstrip() + "\n[... تم اختصار بقية النص لطول الصفحة ...]"
    return combined


def _prepare_grounded_qa_context(
    analysis_id: int,
    q_num: int,
) -> Dict[str, Any]:
    with get_db() as conn:
        _ensure_reader_tables(conn)
        row = conn.execute(
            """
            SELECT id, doc_id, modelltest_num, teil_num, page_start, page_end, analysis_json
            FROM reader_lesen_analyses
            WHERE id = ?
            """,
            (int(analysis_id),),
        ).fetchone()
    if not row:
        raise KeyError("تحليل الجزء غير موجود.")

    try:
        analysis_obj = json.loads(row["analysis_json"] or "{}")
    except Exception as exc:
        raise ValueError("بيانات التحليل المحفوظة غير صالحة.") from exc

    items = analysis_obj.get("items") if isinstance(analysis_obj, dict) else None
    target_item: Optional[Dict[str, Any]] = None
    if isinstance(items, list):
        for it in items:
            if isinstance(it, dict) and int(it.get("q_num") or 0) == int(q_num):
                target_item = it
                break
    if not target_item:
        raise KeyError(f"السؤال رقم {q_num} غير موجود في هذا التحليل.")

    doc_id = int(row["doc_id"])
    page_start = int(row["page_start"])
    page_end = int(row["page_end"])
    teil_num = int(row["teil_num"])
    modelltest_num = int(row["modelltest_num"] or 0)

    pages_text = _load_lesen_pages_verbatim_text(doc_id, page_start, page_end)

    answer_val = str(target_item.get("answer") or "").strip()
    tier_val = str(target_item.get("reliability_tier") or "comprehension").strip()
    qk_quote = str(target_item.get("question_key_quote") or "").strip()
    ev_quote = str(target_item.get("evidence_quote") or "").strip()
    trap_quote = str(target_item.get("trap_quote") or "").strip()
    why_ar = str(target_item.get("why_correct_ar") or "").strip()
    trap_ar = str(target_item.get("distractor_trap_ar") or "").strip()
    trick_ar = str(target_item.get("reusable_trick_ar") or "").strip()

    card_lines = [
        f"- Question: س{int(q_num)}",
        f"- Locked Official Answer: س{int(q_num)} -> {answer_val}",
        f"- Reliability Tier: {tier_val}",
    ]
    if qk_quote:
        card_lines.append(f"- Question/Option Quote: {qk_quote}")
    if ev_quote:
        card_lines.append(f"- Evidence Quote from Text: {ev_quote}")
    if trap_quote:
        card_lines.append(f"- Trap Quote: {trap_quote}")
    if why_ar:
        card_lines.append(f"- Saved Explanation (AR): {why_ar}")
    if trap_ar:
        card_lines.append(f"- Saved Distractor Trap Note (AR): {trap_ar}")
    if trick_ar:
        card_lines.append(f"- Saved Rule/Trick (AR): {trick_ar}")

    return {
        "analysis_id": int(analysis_id),
        "doc_id": doc_id,
        "modelltest_num": modelltest_num,
        "teil_num": teil_num,
        "page_start": page_start,
        "page_end": page_end,
        "q_num": int(q_num),
        "answer": answer_val,
        "card_context": "\n".join(card_lines),
        "pages_text": pages_text,
    }


def _sanitize_qa_history(history: Optional[List[Dict[str, Any]]]) -> List[Dict[str, str]]:
    if not isinstance(history, list) or not history:
        return []
    cleaned: List[Dict[str, str]] = []
    for entry in history:
        if not isinstance(entry, dict):
            continue
        role = str(entry.get("role") or "").strip().lower()
        if role not in ("user", "assistant"):
            continue
        content = " ".join(str(entry.get("content") or "").split()).strip()
        if not content:
            continue
        cleaned.append({"role": role, "content": content[:1200]})
    return cleaned[-MAX_LESEN_QA_HISTORY:]


def _extract_groq_error_message(resp: httpx.Response) -> str:
    try:
        err_obj = resp.json().get("error")
        if isinstance(err_obj, dict):
            return str(err_obj.get("message") or err_obj.get("code") or "").strip()
    except Exception:
        pass
    return ""


async def ask_lesen_question(
    analysis_id: int,
    q_num: int,
    question: str,
    history: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Strictly grounded per-question B2 Lesen AI Tutor using Groq active models (ZERO Gemini)."""
    clean_question = " ".join((question or "").split()).strip()
    if not clean_question:
        raise ValueError("يرجى كتابة سؤالك أولاً.")
    if int(q_num or 0) < 1:
        raise ValueError("رقم السؤال غير صالح.")

    ctx = await asyncio.to_thread(_prepare_grounded_qa_context, int(analysis_id), int(q_num))
    api_key = _resolve_groq_api_key()
    if not api_key:
        raise LesenCoachServiceError(
            "مفتاح GROQ_API_KEY غير مضبوط في .env. يمكنك استخدام زر «📋 لـ Gemini» لنسخ السؤال مع سياق الصفحة مجاناً.",
            status_code=503,
        )

    mt_prefix = f"Modelltest {ctx['modelltest_num']}, " if ctx["modelltest_num"] > 0 else ""
    system_prompt = (
        "You are an accurate Goethe-Institut B2 German Exam Coach.\n"
        "STRICT ANTI-HALLUCINATION RULES:\n"
        f"1. Answer STRICTLY within the context of the provided German exam pages and the locked official answer (س{ctx['q_num']} -> {ctx['answer']}). "
        "NEVER contradict the official answer and NEVER invent German quotes not present in the provided text.\n"
        "2. Explain in clear, direct Egyptian Arabic (العامية المصرية) with exact German words/phrases.\n"
        "3. When the user asks why a word/option was rejected or how a grammar connector works (e.g. dafür vs darauf, deswegen vs doch, pronoun reference):\n"
        "   - First, state in 1–2 lines why it fails or works in this exact sentence.\n"
        "   - Second, give 1–2 ultra-clear contrasting German examples (with brief Arabic meaning) showing what DOES go with it vs what DOESN'T.\n"
        "4. Be concise and sharp (3 to 6 short lines max) — zero filler, zero intros like 'سؤال ممتاز', and zero fake exam tricks. "
        "If something depends purely on meaning/context rather than a mechanical rule, say so honestly.\n\n"
        f"LOCKED QUESTION CONTEXT ({mt_prefix}Teil {ctx['teil_num']}, Pages {ctx['page_start']}–{ctx['page_end']}):\n"
        f"{ctx['card_context']}\n\n"
        "VERBATIM GERMAN EXAM PAGES:\n"
        f"{ctx['pages_text'] or '[لم يتم استخراج نص الصفحات؛ التزم فقط بالاقتباسات المثبتة أعلاه ولا تخترع اقتباسات جديدة]'}"
    )

    messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]
    messages.extend(_sanitize_qa_history(history))
    messages.append({"role": "user", "content": clean_question[:1500]})

    last_status = 503
    last_reason = "تعذر إتمام الرد من Groq حالياً."
    saw_rate_limit = False

    async with httpx.AsyncClient(timeout=httpx.Timeout(45.0, connect=8.0)) as client:
        for model in GROQ_LESEN_MODELS:
            try:
                resp = await client.post(
                    GROQ_CHAT_URL,
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": model,
                        "messages": messages,
                        "temperature": 0.2,
                        "max_tokens": 900,
                    },
                )
            except httpx.TimeoutException as exc:
                logger.warning("Groq Lesen Q&A timed out for model=%s: %s", model, exc)
                last_status = 504
                last_reason = "انتهت مهلة الاتصال بـ Groq. حاول مرة أخرى بعد لحظات أو استخدم زر «📋 لـ Gemini»."
                continue
            except httpx.HTTPError as exc:
                logger.warning("Groq Lesen Q&A network error for model=%s: %s", model, exc)
                last_status = 503
                last_reason = "تعذر الاتصال بخدمة Groq حالياً. تأكد من الإنترنت أو استخدم زر «📋 لـ Gemini»."
                continue

            if resp.status_code in (401, 403):
                logger.warning("Groq Lesen Q&A auth rejected HTTP %s", resp.status_code)
                raise LesenCoachServiceError(
                    f"مفتاح GROQ_API_KEY غير صالح أو مرفوض (HTTP {resp.status_code}). راجع المفتاح أو استخدم «📋 لـ Gemini».",
                    status_code=502,
                )

            if resp.status_code == 429:
                saw_rate_limit = True
                last_status = 429
                last_reason = "تم الوصول للحد المؤقت لطلبات Groq (HTTP 429). انتظر ثوانٍ وحاول مجدداً أو استخدم «📋 لـ Gemini»."
                logger.warning("Groq Lesen Q&A rate-limited on model=%s (429)", model)
                continue

            if resp.status_code != 200:
                err_msg = _extract_groq_error_message(resp)
                logger.warning("Groq Lesen Q&A model=%s returned HTTP %s: %s", model, resp.status_code, err_msg)
                last_status = 502 if resp.status_code in (400, 404) else 503
                if resp.status_code == 404:
                    last_reason = f"موديل Groq ({model}) غير متاح حالياً (HTTP 404). يمكنك استخدام «📋 لـ Gemini»."
                else:
                    last_reason = f"تعذر إتمام الرد من Groq حالياً (HTTP {resp.status_code}). حاول مرة أخرى أو استخدم «📋 لـ Gemini»."
                continue

            try:
                body = resp.json()
                raw_content = (
                    body.get("choices", [{}])[0]
                    .get("message", {})
                    .get("content", "")
                )
            except Exception as exc:
                logger.warning("Groq Lesen Q&A invalid JSON on model=%s: %s", model, exc)
                last_status = 502
                last_reason = "رد Groq غير مكتمل. حاول مرة أخرى أو استخدم زر «📋 لـ Gemini»."
                continue

            answer_ar = re.sub(r"<think>.*?</think>", "", str(raw_content or ""), flags=re.S | re.I).strip()
            if not answer_ar:
                logger.warning("Groq Lesen Q&A empty content on model=%s", model)
                last_status = 502
                last_reason = "لم يرجع Groq إجابة واضحة. جرّب صياغة أقصر أو استخدم زر «📋 لـ Gemini»."
                continue

            return {
                "answer_ar": answer_ar,
                "provider": "groq",
                "model": model,
                "q_num": int(q_num),
            }

    if saw_rate_limit:
        raise LesenCoachServiceError(
            "تم الوصول للحد المؤقت لطلبات Groq (HTTP 429). انتظر ثوانٍ وحاول مجدداً أو استخدم «📋 لـ Gemini».",
            status_code=429,
        )
    raise LesenCoachServiceError(last_reason, status_code=last_status)


def _row_to_card_note_dict(row: Any) -> Dict[str, Any]:
    return {
        "id": int(row["id"]),
        "doc_id": int(row["doc_id"]),
        "analysis_id": int(row["analysis_id"]),
        "q_num": int(row["q_num"]),
        "question_text": str(row["question_text"] or ""),
        "answer_text": str(row["answer_text"] or ""),
        "created_at": str(row["created_at"] or ""),
        "updated_at": str(row["updated_at"] or ""),
    }


def list_lesen_card_notes(analysis_id: int) -> Dict[str, Any]:
    """Lists all pinned card notes for a Lesen analysis ordered by id ASC."""
    with get_db() as conn:
        _ensure_reader_tables(conn)
        ana = conn.execute(
            "SELECT id, doc_id FROM reader_lesen_analyses WHERE id = ?",
            (int(analysis_id),),
        ).fetchone()
        if not ana:
            raise KeyError("تحليل الجزء غير موجود.")
        rows = conn.execute(
            """
            SELECT id, doc_id, analysis_id, q_num, question_text, answer_text, created_at, updated_at
            FROM reader_lesen_card_notes
            WHERE analysis_id = ?
            ORDER BY id ASC
            """,
            (int(analysis_id),),
        ).fetchall()
    items = [_row_to_card_note_dict(r) for r in rows]
    return {
        "analysis_id": int(analysis_id),
        "doc_id": int(ana["doc_id"]),
        "items": items,
        "total": len(items),
    }


def create_lesen_card_note(
    analysis_id: int,
    q_num: int,
    answer_text: str,
    question_text: str = "",
) -> Dict[str, Any]:
    """Saves a pinned explanation or editable note inside a specific Lesen question card."""
    if int(q_num or 0) < 1:
        raise ValueError("رقم السؤال غير صالح.")
    clean_answer = (answer_text or "").strip()
    if not clean_answer:
        raise ValueError("محتوى الملحوظة فارغ.")
    clean_question = " ".join((question_text or "").split()).strip()[:1500]
    clean_answer = clean_answer[:4000]
    now = _utc_now_iso()

    with get_db() as conn:
        _ensure_reader_tables(conn)
        ana = conn.execute(
            "SELECT id, doc_id FROM reader_lesen_analyses WHERE id = ?",
            (int(analysis_id),),
        ).fetchone()
        if not ana:
            raise KeyError("تحليل الجزء غير موجود.")
        doc_id = int(ana["doc_id"])
        cur = conn.execute(
            """
            INSERT INTO reader_lesen_card_notes (
                doc_id, analysis_id, q_num, question_text, answer_text, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (doc_id, int(analysis_id), int(q_num), clean_question, clean_answer, now, now),
        )
        note_id = int(cur.lastrowid)
        row = conn.execute(
            """
            SELECT id, doc_id, analysis_id, q_num, question_text, answer_text, created_at, updated_at
            FROM reader_lesen_card_notes
            WHERE id = ?
            """,
            (note_id,),
        ).fetchone()
    return _row_to_card_note_dict(row)


def update_lesen_card_note(note_id: int, answer_text: str) -> Dict[str, Any]:
    """Updates answer_text for an existing pinned Lesen card note."""
    clean_answer = (answer_text or "").strip()
    if not clean_answer:
        raise ValueError("محتوى الملحوظة فارغ.")
    clean_answer = clean_answer[:4000]
    now = _utc_now_iso()

    with get_db() as conn:
        _ensure_reader_tables(conn)
        existing = conn.execute(
            "SELECT id FROM reader_lesen_card_notes WHERE id = ?",
            (int(note_id),),
        ).fetchone()
        if not existing:
            raise KeyError("الملحوظة غير موجودة.")
        conn.execute(
            """
            UPDATE reader_lesen_card_notes
            SET answer_text = ?, updated_at = ?
            WHERE id = ?
            """,
            (clean_answer, now, int(note_id)),
        )
        row = conn.execute(
            """
            SELECT id, doc_id, analysis_id, q_num, question_text, answer_text, created_at, updated_at
            FROM reader_lesen_card_notes
            WHERE id = ?
            """,
            (int(note_id),),
        ).fetchone()
    return _row_to_card_note_dict(row)


def delete_lesen_card_note(note_id: int) -> bool:
    """Deletes a pinned Lesen card note cleanly."""
    with get_db() as conn:
        _ensure_reader_tables(conn)
        cur = conn.execute("DELETE FROM reader_lesen_card_notes WHERE id = ?", (int(note_id),))
        return cur.rowcount > 0
