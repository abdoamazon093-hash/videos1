import io
import json
import logging
import asyncio
import re
import threading
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Optional
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from fastapi.responses import Response
import docx
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from app.config import UPLOADS_DIR
from app.db import get_db
from app.services.extractor import extract_vocabulary_from_file
from app.services.gemini_enricher import enrich_vocabulary_batch
from app.services.case_classifier import classify_case, split_synonyms_and_case
from app.services.doc_enricher import schedule_document_enrichment
from app.services.glossar_importer import extract_glossar_from_pdf_bytes
from app.services.glossar_enricher import backfill_glossar_entries_offline

router = APIRouter(prefix="/api/upload", tags=["upload"])
logger = logging.getLogger(__name__)

_UPLOAD_JOBS_LOCK = threading.Lock()
_UPLOAD_JOBS: Dict[str, Dict[str, Any]] = {}


def _set_upload_job_state(job_id: str, **updates: Any) -> None:
    with _UPLOAD_JOBS_LOCK:
        job = _UPLOAD_JOBS.get(job_id)
        if job is not None:
            job.update(updates)


def _coerce_sqlite_text(val: Any, default: str = "") -> str:
    """Guarantee a SQLite-bindable str primitive (never dict/list/None)."""
    if val is None:
        return default
    if isinstance(val, str):
        return val
    if isinstance(val, dict):
        for k in ("arabic", "text", "word", "meaning", "ar", "de"):
            cand = val.get(k)
            if isinstance(cand, str) and cand.strip():
                logger.warning("Coerced unexpected dict value via key %s into SQLite TEXT", k)
                return cand.strip()
        logger.warning("Dropped unexpected dict value in SQLite TEXT parameter")
        return default
    if isinstance(val, (list, tuple, set)):
        parts = [str(x).strip() for x in val if isinstance(x, (str, int, float)) and str(x).strip()]
        logger.warning("Coerced unexpected %s value into SQLite TEXT", type(val).__name__)
        return ", ".join(parts) if parts else default
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    return str(val)


def _coerce_sqlite_int(val: Any, default: int = 0) -> int:
    if isinstance(val, bool):
        return 1 if val else 0
    if isinstance(val, int):
        return val
    try:
        return int(val)
    except Exception:
        return default


def _coerce_sqlite_json(val: Any, default_empty: str = "") -> str:
    """Serialize metadata dicts/lists cleanly to JSON text without double-encoding."""
    if val is None:
        return default_empty
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return default_empty
        try:
            parsed = json.loads(s)
            if not parsed and isinstance(parsed, (dict, list)):
                return default_empty
            return s
        except Exception:
            return json.dumps(s, ensure_ascii=False) if default_empty == "[]" else s
    if isinstance(val, (dict, list)):
        if not val:
            return default_empty
        return json.dumps(val, ensure_ascii=False, default=str)
    if isinstance(val, (tuple, set)):
        seq = list(val)
        return json.dumps(seq, ensure_ascii=False, default=str) if seq else default_empty
    return default_empty


def _coerce_synonym_list_input(raw_list: Any) -> list[str]:
    if not isinstance(raw_list, list):
        return []
    out: list[str] = []
    for item in raw_list:
        if isinstance(item, str) and item.strip():
            out.append(item.strip())
        elif isinstance(item, dict):
            tok = item.get("word") or item.get("synonym")
            if isinstance(tok, str) and tok.strip():
                out.append(tok.strip())
    return out


def _assert_sqlite_primitives(params: tuple[Any, ...], context_label: str) -> tuple[Any, ...]:
    """Ensure every bound SQLite parameter is a SQLite primitive before execution."""
    for idx, val in enumerate(params, start=1):
        if not isinstance(val, (type(None), int, float, str, bytes)):
            raise TypeError(
                f"Invalid SQLite parameter {idx} in {context_label}: unsupported type {type(val).__name__}"
            )
    return params


def _prepare_glossar_word_record(it: Dict[str, Any]) -> tuple[tuple[Any, ...], list[tuple[str, str, str, int]]]:
    is_v = bool(it.get("is_verb", False))
    raw_syn_str = _coerce_sqlite_text(it.get("synonym", ""))
    raw_syn_list = _coerce_synonym_list_input(it.get("synonym_list") or [])
    raw_word = _coerce_sqlite_text(it.get("word", ""))
    explicit_case = _coerce_sqlite_text(it.get("grammatical_case", ""))

    clean_syn, clean_syn_list, c_case = split_synonyms_and_case(
        raw_synonym=raw_syn_str,
        raw_syn_list=raw_syn_list,
        word=raw_word,
        is_verb=is_v,
        explicit_case=explicit_case,
    )

    usage_meta = it.get("usage_meta")
    prep_meta = it.get("preposition_meta")
    syn_meta = it.get("synonym_meta")
    extra_ar = it.get("extra_meanings_ar")
    if isinstance(extra_ar, str):
        extra_ar = [x.strip() for x in re.split(r"[,،/;\n]+", extra_ar) if x.strip()]
    elif not isinstance(extra_ar, list):
        extra_ar = []
    else:
        extra_ar = [
            _coerce_sqlite_text(x).strip()
            for x in extra_ar
            if _coerce_sqlite_text(x).strip()
        ]
    rich_card = it.get("rich_card")

    word_params_without_doc = (
        _coerce_sqlite_int(it.get("page_number") or it.get("page"), 1),
        raw_word,
        _coerce_sqlite_text(it.get("spoken_word", "")),
        _coerce_sqlite_text(it.get("youglish_query", "")),
        _coerce_sqlite_text(it.get("arabic", "")),
        _coerce_sqlite_text(clean_syn),
        _coerce_sqlite_json(clean_syn_list, "[]"),
        _coerce_sqlite_json(syn_meta, ""),
        1 if is_v else 0,
        _coerce_sqlite_text(it.get("perfekt", "")),
        _coerce_sqlite_text(it.get("praeteritum", "")),
        _coerce_sqlite_text(c_case, "none") or "none",
        _coerce_sqlite_json(usage_meta, ""),
        _coerce_sqlite_json(prep_meta, ""),
        _coerce_sqlite_text(it.get("exam_unit", "")),
        _coerce_sqlite_text(it.get("skill", "")),
        _coerce_sqlite_text(it.get("teil", "")),
        _coerce_sqlite_text(it.get("book_page", "")),
        _coerce_sqlite_json(extra_ar, "[]"),
        _coerce_sqlite_text(it.get("grammar_note", "")),
        _coerce_sqlite_json(rich_card, ""),
    )

    example_rows: list[tuple[str, str, str, int]] = []
    for idx, ex in enumerate(it.get("examples") or []):
        if not isinstance(ex, dict):
            continue
        de_s = _coerce_sqlite_text(ex.get("de") or ex.get("sentence_de") or ex.get("de_sentence") or "").strip()
        ar_s = _coerce_sqlite_text(ex.get("ar") or ex.get("sentence_ar") or ex.get("ar_sentence") or "").strip()
        tag_s = _coerce_sqlite_text(ex.get("tag") or ex.get("level") or "B2", "B2").strip() or "B2"
        if de_s and ar_s:
            example_rows.append((tag_s, de_s, ar_s, idx))

    return word_params_without_doc, example_rows


def _persist_glossar_import(
    file_bytes: bytes,
    filename: str,
    doc_title: str,
    glossar_res: Dict[str, Any],
    progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    entries = glossar_res.get("entries") or []
    if not entries:
        raise HTTPException(status_code=400, detail="No vocabulary words could be extracted from the Glossar PDF.")

    if progress_cb is not None:
        try:
            progress_cb({
                "phase": "backfill",
                "current_page": glossar_res.get("total_pages", 0),
                "total_pages": glossar_res.get("total_pages", 0),
                "ocr_pages": glossar_res.get("ocr_pages_count", 0),
                "extracted_words": len(entries),
            })
        except Exception:
            pass

    ext = Path(filename).suffix.lower()
    sections_summary = glossar_res.get("sections_summary") or {}
    glossar_meta_payload = {
        **(sections_summary if isinstance(sections_summary, dict) else {}),
        "total_pages": _coerce_sqlite_int(glossar_res.get("total_pages"), 0),
        "ocr_pages_count": _coerce_sqlite_int(glossar_res.get("ocr_pages_count"), 0),
        "scanned_page_numbers": list(glossar_res.get("scanned_page_numbers") or []),
    }

    with get_db() as conn:
        backfill_stats = backfill_glossar_entries_offline(conn, entries)

        # Prepare and validate EVERY SQLite parameter tuple BEFORE inserting any document row
        prepared_records = [_prepare_glossar_word_record(it) for it in entries]
        if not prepared_records:
            raise HTTPException(status_code=400, detail="No valid vocabulary words could be prepared from the Glossar PDF.")

        doc_params = _assert_sqlite_primitives(
            (
                _coerce_sqlite_text(doc_title, "Uploaded Document"),
                _coerce_sqlite_text(filename, "upload.pdf"),
                _coerce_sqlite_text(ext.replace(".", ""), "pdf"),
                len(prepared_records),
                _coerce_sqlite_json(glossar_meta_payload, "{}") or "{}",
            ),
            "documents.insert",
        )

        if progress_cb is not None:
            try:
                progress_cb({
                    "phase": "saving",
                    "current_page": glossar_res.get("total_pages", 0),
                    "total_pages": glossar_res.get("total_pages", 0),
                    "ocr_pages": glossar_res.get("ocr_pages_count", 0),
                    "extracted_words": len(entries),
                    "matched_offline": backfill_stats.get("matched_offline", 0),
                })
            except Exception:
                pass

        if not conn.in_transaction:
            conn.execute("BEGIN IMMEDIATE")

        cursor = conn.execute(
            """
            INSERT INTO documents (title, filename, file_type, total_words, doc_format, glossar_meta_json)
            VALUES (?, ?, ?, ?, 'glossar', ?)
            """,
            doc_params,
        )
        doc_id = cursor.lastrowid
        if not doc_id:
            raise RuntimeError("Failed to create document record during Glossar import.")

        for word_tail_params, example_rows in prepared_records:
            word_params = _assert_sqlite_primitives(
                (doc_id, *word_tail_params),
                "vocabulary_words.insert",
            )
            w_cur = conn.execute(
                """
                INSERT INTO vocabulary_words
                (document_id, page_number, word, spoken_word, youglish_query, arabic,
                 synonym, synonym_list_json, synonym_meta_json, is_verb, perfekt, praeteritum,
                 grammatical_case, usage_meta_json, preposition_meta_json,
                 exam_unit, skill, teil, book_page, extra_meanings_ar_json, grammar_note, rich_card_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                word_params,
            )
            word_db_id = w_cur.lastrowid

            for tag_s, de_s, ar_s, idx in example_rows:
                ex_params = _assert_sqlite_primitives(
                    (word_db_id, tag_s, de_s, ar_s, idx),
                    "word_examples.insert",
                )
                conn.execute(
                    """
                    INSERT INTO word_examples (word_id, tag, de_sentence, ar_sentence, order_index)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    ex_params,
                )

    # Zero Gemini calls for Glossar books; enrichment runs strictly on-demand via Groq.
    return {
        "status": "success",
        "document_id": doc_id,
        "title": doc_title,
        "doc_format": "glossar",
        "total_words": len(entries),
        "matched_offline": backfill_stats["matched_offline"],
        "pending_arabic": backfill_stats["pending_arabic"],
        "ocr_pages_count": glossar_res.get("ocr_pages_count", 0),
        "enrichment_started": False,
        "sections_summary": sections_summary,
        "message": (
            f"Imported Glossar ({len(entries)} entries, "
            f"{backfill_stats['matched_offline']} matched offline, "
            f"{glossar_res.get('ocr_pages_count', 0)} OCR pages)."
        ),
    }


async def _process_standard_import(
    file_bytes: bytes,
    filename: str,
    doc_title: str,
) -> Dict[str, Any]:
    ext = Path(filename).suffix.lower()
    try:
        raw_items = extract_vocabulary_from_file(file_bytes, filename)
    except Exception as e:
        logger.error(f"Error parsing file {filename}: {e}")
        raise HTTPException(status_code=422, detail=f"Failed to extract words from document: {str(e)}")

    if not raw_items:
        raise HTTPException(status_code=400, detail="No vocabulary words could be found in the uploaded file.")

    # Enrich in parallel batches of 20
    batch_size = 20
    chunks = [raw_items[i:i + batch_size] for i in range(0, len(raw_items), batch_size)]
    semaphore = asyncio.Semaphore(3)

    async def process_chunk(chunk):
        async with semaphore:
            return await enrich_vocabulary_batch(chunk)

    chunk_results = await asyncio.gather(*[process_chunk(c) for c in chunks])
    enriched_items = [item for sublist in chunk_results for item in sublist]

    with get_db() as conn:
        if not conn.in_transaction:
            conn.execute("BEGIN IMMEDIATE")
        cursor = conn.execute(
            "INSERT INTO documents (title, filename, file_type, total_words, doc_format) VALUES (?, ?, ?, ?, 'standard')",
            _assert_sqlite_primitives(
                (
                    _coerce_sqlite_text(doc_title, "Uploaded Document"),
                    _coerce_sqlite_text(filename, "upload"),
                    _coerce_sqlite_text(ext.replace(".", ""), "txt"),
                    len(enriched_items),
                ),
                "standard.documents.insert",
            ),
        )
        doc_id = cursor.lastrowid

        for it in enriched_items:
            is_v = bool(it.get("is_verb", False))
            raw_word = _coerce_sqlite_text(it.get("word", ""))
            clean_syn, clean_syn_list, c_case = split_synonyms_and_case(
                raw_synonym=_coerce_sqlite_text(it.get("synonym", "")),
                raw_syn_list=_coerce_synonym_list_input(it.get("synonym_list", [])),
                word=raw_word,
                is_verb=is_v,
                explicit_case=_coerce_sqlite_text(it.get("grammatical_case", "")),
            )
            w_cur = conn.execute("""
                INSERT INTO vocabulary_words
                (document_id, page_number, word, spoken_word, youglish_query, arabic, synonym, synonym_list_json, is_verb, perfekt, praeteritum, grammatical_case)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, _assert_sqlite_primitives((
                doc_id,
                _coerce_sqlite_int(it.get("page"), 1),
                raw_word,
                _coerce_sqlite_text(it.get("spoken_word", "")),
                _coerce_sqlite_text(it.get("youglish_query", "")),
                _coerce_sqlite_text(it.get("arabic", "")),
                _coerce_sqlite_text(clean_syn),
                _coerce_sqlite_json(clean_syn_list, "[]"),
                1 if is_v else 0,
                _coerce_sqlite_text(it.get("perfekt", "")),
                _coerce_sqlite_text(it.get("praeteritum", "")),
                _coerce_sqlite_text(c_case, "none") or "none",
            ), "standard.vocabulary_words.insert"))
            word_db_id = w_cur.lastrowid

            for idx, ex in enumerate(it.get("examples") or []):
                if not isinstance(ex, dict):
                    continue
                tag_s = _coerce_sqlite_text(ex.get("tag") or "مثال", "مثال") or "مثال"
                de_s = _coerce_sqlite_text(ex.get("de") or "").strip()
                ar_s = _coerce_sqlite_text(ex.get("ar") or "").strip()
                conn.execute("""
                    INSERT INTO word_examples (word_id, tag, de_sentence, ar_sentence, order_index)
                    VALUES (?, ?, ?, ?, ?)
                """, _assert_sqlite_primitives((word_db_id, tag_s, de_s, ar_s, idx), "standard.word_examples.insert"))

    # Automatically trigger non-blocking 3-stage enrichment (usage + prep + synonyms)
    enrichment_started = schedule_document_enrichment(doc_id)

    return {
        "status": "success",
        "document_id": doc_id,
        "title": doc_title,
        "doc_format": "standard",
        "total_words": len(enriched_items),
        "enrichment_started": enrichment_started,
        "message": f"Successfully extracted {len(enriched_items)} words; full enrichment running in background."
    }


def _build_clean_fallback_title(filename: str) -> str:
    """Turn a raw upload filename (including scraped hashes/domains) into a clean readable title."""
    base_name = Path(filename or "").name
    stem = Path(base_name).stem.strip()
    if not stem:
        return "Uploaded Document"

    without_hash = re.sub(r"[_-][0-9a-f]{12,}$", "", stem, flags=re.IGNORECASE).strip(" _-")
    if re.search(r"[A-Za-zÄÖÜäöüß\u0600-\u06FF]{2,}", without_hash):
        stem = without_hash

    without_domain = re.sub(
        r"^(?:www\.)?[a-z0-9-]+\.(?:info|com|net|org|de|io)[_-]+",
        "",
        stem,
        flags=re.IGNORECASE,
    ).strip(" _-")
    if re.search(r"[A-Za-zÄÖÜäöüß\u0600-\u06FF]{2,}", without_domain):
        stem = without_domain

    cleaned = re.sub(r"[_\-]+", " ", stem)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return "Uploaded Document"
    return cleaned.title()


def _validate_and_save_upload(file_bytes: bytes, filename: str, title: Optional[str]) -> str:
    base_name = Path(filename or "").name
    ext = Path(base_name).suffix.lower()
    if ext not in [".docx", ".pdf", ".txt", ".tsv", ".csv"]:
        raise HTTPException(
            status_code=400,
            detail="Unsupported format. Only .docx, .pdf, .txt, .tsv, and .csv files are supported."
        )
    if len(file_bytes) == 0:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(base_name).stem).strip("._") or "upload"
    safe_name = f"{safe_stem}{ext}"
    dest_path = UPLOADS_DIR / safe_name
    dest_path.write_bytes(file_bytes)
    return title.strip() if title and title.strip() else _build_clean_fallback_title(base_name)


@router.post("")
async def upload_document(
    file: UploadFile = File(...),
    title: str = Form(None)
):
    """
    Uploads a PDF or Word document. Structured exam Glossar PDFs take a fast
    offline bilingual/OCR path with zero LLM API calls; regular vocabulary files
    follow the standard enrichment flow.
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")

    filename = file.filename
    file_bytes = await file.read()
    doc_title = _validate_and_save_upload(file_bytes, filename, title)

    if filename.lower().endswith(".pdf"):
        try:
            glossar_res = extract_glossar_from_pdf_bytes(file_bytes, filename=filename, title=doc_title)
        except Exception as e:
            logger.error(f"Error inspecting PDF {filename}: {e}")
            glossar_res = {"is_glossar": False}
        if glossar_res.get("is_glossar"):
            return _persist_glossar_import(file_bytes, filename, doc_title, glossar_res)

    return await _process_standard_import(file_bytes, filename, doc_title)


@router.post("/start")
async def start_upload_job(
    file: UploadFile = File(...),
    title: str = Form(None),
):
    """Start background upload processing with live progress polling (ideal for 100+ page Glossar PDFs)."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")

    filename = file.filename
    file_bytes = await file.read()
    doc_title = _validate_and_save_upload(file_bytes, filename, title)

    job_id = str(uuid.uuid4())
    with _UPLOAD_JOBS_LOCK:
        if len(_UPLOAD_JOBS) >= 40:
            oldest_key = next(iter(_UPLOAD_JOBS))
            _UPLOAD_JOBS.pop(oldest_key, None)
        _UPLOAD_JOBS[job_id] = {
            "job_id": job_id,
            "status": "running",
            "phase": "extract",
            "current_page": 0,
            "total_pages": 0,
            "ocr_pages": 0,
            "extracted_words": 0,
            "result": None,
            "error": "",
        }

    def _worker() -> None:
        try:
            def _on_prog(p: Dict[str, Any]) -> None:
                _set_upload_job_state(job_id, **p)

            if filename.lower().endswith(".pdf"):
                glossar_res = extract_glossar_from_pdf_bytes(
                    file_bytes,
                    filename=filename,
                    title=doc_title,
                    progress_cb=_on_prog,
                )
                if glossar_res.get("is_glossar"):
                    res = _persist_glossar_import(
                        file_bytes,
                        filename,
                        doc_title,
                        glossar_res,
                        progress_cb=_on_prog,
                    )
                    _set_upload_job_state(job_id, status="done", phase="done", result=res)
                    return

            _set_upload_job_state(job_id, phase="standard")
            res = asyncio.run(_process_standard_import(file_bytes, filename, doc_title))
            _set_upload_job_state(job_id, status="done", phase="done", result=res)
        except HTTPException as he:
            _set_upload_job_state(job_id, status="error", phase="error", error=str(he.detail))
        except Exception as exc:
            logger.exception("Async upload job failed")
            _set_upload_job_state(job_id, status="error", phase="error", error=str(exc))

    threading.Thread(target=_worker, daemon=True, name=f"upload-job-{job_id[:8]}").start()
    return {"job_id": job_id, "status": "running"}


@router.get("/status/{job_id}")
def get_upload_job_status(job_id: str):
    with _UPLOAD_JOBS_LOCK:
        job = _UPLOAD_JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Upload job not found")
        return dict(job)


@router.get("/template/docx")
def download_docx_template():
    """Generates and serves a formatted Word (.docx) template with sample vocabulary columns."""
    doc = docx.Document()

    p = doc.add_paragraph()
    r = p.add_run("قالب مفردات وقوائم اللغة الألمانية — Vocab Tutor")
    r.font.size = Pt(16)
    r.font.bold = True
    r.font.color.rgb = RGBColor(2, 132, 199)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    sub = doc.add_paragraph()
    sub_r = sub.add_run("يمكنك ملء هذا الجدول بكلماتك مباشرة. يتعرف النظام تلقائياً على الأعمدة وترتيبها.")
    sub_r.font.size = Pt(11)
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER

    table = doc.add_table(rows=1, cols=6)
    table.style = 'Table Grid'
    hdr = table.rows[0].cells
    headers = [
        "#", 
        "Infinitiv (المصدر) / الكلمة", 
        "Präteritum (الماضي البسيط)", 
        "Perfekt (الماضي التام)", 
        "المعنى بالعربية", 
        "مثال سياقي (Beispiel)"
    ]
    for i, h in enumerate(headers):
        hdr[i].text = h

    sample_rows = [
        ("1", "abschließen", "schloss ab", "hat abgeschlossen", "يُنهي / يُبرم (عقداً)", "Er schloss sein Studium erfolgreich ab."),
        ("2", "ablehnen", "lehnte ab", "hat abgelehnt", "يرفض", "Die Firma hat den Antrag abgelehnt."),
        ("3", "anbieten", "bot an", "hat angeboten", "يعرض / يُقدّم", "Das Unternehmen bot ihm eine neue Stelle an."),
        ("4", "die Herausforderung", "-", "-", "التحدي / الصعوبة الكبيرة", "Das ist eine große Herausforderung für uns."),
        ("5", "zuverlässig", "-", "-", "موثوق به / يُعتمد عليه", "Er ist ein sehr zuverlässiger Kollege.")
    ]

    for row_data in sample_rows:
        row = table.add_row().cells
        for i, val in enumerate(row_data):
            row[i].text = val

    bio = io.BytesIO()
    doc.save(bio)
    bio.seek(0)

    return Response(
        content=bio.getvalue(),
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        headers={
            "Content-Disposition": 'attachment; filename="Vocab_Template.docx"'
        }
    )
