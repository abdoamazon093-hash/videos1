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
        **sections_summary,
        "total_pages": glossar_res.get("total_pages", 0),
        "ocr_pages_count": glossar_res.get("ocr_pages_count", 0),
        "scanned_page_numbers": glossar_res.get("scanned_page_numbers", []),
    }

    with get_db() as conn:
        backfill_stats = backfill_glossar_entries_offline(conn, entries)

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

        cursor = conn.execute(
            """
            INSERT INTO documents (title, filename, file_type, total_words, doc_format, glossar_meta_json)
            VALUES (?, ?, ?, ?, 'glossar', ?)
            """,
            (
                doc_title,
                filename,
                ext.replace(".", ""),
                len(entries),
                json.dumps(glossar_meta_payload, ensure_ascii=False),
            ),
        )
        doc_id = cursor.lastrowid

        for it in entries:
            is_v = bool(it.get("is_verb", False))
            syn_list = it.get("synonym_list") or []
            clean_syn, clean_syn_list, c_case = split_synonyms_and_case(
                raw_synonym=it.get("synonym", ""),
                raw_syn_list=syn_list,
                word=it.get("word", ""),
                is_verb=is_v,
                explicit_case=it.get("grammatical_case", ""),
            )
            usage_meta = it.get("usage_meta")
            prep_meta = it.get("preposition_meta")
            syn_meta = it.get("synonym_meta")
            extra_ar = it.get("extra_meanings_ar") or []
            rich_card = it.get("rich_card")

            w_cur = conn.execute(
                """
                INSERT INTO vocabulary_words
                (document_id, page_number, word, spoken_word, youglish_query, arabic,
                 synonym, synonym_list_json, synonym_meta_json, is_verb, perfekt, praeteritum,
                 grammatical_case, usage_meta_json, preposition_meta_json,
                 exam_unit, skill, teil, book_page, extra_meanings_ar_json, grammar_note, rich_card_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_id,
                    int(it.get("page_number") or it.get("page") or 1),
                    it.get("word", ""),
                    it.get("spoken_word", ""),
                    it.get("youglish_query", ""),
                    it.get("arabic", ""),
                    clean_syn,
                    json.dumps(clean_syn_list, ensure_ascii=False),
                    json.dumps(syn_meta, ensure_ascii=False) if syn_meta else "",
                    1 if is_v else 0,
                    it.get("perfekt", ""),
                    it.get("praeteritum", ""),
                    c_case,
                    json.dumps(usage_meta, ensure_ascii=False) if usage_meta else "",
                    json.dumps(prep_meta, ensure_ascii=False) if prep_meta else "",
                    it.get("exam_unit", ""),
                    it.get("skill", ""),
                    it.get("teil", ""),
                    it.get("book_page", ""),
                    json.dumps(extra_ar, ensure_ascii=False),
                    it.get("grammar_note", ""),
                    json.dumps(rich_card, ensure_ascii=False) if rich_card else "",
                ),
            )
            word_db_id = w_cur.lastrowid

            for idx, ex in enumerate(it.get("examples") or []):
                de_s = (ex.get("de") or ex.get("sentence_de") or "").strip()
                ar_s = (ex.get("ar") or ex.get("sentence_ar") or "").strip()
                if de_s and ar_s:
                    conn.execute(
                        """
                        INSERT INTO word_examples (word_id, tag, de_sentence, ar_sentence, order_index)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (word_db_id, ex.get("tag", ex.get("level", "B2")), de_s, ar_s, idx),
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
        cursor = conn.execute(
            "INSERT INTO documents (title, filename, file_type, total_words, doc_format) VALUES (?, ?, ?, ?, 'standard')",
            (doc_title, filename, ext.replace(".", ""), len(enriched_items))
        )
        doc_id = cursor.lastrowid

        for it in enriched_items:
            is_v = bool(it.get("is_verb", False))
            clean_syn, clean_syn_list, c_case = split_synonyms_and_case(
                raw_synonym=it.get("synonym", ""),
                raw_syn_list=it.get("synonym_list", []),
                word=it.get("word", ""),
                is_verb=is_v,
                explicit_case=it.get("grammatical_case", ""),
            )
            w_cur = conn.execute("""
                INSERT INTO vocabulary_words
                (document_id, page_number, word, spoken_word, youglish_query, arabic, synonym, synonym_list_json, is_verb, perfekt, praeteritum, grammatical_case)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                doc_id,
                it.get("page", 1),
                it.get("word", ""),
                it.get("spoken_word", ""),
                it.get("youglish_query", ""),
                it.get("arabic", ""),
                clean_syn,
                json.dumps(clean_syn_list, ensure_ascii=False),
                is_v,
                it.get("perfekt", ""),
                it.get("praeteritum", ""),
                c_case
            ))
            word_db_id = w_cur.lastrowid

            for idx, ex in enumerate(it.get("examples", [])):
                conn.execute("""
                    INSERT INTO word_examples (word_id, tag, de_sentence, ar_sentence, order_index)
                    VALUES (?, ?, ?, ?, ?)
                """, (word_db_id, ex.get("tag", "مثال"), ex.get("de", ""), ex.get("ar", ""), idx))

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
