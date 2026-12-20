"""API router for Interactive PDF & DOCX Document Reader (`القراءة والكتب`)."""

from __future__ import annotations

import logging
import re
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.services.reader_lesen import (
    LesenCoachServiceError,
    analyze_lesen_with_groq,
    ask_lesen_question,
    build_lesen_prompt,
    clear_lesen_drawings,
    create_lesen_card_note,
    create_lesen_drawing,
    delete_lesen_analysis,
    delete_lesen_card_note,
    delete_lesen_drawing,
    get_answer_key_for_document,
    import_lesen_json,
    list_lesen_analyses,
    list_lesen_card_notes,
    list_lesen_drawings,
    list_lesen_mistakes,
    refresh_lesen_analysis_triggers,
    save_answer_key_for_document,
    toggle_lesen_mistake,
    update_lesen_card_note,
)
from app.services.reader_ocr import (
    cancel_ocr_batch,
    cleanup_ocr_page_with_groq,
    get_cached_page_ocr,
    get_ocr_batch_status,
    run_single_page_ocr,
    start_ocr_batch,
)
from app.services.reader_service import (
    ALLOWED_READER_EXTENSIONS,
    MAX_READER_UPLOAD_BYTES,
    UPLOAD_CHUNK_BYTES,
    clear_reader_page_drawings,
    create_reader_drawing,
    create_reader_highlight,
    create_reader_note,
    delete_reader_document,
    delete_reader_drawing,
    delete_reader_highlight,
    delete_reader_note,
    get_reader_document,
    get_reader_document_file,
    get_reader_files_dir,
    list_reader_documents,
    list_reader_drawings,
    list_reader_highlights,
    list_reader_notes,
    save_uploaded_reader_document,
    search_reader_document,
    translate_reader_passage,
    update_reader_document_state,
    update_reader_highlight,
    update_reader_note,
)

router = APIRouter(prefix="/api/reader", tags=["reader"])
logger = logging.getLogger(__name__)


class ReaderStateUpdateRequest(BaseModel):
    last_page: Optional[int] = Field(default=None, ge=1)
    last_zoom: Optional[float] = Field(default=None, ge=0.25, le=4.0)
    clarity_boost: Optional[int | bool] = None
    ink_mode: Optional[str] = None
    warm_paper: Optional[int | bool] = None
    view_mode: Optional[str] = None


class ReaderHighlightCreateRequest(BaseModel):
    page_num: int = Field(default=1, ge=1)
    color: str = Field(default="yellow")
    selected_text: str = Field(..., min_length=1, max_length=4000)
    rects_json: Any
    note: str = Field(default="", max_length=1000)


class ReaderHighlightUpdateRequest(BaseModel):
    color: Optional[str] = None
    note: Optional[str] = Field(default=None, max_length=1000)


class ReaderDrawingCreateRequest(BaseModel):
    page_num: int = Field(default=1, ge=1)
    tool: str = Field(..., min_length=1, max_length=32)
    color: str = Field(..., min_length=1, max_length=24)
    stroke_width: float = Field(default=0.004)
    opacity: float = Field(default=1.0)
    points: Any


class ReaderPassageTranslateRequest(BaseModel):
    text_de: str = Field(..., min_length=1, max_length=4000)
    context_de: Optional[str] = Field(default="", max_length=4000)


class ReaderOcrRunRequest(BaseModel):
    force: bool = False


class ReaderOcrBatchRequest(BaseModel):
    start_page: int
    end_page: int
    force: bool = False


class ReaderLesenPromptRequest(BaseModel):
    teil_num: int
    page_start: int
    page_end: int
    modelltest_num: Optional[int] = None
    manual_answers: Optional[Dict[str, str]] = None


class ReaderLesenImportJsonRequest(BaseModel):
    teil_num: int
    page_start: int
    page_end: int
    modelltest_num: Optional[int] = None
    raw_json: str = ""


class ReaderNoteCreateRequest(BaseModel):
    page_num: int = Field(default=1, ge=1)
    note_type: str = Field(default="callout", max_length=24)
    anchor_x: float
    anchor_y: float
    box_x: float
    box_y: float
    color: str = Field(default="amber", max_length=24)
    word_text: str = Field(default="", max_length=240)
    body: str = Field(..., min_length=1, max_length=2000)


class ReaderNoteUpdateRequest(BaseModel):
    body: Optional[str] = Field(default=None, max_length=2000)
    color: Optional[str] = Field(default=None, max_length=24)
    box_x: Optional[float] = None
    box_y: Optional[float] = None
    anchor_x: Optional[float] = None
    anchor_y: Optional[float] = None


class ReaderLesenMistakeToggleRequest(BaseModel):
    analysis_id: int = Field(..., ge=1)
    q_num: int = Field(..., ge=1)


class ReaderLesenDrawingCreateRequest(BaseModel):
    section_key: str = Field(..., min_length=1, max_length=64)
    tool: str = Field(..., min_length=1, max_length=32)
    color: str = Field(..., min_length=1, max_length=24)
    stroke_width: float = Field(default=0.006)
    opacity: float = Field(default=1.0)
    points: Any


class ReaderLesenAskHistoryItem(BaseModel):
    role: str
    content: str


class ReaderLesenAskRequest(BaseModel):
    q_num: int = Field(..., ge=1)
    question: str = Field(..., min_length=1, max_length=1500)
    history: Optional[List[ReaderLesenAskHistoryItem]] = None


class ReaderLesenCardNoteCreateRequest(BaseModel):
    q_num: int = Field(..., ge=1)
    question_text: str = Field(default="", max_length=1500)
    answer_text: str = Field(..., min_length=1, max_length=4000)


class ReaderLesenCardNoteUpdateRequest(BaseModel):
    answer_text: str = Field(..., min_length=1, max_length=4000)


@router.get("/documents")
def list_reader_documents_endpoint():
    """Lists all uploaded books/files newest-first (without huge html_content blobs)."""
    items = list_reader_documents()
    return {"items": items, "total": len(items)}


@router.post("/documents")
async def upload_reader_document_endpoint(
    file: UploadFile = File(...),
    title: Optional[str] = Form(default=""),
):
    """Streams large .pdf or .docx upload directly to disk, validates/converts, and stores metadata."""
    orig_name = file.filename or "document"
    ext = Path(orig_name).suffix.lower()
    if ext not in ALLOWED_READER_EXTENSIONS:
        try:
            await file.close()
        except Exception:
            pass
        raise HTTPException(status_code=400, detail="يرجى رفع ملف PDF أو Word بصيغة .docx فقط")

    storage_dir = get_reader_files_dir()
    temp_path = storage_dir / f"tmp_{uuid.uuid4().hex[:12]}{ext}"
    total_bytes = 0
    try:
        with open(temp_path, "wb") as out_f:
            while True:
                chunk = await file.read(UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_READER_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="حجم الملف يتجاوز الحد الأقصى المسموح (500 ميجابايت).",
                    )
                out_f.write(chunk)
        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="الملف المرفوع فارغ.")

        return save_uploaded_reader_document(
            temp_path=temp_path,
            original_filename=orig_name,
            file_size_bytes=total_bytes,
            title=title or "",
        )
    except HTTPException:
        temp_path.unlink(missing_ok=True)
        raise
    except ValueError as ve:
        temp_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as exc:
        temp_path.unlink(missing_ok=True)
        logger.warning("Reader upload failed: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        try:
            await file.close()
        except Exception:
            pass


@router.get("/documents/{doc_id}")
def get_reader_document_endpoint(doc_id: int):
    """Returns full document metadata (plus html_content if docx) and all saved highlights."""
    doc = get_reader_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="المستند غير موجود.")
    return doc


@router.api_route("/documents/{doc_id}/file", methods=["GET", "HEAD"])
def serve_reader_document_file_endpoint(doc_id: int):
    """Serves raw PDF/DOCX file with Accept-Ranges: bytes & HTTP 206 Partial Content support."""
    info = get_reader_document_file(doc_id)
    if not info:
        raise HTTPException(status_code=404, detail="الملف غير موجود.")
    disk_path, media_type, orig_name = info
    safe_name = re.sub(r'[\\/:*?"<>|]+', "_", orig_name).strip() or f"document_{doc_id}"
    return FileResponse(
        path=str(disk_path),
        media_type=media_type,
        filename=safe_name,
        content_disposition_type="inline",
        headers={
            "Cache-Control": "no-store",
            "Accept-Ranges": "bytes",
        },
    )


@router.patch("/documents/{doc_id}/state")
def update_reader_document_state_endpoint(doc_id: int, req: ReaderStateUpdateRequest):
    """Silently saves last opened page, zoom level, ink enhancement, warm paper, and view mode."""
    try:
        updated = update_reader_document_state(
            doc_id,
            last_page=req.last_page,
            last_zoom=req.last_zoom,
            clarity_boost=req.clarity_boost,
            ink_mode=req.ink_mode,
            warm_paper=req.warm_paper,
            view_mode=req.view_mode,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not updated:
        raise HTTPException(status_code=404, detail="المستند غير موجود.")
    return updated


@router.get("/documents/{doc_id}/search")
def search_reader_document_endpoint(
    doc_id: int,
    q: str = Query(default="", max_length=200),
):
    """Searches processed OCR pages (PDF) or HTML content (DOCX) inside a document."""
    result = search_reader_document(doc_id, q)
    if result is None:
        raise HTTPException(status_code=404, detail="المستند غير موجود.")
    return result


@router.delete("/documents/{doc_id}")
def delete_reader_document_endpoint(doc_id: int):
    """Deletes DB record, highlights, and file on disk."""
    if not delete_reader_document(doc_id):
        raise HTTPException(status_code=404, detail="المستند غير موجود.")
    return {"deleted": True, "id": doc_id}


@router.get("/documents/{doc_id}/highlights")
def list_reader_highlights_endpoint(
    doc_id: int,
    page_num: Optional[int] = Query(default=None, ge=1),
):
    items = list_reader_highlights(doc_id, page_num=page_num)
    if items is None:
        raise HTTPException(status_code=404, detail="المستند غير موجود.")
    return {"doc_id": doc_id, "items": items, "total": len(items)}


@router.post("/documents/{doc_id}/highlights")
def create_reader_highlight_endpoint(doc_id: int, req: ReaderHighlightCreateRequest):
    try:
        created = create_reader_highlight(
            doc_id=doc_id,
            page_num=req.page_num,
            color=req.color,
            selected_text=req.selected_text,
            rects_json=req.rects_json,
            note=req.note,
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    if not created:
        raise HTTPException(status_code=404, detail="المستند غير موجود.")
    return created


@router.patch("/highlights/{highlight_id}")
def update_reader_highlight_endpoint(highlight_id: int, req: ReaderHighlightUpdateRequest):
    try:
        updated = update_reader_highlight(highlight_id, color=req.color, note=req.note)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    if not updated:
        raise HTTPException(status_code=404, detail="التظليل غير موجود.")
    return updated


@router.delete("/highlights/{highlight_id}")
def delete_reader_highlight_endpoint(highlight_id: int):
    if not delete_reader_highlight(highlight_id):
        raise HTTPException(status_code=404, detail="التظليل غير موجود.")
    return {"deleted": True, "id": highlight_id}


@router.get("/documents/{doc_id}/drawings")
def list_reader_drawings_endpoint(
    doc_id: int,
    response: Response,
    page_num: Optional[int] = Query(default=None, ge=1),
):
    response.headers["Cache-Control"] = "no-store"
    items = list_reader_drawings(doc_id, page_num=page_num)
    if items is None:
        raise HTTPException(status_code=404, detail="المستند غير موجود.")
    return {"doc_id": doc_id, "items": items, "total": len(items)}


@router.post("/documents/{doc_id}/drawings")
def create_reader_drawing_endpoint(
    doc_id: int,
    req: ReaderDrawingCreateRequest,
    response: Response,
):
    response.headers["Cache-Control"] = "no-store"
    try:
        created = create_reader_drawing(
            doc_id=doc_id,
            page_num=req.page_num,
            tool=req.tool,
            color=req.color,
            stroke_width=req.stroke_width,
            opacity=req.opacity,
            points=req.points,
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve)) from ve
    if not created:
        raise HTTPException(status_code=404, detail="المستند غير موجود.")
    return created


@router.delete("/drawings/{drawing_id}")
def delete_reader_drawing_endpoint(drawing_id: int, response: Response):
    response.headers["Cache-Control"] = "no-store"
    if not delete_reader_drawing(drawing_id):
        raise HTTPException(status_code=404, detail="الرسم غير موجود.")
    return {"deleted": True, "id": drawing_id}


@router.delete("/documents/{doc_id}/drawings")
def clear_reader_page_drawings_endpoint(
    doc_id: int,
    response: Response,
    page_num: int = Query(..., ge=1),
):
    response.headers["Cache-Control"] = "no-store"
    try:
        deleted_count = clear_reader_page_drawings(doc_id, page_num=page_num)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve)) from ve
    if deleted_count is None:
        raise HTTPException(status_code=404, detail="المستند غير موجود.")
    return {"deleted": deleted_count, "doc_id": doc_id, "page_num": page_num}


@router.post("/translate-passage")
async def translate_reader_passage_endpoint(req: ReaderPassageTranslateRequest):
    """Contextual German-to-Arabic passage translation (SQLite -> Groq -> Free fallback, ZERO Gemini)."""
    try:
        return await translate_reader_passage(
            text_de=req.text_de,
            context_de=req.context_de or "",
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as exc:
        logger.warning("Reader passage translation failed: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc))


@router.get("/documents/{doc_id}/pages/{page_num}/ocr")
def get_reader_page_ocr_endpoint(doc_id: int, page_num: int):
    """Returns permanently cached OCR words & paragraphs in 0ms without running OCR."""
    try:
        return get_cached_page_ocr(doc_id=doc_id, page_num=page_num)
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke.args[0] if ke.args else ke))
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))


@router.post("/documents/{doc_id}/pages/{page_num}/ocr")
async def run_reader_page_ocr_endpoint(
    doc_id: int,
    page_num: int,
    req: Optional[ReaderOcrRunRequest] = None,
):
    """Runs on-demand single-page German OCR (PyMuPDF + Tesseract deu) and caches in SQLite."""
    try:
        return await run_single_page_ocr(
            doc_id=doc_id,
            page_num=page_num,
            force=bool(req and req.force),
        )
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke.args[0] if ke.args else ke))
    except FileNotFoundError as fnf:
        raise HTTPException(status_code=404, detail=str(fnf))
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except RuntimeError as re_err:
        raise HTTPException(status_code=503, detail=str(re_err))


@router.post("/lesen-analyses/{analysis_id}/ask")
async def ask_reader_lesen_question_endpoint(
    analysis_id: int,
    req: ReaderLesenAskRequest,
    response: Response,
):
    """Strictly grounded per-question B2 Lesen AI Tutor (Groq llama-3.3-70b-versatile, ZERO Gemini)."""
    response.headers["Cache-Control"] = "no-store"
    history_payload = (
        [{"role": h.role, "content": h.content} for h in req.history]
        if req.history
        else None
    )
    try:
        return await ask_lesen_question(
            analysis_id=analysis_id,
            q_num=req.q_num,
            question=req.question,
            history=history_payload,
        )
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke.args[0] if ke.args else ke))
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except LesenCoachServiceError as lse:
        raise HTTPException(status_code=lse.status_code, detail=str(lse))


@router.get("/lesen-analyses/{analysis_id}/card-notes")
def list_reader_lesen_card_notes_endpoint(analysis_id: int, response: Response):
    response.headers["Cache-Control"] = "no-store"
    try:
        return list_lesen_card_notes(analysis_id=analysis_id)
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke.args[0] if ke.args else ke))


@router.post("/lesen-analyses/{analysis_id}/card-notes")
def create_reader_lesen_card_note_endpoint(
    analysis_id: int,
    req: ReaderLesenCardNoteCreateRequest,
    response: Response,
):
    response.headers["Cache-Control"] = "no-store"
    try:
        return create_lesen_card_note(
            analysis_id=analysis_id,
            q_num=req.q_num,
            question_text=req.question_text,
            answer_text=req.answer_text,
        )
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke.args[0] if ke.args else ke))
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))


@router.patch("/lesen-card-notes/{note_id}")
def update_reader_lesen_card_note_endpoint(
    note_id: int,
    req: ReaderLesenCardNoteUpdateRequest,
    response: Response,
):
    response.headers["Cache-Control"] = "no-store"
    try:
        return update_lesen_card_note(note_id=note_id, answer_text=req.answer_text)
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke.args[0] if ke.args else ke))
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))


@router.delete("/lesen-card-notes/{note_id}")
def delete_reader_lesen_card_note_endpoint(note_id: int, response: Response):
    response.headers["Cache-Control"] = "no-store"
    if not delete_lesen_card_note(note_id=note_id):
        raise HTTPException(status_code=404, detail="الملحوظة غير موجودة.")
    return {"deleted": True, "id": note_id}


# ============================================================================
# Persistent On-Page Notes, Arrow Callouts & Lesen Mistake Bookmarks
# ============================================================================


@router.get("/documents/{doc_id}/notes")
def list_reader_notes_endpoint(
    doc_id: int,
    response: Response,
    page_num: Optional[int] = Query(default=None, ge=1),
):
    response.headers["Cache-Control"] = "no-store"
    items = list_reader_notes(doc_id, page_num=page_num)
    if items is None:
        raise HTTPException(status_code=404, detail="المستند غير موجود.")
    return {"doc_id": doc_id, "items": items, "total": len(items)}


@router.post("/documents/{doc_id}/notes")
def create_reader_note_endpoint(
    doc_id: int,
    req: ReaderNoteCreateRequest,
    response: Response,
):
    response.headers["Cache-Control"] = "no-store"
    try:
        created = create_reader_note(
            doc_id=doc_id,
            page_num=req.page_num,
            note_type=req.note_type,
            anchor_x=req.anchor_x,
            anchor_y=req.anchor_y,
            box_x=req.box_x,
            box_y=req.box_y,
            color=req.color,
            word_text=req.word_text,
            body=req.body,
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve)) from ve
    if not created:
        raise HTTPException(status_code=404, detail="المستند غير موجود.")
    return created


@router.patch("/notes/{note_id}")
def update_reader_note_endpoint(
    note_id: int,
    req: ReaderNoteUpdateRequest,
    response: Response,
):
    response.headers["Cache-Control"] = "no-store"
    try:
        updated = update_reader_note(
            note_id=note_id,
            body=req.body,
            color=req.color,
            box_x=req.box_x,
            box_y=req.box_y,
            anchor_x=req.anchor_x,
            anchor_y=req.anchor_y,
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve)) from ve
    if not updated:
        raise HTTPException(status_code=404, detail="الملحوظة غير موجودة.")
    return updated


@router.delete("/notes/{note_id}")
def delete_reader_note_endpoint(note_id: int, response: Response):
    response.headers["Cache-Control"] = "no-store"
    if not delete_reader_note(note_id):
        raise HTTPException(status_code=404, detail="الملحوظة غير موجودة.")
    return {"deleted": True, "id": note_id}


@router.get("/documents/{doc_id}/lesen-mistakes")
def list_reader_lesen_mistakes_endpoint(doc_id: int, response: Response):
    response.headers["Cache-Control"] = "no-store"
    try:
        items = list_lesen_mistakes(doc_id=doc_id)
        return {"doc_id": doc_id, "items": items, "total": len(items)}
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke.args[0] if ke.args else ke))


@router.post("/documents/{doc_id}/lesen-mistakes/toggle")
def toggle_reader_lesen_mistake_endpoint(
    doc_id: int,
    req: ReaderLesenMistakeToggleRequest,
    response: Response,
):
    response.headers["Cache-Control"] = "no-store"
    try:
        return toggle_lesen_mistake(
            doc_id=doc_id,
            analysis_id=req.analysis_id,
            q_num=req.q_num,
        )
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke.args[0] if ke.args else ke))
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))


@router.post("/documents/{doc_id}/pages/{page_num}/ocr-cleanup")
async def cleanup_reader_page_ocr_endpoint(
    doc_id: int,
    page_num: int,
    req: Optional[ReaderOcrRunRequest] = None,
):
    """1-click Groq typo polish for Clean Reading View ONLY (cached permanently, ZERO Gemini)."""
    try:
        return await cleanup_ocr_page_with_groq(
            doc_id=doc_id,
            page_num=page_num,
            force=bool(req and req.force),
        )
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke.args[0] if ke.args else ke))
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except RuntimeError as re_err:
        raise HTTPException(status_code=503, detail=str(re_err))


@router.post("/lesen-analyses/{analysis_id}/ask")
async def ask_reader_lesen_question_endpoint(
    analysis_id: int,
    req: ReaderLesenAskRequest,
    response: Response,
):
    """Strictly grounded per-question B2 Lesen AI Tutor (Groq llama-3.3-70b-versatile, ZERO Gemini)."""
    response.headers["Cache-Control"] = "no-store"
    history_payload = (
        [{"role": h.role, "content": h.content} for h in req.history]
        if req.history
        else None
    )
    try:
        return await ask_lesen_question(
            analysis_id=analysis_id,
            q_num=req.q_num,
            question=req.question,
            history=history_payload,
        )
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke.args[0] if ke.args else ke))
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except LesenCoachServiceError as lse:
        raise HTTPException(status_code=lse.status_code, detail=str(lse))


@router.get("/lesen-analyses/{analysis_id}/card-notes")
def list_reader_lesen_card_notes_endpoint(analysis_id: int, response: Response):
    response.headers["Cache-Control"] = "no-store"
    try:
        return list_lesen_card_notes(analysis_id=analysis_id)
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke.args[0] if ke.args else ke))


@router.post("/lesen-analyses/{analysis_id}/card-notes")
def create_reader_lesen_card_note_endpoint(
    analysis_id: int,
    req: ReaderLesenCardNoteCreateRequest,
    response: Response,
):
    response.headers["Cache-Control"] = "no-store"
    try:
        return create_lesen_card_note(
            analysis_id=analysis_id,
            q_num=req.q_num,
            question_text=req.question_text,
            answer_text=req.answer_text,
        )
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke.args[0] if ke.args else ke))
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))


@router.patch("/lesen-card-notes/{note_id}")
def update_reader_lesen_card_note_endpoint(
    note_id: int,
    req: ReaderLesenCardNoteUpdateRequest,
    response: Response,
):
    response.headers["Cache-Control"] = "no-store"
    try:
        return update_lesen_card_note(note_id=note_id, answer_text=req.answer_text)
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke.args[0] if ke.args else ke))
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))


@router.delete("/lesen-card-notes/{note_id}")
def delete_reader_lesen_card_note_endpoint(note_id: int, response: Response):
    response.headers["Cache-Control"] = "no-store"
    if not delete_lesen_card_note(note_id=note_id):
        raise HTTPException(status_code=404, detail="الملحوظة غير موجودة.")
    return {"deleted": True, "id": note_id}


# ============================================================================
# Persistent On-Page Notes, Arrow Callouts & Lesen Mistake Bookmarks
# ============================================================================


@router.get("/documents/{doc_id}/notes")
def list_reader_notes_endpoint(
    doc_id: int,
    response: Response,
    page_num: Optional[int] = Query(default=None, ge=1),
):
    response.headers["Cache-Control"] = "no-store"
    items = list_reader_notes(doc_id, page_num=page_num)
    if items is None:
        raise HTTPException(status_code=404, detail="المستند غير موجود.")
    return {"doc_id": doc_id, "items": items, "total": len(items)}


@router.post("/documents/{doc_id}/notes")
def create_reader_note_endpoint(
    doc_id: int,
    req: ReaderNoteCreateRequest,
    response: Response,
):
    response.headers["Cache-Control"] = "no-store"
    try:
        created = create_reader_note(
            doc_id=doc_id,
            page_num=req.page_num,
            note_type=req.note_type,
            anchor_x=req.anchor_x,
            anchor_y=req.anchor_y,
            box_x=req.box_x,
            box_y=req.box_y,
            color=req.color,
            word_text=req.word_text,
            body=req.body,
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve)) from ve
    if not created:
        raise HTTPException(status_code=404, detail="المستند غير موجود.")
    return created


@router.patch("/notes/{note_id}")
def update_reader_note_endpoint(
    note_id: int,
    req: ReaderNoteUpdateRequest,
    response: Response,
):
    response.headers["Cache-Control"] = "no-store"
    try:
        updated = update_reader_note(
            note_id=note_id,
            body=req.body,
            color=req.color,
            box_x=req.box_x,
            box_y=req.box_y,
            anchor_x=req.anchor_x,
            anchor_y=req.anchor_y,
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve)) from ve
    if not updated:
        raise HTTPException(status_code=404, detail="الملحوظة غير موجودة.")
    return updated


@router.delete("/notes/{note_id}")
def delete_reader_note_endpoint(note_id: int, response: Response):
    response.headers["Cache-Control"] = "no-store"
    if not delete_reader_note(note_id):
        raise HTTPException(status_code=404, detail="الملحوظة غير موجودة.")
    return {"deleted": True, "id": note_id}


@router.get("/documents/{doc_id}/lesen-mistakes")
def list_reader_lesen_mistakes_endpoint(doc_id: int, response: Response):
    response.headers["Cache-Control"] = "no-store"
    try:
        items = list_lesen_mistakes(doc_id=doc_id)
        return {"doc_id": doc_id, "items": items, "total": len(items)}
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke.args[0] if ke.args else ke))


@router.post("/documents/{doc_id}/lesen-mistakes/toggle")
def toggle_reader_lesen_mistake_endpoint(
    doc_id: int,
    req: ReaderLesenMistakeToggleRequest,
    response: Response,
):
    response.headers["Cache-Control"] = "no-store"
    try:
        return toggle_lesen_mistake(
            doc_id=doc_id,
            analysis_id=req.analysis_id,
            q_num=req.q_num,
        )
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke.args[0] if ke.args else ke))
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))


@router.post("/documents/{doc_id}/ocr-batch")
def start_reader_ocr_batch_endpoint(doc_id: int, req: ReaderOcrBatchRequest):
    """Starts single-thread sequential background OCR for up to 50 pages."""
    try:
        return start_ocr_batch(
            doc_id=doc_id,
            start_page=req.start_page,
            end_page=req.end_page,
            force=req.force,
        )
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke.args[0] if ke.args else ke))
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except RuntimeError as re_err:
        raise HTTPException(status_code=503, detail=str(re_err))


@router.post("/lesen-analyses/{analysis_id}/ask")
async def ask_reader_lesen_question_endpoint(
    analysis_id: int,
    req: ReaderLesenAskRequest,
    response: Response,
):
    """Strictly grounded per-question B2 Lesen AI Tutor (Groq llama-3.3-70b-versatile, ZERO Gemini)."""
    response.headers["Cache-Control"] = "no-store"
    history_payload = (
        [{"role": h.role, "content": h.content} for h in req.history]
        if req.history
        else None
    )
    try:
        return await ask_lesen_question(
            analysis_id=analysis_id,
            q_num=req.q_num,
            question=req.question,
            history=history_payload,
        )
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke.args[0] if ke.args else ke))
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except LesenCoachServiceError as lse:
        raise HTTPException(status_code=lse.status_code, detail=str(lse))


@router.get("/lesen-analyses/{analysis_id}/card-notes")
def list_reader_lesen_card_notes_endpoint(analysis_id: int, response: Response):
    response.headers["Cache-Control"] = "no-store"
    try:
        return list_lesen_card_notes(analysis_id=analysis_id)
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke.args[0] if ke.args else ke))


@router.post("/lesen-analyses/{analysis_id}/card-notes")
def create_reader_lesen_card_note_endpoint(
    analysis_id: int,
    req: ReaderLesenCardNoteCreateRequest,
    response: Response,
):
    response.headers["Cache-Control"] = "no-store"
    try:
        return create_lesen_card_note(
            analysis_id=analysis_id,
            q_num=req.q_num,
            question_text=req.question_text,
            answer_text=req.answer_text,
        )
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke.args[0] if ke.args else ke))
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))


@router.patch("/lesen-card-notes/{note_id}")
def update_reader_lesen_card_note_endpoint(
    note_id: int,
    req: ReaderLesenCardNoteUpdateRequest,
    response: Response,
):
    response.headers["Cache-Control"] = "no-store"
    try:
        return update_lesen_card_note(note_id=note_id, answer_text=req.answer_text)
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke.args[0] if ke.args else ke))
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))


@router.delete("/lesen-card-notes/{note_id}")
def delete_reader_lesen_card_note_endpoint(note_id: int, response: Response):
    response.headers["Cache-Control"] = "no-store"
    if not delete_lesen_card_note(note_id=note_id):
        raise HTTPException(status_code=404, detail="الملحوظة غير موجودة.")
    return {"deleted": True, "id": note_id}


# ============================================================================
# Persistent On-Page Notes, Arrow Callouts & Lesen Mistake Bookmarks
# ============================================================================


@router.get("/documents/{doc_id}/notes")
def list_reader_notes_endpoint(
    doc_id: int,
    response: Response,
    page_num: Optional[int] = Query(default=None, ge=1),
):
    response.headers["Cache-Control"] = "no-store"
    items = list_reader_notes(doc_id, page_num=page_num)
    if items is None:
        raise HTTPException(status_code=404, detail="المستند غير موجود.")
    return {"doc_id": doc_id, "items": items, "total": len(items)}


@router.post("/documents/{doc_id}/notes")
def create_reader_note_endpoint(
    doc_id: int,
    req: ReaderNoteCreateRequest,
    response: Response,
):
    response.headers["Cache-Control"] = "no-store"
    try:
        created = create_reader_note(
            doc_id=doc_id,
            page_num=req.page_num,
            note_type=req.note_type,
            anchor_x=req.anchor_x,
            anchor_y=req.anchor_y,
            box_x=req.box_x,
            box_y=req.box_y,
            color=req.color,
            word_text=req.word_text,
            body=req.body,
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve)) from ve
    if not created:
        raise HTTPException(status_code=404, detail="المستند غير موجود.")
    return created


@router.patch("/notes/{note_id}")
def update_reader_note_endpoint(
    note_id: int,
    req: ReaderNoteUpdateRequest,
    response: Response,
):
    response.headers["Cache-Control"] = "no-store"
    try:
        updated = update_reader_note(
            note_id=note_id,
            body=req.body,
            color=req.color,
            box_x=req.box_x,
            box_y=req.box_y,
            anchor_x=req.anchor_x,
            anchor_y=req.anchor_y,
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve)) from ve
    if not updated:
        raise HTTPException(status_code=404, detail="الملحوظة غير موجودة.")
    return updated


@router.delete("/notes/{note_id}")
def delete_reader_note_endpoint(note_id: int, response: Response):
    response.headers["Cache-Control"] = "no-store"
    if not delete_reader_note(note_id):
        raise HTTPException(status_code=404, detail="الملحوظة غير موجودة.")
    return {"deleted": True, "id": note_id}


@router.get("/documents/{doc_id}/lesen-mistakes")
def list_reader_lesen_mistakes_endpoint(doc_id: int, response: Response):
    response.headers["Cache-Control"] = "no-store"
    try:
        items = list_lesen_mistakes(doc_id=doc_id)
        return {"doc_id": doc_id, "items": items, "total": len(items)}
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke.args[0] if ke.args else ke))


@router.post("/documents/{doc_id}/lesen-mistakes/toggle")
def toggle_reader_lesen_mistake_endpoint(
    doc_id: int,
    req: ReaderLesenMistakeToggleRequest,
    response: Response,
):
    response.headers["Cache-Control"] = "no-store"
    try:
        return toggle_lesen_mistake(
            doc_id=doc_id,
            analysis_id=req.analysis_id,
            q_num=req.q_num,
        )
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke.args[0] if ke.args else ke))
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))


@router.get("/documents/{doc_id}/ocr-batch/status")
def get_reader_ocr_batch_status_endpoint(doc_id: int):
    """Returns live progress of background batch OCR job."""
    try:
        return get_ocr_batch_status(doc_id=doc_id)
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke.args[0] if ke.args else ke))


@router.post("/documents/{doc_id}/ocr-batch/cancel")
def cancel_reader_ocr_batch_endpoint(doc_id: int):
    """Requests clean cancellation of active background batch OCR job."""
    try:
        return cancel_ocr_batch(doc_id=doc_id)
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke.args[0] if ke.args else ke))


# ============================================================================
# Goethe B2 Lesen Exam Coach & Zero-API JSON Bridge Endpoints
# ============================================================================


@router.get("/documents/{doc_id}/answer-key")
def get_reader_answer_key_endpoint(doc_id: int):
    """Returns attached official Lösungen metadata & parsed answers for a book."""
    try:
        return get_answer_key_for_document(doc_id=doc_id)
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke.args[0] if ke.args else ke))


@router.post("/documents/{doc_id}/answer-key")
async def upload_or_save_reader_answer_key_endpoint(doc_id: int, request: Request):
    """Parses a Lösungen PDF/TXT file OR pasted manual answers deterministically (Zero LLM calls)."""
    ctype = (request.headers.get("content-type") or "").lower()
    pdf_bytes: Optional[bytes] = None
    manual_text = ""
    source_name = ""

    if "application/json" in ctype:
        try:
            payload = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail="بيانات JSON غير صالحة لمفتاح الحل.") from exc
        if isinstance(payload, dict):
            manual_text = str(payload.get("manual_text") or "")
            source_name = str(payload.get("source_name") or "")
    elif "multipart/form-data" in ctype or "application/x-www-form-urlencoded" in ctype:
        form = await request.form()
        source_name = str(form.get("source_name") or "")
        manual_text = str(form.get("manual_text") or "")
        up_file = form.get("file")
        if up_file is not None and hasattr(up_file, "read"):
            raw_bytes = await up_file.read()
            fname = str(getattr(up_file, "filename", "") or "Lösungen")
            source_name = source_name or fname
            if fname.lower().endswith(".pdf"):
                pdf_bytes = raw_bytes
            else:
                manual_text = raw_bytes.decode("utf-8", errors="replace")
    else:
        raise HTTPException(status_code=400, detail="يرجى رفع ملف Lösungen PDF أو إرسال نص مفاتيح الحل.")

    try:
        return save_answer_key_for_document(
            doc_id=doc_id,
            source_name=source_name,
            pdf_bytes=pdf_bytes,
            manual_text=manual_text,
        )
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke.args[0] if ke.args else ke))
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as exc:
        logger.warning("Failed to parse Lösungen answer key: %s", exc)
        raise HTTPException(status_code=400, detail=f"تعذر قراءة ملف الحلول: {exc}")


@router.post("/documents/{doc_id}/lesen-prompt")
def generate_reader_lesen_prompt_endpoint(doc_id: int, req: ReaderLesenPromptRequest):
    """Generates a self-contained copyable B2 Lesen prompt (Zero LLM calls)."""
    try:
        return build_lesen_prompt(
            doc_id=doc_id,
            teil_num=req.teil_num,
            page_start=req.page_start,
            page_end=req.page_end,
            modelltest_num=req.modelltest_num,
            manual_answers=req.manual_answers,
        )
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke.args[0] if ke.args else ke))
    except FileNotFoundError as fnf:
        raise HTTPException(status_code=404, detail=str(fnf))
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))


@router.post("/documents/{doc_id}/lesen-import-json")
def import_reader_lesen_json_endpoint(doc_id: int, req: ReaderLesenImportJsonRequest):
    """Validates pasted external LLM JSON, fuzzy-matches quotes to PDF boxes, and persists."""
    try:
        return import_lesen_json(
            doc_id=doc_id,
            teil_num=req.teil_num,
            page_start=req.page_start,
            page_end=req.page_end,
            raw_json=req.raw_json,
            modelltest_num=req.modelltest_num,
        )
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke.args[0] if ke.args else ke))
    except FileNotFoundError as fnf:
        raise HTTPException(status_code=404, detail=str(fnf))
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))


@router.get("/documents/{doc_id}/lesen-analyses")
def list_reader_lesen_analyses_endpoint(doc_id: int):
    """Lists all permanently saved Lesen Teil analyses & highlights for a book (0ms offline)."""
    try:
        items = list_lesen_analyses(doc_id=doc_id)
        return {"doc_id": doc_id, "items": items, "total": len(items)}
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke.args[0] if ke.args else ke))


@router.delete("/lesen-analyses/{analysis_id}")
def delete_reader_lesen_analysis_endpoint(analysis_id: int):
    if not delete_lesen_analysis(analysis_id):
        raise HTTPException(status_code=404, detail="تحليل الجزء غير موجود.")
    return {"deleted": True, "id": analysis_id}


@router.post("/lesen-analyses/{analysis_id}/refresh-triggers")
def refresh_reader_lesen_triggers_endpoint(analysis_id: int, response: Response):
    """Auto-refreshes decisive trigger word boxes for already-saved Lesen analyses."""
    response.headers["Cache-Control"] = "no-store"
    try:
        return refresh_lesen_analysis_triggers(analysis_id=analysis_id)
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke.args[0] if ke.args else ke))
    except FileNotFoundError as fnf:
        raise HTTPException(status_code=404, detail=str(fnf))
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))


@router.get("/lesen-analyses/{analysis_id}/drawings")
def list_reader_lesen_drawings_endpoint(
    analysis_id: int,
    response: Response,
    section_key: Optional[str] = Query(default=None, max_length=64),
):
    response.headers["Cache-Control"] = "no-store"
    try:
        return list_lesen_drawings(analysis_id=analysis_id, section_key=section_key)
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke.args[0] if ke.args else ke))
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))


@router.post("/lesen-analyses/{analysis_id}/drawings")
def create_reader_lesen_drawing_endpoint(
    analysis_id: int,
    req: ReaderLesenDrawingCreateRequest,
    response: Response,
):
    response.headers["Cache-Control"] = "no-store"
    try:
        return create_lesen_drawing(
            analysis_id=analysis_id,
            section_key=req.section_key,
            tool=req.tool,
            color=req.color,
            stroke_width=req.stroke_width,
            opacity=req.opacity,
            points=req.points,
        )
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke.args[0] if ke.args else ke))
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))


@router.delete("/lesen-drawings/{drawing_id}")
def delete_reader_lesen_drawing_endpoint(drawing_id: int, response: Response):
    response.headers["Cache-Control"] = "no-store"
    if not delete_lesen_drawing(drawing_id=drawing_id):
        raise HTTPException(status_code=404, detail="الرسم غير موجود.")
    return {"deleted": True, "id": drawing_id}


@router.delete("/lesen-analyses/{analysis_id}/drawings")
def clear_reader_lesen_drawings_endpoint(
    analysis_id: int,
    response: Response,
    section_key: Optional[str] = Query(default=None, max_length=64),
):
    response.headers["Cache-Control"] = "no-store"
    try:
        deleted_count = clear_lesen_drawings(analysis_id=analysis_id, section_key=section_key)
        return {"deleted": deleted_count, "analysis_id": analysis_id}
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke.args[0] if ke.args else ke))
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))


@router.post("/documents/{doc_id}/lesen-analyze")
async def analyze_reader_lesen_groq_endpoint(doc_id: int, req: ReaderLesenPromptRequest):
    """Optional secondary Groq fallback analyzer (ZERO Gemini)."""
    try:
        return await analyze_lesen_with_groq(
            doc_id=doc_id,
            teil_num=req.teil_num,
            page_start=req.page_start,
            page_end=req.page_end,
            modelltest_num=req.modelltest_num,
            manual_answers=req.manual_answers,
        )
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke.args[0] if ke.args else ke))
    except FileNotFoundError as fnf:
        raise HTTPException(status_code=404, detail=str(fnf))
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except RuntimeError as re_err:
        raise HTTPException(status_code=503, detail=str(re_err))


@router.post("/lesen-analyses/{analysis_id}/ask")
async def ask_reader_lesen_question_endpoint(
    analysis_id: int,
    req: ReaderLesenAskRequest,
    response: Response,
):
    """Strictly grounded per-question B2 Lesen AI Tutor (Groq llama-3.3-70b-versatile, ZERO Gemini)."""
    response.headers["Cache-Control"] = "no-store"
    history_payload = (
        [{"role": h.role, "content": h.content} for h in req.history]
        if req.history
        else None
    )
    try:
        return await ask_lesen_question(
            analysis_id=analysis_id,
            q_num=req.q_num,
            question=req.question,
            history=history_payload,
        )
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke.args[0] if ke.args else ke))
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except LesenCoachServiceError as lse:
        raise HTTPException(status_code=lse.status_code, detail=str(lse))


@router.get("/lesen-analyses/{analysis_id}/card-notes")
def list_reader_lesen_card_notes_endpoint(analysis_id: int, response: Response):
    response.headers["Cache-Control"] = "no-store"
    try:
        return list_lesen_card_notes(analysis_id=analysis_id)
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke.args[0] if ke.args else ke))


@router.post("/lesen-analyses/{analysis_id}/card-notes")
def create_reader_lesen_card_note_endpoint(
    analysis_id: int,
    req: ReaderLesenCardNoteCreateRequest,
    response: Response,
):
    response.headers["Cache-Control"] = "no-store"
    try:
        return create_lesen_card_note(
            analysis_id=analysis_id,
            q_num=req.q_num,
            question_text=req.question_text,
            answer_text=req.answer_text,
        )
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke.args[0] if ke.args else ke))
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))


@router.patch("/lesen-card-notes/{note_id}")
def update_reader_lesen_card_note_endpoint(
    note_id: int,
    req: ReaderLesenCardNoteUpdateRequest,
    response: Response,
):
    response.headers["Cache-Control"] = "no-store"
    try:
        return update_lesen_card_note(note_id=note_id, answer_text=req.answer_text)
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke.args[0] if ke.args else ke))
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))


@router.delete("/lesen-card-notes/{note_id}")
def delete_reader_lesen_card_note_endpoint(note_id: int, response: Response):
    response.headers["Cache-Control"] = "no-store"
    if not delete_lesen_card_note(note_id=note_id):
        raise HTTPException(status_code=404, detail="الملحوظة غير موجودة.")
    return {"deleted": True, "id": note_id}


# ============================================================================
# Persistent On-Page Notes, Arrow Callouts & Lesen Mistake Bookmarks
# ============================================================================


@router.get("/documents/{doc_id}/notes")
def list_reader_notes_endpoint(
    doc_id: int,
    response: Response,
    page_num: Optional[int] = Query(default=None, ge=1),
):
    response.headers["Cache-Control"] = "no-store"
    items = list_reader_notes(doc_id, page_num=page_num)
    if items is None:
        raise HTTPException(status_code=404, detail="المستند غير موجود.")
    return {"doc_id": doc_id, "items": items, "total": len(items)}


@router.post("/documents/{doc_id}/notes")
def create_reader_note_endpoint(
    doc_id: int,
    req: ReaderNoteCreateRequest,
    response: Response,
):
    response.headers["Cache-Control"] = "no-store"
    try:
        created = create_reader_note(
            doc_id=doc_id,
            page_num=req.page_num,
            note_type=req.note_type,
            anchor_x=req.anchor_x,
            anchor_y=req.anchor_y,
            box_x=req.box_x,
            box_y=req.box_y,
            color=req.color,
            word_text=req.word_text,
            body=req.body,
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve)) from ve
    if not created:
        raise HTTPException(status_code=404, detail="المستند غير موجود.")
    return created


@router.patch("/notes/{note_id}")
def update_reader_note_endpoint(
    note_id: int,
    req: ReaderNoteUpdateRequest,
    response: Response,
):
    response.headers["Cache-Control"] = "no-store"
    try:
        updated = update_reader_note(
            note_id=note_id,
            body=req.body,
            color=req.color,
            box_x=req.box_x,
            box_y=req.box_y,
            anchor_x=req.anchor_x,
            anchor_y=req.anchor_y,
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve)) from ve
    if not updated:
        raise HTTPException(status_code=404, detail="الملحوظة غير موجودة.")
    return updated


@router.delete("/notes/{note_id}")
def delete_reader_note_endpoint(note_id: int, response: Response):
    response.headers["Cache-Control"] = "no-store"
    if not delete_reader_note(note_id):
        raise HTTPException(status_code=404, detail="الملحوظة غير موجودة.")
    return {"deleted": True, "id": note_id}


@router.get("/documents/{doc_id}/lesen-mistakes")
def list_reader_lesen_mistakes_endpoint(doc_id: int, response: Response):
    response.headers["Cache-Control"] = "no-store"
    try:
        items = list_lesen_mistakes(doc_id=doc_id)
        return {"doc_id": doc_id, "items": items, "total": len(items)}
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke.args[0] if ke.args else ke))


@router.post("/documents/{doc_id}/lesen-mistakes/toggle")
def toggle_reader_lesen_mistake_endpoint(
    doc_id: int,
    req: ReaderLesenMistakeToggleRequest,
    response: Response,
):
    response.headers["Cache-Control"] = "no-store"
    try:
        return toggle_lesen_mistake(
            doc_id=doc_id,
            analysis_id=req.analysis_id,
            q_num=req.q_num,
        )
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke.args[0] if ke.args else ke))
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
