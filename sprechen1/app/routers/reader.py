"""API router for Interactive PDF & DOCX Document Reader (`القراءة والكتب`)."""

from __future__ import annotations

import logging
import re
import uuid
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.services.reader_service import (
    ALLOWED_READER_EXTENSIONS,
    MAX_READER_UPLOAD_BYTES,
    UPLOAD_CHUNK_BYTES,
    create_reader_highlight,
    delete_reader_document,
    delete_reader_highlight,
    get_reader_document,
    get_reader_document_file,
    get_reader_files_dir,
    list_reader_documents,
    list_reader_highlights,
    save_uploaded_reader_document,
    translate_reader_passage,
    update_reader_document_state,
    update_reader_highlight,
)

router = APIRouter(prefix="/api/reader", tags=["reader"])
logger = logging.getLogger(__name__)


class ReaderStateUpdateRequest(BaseModel):
    last_page: Optional[int] = Field(default=None, ge=1)
    last_zoom: Optional[float] = Field(default=None, ge=0.25, le=4.0)


class ReaderHighlightCreateRequest(BaseModel):
    page_num: int = Field(default=1, ge=1)
    color: str = Field(default="yellow")
    selected_text: str = Field(..., min_length=1, max_length=4000)
    rects_json: Any
    note: str = Field(default="", max_length=1000)


class ReaderHighlightUpdateRequest(BaseModel):
    color: Optional[str] = None
    note: Optional[str] = Field(default=None, max_length=1000)


class ReaderPassageTranslateRequest(BaseModel):
    text_de: str = Field(..., min_length=1, max_length=4000)
    context_de: Optional[str] = Field(default="", max_length=4000)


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
    """Silently saves last opened page & zoom level."""
    updated = update_reader_document_state(doc_id, last_page=req.last_page, last_zoom=req.last_zoom)
    if not updated:
        raise HTTPException(status_code=404, detail="المستند غير موجود.")
    return updated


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
