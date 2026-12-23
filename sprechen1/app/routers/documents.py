import json
import logging
from typing import List, Dict, Any
from fastapi import APIRouter, HTTPException
from app.db import get_db

router = APIRouter(prefix="/api/documents", tags=["documents"])
logger = logging.getLogger(__name__)


@router.get("", response_model=List[Dict[str, Any]])
def list_documents():
    """Lists all available documents/books with stats."""
    with get_db() as conn:
        rows = conn.execute("""
            SELECT d.id, d.title, d.filename, d.file_type, d.total_words,
                   COALESCE(d.doc_format, 'standard') as doc_format,
                   COALESCE(d.glossar_meta_json, '') as glossar_meta_json,
                   d.created_at,
                   COUNT(CASE WHEN p.is_learned = 1 THEN 1 END) as learned_count,
                   COUNT(CASE WHEN p.is_review = 1 THEN 1 END) as review_count,
                   COUNT(CASE WHEN COALESCE(TRIM(w.arabic), '') != '' THEN 1 END) as translated_count,
                   COUNT(CASE WHEN COALESCE(TRIM(w.rich_card_json), '') != '' THEN 1 END) as enriched_count
            FROM documents d
            LEFT JOIN vocabulary_words w ON d.id = w.document_id
            LEFT JOIN user_progress p ON w.id = p.word_id
            GROUP BY d.id
            ORDER BY d.id ASC
        """).fetchall()

        out = []
        for r in rows:
            raw_gm = r["glossar_meta_json"] or ""
            try:
                glossar_meta = json.loads(raw_gm) if raw_gm else None
            except Exception:
                glossar_meta = None
            out.append({
                "id": r["id"],
                "title": r["title"],
                "filename": r["filename"],
                "file_type": r["file_type"],
                "total_words": r["total_words"],
                "doc_format": r["doc_format"] or "standard",
                "glossar_meta": glossar_meta,
                "created_at": r["created_at"],
                "learned_count": r["learned_count"],
                "review_count": r["review_count"],
                "translated_count": r["translated_count"],
                "enriched_count": r["enriched_count"],
            })
        return out


@router.get("/{document_id}")
def get_document(document_id: int):
    with get_db() as conn:
        row = conn.execute("SELECT * FROM documents WHERE id = ?", (document_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Document not found")
        return dict(row)


@router.get("/{document_id}/enrichment-status")
def get_document_enrichment_progress(document_id: int):
    from app.services.doc_enricher import get_document_enrichment_status
    with get_db() as conn:
        row = conn.execute("SELECT id FROM documents WHERE id = ?", (document_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Document not found")
    return get_document_enrichment_status(document_id)


@router.delete("/{document_id}")
def delete_document(document_id: int):
    with get_db() as conn:
        row = conn.execute("SELECT id, title, filename FROM documents WHERE id = ?", (document_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Document not found")
        if document_id == 1 or row["filename"] == "__smart_clipboard__":
            raise HTTPException(status_code=400, detail="لا يمكن حذف المستندات الأساسية للنظام أو الحافظة الذكية.")
        conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))
        return {"status": "success", "message": f"Document {document_id} deleted."}
