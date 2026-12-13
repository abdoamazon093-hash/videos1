"""API router for B2 Vocabulary Extractor from arbitrary German text."""

import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

from app.services.b2_extractor import (
    build_content_disposition,
    build_export_payload,
    create_document_from_extracted,
    extract_b2_vocabulary,
)
from app.services.gemini_keys import GeminiRateLimitError

router = APIRouter(prefix="/api/b2-extractor", tags=["b2-extractor"])
logger = logging.getLogger(__name__)


class ExtractB2Request(BaseModel):
    text_de: str = Field(..., min_length=1, max_length=25000)
    include_b1_plus: bool = True
    include_c1: bool = True
    levels: Optional[List[str]] = None


class CreateB2DocumentRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=160)
    items: List[Dict[str, Any]]
    enrich_cards: bool = True


class ExportB2Request(BaseModel):
    title: str = "B2_Vocabulary"
    format: str = "csv"
    items: List[Dict[str, Any]]


@router.post("/extract")
def extract_b2_endpoint(req: ExtractB2Request):
    """Extracts CEFR B2 vocabulary from arbitrary German text and marks duplicates in sprechen.db."""
    try:
        return extract_b2_vocabulary(
            text_de=req.text_de,
            include_b1_plus=req.include_b1_plus,
            include_c1=req.include_c1,
            levels=req.levels,
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except GeminiRateLimitError as rle:
        raise HTTPException(status_code=429, detail=str(rle))
    except Exception as exc:
        logger.warning("B2 extraction failed: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc))


@router.post("/create-document")
def create_b2_document_endpoint(req: CreateB2DocumentRequest):
    """Creates a new Vocab Tutor document from extracted words and optionally enriches cards in batches of 5."""
    try:
        return create_document_from_extracted(
            title=req.title,
            items=req.items,
            enrich_cards=req.enrich_cards,
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except GeminiRateLimitError as rle:
        raise HTTPException(status_code=429, detail=str(rle))
    except Exception as exc:
        logger.warning("B2 document creation failed: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc))


@router.post("/export")
def export_b2_endpoint(req: ExportB2Request):
    """Exports extracted B2 items as UTF-8-BOM CSV (Excel-safe Arabic) or clean TXT."""
    try:
        payload, media_type, fname = build_export_payload(
            title=req.title,
            fmt=req.format,
            items=req.items,
        )
        return Response(
            content=payload,
            media_type=media_type,
            headers={
                "Content-Disposition": build_content_disposition(fname),
                "Cache-Control": "no-store",
            },
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
