"""API router for Sentence Memorizer (`حفظ الجمل`)."""

import logging
from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.services.gemini_keys import GeminiRateLimitError
from app.services.sentence_memorizer import (
    ALLOWED_SPLIT_MODES,
    create_memory_sentence,
    delete_memory_sentence,
    list_memory_sentences,
    split_or_get_cached_sentence,
)

router = APIRouter(prefix="/api", tags=["memory-sentences"])
logger = logging.getLogger(__name__)


class CreateMemorySentenceRequest(BaseModel):
    text_de: str = Field(..., min_length=1, max_length=3500)
    split_mode: Optional[str] = "natural"
    tag: Optional[str] = ""


class SwitchSplitModeRequest(BaseModel):
    split_mode: str


@router.get("/memory-sentences")
def get_memory_sentences_endpoint():
    """Returns all saved memory sentences newest-first (0ms, zero API calls)."""
    items = list_memory_sentences()
    return {"items": items, "total": len(items)}


@router.post("/memory-sentences")
def create_memory_sentence_endpoint(req: CreateMemorySentenceRequest):
    """Splits text deterministically, translates + builds contextual glossary in 1 LLM call, and saves."""
    clean_mode = (req.split_mode or "natural").strip().lower()
    if clean_mode not in ALLOWED_SPLIT_MODES:
        raise HTTPException(status_code=400, detail=f"Unsupported split_mode: {req.split_mode}")
    try:
        return create_memory_sentence(
            text_de=req.text_de,
            split_mode=clean_mode,
            tag=req.tag or "",
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except GeminiRateLimitError as rle:
        raise HTTPException(status_code=429, detail=str(rle))
    except Exception as exc:
        logger.warning("Failed to create memory sentence: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc))


@router.post("/memory-sentences/{sentence_id}/split")
def switch_memory_sentence_split_endpoint(sentence_id: int, req: SwitchSplitModeRequest):
    """Switches split mode (returns instantly in 0ms if cached, else translates chunks once & caches)."""
    clean_mode = (req.split_mode or "").strip().lower()
    if clean_mode not in ALLOWED_SPLIT_MODES:
        raise HTTPException(status_code=400, detail=f"Unsupported split_mode: {req.split_mode}")
    try:
        return split_or_get_cached_sentence(sentence_id=sentence_id, split_mode=clean_mode)
    except KeyError:
        raise HTTPException(status_code=404, detail="Memory sentence not found")
    except GeminiRateLimitError as rle:
        raise HTTPException(status_code=429, detail=str(rle))
    except Exception as exc:
        logger.warning("Failed to switch split mode for sentence_id=%s: %s", sentence_id, exc)
        raise HTTPException(status_code=503, detail=str(exc))


@router.delete("/memory-sentences/{sentence_id}")
def delete_memory_sentence_endpoint(sentence_id: int):
    """Deletes a saved memory sentence and its cached split modes."""
    deleted = delete_memory_sentence(sentence_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Memory sentence not found")
    return {"deleted": True, "id": sentence_id}
