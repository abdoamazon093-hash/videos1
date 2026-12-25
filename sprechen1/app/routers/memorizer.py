"""API router for Sentence Memorizer (`حفظ الجمل`)."""

import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, Field

from app.services.gemini_keys import GeminiRateLimitError
from app.services.sentence_memorizer import (
    ALLOWED_SPLIT_MODES,
    create_memory_sentence,
    create_or_update_sentence_highlight,
    delete_memory_sentence,
    delete_sentence_highlight,
    edit_memory_sentence,
    list_memory_sentences,
    list_sentence_highlights,
    split_or_get_cached_sentence,
    update_sentence_highlight_color,
)

router = APIRouter(prefix="/api", tags=["memory-sentences"])
logger = logging.getLogger(__name__)


class CreateMemorySentenceRequest(BaseModel):
    text_de: str = Field(..., min_length=1, max_length=3500)
    split_mode: Optional[str] = "manual"
    tag: Optional[str] = ""


class EditMemorySentenceRequest(BaseModel):
    raw_text_de: str = Field(..., min_length=1, max_length=3500)
    tag: Optional[str] = None


class SwitchSplitModeRequest(BaseModel):
    split_mode: str


class CreateMemoryHighlightRequest(BaseModel):
    target_scope: str = "full"
    chunk_index: int = -1
    start_offset: int = Field(..., ge=0)
    end_offset: int = Field(..., gt=0)
    selected_text: str = Field(default="", max_length=3500)
    color: str = Field(default="yellow", min_length=1, max_length=24)


class UpdateMemoryHighlightRequest(BaseModel):
    color: str = Field(..., min_length=1, max_length=24)


@router.get("/memory-sentences")
def get_memory_sentences_endpoint():
    """Returns all saved memory sentences newest-first (0ms, zero API calls)."""
    items = list_memory_sentences()
    return {"items": items, "total": len(items)}


@router.post("/memory-sentences")
def create_memory_sentence_endpoint(req: CreateMemorySentenceRequest):
    """Saves manual line-by-line (or preset) split sentence + translation + contextual glossary."""
    clean_mode = (req.split_mode or "manual").strip().lower()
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


@router.put("/memory-sentences/{sentence_id}/edit")
def edit_memory_sentence_endpoint(sentence_id: int, req: EditMemorySentenceRequest):
    """Unlimited re-splitting or text editing (reuses unchanged lines, full translation & glossary when text is identical)."""
    try:
        return edit_memory_sentence(
            sentence_id=sentence_id,
            raw_text_de=req.raw_text_de,
            tag=req.tag,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="Memory sentence not found")
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except GeminiRateLimitError as rle:
        raise HTTPException(status_code=429, detail=str(rle))
    except Exception as exc:
        logger.warning("Failed to edit memory sentence_id=%s: %s", sentence_id, exc)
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


@router.get("/memory-sentences/{sentence_id}/highlights")
def list_memory_sentence_highlights_endpoint(sentence_id: int, response: Response):
    response.headers["Cache-Control"] = "no-store"
    items = list_sentence_highlights(sentence_id)
    if items is None:
        raise HTTPException(status_code=404, detail="Memory sentence not found")
    return {"sentence_id": sentence_id, "items": items, "total": len(items)}


@router.post("/memory-sentences/{sentence_id}/highlights")
def create_memory_sentence_highlight_endpoint(
    sentence_id: int,
    req: CreateMemoryHighlightRequest,
    response: Response,
):
    response.headers["Cache-Control"] = "no-store"
    try:
        return create_or_update_sentence_highlight(
            sentence_id=sentence_id,
            target_scope=req.target_scope,
            chunk_index=req.chunk_index,
            start_offset=req.start_offset,
            end_offset=req.end_offset,
            selected_text=req.selected_text,
            color=req.color,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="Memory sentence not found")
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))


@router.patch("/memory-sentences/highlights/{highlight_id}")
def update_memory_sentence_highlight_endpoint(
    highlight_id: int,
    req: UpdateMemoryHighlightRequest,
    response: Response,
):
    response.headers["Cache-Control"] = "no-store"
    try:
        updated = update_sentence_highlight_color(highlight_id=highlight_id, color=req.color)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    if not updated:
        raise HTTPException(status_code=404, detail="Highlight not found")
    return updated


@router.delete("/memory-sentences/highlights/{highlight_id}")
def delete_memory_sentence_highlight_endpoint(highlight_id: int, response: Response):
    response.headers["Cache-Control"] = "no-store"
    deleted = delete_sentence_highlight(highlight_id=highlight_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Highlight not found")
    return deleted
