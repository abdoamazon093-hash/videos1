"""API router for customizable async MP3 playlist export."""

from __future__ import annotations

import logging
from typing import List, Literal, Optional, Union

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator

from app.services.tts_export import (
    DEFAULT_AR_VOICE,
    DEFAULT_DE_VOICE,
    MAX_EXPORT_ITEMS,
    ExportItemPayload,
    ExportMp3Config,
    cancel_export_mp3_job,
    get_export_mp3_job,
    normalize_tts_rate,
    start_export_mp3_job,
)

logger = logging.getLogger("tts_export_router")

router = APIRouter(tags=["tts-export"])

NO_STORE_HEADERS = {
    "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
    "Pragma": "no-cache",
    "Expires": "0",
}


class TtsExportItemIn(BaseModel):
    word: str
    arabic: Optional[str] = ""
    example_de: Optional[str] = ""

    @field_validator("word")
    @classmethod
    def _word_non_empty(cls, v: str) -> str:
        clean = (v or "").strip()
        if not clean:
            raise ValueError("يجب أن تحتوي كل كلمة على نص ألماني غير فارغ.")
        return clean


class TtsExportMp3Request(BaseModel):
    items: List[TtsExportItemIn] = Field(..., min_length=1, max_length=MAX_EXPORT_ITEMS)
    repeat_count: int = Field(default=2, ge=1, le=10)
    silence_seconds: float = Field(default=2.0, ge=0.5, le=30.0)
    between_words_silence: Optional[float] = Field(default=None, ge=0.5, le=30.0)
    include_arabic: bool = False
    arabic_position: Literal["after", "before"] = "after"
    include_example: bool = False
    rate: Union[str, float, int] = 1.0
    voice_de: Optional[str] = DEFAULT_DE_VOICE
    voice_ar: Optional[str] = DEFAULT_AR_VOICE
    filename_label: Optional[str] = ""


def _resolve_url_prefix(request: Request) -> str:
    if request.url.path.startswith("/vocab/api/"):
        return "/vocab/api/tts/export-mp3"
    return "/api/tts/export-mp3"


@router.post("/api/tts/export-mp3")
@router.post("/vocab/api/tts/export-mp3")
async def start_tts_mp3_export(payload: TtsExportMp3Request):
    try:
        normalize_tts_rate(payload.rate)
        cfg = ExportMp3Config(
            items=[
                ExportItemPayload(
                    word=it.word,
                    arabic=(it.arabic or "").strip(),
                    example_de=(it.example_de or "").strip(),
                )
                for it in payload.items
            ],
            repeat_count=payload.repeat_count,
            silence_seconds=float(payload.silence_seconds),
            between_words_silence=(
                float(payload.between_words_silence)
                if payload.between_words_silence is not None
                else None
            ),
            include_arabic=bool(payload.include_arabic),
            arabic_position=payload.arabic_position,
            include_example=bool(payload.include_example),
            rate=payload.rate,
            voice_de=(payload.voice_de or DEFAULT_DE_VOICE).strip() or DEFAULT_DE_VOICE,
            voice_ar=(payload.voice_ar or DEFAULT_AR_VOICE).strip() or DEFAULT_AR_VOICE,
            filename_label=(payload.filename_label or "").strip(),
        )
        job = start_export_mp3_job(cfg)
        return JSONResponse(
            content={
                "job_id": job.job_id,
                "total": job.total,
                "status": job.status,
                "filename": job.filename,
            },
            headers=NO_STORE_HEADERS,
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except RuntimeError as re_err:
        raise HTTPException(status_code=503, detail=str(re_err))


@router.get("/api/tts/export-mp3/{job_id}/status")
@router.get("/vocab/api/tts/export-mp3/{job_id}/status")
async def get_tts_mp3_export_status(job_id: str, request: Request):
    job = get_export_mp3_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="مهمة تجهيز الصوت غير موجودة.")
    return JSONResponse(
        content=job.to_status_dict(url_prefix=_resolve_url_prefix(request)),
        headers=NO_STORE_HEADERS,
    )


@router.post("/api/tts/export-mp3/{job_id}/cancel")
@router.post("/vocab/api/tts/export-mp3/{job_id}/cancel")
async def cancel_tts_mp3_export(job_id: str, request: Request):
    job = cancel_export_mp3_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="مهمة تجهيز الصوت غير موجودة.")
    return JSONResponse(
        content=job.to_status_dict(url_prefix=_resolve_url_prefix(request)),
        headers=NO_STORE_HEADERS,
    )


@router.get("/api/tts/export-mp3/{job_id}/download")
@router.get("/vocab/api/tts/export-mp3/{job_id}/download")
async def download_tts_mp3_export(job_id: str):
    job = get_export_mp3_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="مهمة تجهيز الصوت غير موجودة.")
    if job.status != "done" or not job.file_path or not job.file_path.is_file():
        raise HTTPException(status_code=409, detail="ملف الصوت غير جاهز بعد.")
    return FileResponse(
        path=str(job.file_path),
        media_type="audio/mpeg",
        filename=job.filename,
        headers=NO_STORE_HEADERS,
    )
