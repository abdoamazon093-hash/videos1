"""API router for Goethe Audio Silence Trimmer (`صوتيات جوتة`)."""

import logging
import re
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from app.services.audio_trimmer import (
    ALLOWED_AUDIO_EXTENSIONS,
    DEFAULT_WHISPER_MODEL,
    MAX_UPLOAD_BYTES,
    cancel_playlist_job,
    delete_trimmed_audio_item,
    extract_vocab_for_trimmed_audio,
    get_active_playlist_job_state,
    get_audio_trimmer_dir,
    get_cached_audio_vocab,
    get_cached_transcript,
    get_playlist_job,
    get_trimmed_audio_item,
    list_trimmed_audio_items,
    preview_youtube_playlist,
    process_uploaded_audio,
    process_youtube_audio,
    reprocess_trimmed_audio,
    start_playlist_job,
    start_resume_pending_job,
    transcribe_trimmed_audio,
)
from app.services.gemini_keys import GeminiRateLimitError

router = APIRouter(prefix="/api/audio-trimmer", tags=["audio-trimmer"])
logger = logging.getLogger(__name__)


class YouTubeTrimRequest(BaseModel):
    url: str
    title: Optional[str] = ""
    min_silence_sec: float = 2.0
    keep_silence_sec: float = 0.7
    noise_db: int = -35


class ReprocessTrimRequest(BaseModel):
    min_silence_sec: float = 2.0
    keep_silence_sec: float = 0.7
    noise_db: int = -35


class TranscribeRequest(BaseModel):
    force: bool = False
    model: str = DEFAULT_WHISPER_MODEL


class ExtractAudioVocabRequest(BaseModel):
    force: bool = False
    levels: Optional[List[str]] = None


class PlaylistPreviewRequest(BaseModel):
    url: str


class PlaylistStartJobRequest(BaseModel):
    playlist_title: Optional[str] = "قائمة تشغيل يوتيوب"
    videos: List[Dict[str, Any]]
    run_trim: bool = True
    run_transcribe: bool = True
    run_extract_vocab: bool = True
    delete_raw_after_trim: bool = True
    min_silence_sec: float = 2.0
    keep_silence_sec: float = 0.7
    noise_db: int = -35


@router.get("/items")
def list_audio_trimmer_items_endpoint():
    """Lists all processed Goethe audio items newest-first (0ms)."""
    items = list_trimmed_audio_items()
    return {"items": items, "total": len(items)}


@router.post("/process-upload")
async def process_audio_upload_endpoint(
    file: UploadFile = File(...),
    title: Optional[str] = Form(default=""),
    min_silence_sec: float = Form(default=2.0),
    keep_silence_sec: float = Form(default=0.7),
    noise_db: int = Form(default=-35),
):
    """Receives audio/video upload (up to 200MB), trims long silences via FFmpeg, and saves to library."""
    orig_name = file.filename or "audio.mp3"
    ext = Path(orig_name).suffix.lower()
    if ext not in ALLOWED_AUDIO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"صيغة الملف غير مدعومة ({ext}). الصيغ المدعومة: MP3, WAV, M4A, OGG, AAC, MP4, WEBM, MKV",
        )

    storage_dir = get_audio_trimmer_dir()
    temp_path = storage_dir / f"tmp_{uuid.uuid4().hex[:10]}{ext}"
    total_read = 0
    try:
        with open(temp_path, "wb") as out_f:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_read += len(chunk)
                if total_read > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="حجم الملف أكبر من الحد الأقصى المسموح (200 ميجابايت).")
                out_f.write(chunk)
        if total_read == 0:
            raise HTTPException(status_code=400, detail="الملف المرفوع فارغ.")

        return process_uploaded_audio(
            raw_file_path=temp_path,
            original_name=orig_name,
            title=title or "",
            min_silence_sec=min_silence_sec,
            keep_silence_sec=keep_silence_sec,
            noise_db=noise_db,
        )
    except HTTPException:
        temp_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        temp_path.unlink(missing_ok=True)
        logger.warning("Audio upload trim failed: %s", exc)
        raise HTTPException(status_code=400, detail=str(exc))
    finally:
        try:
            await file.close()
        except Exception:
            pass


@router.post("/process-youtube")
def process_youtube_audio_endpoint(req: YouTubeTrimRequest):
    """Downloads best audio stream from YouTube via yt-dlp, trims long silences via FFmpeg, and saves."""
    try:
        return process_youtube_audio(
            url=req.url,
            title=req.title or "",
            min_silence_sec=req.min_silence_sec,
            keep_silence_sec=req.keep_silence_sec,
            noise_db=req.noise_db,
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as exc:
        logger.warning("YouTube audio trim failed: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc))


@router.post("/items/{item_id}/reprocess")
def reprocess_audio_item_endpoint(item_id: int, req: ReprocessTrimRequest):
    """Re-trims the saved original audio file with updated silence settings (no re-upload/download needed)."""
    try:
        return reprocess_trimmed_audio(
            item_id,
            min_silence_sec=req.min_silence_sec,
            keep_silence_sec=req.keep_silence_sec,
            noise_db=req.noise_db,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="الملف غير موجود.")
    except FileNotFoundError as fnf:
        raise HTTPException(status_code=404, detail=str(fnf))
    except Exception as exc:
        logger.warning("Audio reprocess failed for id=%s: %s", item_id, exc)
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/items/{item_id}/audio")
def stream_trimmed_audio_endpoint(
    item_id: int,
    download: int = Query(default=0),
):
    """Streams trimmed MP3 with Byte Range seeking support (200/206) or triggers MP3 download."""
    item = get_trimmed_audio_item(item_id)
    if not item:
        raise HTTPException(status_code=404, detail="الملف غير موجود.")
    out_path = get_audio_trimmer_dir() / item["output_filename"]
    if not out_path.is_file():
        raise HTTPException(status_code=404, detail="ملف MP3 المخرج غير موجود على القرص.")

    safe_name = re.sub(r'[\\/:*?"<>|]+', "_", item["title"]).strip() or f"goethe_audio_{item_id}"
    if not safe_name.lower().endswith(".mp3"):
        safe_name += ".mp3"

    if download:
        return FileResponse(
            path=str(out_path),
            media_type="audio/mpeg",
            filename=safe_name,
            headers={"Cache-Control": "no-store"},
        )
    return FileResponse(
        path=str(out_path),
        media_type="audio/mpeg",
        headers={"Cache-Control": "no-store"},
    )


@router.delete("/items/{item_id}")
def delete_audio_trimmer_item_endpoint(item_id: int):
    """Deletes DB record and both original & trimmed files from local disk."""
    deleted = delete_trimmed_audio_item(item_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="الملف غير موجود.")
    return {"deleted": True, "id": item_id}


@router.get("/items/{item_id}/transcript")
def get_audio_transcript_endpoint(item_id: int):
    """Returns permanently cached word-level German transcript from SQLite (0ms, zero API calls)."""
    item = get_trimmed_audio_item(item_id)
    if not item:
        raise HTTPException(status_code=404, detail="الملف غير موجود.")
    cached = get_cached_transcript(item_id)
    if not cached:
        return {
            "has_transcript": False,
            "audio_item_id": item_id,
            "language": "de",
            "full_text": "",
            "segments": [],
            "words": [],
            "provider": "",
            "created_at": "",
        }
    return cached


@router.post("/items/{item_id}/transcribe")
def transcribe_audio_item_endpoint(item_id: int, req: Optional[TranscribeRequest] = None):
    """Generates and permanently caches word-level transcript for the trimmed audio via Groq Whisper."""
    payload = req or TranscribeRequest()
    try:
        return transcribe_trimmed_audio(
            item_id,
            force=bool(payload.force),
            model=payload.model or DEFAULT_WHISPER_MODEL,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="الملف غير موجود.")
    except FileNotFoundError as fnf:
        raise HTTPException(status_code=404, detail=str(fnf))
    except Exception as exc:
        msg = str(exc)
        status = 429 if ("الحد المؤقت" in msg or "429" in msg) else 503
        logger.warning("Audio transcribe failed for id=%s: %s", item_id, msg)
        raise HTTPException(status_code=status, detail=msg)


@router.get("/items/{item_id}/vocab")
def get_audio_vocab_endpoint(item_id: int):
    """Returns cached B1+/B2/C1 vocabulary for this audio item from SQLite in 0ms."""
    item = get_trimmed_audio_item(item_id)
    if not item:
        raise HTTPException(status_code=404, detail="الملف غير موجود.")
    cached = get_cached_audio_vocab(item_id)
    if not cached:
        return {
            "has_vocab": False,
            "audio_item_id": item_id,
            "items": [],
            "total_extracted": 0,
            "new_count": 0,
            "duplicate_count": 0,
            "provider": "",
            "created_at": "",
        }
    return cached


@router.post("/items/{item_id}/extract-vocab")
def extract_audio_vocab_endpoint(item_id: int, req: Optional[ExtractAudioVocabRequest] = None):
    """Extracts and permanently caches high-level (C1/B2/B1+) vocabulary from the audio transcript."""
    payload = req or ExtractAudioVocabRequest()
    try:
        return extract_vocab_for_trimmed_audio(
            item_id,
            force=bool(payload.force),
            levels=payload.levels,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="الملف غير موجود.")
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except GeminiRateLimitError as rle:
        raise HTTPException(status_code=429, detail=str(rle))
    except Exception as exc:
        logger.warning("Audio vocab extract failed for id=%s: %s", item_id, exc)
        raise HTTPException(status_code=503, detail=str(exc))


@router.post("/playlist-preview")
def preview_youtube_playlist_endpoint(req: PlaylistPreviewRequest):
    """Fast flat preview of a real YouTube playlist (capped at 100, rejects Mix playlists, deduplicates vs library)."""
    try:
        return preview_youtube_playlist(req.url)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as exc:
        logger.warning("Playlist preview failed: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc))


@router.post("/playlist-jobs")
def start_playlist_job_endpoint(req: PlaylistStartJobRequest):
    """Starts a single sequential background batch job for selected playlist videos."""
    try:
        return start_playlist_job(
            playlist_title=req.playlist_title or "قائمة تشغيل يوتيوب",
            videos=req.videos,
            run_trim=req.run_trim,
            run_transcribe=req.run_transcribe,
            run_extract_vocab=req.run_extract_vocab,
            delete_raw_after_trim=req.delete_raw_after_trim,
            min_silence_sec=req.min_silence_sec,
            keep_silence_sec=req.keep_silence_sec,
            noise_db=req.noise_db,
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except RuntimeError as conflict_exc:
        raise HTTPException(status_code=409, detail=str(conflict_exc))
    except Exception as exc:
        logger.warning("Playlist job start failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))


@router.get("/playlist-jobs/active")
def get_active_playlist_job_endpoint():
    """Returns currently running (or most recent) playlist job and pending-resume count."""
    return get_active_playlist_job_state()


@router.get("/playlist-jobs/{job_id}")
def get_playlist_job_endpoint(job_id: int):
    """Returns live progress and per-video status for a specific playlist job."""
    job = get_playlist_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="المهمة غير موجودة.")
    return job


@router.post("/playlist-jobs/{job_id}/cancel")
def cancel_playlist_job_endpoint(job_id: int):
    """Requests safe cancellation of an active playlist job after/before current step."""
    try:
        return cancel_playlist_job(job_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="المهمة غير موجودة.")


@router.post("/items/resume-pending")
def resume_pending_audio_items_endpoint():
    """Queues all library items marked rate_limited_pending for sequential transcript/vocab completion."""
    try:
        return start_resume_pending_job()
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except RuntimeError as conflict_exc:
        raise HTTPException(status_code=409, detail=str(conflict_exc))
    except Exception as exc:
        logger.warning("Resume pending failed: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc))
