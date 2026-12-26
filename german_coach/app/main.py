import asyncio
import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager, suppress

logger = logging.getLogger(__name__)
from typing import Any, Dict, List, Optional
from fastapi import BackgroundTasks, Body, FastAPI, File, Form, HTTPException, Path, Query, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.config import BASE_DIR, GROQ_API_KEY, GROQ_WHISPER_MODEL, MYMEMORY_EMAIL, VOCAB_URL, get_env_status
from app.fast_media import (
    get_or_create_tts_audio,
    quick_translate_de_to_ar,
    transcribe_audio_groq,
    translate_text_fast,
)
from app.db import (
    bulk_import_clips,
    bulk_insert_turns,
    check_db_health,
    clear_ai_chat,
    clear_clips,
    clear_turns,
    delete_clip,
    delete_turn,
    get_ai_chat,
    get_cached_correction,
    get_cached_word,
    get_clip_by_id,
    get_clips,
    get_history,
    get_radar_stats,
    get_turns,
    init_db,
    normalize_cache_key,
    rename_or_merge_clip,
    save_ai_chat,
    save_clip,
    save_correction,
    save_turn,
    set_cached_correction,
    set_cached_word,
    update_clip,
    update_clip_special_by_text,
    update_correction_details,
)
from app.gemini_keys import (
    RATE_LIMIT_ARABIC_MSG,
    SERVICE_UNAVAILABLE_ARABIC_MSG,
    GeminiRateLimitError,
    is_live_priority_active,
    is_model_unavailable_error,
    is_rate_limit_error,
)
from app.gemini_service import (
    GeminiKeyMissingError,
    GeminiServiceError,
    analyze_usage_batch,
    ask_assistant,
    correct_sentence,
    explain_clip,
    explain_word,
    generate_correction_details,
    is_usage_meta_valid_v6,
    iter_fast_correction_chunks,
    normalize_usage_meta,
    parse_fast_stream_text,
)
from app.preposition_service import (
    analyze_prepositions_batch,
    generate_deep_explain,
    is_preposition_meta_valid_v3,
    lookup_known_preposition,
    normalize_preposition_meta,
)
from app.synonym_service import (
    analyze_synonyms_batch,
    is_synonym_meta_valid,
)
from app.clip_lemma_service import (
    ClipEnrichError,
    call_groq_lemma_normalize,
    enrich_clip_rich_with_groq,
    enrich_clips_batch_with_groq,
    is_poisoned_literal_translation,
    looks_inflected_german,
    normalize_german_lemma_local,
    resolve_groq_api_key,
    strip_case_suffix_and_infer_case,
)
from app.telegram_backup import (
    TelegramBackupError,
    TelegramConfigMissingError,
    send_backup_to_telegram,
)

# Silent sequential background auto-enrichment for NEWLY saved clips only
AUTO_ENRICH_NEW_CLIPS = os.getenv("AUTO_ENRICH_NEW_CLIPS", "1").strip() != "0"
AUTO_ENRICH_PACING_SEC = float(os.getenv("AUTO_ENRICH_PACING_SEC", "1.5"))
AUTO_ENRICH_BACKOFF_SEC = float(os.getenv("AUTO_ENRICH_BACKOFF_SEC", "30.0"))

_clip_enrich_queue: Optional[asyncio.Queue[int]] = None
_clip_enrich_loop: Optional[asyncio.AbstractEventLoop] = None
_clip_enrich_worker_task: Optional[asyncio.Task[None]] = None
queued_clip_ids: set[int] = set()
enriching_clip_ids: set[int] = set()
_manual_batch_active_count: int = 0


def is_auto_enrich_enabled() -> bool:
    env_flag = os.getenv("AUTO_ENRICH_NEW_CLIPS", "1").strip()
    if env_flag == "0":
        return False
    return bool(AUTO_ENRICH_NEW_CLIPS)


def _clip_has_complete_rich_card(clip: Optional[Dict[str, Any]]) -> bool:
    if not clip:
        return False
    if is_poisoned_literal_translation(str(clip.get("text") or ""), str(clip.get("arabic_meaning") or "")):
        return False
    rc = clip.get("rich_card") if isinstance(clip.get("rich_card"), dict) else None
    has_extra = bool(rc and isinstance(rc.get("extra_examples"), list) and len(rc["extra_examples"]) > 0)
    has_syns = bool(clip.get("has_synonyms") or (rc and isinstance(rc.get("synonyms"), list) and len(rc["synonyms"]) > 0))
    return bool(has_extra and has_syns and not clip.get("looks_inflected"))


def _compute_clip_enrich_status(clip: Dict[str, Any]) -> str:
    cid = int(clip.get("id") or 0)
    if cid in enriching_clip_ids:
        return "enriching"
    if cid in queued_clip_ids:
        return "queued"
    if _clip_has_complete_rich_card(clip) or not clip.get("needs_enrichment"):
        return "ready"
    return "pending"


def _with_enrich_status(clip: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(clip)
    out["enrich_status"] = _compute_clip_enrich_status(out)
    return out


async def _clip_auto_enrich_worker() -> None:
    """Single-worker sequential queue draining newly saved clips one-by-one via Groq (ZERO Gemini)."""
    q = _clip_enrich_queue
    if q is None:
        return
    retries_done: Dict[int, int] = {}
    try:
        while True:
            clip_id = await q.get()
            requeued = False
            try:
                if not is_auto_enrich_enabled():
                    continue
                if AUTO_ENRICH_PACING_SEC > 0:
                    await asyncio.sleep(AUTO_ENRICH_PACING_SEC)
                # Yield politely whenever user triggers manual batch audit/enrich so quotas don't collide
                if _manual_batch_active_count > 0:
                    while _manual_batch_active_count > 0:
                        await asyncio.sleep(0.5)
                    await asyncio.sleep(0.25)
                clip = await asyncio.to_thread(get_clip_by_id, clip_id)
                if not clip or _clip_has_complete_rich_card(clip):
                    continue
                queued_clip_ids.discard(clip_id)
                enriching_clip_ids.add(clip_id)
                try:
                    await _run_enrich_rich_for_clip(clip_id, force=False)
                except ClipEnrichError as ce:
                    limit_type = str(getattr(ce, "limit_type", "") or "")
                    max_retries = 1 if limit_type == "daily" else 3
                    if (ce.status_code == 429 or ce.status_code >= 500) and retries_done.get(clip_id, 0) < max_retries:
                        retries_done[clip_id] = retries_done.get(clip_id, 0) + 1
                        enriching_clip_ids.discard(clip_id)
                        logger.warning("Auto-enrich clip id=%s hit HTTP %s (%s); backing off cleanly.", clip_id, ce.status_code, limit_type or "retry")
                        if limit_type == "daily":
                            wait_sec = 0.0
                        elif AUTO_ENRICH_BACKOFF_SEC <= 0.25:
                            wait_sec = AUTO_ENRICH_BACKOFF_SEC
                        else:
                            wait_sec = min(90.0, max(AUTO_ENRICH_BACKOFF_SEC, float(getattr(ce, "retry_after_sec", 0.0) or 0.0)))
                        if wait_sec > 0:
                            await asyncio.sleep(wait_sec)
                        if limit_type != "daily" and is_auto_enrich_enabled() and clip_id not in queued_clip_ids:
                            queued_clip_ids.add(clip_id)
                            q.put_nowait(clip_id)
                            requeued = True
                    else:
                        logger.warning("Auto-enrich clip id=%s skipped (HTTP %s): %s", clip_id, ce.status_code, ce)
                except Exception as exc:
                    logger.warning("Auto-enrich clip id=%s failed cleanly: %s", clip_id, exc)
            finally:
                enriching_clip_ids.discard(clip_id)
                if not requeued:
                    queued_clip_ids.discard(clip_id)
                q.task_done()
    except asyncio.CancelledError:
        return


def ensure_clip_enrich_worker() -> Optional[asyncio.Queue[int]]:
    """Starts or refreshes the sequential background queue worker on the active asyncio loop."""
    global _clip_enrich_queue, _clip_enrich_loop, _clip_enrich_worker_task
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return None
    if _clip_enrich_loop is not loop or _clip_enrich_queue is None:
        _clip_enrich_queue = asyncio.Queue()
        _clip_enrich_loop = loop
        _clip_enrich_worker_task = None
        queued_clip_ids.clear()
        enriching_clip_ids.clear()
    if _clip_enrich_worker_task is None or _clip_enrich_worker_task.done():
        _clip_enrich_worker_task = loop.create_task(_clip_auto_enrich_worker())
    return _clip_enrich_queue


def enqueue_clip_auto_enrich(clip_id: int) -> bool:
    """Non-blocking enqueue for a newly saved clip (deduplicated via queued_clip_ids)."""
    cid = int(clip_id or 0)
    if cid <= 0 or not is_auto_enrich_enabled() or not resolve_groq_api_key():
        return False
    if cid in queued_clip_ids or cid in enriching_clip_ids:
        return False
    q = ensure_clip_enrich_worker()
    if q is None:
        return False
    queued_clip_ids.add(cid)
    q.put_nowait(cid)
    return True


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _clip_enrich_worker_task, _clip_enrich_queue, _clip_enrich_loop
    # Startup: Ensure SQLite database and all tables exist
    init_db()
    if is_auto_enrich_enabled():
        ensure_clip_enrich_worker()
    yield
    if _clip_enrich_worker_task is not None and not _clip_enrich_worker_task.done():
        _clip_enrich_worker_task.cancel()
        with suppress(asyncio.CancelledError):
            await _clip_enrich_worker_task
    _clip_enrich_worker_task = None
    _clip_enrich_queue = None
    _clip_enrich_loop = None
    queued_clip_ids.clear()
    enriching_clip_ids.clear()


app = FastAPI(
    title="German Coach API",
    description="Contextual German Corrector (B1–C2) with Arabic Translation, SQLite Caching, Smart Clips, & Grammar Error Radar",
    version="2.0.0",
    lifespan=lifespan,
)

# Enable GZip compression & CORS for frontend integration
app.add_middleware(GZipMiddleware, minimum_size=500)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static Files & Frontend Routing
STATIC_DIR = BASE_DIR / "app" / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)
PORTAL_STATIC_DIR = BASE_DIR.parent / "static"
_THEME_NO_CACHE_HEADERS = {
    "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
    "Pragma": "no-cache",
    "Expires": "0",
}


@app.api_route("/portal-theme.css", methods=["GET", "HEAD"], include_in_schema=False)
async def serve_portal_theme_css():
    css_file = PORTAL_STATIC_DIR / "portal-theme.css"
    if css_file.exists():
        return FileResponse(str(css_file), media_type="text/css", headers=_THEME_NO_CACHE_HEADERS)
    return StreamingResponse(iter([b""]), media_type="text/css", headers=_THEME_NO_CACHE_HEADERS)


@app.api_route("/portal-theme.js", methods=["GET", "HEAD"], include_in_schema=False)
async def serve_portal_theme_js():
    js_file = PORTAL_STATIC_DIR / "portal-theme.js"
    if js_file.exists():
        return FileResponse(str(js_file), media_type="application/javascript", headers=_THEME_NO_CACHE_HEADERS)
    return StreamingResponse(iter([b""]), media_type="application/javascript", headers=_THEME_NO_CACHE_HEADERS)


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
async def serve_index():
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(
        str(index_file),
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
            "Pragma": "no-cache",
            "Expires": "0",
        }
    )


# ============================================================================
# Request / Response Schemas
# ============================================================================

class CorrectionRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000, description="German sentence to correct (can contain embedded Arabic words).")
    level: str = Field(default="B2", pattern="^(B1|B2|C1|C2|b1|b2|c1|c2)$", description="Target CEFR level.")
    tone: str = Field(default="du", pattern="^(du|Sie|DU|SIE)$", description="Social context / tone: du (friendly) or Sie (formal).")
    force_refresh: bool = Field(default=False, description="Whether to bypass SQLite cache and force a new AI generation.")


class CorrectionDetailsRequest(BaseModel):
    original_text: str = Field(..., min_length=1, max_length=2000, description="Original user sentence.")
    direct_correction: Optional[str] = Field(default="", description="Corrected German sentence from Stage 1.")
    level: str = Field(default="B2", pattern="^(B1|B2|C1|C2|b1|b2|c1|c2)$", description="Target CEFR level.")
    tone: str = Field(default="du", pattern="^(du|Sie|DU|SIE)$", description="Social context / tone: du or Sie.")
    correction_id: Optional[int] = Field(default=None, description="Optional Stage 1 corrections row ID to update.")


class WordRequest(BaseModel):
    word: str = Field(..., min_length=1, max_length=250, description="German word or phrase to lookup.")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000, description="Question for the German assistant.")
    current_sentence: Optional[str] = Field(default=None, max_length=2000, description="Optional sentence context.")


class TurnCreateRequest(BaseModel):
    user_sentence: str = Field(..., min_length=1)
    corrected_german: str = Field(..., min_length=1)
    arabic_meaning: Optional[str] = ""
    is_correct: bool = False
    summary_ar: Optional[str] = ""


class TurnBulkRequest(BaseModel):
    turns: List[Dict[str, Any]] = Field(..., description="List of turns to restore.")


class ClipCreateRequest(BaseModel):
    text: str = Field(..., min_length=1, description="German phrase or word to save in clips.")
    arabic_meaning: Optional[str] = ""
    label: Optional[str] = ""
    grammar_explanation: Optional[str] = ""
    examples: Optional[List[Dict[str, str]]] = None
    synonyms: Optional[List[str]] = None
    is_open: bool = False
    is_special: bool = False
    usage_meta: Optional[Dict[str, Any]] = None
    preposition_meta: Optional[Dict[str, Any]] = None
    surface_form: Optional[str] = ""
    resolved_word: Optional[str] = ""
    lemma: Optional[str] = ""
    case_tag: Optional[str] = ""
    pronominal_note: Optional[str] = ""
    context_sentence: Optional[str] = ""
    other_meanings: Optional[str] = ""


class ClipEnrichRichRequest(BaseModel):
    force: bool = False


class ClipBatchEnrichRequest(BaseModel):
    clip_ids: List[int] = Field(..., min_length=1, max_length=25)
    force: bool = False


class ClipNormalizeCheckRequest(BaseModel):
    clip_ids: Optional[List[int]] = None
    texts: Optional[List[str]] = None


class ClipSpecialUpdateRequest(BaseModel):
    is_special: Optional[bool] = Field(None, description="Set true/false, or omit to toggle.")


class ClipTextSpecialUpdateRequest(BaseModel):
    text: str = Field(..., min_length=1, description="German text to match in clips.")
    is_special: bool = False


class ClipImportRequest(BaseModel):
    clips: List[Dict[str, Any]] = Field(..., description="List of clips to import.")


class HealthResponse(BaseModel):
    status: str
    service: str
    database: str
    environment: Dict[str, Any]


# ============================================================================
# System Endpoints
# ============================================================================

@app.get("/api/version", tags=["System"])
async def get_version():
    vf = BASE_DIR / "VERSION"
    if vf.exists():
        val = vf.read_text(encoding="utf-8").strip()
        if val:
            return {"version": val}
    return {"version": "v57"}


@app.get("/api/config", tags=["System"])
async def get_safe_config():
    """Returns safe non-secret feature availability flags for the frontend."""
    ver = await get_version()
    return {
        "groq_whisper_enabled": bool(GROQ_API_KEY),
        "whisper_model": GROQ_WHISPER_MODEL,
        "mymemory_configured": bool(MYMEMORY_EMAIL),
        "version": ver["version"],
    }


@app.get("/health", tags=["System"])
async def lightweight_health_check():
    """Lightweight health + service identity endpoint."""
    return {"status": "ok", "service": "german_coach"}


@app.get("/api/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Returns server and database health, along with configuration status without leaking secret values."""
    db_ok = check_db_health()
    env_info = get_env_status()

    return {
        "status": "healthy" if db_ok else "degraded",
        "service": "german_coach",
        "database": "connected" if db_ok else "unreachable",
        "environment": env_info,
    }


# ============================================================================
# Section 1 & 2: Correction & Caching
# ============================================================================

@app.post("/api/correct", status_code=status.HTTP_200_OK, tags=["Correction"])
async def correct_endpoint(payload: CorrectionRequest):
    """
    Corrects a German sentence with sub-5ms SQLite caching,
    translates embedded Arabic words, outputs replacements & radar rules,
    and updates error radar statistics.
    """
    clean_text = payload.text.strip()
    target_level = payload.level.upper()
    target_tone = "Sie" if payload.tone.lower() == "sie" else "du"
    cache_key = normalize_cache_key(clean_text, target_level, target_tone)

    t_start = time.perf_counter()

    # 1. Check SQLite Cache first (unless force_refresh is requested)
    if not payload.force_refresh:
        cached_result = get_cached_correction(cache_key)
        if cached_result:
            elapsed_ms = round((time.perf_counter() - t_start) * 1000, 2)
            cached_result["cached"] = True
            cached_result["elapsed_ms"] = elapsed_ms
            return cached_result

    # 2. Call Gemini API for live analysis
    try:
        ai_result = await asyncio.to_thread(
            correct_sentence,
            text=clean_text,
            level=target_level,
            tone=target_tone,
        )
        elapsed_ms = round((time.perf_counter() - t_start) * 1000, 2)

        # 3. Persist to SQLite History & Radar Error Logs
        saved_record = save_correction(
            original_text=ai_result["original_text"],
            corrected_text=ai_result["corrected_text"],
            direct_correction=ai_result.get("direct_correction", ai_result["corrected_text"]),
            native_version=ai_result.get("native_version", ai_result["corrected_text"]),
            tone=target_tone,
            direct_arabic_meaning=ai_result.get("direct_arabic_meaning", ""),
            native_arabic_meaning=ai_result.get("native_arabic_meaning", ""),
            level=ai_result["level"],
            explanation=ai_result.get("explanation", ""),
            arabic_translations=ai_result.get("arabic_translations", []),
            diff_data=ai_result.get("diff_data", []),
            contextual_examples=ai_result.get("contextual_examples", []),
            errors=ai_result.get("errors", []),
        )

        response_payload = {
            **ai_result,
            "id": saved_record["id"],
            "cached": False,
            "elapsed_ms": elapsed_ms,
            "created_at": saved_record["created_at"],
        }

        # 4. Store in SQLite Cache for subsequent instant calls
        set_cached_correction(cache_key, target_level, response_payload)

        return response_payload

    except GeminiKeyMissingError as kme:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(kme),
        )
    except GeminiRateLimitError:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=RATE_LIMIT_ARABIC_MSG,
        )
    except GeminiServiceError as gse:
        if is_rate_limit_error(gse):
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=RATE_LIMIT_ARABIC_MSG,
            )
        if is_model_unavailable_error(gse):
            logger.warning(f"Gemini unavailable during /api/correct: {gse}")
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=SERVICE_UNAVAILABLE_ARABIC_MSG,
            )
        logger.warning(f"Gemini error during /api/correct: {gse}")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=SERVICE_UNAVAILABLE_ARABIC_MSG,
        )
    except ValueError as ve:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(ve),
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Unexpected server error: {str(e)}",
        )


@app.post("/api/correct/fast-stream", tags=["Correction"])
async def correct_fast_stream_endpoint(payload: CorrectionRequest):
    """
    Ultra-fast SSE streaming correction for the '⚡ تصحيح سريع' tab.
    Streams CORRECT / AR / WORDS chunks live (< 1s TTFT) with SQLite fast-cache support.
    """
    clean_text = payload.text.strip()
    if not clean_text:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    target_level = payload.level.upper()
    target_tone = "Sie" if payload.tone.lower() == "sie" else "du"
    fast_cache_key = normalize_cache_key(f"FAST_V1:{clean_text}", target_level, target_tone)

    def _sse(obj: Dict[str, Any]) -> str:
        return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"

    async def event_generator():
        t_start = time.perf_counter()

        if not payload.force_refresh:
            cached = get_cached_correction(fast_cache_key)
            if cached and cached.get("correct"):
                elapsed_ms = round((time.perf_counter() - t_start) * 1000, 2)
                yield _sse({
                    "type": "done",
                    "cached": True,
                    "ttft_ms": elapsed_ms,
                    "elapsed_ms": elapsed_ms,
                    "correct": cached.get("correct", ""),
                    "ar": cached.get("ar", ""),
                    "words": cached.get("words") or [],
                    "model": cached.get("model", "sqlite_cache"),
                })
                return

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        sentinel = object()

        def _worker():
            try:
                for ch in iter_fast_correction_chunks(
                    text=clean_text,
                    level=target_level,
                    tone=target_tone,
                ):
                    loop.call_soon_threadsafe(queue.put_nowait, ("chunk", ch))
            except Exception as exc:
                loop.call_soon_threadsafe(queue.put_nowait, ("err", exc))
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, ("end", sentinel))

        threading.Thread(target=_worker, daemon=True).start()

        chunks_buf: List[str] = []
        ttft_ms: Optional[float] = None
        used_model = ""
        used_provider = ""

        yield _sse({"type": "start", "cached": False})

        while True:
            kind, payload_item = await queue.get()
            if kind == "chunk":
                delta = payload_item.get("delta") or ""
                if not delta:
                    continue
                if ttft_ms is None:
                    ttft_ms = round((time.perf_counter() - t_start) * 1000, 1)
                used_model = payload_item.get("model") or used_model
                used_provider = payload_item.get("provider") or used_provider
                chunks_buf.append(delta)
                full_so_far = "".join(chunks_buf)
                parsed_partial = parse_fast_stream_text(full_so_far)
                yield _sse({
                    "type": "chunk",
                    "delta": delta,
                    "ttft_ms": ttft_ms,
                    "elapsed_ms": round((time.perf_counter() - t_start) * 1000, 1),
                    "correct": parsed_partial.get("correct", ""),
                    "ar": parsed_partial.get("ar", ""),
                    "words": parsed_partial.get("words") or [],
                })
            elif kind == "err":
                exc = payload_item
                if isinstance(exc, GeminiRateLimitError) or is_rate_limit_error(exc):
                    yield _sse({"type": "error", "status": 429, "detail": RATE_LIMIT_ARABIC_MSG})
                elif isinstance(exc, GeminiKeyMissingError):
                    yield _sse({"type": "error", "status": 503, "detail": SERVICE_UNAVAILABLE_ARABIC_MSG})
                else:
                    logger.warning(f"Fast-stream error: {exc}")
                    yield _sse({"type": "error", "status": 503, "detail": SERVICE_UNAVAILABLE_ARABIC_MSG})
                return
            elif kind == "end":
                break

        raw_final = "".join(chunks_buf).strip()
        if not raw_final:
            yield _sse({"type": "error", "status": 503, "detail": SERVICE_UNAVAILABLE_ARABIC_MSG})
            return

        parsed_final = parse_fast_stream_text(raw_final)
        correct_out = parsed_final.get("correct") or raw_final
        ar_out = parsed_final.get("ar") or ""
        words_out = parsed_final.get("words") or []
        total_ms = round((time.perf_counter() - t_start) * 1000, 1)
        if ttft_ms is None:
            ttft_ms = total_ms

        cache_payload = {
            "correct": correct_out,
            "ar": ar_out,
            "words": words_out,
            "model": used_model,
            "provider": used_provider,
            "raw_text": raw_final,
        }
        set_cached_correction(fast_cache_key, target_level, cache_payload)

        yield _sse({
            "type": "done",
            "cached": False,
            "ttft_ms": ttft_ms,
            "elapsed_ms": total_ms,
            "correct": correct_out,
            "ar": ar_out,
            "words": words_out,
            "model": used_model,
        })

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/correct/details", status_code=status.HTTP_200_OK, tags=["Correction"])
async def correct_details_endpoint(payload: CorrectionDetailsRequest):
    """
    Stage 2 Non-Blocking Details: fetches radar_rules and contextual_examples after Stage 1,
    merges them into SQLite cache & history, and never blocks core correction latency.
    """
    clean_text = payload.original_text.strip()
    target_level = payload.level.upper()
    target_tone = "Sie" if payload.tone.lower() == "sie" else "du"
    cache_key = normalize_cache_key(clean_text, target_level, target_tone)

    t_start = time.perf_counter()
    cached_result = get_cached_correction(cache_key)
    if cached_result and cached_result.get("details_loaded"):
        elapsed_ms = round((time.perf_counter() - t_start) * 1000, 2)
        return {
            "radar_rules": cached_result.get("radar_rules") or [],
            "contextual_examples": cached_result.get("contextual_examples") or [],
            "cached": True,
            "elapsed_ms": elapsed_ms,
        }

    try:
        details = await asyncio.to_thread(
            generate_correction_details,
            original_text=clean_text,
            direct_correction=(payload.direct_correction or clean_text).strip(),
            level=target_level,
            tone=target_tone,
        )
        radar_rules = details.get("radar_rules") or []
        contextual_examples = details.get("contextual_examples") or []

        if payload.correction_id:
            try:
                update_correction_details(payload.correction_id, contextual_examples)
            except Exception as db_err:
                logger.warning(f"Failed updating correction details row: {db_err}")

        if cached_result is not None:
            cached_result["radar_rules"] = radar_rules
            cached_result["contextual_examples"] = contextual_examples
            cached_result["details_pending"] = False
            cached_result["details_loaded"] = True
            set_cached_correction(cache_key, target_level, cached_result)

        elapsed_ms = round((time.perf_counter() - t_start) * 1000, 2)
        return {
            "radar_rules": radar_rules,
            "contextual_examples": contextual_examples,
            "cached": False,
            "elapsed_ms": elapsed_ms,
        }
    except Exception as e:
        logger.warning(f"Stage 2 details async fetch skipped cleanly: {e}")
        return {
            "radar_rules": [],
            "contextual_examples": [],
            "cached": False,
            "elapsed_ms": round((time.perf_counter() - t_start) * 1000, 2),
        }


# ============================================================================
# Section 2: Word Meaning Lookup & Caching
# ============================================================================

@app.post("/api/word", tags=["Dictionary"])
async def word_lookup_endpoint(payload: WordRequest):
    """
    Looks up a German word meaning, article, and examples with SQLite caching.
    """
    clean_word = payload.word.strip()
    t_start = time.perf_counter()

    # Check cache (never trigger slow synchronous Gemini calls during word hover/lookup)
    cached = get_cached_word(clean_word)
    if cached:
        elapsed_ms = round((time.perf_counter() - t_start) * 1000, 2)
        lookup_term = cached.get("german_word") or clean_word
        prep_meta = lookup_known_preposition(lookup_term)
        raw_usage = cached.get("usage_meta")
        usage_meta = raw_usage if is_usage_meta_valid_v6(raw_usage, lookup_term) else None
        return {**cached, "usage_meta": usage_meta, "preposition_meta": prep_meta, "cached": True, "elapsed_ms": elapsed_ms}

    # Fast Tier 1 (translation_cache) + Tier 2 (non-Gemini quick translate)
    try:
        fast_res = await quick_translate_de_to_ar(clean_word)
        if fast_res.get("arabic_meaning"):
            elapsed_ms = round((time.perf_counter() - t_start) * 1000, 2)
            return {
                "word": clean_word.lower(),
                "german_word": clean_word,
                "arabic_meaning": fast_res["arabic_meaning"],
                "examples": [],
                "usage_meta": None,
                "preposition_meta": lookup_known_preposition(clean_word),
                "cached": bool(fast_res.get("cached")),
                "source": fast_res.get("source", "quick_translate"),
                "elapsed_ms": elapsed_ms,
            }
    except Exception:
        pass

    try:
        data = await asyncio.to_thread(explain_word, clean_word)
        elapsed_ms = round((time.perf_counter() - t_start) * 1000, 2)

        saved = set_cached_word(
            word=data["word"],
            german_word=data["german_word"],
            arabic_meaning=data["arabic_meaning"],
            examples=data.get("examples", []),
        )
        return {
            **saved,
            "usage_meta": data.get("usage_meta"),
            "preposition_meta": data.get("preposition_meta"),
            "cached": False,
            "elapsed_ms": elapsed_ms,
        }

    except GeminiKeyMissingError as kme:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(kme))
    except GeminiRateLimitError:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=RATE_LIMIT_ARABIC_MSG)
    except Exception as e:
        if is_rate_limit_error(e):
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=RATE_LIMIT_ARABIC_MSG)
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="تعذر جلب ترجمة الكلمة مؤقتاً. حاول مرة أخرى.")


class QuickTranslateRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000)
    source: str = Field(default="de")
    target: str = Field(default="ar")
    context_sentence: str = Field(default="", max_length=1000)


class DirectTranslateRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000)
    source: str = Field(default="de", pattern="^(de|ar|DE|AR)$")
    target: str = Field(default="ar", pattern="^(de|ar|DE|AR)$")


@app.post("/api/translate/quick", tags=["Dictionary"])
async def quick_translate_endpoint(payload: QuickTranslateRequest):
    """Near-instant SQLite-cached & context-aware quick translation (Groq-first, ZERO Gemini)."""
    return await quick_translate_de_to_ar(
        payload.text,
        source_lang=payload.source or "de",
        target_lang=payload.target or "ar",
        context_sentence=payload.context_sentence or "",
    )


@app.post("/api/translate/direct", tags=["Translation"])
async def direct_translate_endpoint(payload: DirectTranslateRequest):
    """Zero-Gemini instant bidirectional translation (DE <-> AR) via SQLite cache + MyMemory."""
    clean_text = (payload.text or "").strip()
    if not clean_text:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")
    sl = payload.source.strip().lower()
    tl = payload.target.strip().lower()
    if sl == tl:
        raise HTTPException(status_code=400, detail="Source and target languages must differ.")
    return await translate_text_fast(clean_text, source_lang=sl, target_lang=tl)


@app.post("/api/stt/whisper", tags=["Speech"])
async def whisper_stt_endpoint(
    file: UploadFile = File(...),
    language: str = Form(default="de"),
):
    """Speech-to-Text endpoint powered by Groq Whisper (whisper-large-v3-turbo)."""
    if not GROQ_API_KEY:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Groq Whisper STT is not configured.",
        )
    audio_bytes = await file.read()
    try:
        return await transcribe_audio_groq(
            audio_bytes=audio_bytes,
            filename=file.filename or "speech.webm",
            content_type=file.content_type or "audio/webm",
            language=language,
        )
    except Exception as e:
        logger.warning(f"Whisper STT error: {e}")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="تعذر تفريغ الصوت مؤقتاً عبر Whisper.",
        )


@app.get("/api/tts", tags=["Dictionary"])
async def tts_audio_endpoint(
    text: str = Query(..., min_length=1, max_length=500),
    lang: str = Query(default="de"),
    voice: str = Query(default="default"),
    rate: str = Query(default="1.0"),
):
    """Serves disk-cached MP3 pronunciation with immutable browser cache headers."""
    try:
        res = await get_or_create_tts_audio(text, lang=lang, voice=voice, rate=rate)
        return FileResponse(
            path=str(res["path"]),
            media_type="audio/mpeg",
            headers={
                "Cache-Control": "public, max-age=31536000, immutable",
                "X-TTS-Cache": "HIT" if res.get("cached") else "MISS",
            },
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.warning(f"TTS fetch failed for {text!r}: {e}")
        raise HTTPException(status_code=503, detail="TTS service temporarily unavailable")


# ============================================================================
# Section 3: AI Assistant (Grammar & Sentence Q&A)
# ============================================================================

@app.post("/api/ask", tags=["Assistant"])
async def ask_endpoint(payload: AskRequest):
    """Answers a grammar or contextual question concisely and saves it in chat history."""
    try:
        ai_resp = await asyncio.to_thread(
            ask_assistant,
            question=payload.question,
            current_sentence=payload.current_sentence,
        )
        saved = save_ai_chat(
            question=ai_resp["question"],
            answer_ar=ai_resp["answer_ar"],
            german_highlight=ai_resp.get("german_highlight", ""),
            examples=ai_resp.get("examples", []),
        )
        return saved
    except GeminiKeyMissingError as kme:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(kme))
    except GeminiRateLimitError:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=RATE_LIMIT_ARABIC_MSG)
    except Exception as e:
        if is_rate_limit_error(e):
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=RATE_LIMIT_ARABIC_MSG)
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="تعذر الاتصال بالمساعد الذكي مؤقتاً. حاول مرة أخرى.")


@app.get("/api/ask/history", tags=["Assistant"])
async def ask_history_endpoint(limit: int = Query(default=20, ge=1, le=100)):
    """Retrieves recent AI Assistant Q&A history."""
    return get_ai_chat(limit=limit)


@app.delete("/api/ask/history", tags=["Assistant"])
async def clear_ask_history_endpoint():
    """Clears AI Assistant chat history."""
    count = clear_ai_chat()
    return {"status": "success", "cleared_count": count}


# ============================================================================
# Section 3: Conversation Turns (Session Management)
# ============================================================================

@app.get("/api/turns", tags=["Turns"])
async def get_turns_endpoint(
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
):
    """Retrieves saved conversation turns."""
    items = get_turns(limit=limit, offset=offset)
    return {"total": len(items), "items": items}


@app.post("/api/turns", tags=["Turns"])
async def create_turn_endpoint(payload: TurnCreateRequest):
    """Saves a single conversation turn."""
    saved = save_turn(
        user_sentence=payload.user_sentence,
        corrected_german=payload.corrected_german,
        arabic_meaning=payload.arabic_meaning,
        is_correct=payload.is_correct,
        summary_ar=payload.summary_ar,
    )
    return saved


@app.delete("/api/turns/{turn_id}", tags=["Turns"])
async def delete_turn_endpoint(turn_id: int = Path(..., ge=1)):
    """Deletes a single turn by id."""
    deleted = delete_turn(turn_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Turn not found")
    return {"status": "success", "deleted_id": turn_id}


@app.delete("/api/turns", tags=["Turns"])
async def clear_turns_endpoint():
    """Clears all conversation turns."""
    count = clear_turns()
    return {"status": "success", "cleared_count": count}


@app.post("/api/turns/bulk", tags=["Turns"])
async def bulk_turns_endpoint(payload: TurnBulkRequest):
    """Restores a list of turns (used for Undo functionality)."""
    inserted = bulk_insert_turns(payload.turns)
    return {"status": "success", "inserted_count": len(inserted), "items": inserted}


# ============================================================================
# Section 6: Smart Clips (Clipboard Management)
# ============================================================================

@app.get("/api/clips", tags=["Clips"])
async def get_clips_endpoint():
    """Retrieves all saved smart clips."""
    clips = [_with_enrich_status(c) for c in get_clips()]
    special_total = sum(1 for c in clips if c.get("is_special"))
    return {"total": len(clips), "special_total": special_total, "items": clips}


@app.post("/api/clips", tags=["Clips"])
async def create_clip_endpoint(payload: ClipCreateRequest, background_tasks: BackgroundTasks):
    """Saves or updates a smart clip directly to SQLite (< 20ms when arabic_meaning is supplied), normalizing to German base lemma."""
    raw_input = " ".join((payload.text or "").split()).strip()
    arabic_meaning = (payload.arabic_meaning or "").strip()
    grammar_explanation = (payload.grammar_explanation or "").strip()
    examples = payload.examples or []
    synonyms = payload.synonyms or []

    lemma_res = normalize_german_lemma_local(
        raw_input,
        resolved_word=(payload.resolved_word or "").strip(),
        lemma_hint=(payload.lemma or "").strip(),
        arabic_meaning=arabic_meaning,
    )
    clean_text, resolved_case_tag = strip_case_suffix_and_infer_case(
        lemma_res["base_word"] or raw_input,
        explicit_case=(payload.case_tag or "").strip(),
    )
    if lemma_res.get("base_arabic"):
        arabic_meaning = str(lemma_res["base_arabic"]).strip()

    pronominal_note = " ".join(str(payload.pronominal_note or "").split()).strip()
    context_sentence = " ".join(str(payload.context_sentence or "").split()).strip()[:1000]

    surface_form = " ".join(str(payload.surface_form or lemma_res.get("surface_form") or "").split()).strip()
    if surface_form:
        bare_base = clean_text
        for art in ("der ", "die ", "das "):
            if bare_base.lower().startswith(art):
                bare_base = bare_base[len(art):].strip()
                break
        if surface_form.lower() == clean_text.lower() or surface_form.lower() == bare_base.lower():
            surface_form = ""

    usage_meta = normalize_usage_meta(payload.usage_meta, clean_text) if payload.usage_meta else None
    preposition_meta = normalize_preposition_meta(payload.preposition_meta, clean_text) if payload.preposition_meta else None

    # If Arabic translation is missing, auto-fetch from SQLite cache first, then fast quick-translate / fallback
    if not arabic_meaning:
        if " " not in clean_text:
            cached = get_cached_word(clean_text) or (get_cached_word(raw_input) if raw_input != clean_text else None)
            if (
                cached
                and cached.get("arabic_meaning")
                and not is_poisoned_literal_translation(clean_text, str(cached.get("arabic_meaning") or ""))
            ):
                arabic_meaning = cached["arabic_meaning"]
                if not examples and cached.get("examples"):
                    examples = cached["examples"]

        if not arabic_meaning:
            try:
                fast_tr = await quick_translate_de_to_ar(clean_text, source_lang="de", target_lang="ar")
                if fast_tr and fast_tr.get("arabic_meaning"):
                    arabic_meaning = str(fast_tr["arabic_meaning"]).strip()
            except Exception as e:
                logger.warning(f"Fast translate clip fallback skipped for '{clean_text}': {e}")

        if not arabic_meaning:
            try:
                analysis = await asyncio.to_thread(explain_clip, clean_text)
                if analysis.get("arabic_translation"):
                    arabic_meaning = analysis["arabic_translation"]
                if not grammar_explanation and analysis.get("grammar_explanation"):
                    grammar_explanation = analysis["grammar_explanation"]
                if not synonyms and analysis.get("synonyms"):
                    synonyms = analysis["synonyms"]
                if not examples and analysis.get("examples"):
                    examples = analysis["examples"]
                if not usage_meta and analysis.get("usage_meta"):
                    usage_meta = analysis["usage_meta"]
                if not preposition_meta and analysis.get("preposition_meta"):
                    preposition_meta = analysis["preposition_meta"]
            except Exception as e:
                logger.warning(f"Auto-translate clip failed for '{clean_text}': {e}")

    # Fast zero-network in-memory known-preposition lookup when preposition_meta is missing
    if not preposition_meta:
        preposition_meta = lookup_known_preposition(clean_text)

    saved = save_clip(
        text=clean_text,
        arabic_meaning=arabic_meaning,
        label=payload.label,
        grammar_explanation=grammar_explanation,
        examples=examples,
        synonyms=synonyms,
        synonym_meta=None,
        is_open=payload.is_open,
        is_special=payload.is_special,
        usage_meta=usage_meta,
        preposition_meta=preposition_meta,
        surface_form=surface_form,
        case_tag=resolved_case_tag,
        pronominal_note=pronominal_note,
        context_sentence=context_sentence,
    )
    if saved and saved.get("is_special"):
        background_tasks.add_task(_sync_vocab_special_sync, saved["text"], True)
    if saved and lemma_res.get("looks_inflected") and resolve_groq_api_key():
        background_tasks.add_task(_normalize_clip_with_groq_bg, int(saved["id"]))
    # Enqueue ONLY newly saved clips that do not already have a complete rich card
    if saved and not saved.get("already_existed") and not _clip_has_complete_rich_card(saved):
        enqueue_clip_auto_enrich(int(saved["id"]))
    return _with_enrich_status(saved) if saved else saved


def _normalize_clip_with_groq_bg(clip_id: int) -> None:
    """Non-blocking background Groq llama-3.3-70b-versatile lemma normalizer for ambiguous inflected saves."""
    try:
        clip = get_clip_by_id(clip_id)
        if not clip or not looks_inflected_german(clip["text"], clip.get("usage_meta")):
            return
        res = call_groq_lemma_normalize(clip["text"], clip.get("arabic_meaning", ""))
        if not res:
            return
        base_word = (res.get("base_word") or "").strip()
        if not base_word or base_word.lower() == clip["text"].lower():
            return
        surf = (clip.get("surface_form") or "").strip() or clip["text"]
        bare_base = base_word
        for art in ("der ", "die ", "das "):
            if bare_base.lower().startswith(art):
                bare_base = bare_base[len(art):].strip()
                break
        if surf.lower() == bare_base.lower():
            surf = ""
        rename_or_merge_clip(
            clip_id,
            base_word,
            arabic_meaning=(res.get("base_arabic") or clip.get("arabic_meaning") or "").strip(),
            surface_form=surf,
        )
    except Exception as exc:
        logger.debug("Background clip normalization failed for id=%s: %s", clip_id, exc)


def _resolve_vocab_sync_base_url() -> str:
    env_url = (os.getenv("VOCAB_URL") or os.getenv("VOCAB_TUTOR_URL") or "").strip()
    if env_url:
        return env_url.rstrip("/")
    rt_override = os.getenv("VIDEOS1_RUNTIME_PORTS_FILE", "").strip()
    rt_file = Path(rt_override) if rt_override else (BASE_DIR.parent / ".runtime_ports.json")
    if rt_file.is_file():
        try:
            data = json.loads(rt_file.read_text(encoding="utf-8"))
            svc = (data.get("services") or {}).get("sprechen1")
            if isinstance(svc, dict) and svc.get("url"):
                return str(svc["url"]).rstrip("/")
        except Exception:
            pass
    return VOCAB_URL.rstrip("/")


def _sync_vocab_special_sync(text: str = "", is_special: bool = False, clear_all: bool = False) -> None:
    """Propagates clip is_special changes back to Vocab Tutor dynamically when running outside /tmp tests."""
    import urllib.request

    if os.environ.get("DB_PATH", "").startswith("/tmp"):
        return
    try:
        base_url = _resolve_vocab_sync_base_url()
        payload = json.dumps({
            "text": text,
            "is_special": bool(is_special),
            "clear_all": bool(clear_all),
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/api/vocab/sync-special",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=1.5):
            pass
    except Exception:
        pass


@app.post("/api/clips/enrich-usage", tags=["Clips"])
async def enrich_clips_usage_endpoint():
    """Enriches any saved clips missing or stale (< v6) usage_meta in SQLite via a fast batch AI call.
    NEVER overwrites SQLite with dummy fallbacks — only validated v6 records are persisted."""
    clips = get_clips()
    missing = [c for c in clips if not is_usage_meta_valid_v6(c.get("usage_meta"), c.get("text", ""))]
    if not missing:
        return {"status": "ok", "enriched_count": 0, "items": clips}
    if is_live_priority_active():
        return {"status": "deferred", "enriched_count": 0, "items": clips}

    target_batch = missing[:12]
    texts = [c["text"] for c in target_batch]
    usage_map = await asyncio.to_thread(analyze_usage_batch, texts)
    saved_count = 0
    for c in target_batch:
        meta = usage_map.get(c["text"])
        if meta and is_usage_meta_valid_v6(meta, c["text"]):
            update_clip(clip_id=c["id"], usage_meta=meta)
            saved_count += 1

    updated_clips = get_clips()
    return {"status": "ok", "enriched_count": saved_count, "items": updated_clips}


@app.post("/api/clips/enrich-prepositions", tags=["Clips"])
async def enrich_clips_prepositions_endpoint():
    """Enriches any saved clips missing preposition_meta in SQLite via strict valency analysis."""
    clips = get_clips()
    missing = [c for c in clips if not is_preposition_meta_valid_v3(c.get("preposition_meta"))]
    if not missing:
        return {"status": "ok", "enriched_count": 0, "items": clips}
    if is_live_priority_active():
        return {"status": "deferred", "enriched_count": 0, "items": clips}

    target_batch = missing[:30]
    texts = [c["text"] for c in target_batch]
    prep_map = await asyncio.to_thread(analyze_prepositions_batch, texts)
    saved_count = 0
    for c in target_batch:
        meta = prep_map.get(c["text"])
        if meta is not None and is_preposition_meta_valid_v3(meta):
            update_clip(clip_id=c["id"], preposition_meta=meta)
            saved_count += 1

    updated_clips = get_clips()
    return {"status": "ok", "enriched_count": saved_count, "items": updated_clips}


@app.post("/api/clips/enrich-synonyms", tags=["Clips"])
async def enrich_clips_synonyms_endpoint():
    """Enriches saved clips that have synonyms with Schema v2 metadata (meaning_ar, POS lock, match %, register, same-sentence swap)."""
    clips = get_clips()
    def _clip_syn_valid(c):
        um = c.get("usage_meta") if isinstance(c.get("usage_meta"), dict) else {}
        return is_synonym_meta_valid(
            c.get("synonym_meta"),
            c.get("synonyms") or [],
            headword=c.get("text", ""),
            headword_pos=str(um.get("headword_pos") or ""),
            quick_example=str(um.get("quick_example") or ""),
        )
    missing = [
        c for c in clips
        if (c.get("synonyms") or []) and not _clip_syn_valid(c)
    ]
    if not missing:
        return {"status": "ok", "enriched_count": 0, "items": clips}
    if is_live_priority_active():
        return {"status": "deferred", "enriched_count": 0, "items": clips}

    target_batch = missing[:20]
    syn_map = await asyncio.to_thread(analyze_synonyms_batch, target_batch)
    saved_count = 0
    for c in target_batch:
        meta_list = syn_map.get(c["id"])
        um = c.get("usage_meta") if isinstance(c.get("usage_meta"), dict) else {}
        if meta_list and is_synonym_meta_valid(
            meta_list,
            c.get("synonyms") or [],
            headword=c.get("text", ""),
            headword_pos=str(um.get("headword_pos") or ""),
            quick_example=str(um.get("quick_example") or ""),
        ):
            update_clip(clip_id=c["id"], synonym_meta=meta_list)
            saved_count += 1

    updated_clips = get_clips()
    return {"status": "ok", "enriched_count": saved_count, "items": updated_clips}


@app.patch("/api/clips/by-text/special", tags=["Clips"])
@app.post("/api/clips/by-text/special", tags=["Clips"])
async def update_clip_special_by_text_endpoint(payload: ClipTextSpecialUpdateRequest):
    """Updates is_special on a clip matched by German text (supports toggling OFF from Vocab Tutor cards)."""
    updated = update_clip_special_by_text(payload.text, bool(payload.is_special))
    if updated:
        await asyncio.to_thread(_sync_vocab_special_sync, updated["text"], bool(updated["is_special"]))
        return {"status": "ok", "found": True, "clip": updated}
    return {"status": "ok", "found": False, "clip": None}


@app.patch("/api/clips/{clip_id}/special", tags=["Clips"])
@app.post("/api/clips/{clip_id}/special", tags=["Clips"])
async def toggle_clip_special_endpoint(
    clip_id: int = Path(..., ge=1),
    payload: Optional[ClipSpecialUpdateRequest] = None,
):
    """Marks or unmarks a clip as 'مميز جداً' (is_special)."""
    clip = get_clip_by_id(clip_id)
    if not clip:
        raise HTTPException(status_code=404, detail="Clip not found")

    next_val = (not clip["is_special"]) if (payload is None or payload.is_special is None) else bool(payload.is_special)
    updated = update_clip(clip_id=clip_id, is_special=next_val)
    if updated:
        await asyncio.to_thread(_sync_vocab_special_sync, updated["text"], bool(updated["is_special"]))
    return updated


@app.post("/api/clips/normalize-check", tags=["Clips"])
async def normalize_check_clips_endpoint(payload: Optional[ClipNormalizeCheckRequest] = Body(default=None)):
    """Fast local inspector (ZERO AI calls) reporting clips that look inflected or lack synonyms."""
    if payload and payload.texts:
        checked = []
        for raw_t in payload.texts:
            norm = normalize_german_lemma_local(raw_t)
            checked.append({
                "text": raw_t,
                "suggested_base": norm["base_word"],
                "normalized": norm["normalized"],
                "looks_inflected": norm["looks_inflected"] or norm["normalized"],
            })
        return {
            "total": len(checked),
            "needs_normalize_count": sum(1 for x in checked if x["looks_inflected"]),
            "items": checked,
        }

    clips = get_clips()
    if payload and payload.clip_ids:
        id_set = set(payload.clip_ids)
        clips = [c for c in clips if c["id"] in id_set]

    items = []
    for c in clips:
        norm = normalize_german_lemma_local(c["text"], arabic_meaning=c.get("arabic_meaning", ""))
        looks_inf = bool(c.get("looks_inflected")) or norm["normalized"]
        has_syn = bool(c.get("has_synonyms"))
        items.append({
            "id": c["id"],
            "text": c["text"],
            "surface_form": c.get("surface_form", ""),
            "suggested_base": norm["base_word"],
            "can_normalize_locally": norm["normalized"],
            "looks_inflected": looks_inf,
            "has_synonyms": has_syn,
            "needs_enrichment": bool(c.get("needs_enrichment")),
        })
    return {
        "total": len(items),
        "needs_normalize_count": sum(1 for x in items if x["looks_inflected"]),
        "missing_synonyms_count": sum(1 for x in items if not x["has_synonyms"]),
        "needs_enrichment_count": sum(1 for x in items if x["needs_enrichment"]),
        "items": items,
    }


def _build_ready_clip_response(clip: Dict[str, Any]) -> Dict[str, Any]:
    prev_word = str(clip.get("text") or "").strip()
    prev_ar = str(clip.get("arabic_meaning") or "").strip()
    return {
        **clip,
        "enrich_status": "ready",
        "cached": True,
        "audit_diff": {
            "changed": False,
            "old_word": prev_word,
            "new_word": prev_word,
            "old_arabic": prev_ar,
            "new_arabic": prev_ar,
        },
    }


def _is_clip_ready_for_skip(clip: Dict[str, Any], *, force: bool = False) -> bool:
    if force:
        return False
    prev_word = str(clip.get("text") or "").strip()
    prev_ar = str(clip.get("arabic_meaning") or "").strip()
    if is_poisoned_literal_translation(prev_word, prev_ar):
        return False
    rc = clip.get("rich_card") if isinstance(clip.get("rich_card"), dict) else None
    has_rich_extras = bool(rc and isinstance(rc.get("extra_examples"), list) and len(rc["extra_examples"]) > 0)
    has_multi_audit = bool(rc and rc.get("multi_meaning_audited") is True)
    return bool(
        has_multi_audit
        and clip.get("has_synonyms")
        and not clip.get("looks_inflected")
        and isinstance(clip.get("usage_meta"), dict)
        and clip["usage_meta"].get("quick_example")
        and clip.get("synonym_meta") is not None
        and has_rich_extras
    )


def _apply_enriched_payload_to_clip(clip: Dict[str, Any], enriched: Dict[str, Any]) -> Dict[str, Any]:
    clip_id = int(clip["id"])
    previous_word = str(clip.get("text") or "").strip()
    previous_arabic = str(clip.get("arabic_meaning") or "").strip()
    updated = rename_or_merge_clip(
        clip_id,
        enriched["base_word"],
        arabic_meaning=enriched["base_arabic"] or previous_arabic,
        surface_form=enriched["surface_form"],
        case_tag=enriched.get("case_tag") or clip.get("case_tag", ""),
        pronominal_note=enriched.get("pronominal_note") or clip.get("pronominal_note", ""),
        context_sentence=enriched.get("context_sentence") or clip.get("context_sentence", ""),
        grammar_explanation=enriched["grammar_explanation"] or clip.get("grammar_explanation", ""),
        examples=enriched["examples"] or clip.get("examples", []),
        synonyms=enriched["synonyms"],
        synonym_meta=enriched["synonym_meta"],
        usage_meta=enriched["usage_meta"] or clip.get("usage_meta"),
        preposition_meta=enriched["preposition_meta"] or clip.get("preposition_meta"),
        rich_card=enriched["rich_card"],
    )
    if not updated:
        raise HTTPException(status_code=404, detail="Clip not found")
    new_word = str(updated.get("text") or "").strip()
    new_arabic = str(updated.get("arabic_meaning") or "").strip()
    audit_diff = {
        "changed": (previous_word != new_word) or (previous_arabic != new_arabic),
        "old_word": previous_word,
        "new_word": new_word,
        "old_arabic": previous_arabic,
        "new_arabic": new_arabic,
    }
    return {**updated, "enrich_status": "ready", "cached": False, "audit_diff": audit_diff}


def _raise_clip_http_error(ce: ClipEnrichError) -> None:
    headers: Dict[str, str] = {}
    if ce.status_code == 429 and getattr(ce, "retry_after_sec", 0.0) > 0:
        headers["Retry-After"] = str(int(max(1.0, float(ce.retry_after_sec) + 0.999)))
    if getattr(ce, "limit_type", ""):
        headers["X-RateLimit-Type"] = str(ce.limit_type)
    raise HTTPException(status_code=ce.status_code, detail=str(ce), headers=headers or None)


async def _run_enrich_rich_for_clip(clip_id: int, *, force: bool = False) -> Dict[str, Any]:
    """Normalizes clip headword to base lemma and generates full Groq rich card + synonyms (ZERO Gemini)."""
    clip = get_clip_by_id(clip_id)
    if not clip:
        raise HTTPException(status_code=404, detail="Clip not found")

    if _is_clip_ready_for_skip(clip, force=force):
        return _build_ready_clip_response(clip)

    try:
        enriched = await asyncio.to_thread(
            enrich_clip_rich_with_groq,
            clip["text"],
            current_arabic=clip.get("arabic_meaning", ""),
            surface_form=clip.get("surface_form", ""),
            context_sentence=clip.get("context_sentence", ""),
            case_tag=clip.get("case_tag", ""),
            pronominal_note=clip.get("pronominal_note", ""),
        )
    except ClipEnrichError as ce:
        _raise_clip_http_error(ce)
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=f"Enrich clip error: {exc}")

    return _apply_enriched_payload_to_clip(clip, enriched)


@app.post("/api/clips/enrich-rich-batch", tags=["Clips"])
async def enrich_clips_rich_batch_endpoint(payload: ClipBatchEnrichRequest):
    """Enriches up to 5 clips per Groq JSON call with rate-limit preservation and partial progress."""
    global _manual_batch_active_count
    _manual_batch_active_count += 1
    try:
        ordered_ids: List[int] = []
        seen = set()
        for raw_id in payload.clip_ids or []:
            try:
                cid = int(raw_id)
            except Exception:
                continue
            if cid > 0 and cid not in seen:
                seen.add(cid)
                ordered_ids.append(cid)
        if not ordered_ids:
            return {"items": [], "processed_count": 0, "remaining_ids": [], "rate_limited": False, "retry_after_sec": 0.0, "limit_type": ""}

        max_per_call = 5
        chunk_ids = ordered_ids[:max_per_call]
        overflow_ids = ordered_ids[max_per_call:]

        items_out: List[Dict[str, Any]] = []
        pending_clips: List[Dict[str, Any]] = []
        clip_by_id: Dict[int, Dict[str, Any]] = {}

        for cid in chunk_ids:
            clip = await asyncio.to_thread(get_clip_by_id, cid)
            if not clip:
                continue
            if _is_clip_ready_for_skip(clip, force=bool(payload.force)):
                items_out.append(_build_ready_clip_response(clip))
            else:
                clip_by_id[cid] = clip
                pending_clips.append(clip)

        remaining_ids: List[int] = []
        rate_limited = False
        retry_after_sec = 0.0
        limit_type = ""
        rate_detail = ""

        if pending_clips:
            if len(pending_clips) == 1:
                only_clip = pending_clips[0]
                try:
                    enriched = await asyncio.to_thread(
                        enrich_clip_rich_with_groq,
                        only_clip["text"],
                        current_arabic=only_clip.get("arabic_meaning", ""),
                        surface_form=only_clip.get("surface_form", ""),
                        context_sentence=only_clip.get("context_sentence", ""),
                        case_tag=only_clip.get("case_tag", ""),
                        pronominal_note=only_clip.get("pronominal_note", ""),
                    )
                    items_out.append(_apply_enriched_payload_to_clip(only_clip, enriched))
                except ClipEnrichError as ce:
                    if not items_out:
                        _raise_clip_http_error(ce)
                    rate_limited = (ce.status_code == 429)
                    retry_after_sec = float(getattr(ce, "retry_after_sec", 0.0) or 0.0)
                    limit_type = str(getattr(ce, "limit_type", "") or "")
                    rate_detail = str(ce)
                    remaining_ids.append(int(only_clip["id"]))
            else:
                batch_res: Optional[Dict[str, Any]] = None
                try:
                    batch_res = await asyncio.to_thread(enrich_clips_batch_with_groq, pending_clips)
                except ClipEnrichError as ce:
                    if ce.status_code == 429:
                        if not items_out:
                            _raise_clip_http_error(ce)
                        rate_limited = True
                        retry_after_sec = float(getattr(ce, "retry_after_sec", 0.0) or 0.0)
                        limit_type = str(getattr(ce, "limit_type", "") or "")
                        rate_detail = str(ce)
                        remaining_ids.extend(int(c["id"]) for c in pending_clips)
                    else:
                        batch_res = {"results": {}, "errors": {int(c["id"]): str(ce) for c in pending_clips}}

                if batch_res is not None:
                    res_map = batch_res.get("results") or {}
                    missing_clips: List[Dict[str, Any]] = []
                    for c in pending_clips:
                        cid = int(c["id"])
                        enriched = res_map.get(cid)
                        if enriched:
                            items_out.append(_apply_enriched_payload_to_clip(c, enriched))
                        else:
                            missing_clips.append(c)

                    # Clean per-item recovery for any item dropped/rejected in batch JSON
                    for idx_m, mc in enumerate(missing_clips):
                        try:
                            enriched_m = await asyncio.to_thread(
                                enrich_clip_rich_with_groq,
                                mc["text"],
                                current_arabic=mc.get("arabic_meaning", ""),
                                surface_form=mc.get("surface_form", ""),
                                context_sentence=mc.get("context_sentence", ""),
                                case_tag=mc.get("case_tag", ""),
                                pronominal_note=mc.get("pronominal_note", ""),
                            )
                            items_out.append(_apply_enriched_payload_to_clip(mc, enriched_m))
                        except ClipEnrichError as ce_m:
                            if ce_m.status_code == 429:
                                rate_limited = True
                                retry_after_sec = float(getattr(ce_m, "retry_after_sec", 0.0) or 0.0)
                                limit_type = str(getattr(ce_m, "limit_type", "") or "")
                                rate_detail = str(ce_m)
                                remaining_ids.extend(int(x["id"]) for x in missing_clips[idx_m:])
                                break
                            remaining_ids.append(int(mc["id"]))

        remaining_ids.extend(overflow_ids)
        return {
            "items": items_out,
            "processed_count": len(items_out),
            "remaining_ids": remaining_ids,
            "rate_limited": rate_limited,
            "retry_after_sec": retry_after_sec,
            "limit_type": limit_type,
            "detail": rate_detail,
        }
    finally:
        _manual_batch_active_count = max(0, _manual_batch_active_count - 1)


@app.post("/api/clips/{clip_id}/enrich-rich", tags=["Clips"])
async def enrich_clip_rich_endpoint(
    clip_id: int = Path(..., ge=1),
    payload: Optional[ClipEnrichRichRequest] = Body(default=None),
):
    """Normalizes a clip to its German base lemma and enriches synonyms + examples via Groq (ZERO Gemini)."""
    global _manual_batch_active_count
    _manual_batch_active_count += 1
    try:
        force = bool(payload.force) if payload else False
        return await _run_enrich_rich_for_clip(clip_id, force=force)
    finally:
        _manual_batch_active_count = max(0, _manual_batch_active_count - 1)


@app.post("/api/clips/{clip_id}/explain", tags=["Clips"])
async def explain_clip_endpoint(clip_id: int = Path(..., ge=1)):
    """Normalizes and enriches a saved clip with Groq (base lemma, synonyms, usage_meta, and graded examples)."""
    return await _run_enrich_rich_for_clip(clip_id, force=True)


@app.post("/api/clips/{clip_id}/explain-deeper", tags=["Clips"])
async def explain_clip_deeper_endpoint(clip_id: int = Path(..., ge=1)):
    """Returns permanently cached deep Arabic explanation ('فهمني أكتر') for a saved clip."""
    clip = get_clip_by_id(clip_id)
    if not clip:
        raise HTTPException(status_code=404, detail="Clip not found")

    existing = clip.get("deep_explain")
    if isinstance(existing, dict) and existing.get("summary_ar"):
        return {"clip_id": clip_id, "deep_explain": existing, "cached": True}

    generated = await asyncio.to_thread(
        generate_deep_explain,
        clip["text"],
        clip.get("arabic_meaning", ""),
        clip.get("preposition_meta"),
    )
    update_clip(clip_id=clip_id, deep_explain=generated)
    return {"clip_id": clip_id, "deep_explain": generated, "cached": False}


@app.delete("/api/clips/{clip_id}", tags=["Clips"])
async def delete_clip_endpoint(clip_id: int = Path(..., ge=1)):
    """Deletes a clip by id."""
    clip = get_clip_by_id(clip_id)
    deleted = delete_clip(clip_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Clip not found")
    if clip:
        await asyncio.to_thread(_sync_vocab_special_sync, clip["text"], False)
    return {"status": "success", "deleted_id": clip_id}


@app.delete("/api/clips", tags=["Clips"])
async def clear_clips_endpoint():
    """Clears all smart clips."""
    count = clear_clips()
    await asyncio.to_thread(_sync_vocab_special_sync, "", False, True)
    return {"status": "success", "cleared_count": count}


@app.post("/api/clips/import", tags=["Clips"])
async def import_clips_endpoint(payload: ClipImportRequest):
    """Imports or merges a JSON backup of clips."""
    count = bulk_import_clips(payload.clips)
    return {"status": "success", "imported_count": count}


# ============================================================================
# History, Radar & Backup
# ============================================================================

@app.get("/api/history", tags=["History"])
async def history_endpoint(
    limit: int = Query(default=20, ge=1, le=100, description="Number of records to return"),
    offset: int = Query(default=0, ge=0, description="Offset for pagination"),
):
    """Returns the latest saved sentence corrections and error classifications."""
    records = get_history(limit=limit, offset=offset)
    return {
        "total": len(records),
        "limit": limit,
        "offset": offset,
        "items": records,
    }


@app.get("/api/radar", tags=["Radar"])
async def radar_endpoint():
    """Returns aggregated grammatical error statistics categorized for the error radar."""
    stats = get_radar_stats()
    return stats


@app.post("/api/backup/telegram", tags=["Backup"])
async def telegram_backup_endpoint():
    """Safely backs up SQLite database using SQLite Online Backup API and sends it to Telegram."""
    try:
        backup_result = await send_backup_to_telegram()
        return backup_result
    except TelegramConfigMissingError as tcme:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(tcme),
        )
    except TelegramBackupError as tbe:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(tbe),
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Unexpected backup error: {str(e)}",
        )
