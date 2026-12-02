import asyncio
import hashlib
import logging
import os
import re
import time
from pathlib import Path
from typing import Dict, Any, List, Optional
import httpx

from app.config import BASE_DIR
from app.db import get_cached_translation, save_cached_translation

logger = logging.getLogger(__name__)

TTS_CACHE_DIR = BASE_DIR / "tts_cache"
TTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)

_media_http_client: Optional[httpx.AsyncClient] = None


def _get_http_client() -> httpx.AsyncClient:
    global _media_http_client
    try:
        loop = asyncio.get_running_loop()
        if (
            _media_http_client is None
            or _media_http_client.is_closed
            or getattr(_media_http_client, "_loop", None) is not loop
        ):
            _media_http_client = httpx.AsyncClient(
                timeout=httpx.Timeout(4.0, connect=2.0),
                limits=httpx.Limits(max_keepalive_connections=20, max_connections=50),
                headers={"User-Agent": "Mozilla/5.0"},
            )
            _media_http_client._loop = loop  # type: ignore[attr-defined]
    except Exception:
        if _media_http_client is None or _media_http_client.is_closed:
            _media_http_client = httpx.AsyncClient(
                timeout=httpx.Timeout(4.0, connect=2.0),
                limits=httpx.Limits(max_keepalive_connections=20, max_connections=50),
                headers={"User-Agent": "Mozilla/5.0"},
            )
    return _media_http_client


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def _chunk_tts_text(text: str, max_len: int = 180) -> List[str]:
    clean = _clean_text(text)
    if not clean:
        return []
    if len(clean) <= max_len:
        return [clean]
    chunks: List[str] = []
    # Split cleanly at sentence punctuation first, then words
    parts = re.split(r"(?<=[.!?;,])\s+", clean)
    buf = ""
    for part in parts:
        if not part:
            continue
        if len(part) > max_len:
            words = part.split(" ")
            for w in words:
                cand = f"{buf} {w}".strip() if buf else w
                if len(cand) <= max_len:
                    buf = cand
                else:
                    if buf:
                        chunks.append(buf)
                    buf = w[:max_len]
        else:
            cand = f"{buf} {part}".strip() if buf else part
            if len(cand) <= max_len:
                buf = cand
            else:
                if buf:
                    chunks.append(buf)
                buf = part
    if buf:
        chunks.append(buf)
    return chunks


def get_tts_cache_key(text: str, lang: str = "de", voice: str = "default", rate: str = "1.0") -> str:
    norm_text = _clean_text(text)
    raw = f"{(lang or 'de').strip().lower()}:{(voice or 'default').strip().lower()}:{(rate or '1.0').strip()}:{norm_text}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


async def quick_translate_de_to_ar(
    text: str, source_lang: str = "de", target_lang: str = "ar"
) -> Dict[str, Any]:
    """
    Fast 2-tier translation (SQLite -> fast async Google Translate endpoint),
    strictly decoupled from slow/rate-limited Gemini calls.
    """
    t0 = time.perf_counter()
    clean = _clean_text(text)
    if not clean:
        return {
            "text": "",
            "arabic_meaning": "",
            "cached": False,
            "source": "empty",
            "elapsed_ms": 0,
        }

    # Tier 1: SQLite permanent cache
    cached_ar = await asyncio.to_thread(get_cached_translation, clean)
    if cached_ar:
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return {
            "text": clean,
            "arabic_meaning": cached_ar,
            "cached": True,
            "source": "sqlite_cache",
            "elapsed_ms": elapsed_ms,
        }

    # Tier 2: Fast non-Gemini HTTP translators with automatic multi-provider fallback
    translated = ""
    source_used = "unavailable"
    sl = (source_lang or "de").strip().lower()
    tl = (target_lang or "ar").strip().lower()
    client = _get_http_client()

    # Provider A: Google Translate gtx
    try:
        resp = await client.get(
            "https://translate.googleapis.com/translate_a/single",
            params={"client": "gtx", "sl": sl, "tl": tl, "dt": "t", "q": clean},
            timeout=2.5,
        )
        if resp.status_code == 200:
            data = resp.json()
            if isinstance(data, list) and data and isinstance(data[0], list):
                segments = [
                    seg[0]
                    for seg in data[0]
                    if isinstance(seg, list) and seg and isinstance(seg[0], str)
                ]
                translated = _clean_text("".join(segments))
                if translated:
                    source_used = "google_translate"
    except Exception as e:
        logger.debug(f"Quick translate gtx failed for {clean!r}: {e}")

    # Provider B: Google Translate clients5 (backup when gtx rate-limits)
    if not translated:
        try:
            resp = await client.get(
                "https://clients5.google.com/translate_a/t",
                params={"client": "dict-chrome-ex", "sl": sl, "tl": tl, "q": clean},
                timeout=3.0,
            )
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, list) and data and isinstance(data[0], str):
                    translated = _clean_text(data[0])
                elif isinstance(data, dict) and isinstance(data.get("sentences"), list):
                    translated = _clean_text(
                        "".join(str(s.get("trans") or "") for s in data["sentences"] if isinstance(s, dict))
                    )
                if translated:
                    source_used = "google_clients5"
        except Exception as e:
            logger.debug(f"Quick translate clients5 failed for {clean!r}: {e}")

    # Provider C: MyMemory fallback
    if not translated:
        try:
            resp = await client.get(
                "https://api.mymemory.translated.net/get",
                params={"q": clean, "langpair": f"{sl}|{tl}"},
                timeout=3.5,
            )
            if resp.status_code == 200:
                data = resp.json() or {}
                cand = _clean_text(str((data.get("responseData") or {}).get("translatedText") or ""))
                if cand and "MYMEMORY WARNING" not in cand.upper():
                    translated = cand
                    source_used = "mymemory"
        except Exception as e:
            logger.debug(f"Quick translate mymemory failed for {clean!r}: {e}")

    if translated:
        await asyncio.to_thread(save_cached_translation, clean, translated)
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return {
            "text": clean,
            "arabic_meaning": translated,
            "cached": False,
            "source": source_used,
            "elapsed_ms": elapsed_ms,
        }

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    return {
        "text": clean,
        "arabic_meaning": "",
        "cached": False,
        "source": "unavailable",
        "elapsed_ms": elapsed_ms,
    }


async def get_or_create_tts_audio(
    text: str, lang: str = "de", voice: str = "default", rate: str = "1.0"
) -> Dict[str, Any]:
    """
    Returns path to disk-cached audio/mpeg file for German text,
    fetching non-blocking MP3 bytes on first miss and caching permanently in tts_cache/.
    """
    clean = _clean_text(text)
    if not clean:
        raise ValueError("Text is required for TTS")

    TTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    digest = get_tts_cache_key(clean, lang=lang, voice=voice, rate=rate)
    target_path = TTS_CACHE_DIR / f"{digest}.mp3"

    if target_path.exists() and target_path.stat().st_size > 128:
        return {"path": target_path, "cached": True, "digest": digest}

    chunks = _chunk_tts_text(clean, max_len=180)
    client = _get_http_client()
    audio_parts: List[bytes] = []

    for chunk in chunks:
        resp = await client.get(
            "https://translate.google.com/translate_tts",
            params={
                "ie": "UTF-8",
                "client": "tw-ob",
                "tl": (lang or "de").strip().lower(),
                "q": chunk,
            },
            timeout=4.5,
        )
        if resp.status_code != 200 or not resp.content:
            raise RuntimeError(f"TTS upstream error: HTTP {resp.status_code}")
        audio_parts.append(resp.content)

    audio_bytes = b"".join(audio_parts)
    if len(audio_bytes) < 64:
        raise RuntimeError("TTS upstream returned empty audio")

    tmp_path = TTS_CACHE_DIR / f".{digest}.{os.getpid()}.tmp"
    tmp_path.write_bytes(audio_bytes)
    tmp_path.replace(target_path)
    return {"path": target_path, "cached": False, "digest": digest}
