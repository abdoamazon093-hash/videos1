import asyncio
import hashlib
import html
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
import httpx

from app import config as app_config
from app.config import BASE_DIR
from app.db import (
    get_cached_context_translation,
    get_cached_translation,
    save_cached_context_translation,
    save_cached_translation,
)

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
    parts = re.split(r"(?<=[.!?;,])\s+", clean)
    buf = ""
    for part in parts:
        if not part:
            continue
        if len(part) > max_len:
            for w in part.split(" "):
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


MYMEMORY_SAFE_MAX_BYTES = 420
_MYMEMORY_BAD_MARKERS = (
    "MYMEMORY WARNING",
    "QUERY LENGTH LIMIT EXCEEDED",
    "YOU USED ALL AVAILABLE FREE TRANSLATIONS",
    "INVALID EMAIL PROVIDED",
    "PLEASE SELECT TWO DISTINCT LANGUAGES",
)
_WHISPER_HALLUCINATIONS = {
    "vielen dank",
    "vielen dank.",
    "vielen dank für ihre aufmerksamkeit.",
    "untertitel der amara.org-community",
    "untertitel im auftrag des zdf",
    "danke fürs zuschauen.",
    "شكراً لمشاهدتكم",
    "شكرا لمشاهدتكم",
    "اشتركوا في القناة",
}


def split_text_utf8_chunks(text: str, max_bytes: int = MYMEMORY_SAFE_MAX_BYTES) -> List[str]:
    """Splits text safely into UTF-8 chunks <= max_bytes without breaking words or multi-byte chars."""
    clean = _clean_text(text)
    if not clean:
        return []
    if len(clean.encode("utf-8")) <= max_bytes:
        return [clean]

    def _slice_token(tok: str) -> List[str]:
        out: List[str] = []
        buf = ""
        for ch in tok:
            cand = buf + ch
            if len(cand.encode("utf-8")) <= max_bytes:
                buf = cand
            else:
                if buf:
                    out.append(buf)
                buf = ch
        if buf:
            out.append(buf)
        return out

    chunks: List[str] = []
    parts = re.split(r"(?<=[.!?؟،,;:\n])\s+", clean)
    buf = ""
    for part in parts:
        if not part:
            continue
        if len(part.encode("utf-8")) > max_bytes:
            for word in part.split(" "):
                if not word:
                    continue
                if len(word.encode("utf-8")) > max_bytes:
                    if buf:
                        chunks.append(buf)
                        buf = ""
                    chunks.extend(_slice_token(word))
                    continue
                cand = f"{buf} {word}".strip() if buf else word
                if len(cand.encode("utf-8")) <= max_bytes:
                    buf = cand
                else:
                    if buf:
                        chunks.append(buf)
                    buf = word
        else:
            cand = f"{buf} {part}".strip() if buf else part
            if len(cand.encode("utf-8")) <= max_bytes:
                buf = cand
            else:
                if buf:
                    chunks.append(buf)
                buf = part
    if buf:
        chunks.append(buf)
    return chunks


def _decode_and_validate_mymemory(data: Dict[str, Any]) -> str:
    status_code = str(data.get("responseStatus", "200")).strip()
    raw = str((data.get("responseData") or {}).get("translatedText") or "")
    decoded = _clean_text(html.unescape(raw))
    if not decoded or status_code != "200":
        return ""
    upper = decoded.upper()
    if any(marker in upper for marker in _MYMEMORY_BAD_MARKERS):
        logger.warning(f"Rejected MyMemory warning/quota text: {decoded[:120]}")
        return ""
    return decoded


async def _translate_chunk_mymemory(
    client: httpx.AsyncClient, chunk: str, sl: str, tl: str, email: str
) -> str:
    params: Dict[str, str] = {"q": chunk, "langpair": f"{sl}|{tl}"}
    if email:
        params["de"] = email
    resp = await client.get(
        "https://api.mymemory.translated.net/get",
        params=params,
        timeout=4.0,
    )
    if resp.status_code != 200:
        return ""
    return _decode_and_validate_mymemory(resp.json() or {})


async def _translate_via_mymemory(
    client: httpx.AsyncClient, clean: str, sl: str, tl: str, email: str
) -> str:
    chunks = split_text_utf8_chunks(clean, max_bytes=MYMEMORY_SAFE_MAX_BYTES)
    if not chunks:
        return ""
    if len(chunks) == 1:
        return await _translate_chunk_mymemory(client, chunks[0], sl, tl, email)
    results = await asyncio.gather(
        *[_translate_chunk_mymemory(client, ch, sl, tl, email) for ch in chunks],
        return_exceptions=True,
    )
    parts: List[str] = []
    for res in results:
        if isinstance(res, Exception) or not res:
            return ""
        parts.append(str(res))
    return _clean_text(" ".join(parts))


def _is_suspicious_short_translation(source_text: str, translated_text: str) -> bool:
    """Rejects bloated TM garbage when translating short 1-2 word inputs."""
    clean_src = _clean_text(source_text)
    clean_tr = _clean_text(translated_text)
    if not clean_src or not clean_tr:
        return True
    src_words = [w for w in clean_src.split(" ") if w]
    tr_words = [w for w in clean_tr.split(" ") if w]
    if 1 <= len(src_words) <= 2 and len(tr_words) >= 6:
        return True
    return False


GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_CONTEXT_MODELS = [
    m for m in dict.fromkeys([
        os.getenv("GROQ_CONTEXT_TRANSLATE_MODEL", "").strip(),
        "qwen/qwen3.8-27b",
        "openai/gpt-oss-120b",
    ])
    if m
]


def _trim_context_around_word(word: str, context_sentence: str, max_len: int = 300) -> str:
    norm = _clean_text(context_sentence)
    if not norm or len(norm) <= max_len:
        return norm
    idx = norm.lower().find(word.lower())
    if idx < 0:
        return norm[:max_len].strip()
    half = max_len // 2
    start = max(0, idx - half)
    end = min(len(norm), start + max_len)
    if start > 0:
        sp = norm.find(" ", start)
        if 0 <= sp < idx:
            start = sp + 1
    if end < len(norm):
        sp = norm.rfind(" ", idx, end)
        if sp > idx:
            end = sp
    return norm[start:end].strip()


def _strip_json_response(raw_text: str) -> str:
    txt = re.sub(r"<think>.*?</think>", "", str(raw_text or ""), flags=re.S | re.I).strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt, flags=re.I)
        txt = re.sub(r"\s*```$", "", txt)
    return txt.strip()


async def _call_groq_context_meaning(word: str, context_sentence: str) -> Optional[Dict[str, str]]:
    """Fast Groq-only contextual German->Arabic word lookup (4.5s timeout, ZERO Gemini)."""
    api_key = (getattr(app_config, "GROQ_API_KEY", "") or os.getenv("GROQ_API_KEY", "")).strip()
    if not api_key:
        return None

    trimmed = _trim_context_around_word(word, context_sentence, max_len=300)
    if not trimmed:
        return None

    system_prompt = (
        "You are a precise German-Arabic lexicographer. "
        "Respond ONLY with valid JSON. Never include extra commentary."
    )
    user_prompt = (
        f'Selected German word: "{word}"\n'
        f'Surrounding German sentence: "{trimmed}"\n\n'
        "Task: Determine the exact Arabic meaning of the selected word STRICTLY as used in this sentence.\n"
        "Return ONLY this JSON object:\n"
        "{\n"
        '  "context_meaning_ar": "1-4 concise Arabic words strictly for this sentence context",\n'
        '  "other_meanings_ar": "1-3 other common everyday Arabic meanings separated by \' • \', or empty string if there is only one main meaning",\n'
        '  "lemma": "base German dictionary form (e.g. bloß, infinitive verb, or noun)"\n'
        "}"
    )

    client = _get_http_client()
    for model in GROQ_CONTEXT_MODELS:
        try:
            resp = await client.post(
                GROQ_CHAT_URL,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": 0.1,
                    "response_format": {"type": "json_object"},
                },
                timeout=httpx.Timeout(4.5, connect=2.0),
            )
            if resp.status_code != 200:
                logger.debug("Groq context translate model %s returned HTTP %s", model, resp.status_code)
                continue
            body = resp.json()
            raw_content = (
                body.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
            )
            parsed = json.loads(_strip_json_response(raw_content))
            if not isinstance(parsed, dict):
                continue
            cm = _clean_text(str(parsed.get("context_meaning_ar") or ""))
            if not cm:
                continue
            om = _clean_text(str(parsed.get("other_meanings_ar") or ""))
            # Normalize bullet spacing
            if om:
                parts = [p.strip() for p in re.split(r"\s*[•|,/؛،]+\s*", om) if p.strip()]
                parts = [p for p in parts if p != cm][:3]
                om = " • ".join(parts)
            lm = _clean_text(str(parsed.get("lemma") or ""))
            return {
                "context_meaning_ar": cm,
                "other_meanings_ar": om,
                "lemma": lm,
            }
        except Exception as exc:
            logger.debug("Groq context translate model %s failed: %s", model, exc)
            continue
    return None


async def quick_translate_de_to_ar(
    text: str,
    source_lang: str = "de",
    target_lang: str = "ar",
    context_sentence: str = "",
) -> Dict[str, Any]:
    """
    Zero-Gemini contextual + free-fallback fast translator:
    When `context_sentence` is provided (DE->AR short word/phrase):
      1) SQLite `context_word_translations` cache by (word + sha256(sentence)) (0ms)
      2) Groq-first (4.5s tight timeout, ZERO Gemini)
      3) Fallback to free SQLite + Google Translate HTTP + MyMemory
    """
    t0 = time.perf_counter()
    clean = _clean_text(text)
    sl = (source_lang or "de").strip().lower()
    tl = (target_lang or "ar").strip().lower()
    if not clean:
        return {
            "text": "",
            "source_lang": sl,
            "target_lang": tl,
            "translated_text": "",
            "arabic_meaning": "",
            "meaning_ar": "",
            "context_meaning_ar": "",
            "other_meanings_ar": "",
            "lemma": "",
            "is_contextual": False,
            "cached": False,
            "provider": "fallback",
            "source": "empty",
            "elapsed_ms": 0,
        }

    trimmed_ctx = _trim_context_around_word(clean, context_sentence, max_len=300)
    word_count = len([w for w in clean.split(" ") if w])
    if trimmed_ctx and sl == "de" and tl == "ar" and 1 <= word_count <= 5:
        ctx_hit = await asyncio.to_thread(get_cached_context_translation, clean, trimmed_ctx)
        if ctx_hit:
            cm = ctx_hit["context_meaning_ar"]
            return {
                "text": clean,
                "source_lang": sl,
                "target_lang": tl,
                "translated_text": cm,
                "arabic_meaning": cm,
                "meaning_ar": cm,
                "context_meaning_ar": cm,
                "other_meanings_ar": ctx_hit["other_meanings_ar"],
                "lemma": ctx_hit["lemma"],
                "is_contextual": True,
                "cached": True,
                "provider": ctx_hit["provider"] or "groq",
                "source": "context_sqlite_cache",
                "elapsed_ms": int((time.perf_counter() - t0) * 1000),
            }

        groq_res = await _call_groq_context_meaning(clean, trimmed_ctx)
        if groq_res and groq_res.get("context_meaning_ar"):
            cm = groq_res["context_meaning_ar"]
            om = groq_res.get("other_meanings_ar", "")
            lm = groq_res.get("lemma", "")
            await asyncio.to_thread(
                save_cached_context_translation,
                clean,
                trimmed_ctx,
                cm,
                om,
                lm,
                "groq",
            )
            return {
                "text": clean,
                "source_lang": sl,
                "target_lang": tl,
                "translated_text": cm,
                "arabic_meaning": cm,
                "meaning_ar": cm,
                "context_meaning_ar": cm,
                "other_meanings_ar": om,
                "lemma": lm,
                "is_contextual": True,
                "cached": False,
                "provider": "groq",
                "source": "groq_context",
                "elapsed_ms": int((time.perf_counter() - t0) * 1000),
            }

    # Layer 1: SQLite permanent cache (non-contextual fallback)
    cached_val = await asyncio.to_thread(get_cached_translation, clean, sl, tl)
    if cached_val and not _is_suspicious_short_translation(clean, cached_val):
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return {
            "text": clean,
            "source_lang": sl,
            "target_lang": tl,
            "translated_text": cached_val,
            "arabic_meaning": cached_val,
            "meaning_ar": cached_val,
            "context_meaning_ar": cached_val,
            "other_meanings_ar": "",
            "lemma": "",
            "is_contextual": False,
            "cached": True,
            "provider": "fallback",
            "source": "sqlite_cache",
            "elapsed_ms": elapsed_ms,
        }

    translated = ""
    source_used = "unavailable"
    client = _get_http_client()

    # Layer 2 (PRIMARY): Google Translate gtx HTTP (free, zero Gemini, high single-word accuracy)
    try:
        resp = await client.get(
            "https://translate.googleapis.com/translate_a/single",
            params={"client": "gtx", "sl": sl, "tl": tl, "dt": "t", "q": clean},
            timeout=3.5,
        )
        if resp.status_code == 200:
            data = resp.json()
            if isinstance(data, list) and data and isinstance(data[0], list):
                segments = [
                    seg[0]
                    for seg in data[0]
                    if isinstance(seg, list) and seg and isinstance(seg[0], str)
                ]
                cand = _clean_text(html.unescape("".join(segments)))
                if cand and not _is_suspicious_short_translation(clean, cand):
                    translated = cand
                    source_used = "google_translate"
    except Exception as e:
        logger.debug(f"Fallback gtx translate failed for {clean[:40]!r}: {e}")

    # Layer 3 (Secondary): clients5 Google Translate HTTP
    if not translated:
        try:
            resp = await client.get(
                "https://clients5.google.com/translate_a/t",
                params={"client": "dict-chrome-ex", "sl": sl, "tl": tl, "q": clean},
                timeout=3.0,
            )
            if resp.status_code == 200:
                data = resp.json()
                cand = ""
                if isinstance(data, list) and data and isinstance(data[0], str):
                    cand = _clean_text(html.unescape(data[0]))
                elif isinstance(data, dict) and isinstance(data.get("sentences"), list):
                    cand = _clean_text(
                        html.unescape(
                            "".join(str(s.get("trans") or "") for s in data["sentences"] if isinstance(s, dict))
                        )
                    )
                if cand and not _is_suspicious_short_translation(clean, cand):
                    translated = cand
                    source_used = "google_clients5"
        except Exception as e:
            logger.debug(f"Fallback clients5 translate failed for {clean[:40]!r}: {e}")

    # Layer 4 (Fallback ONLY): MyMemory API guarded by short-word TM sanity validator
    if not translated:
        mymemory_email = (getattr(app_config, "MYMEMORY_EMAIL", "") or "").strip()
        try:
            cand = await _translate_via_mymemory(client, clean, sl, tl, mymemory_email)
            if cand and _is_suspicious_short_translation(clean, cand):
                logger.warning(f"Rejected bloated MyMemory translation for {clean!r}: {cand[:80]!r}")
                cand = ""
            if cand:
                translated = cand
                source_used = "mymemory"
        except Exception as e:
            logger.debug(f"MyMemory translate failed for {clean[:40]!r}: {e}")

    if translated:
        await asyncio.to_thread(save_cached_translation, clean, translated, sl, tl)
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return {
            "text": clean,
            "source_lang": sl,
            "target_lang": tl,
            "translated_text": translated,
            "arabic_meaning": translated,
            "meaning_ar": translated,
            "context_meaning_ar": translated,
            "other_meanings_ar": "",
            "lemma": "",
            "is_contextual": False,
            "cached": False,
            "provider": "fallback",
            "source": source_used,
            "elapsed_ms": elapsed_ms,
        }

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    return {
        "text": clean,
        "source_lang": sl,
        "target_lang": tl,
        "translated_text": "",
        "arabic_meaning": "",
        "meaning_ar": "",
        "context_meaning_ar": "",
        "other_meanings_ar": "",
        "lemma": "",
        "is_contextual": False,
        "cached": False,
        "provider": "fallback",
        "source": "unavailable",
        "elapsed_ms": elapsed_ms,
    }


async def translate_text_fast(
    text: str, source_lang: str = "de", target_lang: str = "ar"
) -> Dict[str, Any]:
    return await quick_translate_de_to_ar(text, source_lang=source_lang, target_lang=target_lang)


async def transcribe_audio_groq(
    audio_bytes: bytes,
    filename: str = "speech.webm",
    content_type: str = "audio/webm",
    language: str = "de",
) -> Dict[str, Any]:
    """Transcribes browser audio asynchronously via Groq Whisper (whisper-large-v3-turbo)."""
    groq_key = (getattr(app_config, "GROQ_API_KEY", "") or "").strip()
    if not groq_key:
        raise RuntimeError("Groq Whisper API key is not configured.")

    if not audio_bytes or len(audio_bytes) < 200:
        return {"text": "", "latency_ms": 0, "engine": "groq-whisper", "model": "", "empty": True}

    lang_norm = "ar" if (language or "de").strip().lower().startswith("ar") else "de"
    primary_model = (getattr(app_config, "GROQ_WHISPER_MODEL", "") or "whisper-large-v3-turbo").strip()
    candidates = [primary_model]
    if "whisper-large-v3" not in candidates:
        candidates.append("whisper-large-v3")

    client = _get_http_client()
    t0 = time.perf_counter()
    last_err: Optional[str] = None

    for model_name in candidates:
        try:
            resp = await client.post(
                "https://api.groq.com/openai/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {groq_key}"},
                data={
                    "model": model_name,
                    "language": lang_norm,
                    "response_format": "verbose_json",
                    "temperature": "0",
                },
                files={"file": (filename or "speech.webm", audio_bytes, content_type or "audio/webm")},
                timeout=12.0,
            )
            if resp.status_code == 200:
                data = resp.json() or {}
                raw_text = _clean_text(str(data.get("text") or ""))
                segments = data.get("segments") or []
                if segments and all(float(s.get("no_speech_prob", 0.0) or 0.0) >= 0.72 for s in segments):
                    raw_text = ""
                elif raw_text.lower() in _WHISPER_HALLUCINATIONS:
                    if not segments or any(float(s.get("no_speech_prob", 0.0) or 0.0) >= 0.45 for s in segments):
                        raw_text = ""
                elapsed_ms = int((time.perf_counter() - t0) * 1000)
                return {
                    "text": raw_text,
                    "latency_ms": elapsed_ms,
                    "engine": "groq-whisper",
                    "model": model_name,
                    "empty": not bool(raw_text),
                }
            last_err = f"HTTP {resp.status_code}"
            if resp.status_code not in (429, 500, 502, 503, 504):
                break
        except Exception as e:
            last_err = type(e).__name__

    raise RuntimeError(f"Groq Whisper transcription failed ({last_err or 'unknown'})")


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
