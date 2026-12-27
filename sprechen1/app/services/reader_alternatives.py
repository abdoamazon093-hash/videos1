"""Context-aware, grammatically inflected German alternatives engine (Groq-only, SQLite-cached, ZERO Gemini)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from app.db import _ensure_reader_tables, get_db
from app.services.fast_media import (
    _GROQ_MOD,
    _dehyphenate_german_text,
    _resolve_groq_api_key,
)

logger = logging.getLogger("reader_alternatives")

ALT_CACHE_SCHEMA_VERSION = "v1"
MAX_TARGET_CHARS = 1200
MAX_SENTENCE_CHARS = 1800

ALLOWED_POS_TAGS = frozenset(
    {"noun", "verb", "adjective", "adverb", "preposition", "connector", "phrase", "sentence", "other"}
)

GROQ_ALTERNATIVES_MODELS = tuple(
    m
    for m in dict.fromkeys(
        [
            os.getenv("GROQ_ALTERNATIVES_MODEL", "").strip(),
            *getattr(_GROQ_MOD, "DEFAULT_GROQ_RICH_MODELS", ("openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b")),
        ]
    )
    if m
)


class ReaderAlternativesError(RuntimeError):
    """Structured error preserving HTTP status and rate-limit metadata."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 503,
        retry_after_sec: float = 0.0,
        limit_type: str = "error",
    ) -> None:
        super().__init__(message)
        self.status_code = int(status_code)
        self.retry_after_sec = max(0.0, float(retry_after_sec or 0.0))
        self.limit_type = str(limit_type or "error")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _collapse_ws(text: str) -> str:
    return " ".join(_dehyphenate_german_text(str(text or "")).split()).strip()


def _normalize_target_and_sentence(
    target_text: str,
    sentence_text: str,
    target_start: Optional[int] = None,
) -> Tuple[str, str, str, int, str]:
    """
    Normalizes target + sentence, classifies mode ('word'|'phrase'|'sentence'),
    locates exact target occurrence, and returns `(clean_target, clean_sentence, mode, occ_idx, marked_sentence)`.
    """
    raw_target = _collapse_ws(target_text)
    if not raw_target:
        raise ValueError("النص المحدد لاقتراح البدائل فارغ.")

    if " " not in raw_target:
        stripped = raw_target.strip(".,;:!?…\"'„“‚‘»«()[]{}—–")
        clean_target = stripped or raw_target
    else:
        clean_target = raw_target

    if len(clean_target) > MAX_TARGET_CHARS:
        clean_target = clean_target[:MAX_TARGET_CHARS].rsplit(" ", 1)[0].strip() or clean_target[:MAX_TARGET_CHARS]

    clean_sentence = _collapse_ws(sentence_text) or clean_target
    if len(clean_sentence) > MAX_SENTENCE_CHARS:
        idx_hint = clean_sentence.lower().find(clean_target.lower())
        if idx_hint >= 0:
            half = MAX_SENTENCE_CHARS // 2
            s0 = max(0, idx_hint - half)
            e0 = min(len(clean_sentence), s0 + MAX_SENTENCE_CHARS)
            clean_sentence = clean_sentence[s0:e0].strip()
        else:
            clean_sentence = clean_sentence[:MAX_SENTENCE_CHARS].strip()

    words = [w for w in clean_target.split(" ") if w]
    sent_words = [w for w in clean_sentence.split(" ") if w]
    if len(words) <= 1:
        mode = "word"
    elif clean_target.rstrip(".!?") == clean_sentence.rstrip(".!?") or (
        len(words) >= 5 and len(clean_target) >= 0.78 * len(clean_sentence)
    ):
        mode = "sentence"
    else:
        mode = "phrase"
    if mode == "phrase" and len(sent_words) <= len(words) and len(words) >= 5:
        mode = "sentence"

    # Locate exact occurrence of clean_target inside clean_sentence
    occ_idx = 0
    marked_sentence = clean_sentence
    esc_target = re.escape(clean_target)
    if mode == "word":
        wb_pat = rf"(?<![A-Za-zÄÖÜäöüß0-9]){esc_target}(?![A-Za-zÄÖÜäöüß0-9])"
        matches = list(re.finditer(wb_pat, clean_sentence)) or list(re.finditer(wb_pat, clean_sentence, flags=re.IGNORECASE))
    else:
        matches = []
    if not matches:
        matches = list(re.finditer(esc_target, clean_sentence))
    if not matches:
        matches = list(re.finditer(esc_target, clean_sentence, flags=re.IGNORECASE))

    if matches:
        chosen = matches[0]
        if target_start is not None and len(matches) > 1:
            hint = max(0, int(target_start))
            best_i = 0
            best_dist = abs(matches[0].start() - hint)
            for i, m in enumerate(matches):
                d = abs(m.start() - hint)
                if d < best_dist:
                    best_dist = d
                    best_i = i
            occ_idx = best_i
            chosen = matches[best_i]
        s_i, e_i = chosen.start(), chosen.end()
        marked_sentence = f"{clean_sentence[:s_i]}[[{clean_sentence[s_i:e_i]}]]{clean_sentence[e_i:]}"

    return clean_target, clean_sentence, mode, occ_idx, marked_sentence


def build_alternatives_cache_key(
    clean_target: str,
    clean_sentence: str,
    occ_idx: int = 0,
) -> Tuple[str, str]:
    """Builds deterministic cache key `(cache_key, sentence_hash)` from normalized target + sentence."""
    sent_hash = hashlib.sha256(clean_sentence.encode("utf-8")).hexdigest()
    occ_suffix = f"#occ{int(occ_idx)}" if int(occ_idx or 0) > 0 else ""
    key = f"{ALT_CACHE_SCHEMA_VERSION}::{clean_target}{occ_suffix}::{sent_hash}"
    return key, sent_hash


def _get_cached_alternatives(cache_key: str) -> Optional[Dict[str, Any]]:
    with get_db() as conn:
        _ensure_reader_tables(conn)
        row = conn.execute(
            """
            SELECT target_text, sentence_text, mode, result_json, provider, model
            FROM reader_context_alternatives_cache
            WHERE cache_key = ?
            """,
            (cache_key,),
        ).fetchone()
        if not row or not row["result_json"]:
            return None
        try:
            payload = json.loads(row["result_json"])
        except Exception:
            return None
        if not isinstance(payload, dict) or not isinstance(payload.get("items"), list) or not payload["items"]:
            return None
        return {
            "target_text": str(row["target_text"]),
            "sentence_text": str(row["sentence_text"]),
            "mode": str(row["mode"] or "word"),
            "pos": str(payload.get("pos") or "other"),
            "items": payload["items"],
            "provider": str(row["provider"] or "groq"),
            "model": str(row["model"] or ""),
            "cached": True,
        }


def _save_cached_alternatives(
    cache_key: str,
    clean_target: str,
    clean_sentence: str,
    sent_hash: str,
    mode: str,
    pos: str,
    items: List[Dict[str, Any]],
    provider: str = "groq",
    model: str = "",
) -> None:
    now = _utc_now_iso()
    result_json = json.dumps({"pos": pos, "items": items}, ensure_ascii=False, separators=(",", ":"))
    with get_db() as conn:
        _ensure_reader_tables(conn)
        conn.execute(
            """
            INSERT INTO reader_context_alternatives_cache (
                cache_key, target_text, sentence_text, sentence_hash, mode,
                result_json, provider, model, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(cache_key) DO UPDATE SET
                target_text = excluded.target_text,
                sentence_text = excluded.sentence_text,
                sentence_hash = excluded.sentence_hash,
                mode = excluded.mode,
                result_json = excluded.result_json,
                provider = excluded.provider,
                model = excluded.model,
                updated_at = excluded.updated_at
            """,
            (
                cache_key,
                clean_target,
                clean_sentence,
                sent_hash,
                mode,
                result_json,
                (provider or "groq").strip(),
                (model or "").strip(),
                now,
                now,
            ),
        )


def _align_span_in_sentence(clean_sentence: str, raw_span: str, clean_target: str) -> Optional[str]:
    """Ensures `original_span` genuinely exists in `clean_sentence` and covers `clean_target`."""
    span = _collapse_ws(raw_span)
    if not span:
        return None
    if clean_target.casefold() not in span.casefold():
        return None
    idx = clean_sentence.find(span)
    if idx >= 0:
        return clean_sentence[idx : idx + len(span)]
    m_ci = re.search(re.escape(span), clean_sentence, flags=re.IGNORECASE)
    if m_ci:
        return clean_sentence[m_ci.start() : m_ci.end()]
    # Allow minor punctuation spacing flexibility
    parts = [re.escape(tok) for tok in span.split(" ") if tok]
    if parts:
        flex_pat = r"\s+".join(parts)
        m_flex = re.search(flex_pat, clean_sentence, flags=re.IGNORECASE)
        if m_flex:
            return clean_sentence[m_flex.start() : m_flex.end()]
    return None


def _sanitize_alternatives_payload(
    raw_parsed: Dict[str, Any],
    clean_target: str,
    clean_sentence: str,
    mode: str,
) -> Tuple[str, List[Dict[str, Any]]]:
    raw_pos = str(raw_parsed.get("pos") or "").strip().lower()
    if raw_pos not in ALLOWED_POS_TAGS:
        raw_pos = "sentence" if mode == "sentence" else ("phrase" if mode == "phrase" else "other")

    raw_items = raw_parsed.get("items")
    if not isinstance(raw_items, list):
        raw_items = raw_parsed.get("alternatives") if isinstance(raw_parsed.get("alternatives"), list) else []

    max_items = 6 if mode == "word" else 5
    seen_keys = set()
    cleaned_items: List[Dict[str, Any]] = []

    for entry in raw_items:
        if not isinstance(entry, dict):
            continue
        repl = _collapse_ws(str(entry.get("replacement") or ""))
        if not repl:
            continue
        if repl.casefold() == clean_target.casefold():
            continue

        lemma = _collapse_ws(str(entry.get("lemma") or repl)) or repl
        meaning_ar = _collapse_ws(str(entry.get("meaning_ar") or "")) or "بديل مطابق للسياق"
        note_ar = _collapse_ws(str(entry.get("note_ar") or ""))[:60]
        gender_change = bool(entry.get("gender_change"))

        phrase_override: Optional[Dict[str, str]] = None
        raw_po = entry.get("phrase_override")
        if isinstance(raw_po, dict):
            orig_span = _align_span_in_sentence(
                clean_sentence,
                str(raw_po.get("original_span") or raw_po.get("replace_target") or ""),
                clean_target,
            )
            repl_span = _collapse_ws(str(raw_po.get("replacement_span") or raw_po.get("replace_with") or ""))
            if orig_span and repl_span and orig_span.casefold() != repl_span.casefold():
                phrase_override = {
                    "original_span": orig_span,
                    "replacement_span": repl_span,
                }

        dedup_key = (
            f"{repl.casefold()}::{(phrase_override['replacement_span'].casefold() if phrase_override else '')}"
        )
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)

        cleaned_items.append(
            {
                "replacement": repl,
                "lemma": lemma,
                "meaning_ar": meaning_ar,
                "note_ar": note_ar,
                "gender_change": gender_change,
                "phrase_override": phrase_override,
            }
        )
        if len(cleaned_items) >= max_items:
            break

    return raw_pos, cleaned_items


def _build_alternatives_messages(
    clean_target: str,
    clean_sentence: str,
    mode: str,
    marked_sentence: str,
    *,
    force_refresh: bool = False,
) -> List[Dict[str, str]]:
    if mode == "word":
        count_rule = "Return 4 to 6 natural B1+/B2 German alternatives."
    elif mode == "phrase":
        count_rule = "Return 3 to 5 natural B1+/B2 German alternative phrasings."
    else:
        count_rule = "Return 3 to 5 natural B1+/B2 German alternative sentence rephrasings."

    refresh_hint = (
        "\nProvide a fresh, varied set of natural alternatives distinct from overly obvious clichés while still 100% accurate."
        if force_refresh
        else ""
    )

    system_prompt = (
        "You are an expert German-as-a-Foreign-Language (DaF B1+/B2) lexicographer, grammarian, and Arabic bilingual coach.\n"
        "Your ONLY job is to generate strictly context-bound, ALREADY GRAMMATICALLY INFLECTED drop-in German alternatives "
        "for the target word/phrase/sentence marked with [[...]] inside the given German sentence.\n"
        "Respond ONLY with valid JSON. Never include markdown outside JSON or commentary."
    )

    user_prompt = (
        f'Target selection: "{clean_target}" (mode: {mode})\n'
        f'Full German sentence (target marked in [[...]]): "{marked_sentence}"\n'
        f'Plain sentence: "{clean_sentence}"\n'
        f"{count_rule}{refresh_hint}\n\n"
        "CRITICAL CONTEXT & GRAMMAR RULES (STRICTLY ENFORCED):\n"
        "1) CONTEXT LOCK: Every alternative MUST match the EXACT meaning, tone, and collocation in THIS sentence. NEVER return out-of-context dictionary synonyms.\n"
        "2) EXACT DROP-IN INFLECTION: Every `replacement` MUST already be conjugated/declined to drop seamlessly into the [[...]] slot:\n"
        "   - Verbs: match exact tense, person, number, mood, separable prefix placement, OR `zu`-infinitive! "
        "(Example: for [[wegzuwerfen]] in 'statt ... [[wegzuwerfen]]' -> 'fortzuwerfen', 'zu entsorgen', 'wegzuschmeißen' — NEVER bare 'entsorgen'!)\n"
        "   - Adjectives: match exact adjective declension ending in this noun phrase! "
        "(Example: for 'einen [[stabilen]] Becher' -> 'robusten', 'hochwertigen', 'dichten' — NEVER uninflected 'robust'!)\n"
        "   - Capitalization: match sentence-position capitalization of [[target]].\n"
        "3) NOUNS & GENDER / PREPOSITION SAFETY:\n"
        "   - Prioritize natural alternatives with the SAME grammatical gender & number (`gender_change: false`, `phrase_override: null`).\n"
        "   - If an excellent alternative has a DIFFERENT gender OR requires adjusting a preceding article/adjective/preposition/detached prefix, "
        "set `gender_change: true` AND provide `phrase_override` with:\n"
        '     * `original_span`: EXACT verbatim substring from Plain sentence containing the target and its affected article/adjectives/preposition (e.g. "eine eigene, wiederverwendbare Trinkflasche")\n'
        '     * `replacement_span`: grammatically corrected drop-in replacement (e.g. "einen eigenen, wiederverwendbaren Thermobecher")\n'
        "   - NEVER invent words in `original_span` that do not appear verbatim in Plain sentence.\n"
        "4) PHRASES & FULL SENTENCES: Preserve exact meaning and clean natural B1+/B2 German syntax so `replacement` fits seamlessly.\n"
        "5) ARABIC GLOSS & TAG:\n"
        "   - `meaning_ar`: concise, natural Arabic meaning/nuance in this specific context (3-8 words).\n"
        "   - `note_ar`: short Arabic label like 'B2 طبيعي', 'رسمي أكتر', 'أسهل للحفظ', 'عامي لطيف', or 'تغيير جنس الاسم'.\n"
        "6) NEVER return the exact same target text as an alternative.\n\n"
        "Return ONLY valid JSON with this exact schema:\n"
        "{\n"
        '  "pos": "noun|verb|adjective|adverb|preposition|connector|phrase|sentence|other",\n'
        '  "items": [\n'
        "    {\n"
        '      "replacement": "exact inflected German text",\n'
        '      "lemma": "base citation form (e.g. der Thermobecher / entsorgen)",\n'
        '      "meaning_ar": "المعنى الدقيق في السياق",\n'
        '      "note_ar": "B2 طبيعي",\n'
        '      "gender_change": false,\n'
        '      "phrase_override": null\n'
        "    }\n"
        "  ]\n"
        "}"
    )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _invoke_groq_alternatives_sync(
    messages: List[Dict[str, str]],
    *,
    temperature: float = 0.2,
) -> Dict[str, Any]:
    api_key = _resolve_groq_api_key()
    if not api_key:
        raise ReaderAlternativesError(
            "مفتاح GROQ_API_KEY غير مضبوط في .env.",
            status_code=503,
            limit_type="no_key",
        )
    try:
        return _GROQ_MOD.post_groq_chat_json(
            api_key,
            messages,
            models=GROQ_ALTERNATIVES_MODELS,
            temperature=temperature,
            timeout_sec=18.0,
            max_tokens=1400,
            min_tokens_headroom=1100,
            max_inline_wait_sec=2.0,
        )
    except _GROQ_MOD.GroqCallError as gce:
        if int(gce.status_code) == 429:
            msg = (
                "تم الوصول للحد اليومي المؤقت لطلبات Groq (HTTP 429). حاول بعد قليل."
                if gce.limit_type == "daily"
                else "تم الوصول للحد المؤقت لطلبات Groq (HTTP 429). انتظر ثوانٍ وحاول مجدداً."
            )
            raise ReaderAlternativesError(
                msg,
                status_code=429,
                retry_after_sec=gce.retry_after_sec,
                limit_type=gce.limit_type,
            ) from gce
        raise ReaderAlternativesError(
            str(gce) or "تعذر الاتصال بخدمة Groq حالياً.",
            status_code=int(gce.status_code or 502),
            retry_after_sec=gce.retry_after_sec,
            limit_type=gce.limit_type,
        ) from gce
    except Exception as exc:
        raise ReaderAlternativesError(
            f"تعذر توليد البدائل حالياً: {exc}",
            status_code=502,
            limit_type="error",
        ) from exc


async def _call_groq_context_alternatives(
    clean_target: str,
    clean_sentence: str,
    mode: str,
    marked_sentence: str,
    *,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    messages = _build_alternatives_messages(
        clean_target,
        clean_sentence,
        mode,
        marked_sentence,
        force_refresh=force_refresh,
    )
    temp = 0.45 if force_refresh else 0.2
    return await asyncio.to_thread(_invoke_groq_alternatives_sync, messages, temperature=temp)


async def generate_reader_context_alternatives(
    target_text: str,
    sentence_text: str,
    *,
    target_start: Optional[int] = None,
    target_end: Optional[int] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """
    Generates or fetches SQLite-cached context-aware, inflected German alternatives
    for a clicked word, phrase, or sentence (Groq-only, ZERO Gemini).
    """
    _ = target_end  # accepted for explicit span symmetry; target_start disambiguates repeated tokens
    clean_target, clean_sentence, mode, occ_idx, marked_sentence = _normalize_target_and_sentence(
        target_text,
        sentence_text,
        target_start=target_start,
    )
    cache_key, sent_hash = build_alternatives_cache_key(clean_target, clean_sentence, occ_idx=occ_idx)

    if not force:
        cached = await asyncio.to_thread(_get_cached_alternatives, cache_key)
        if cached:
            return cached

    raw_parsed = await _call_groq_context_alternatives(
        clean_target,
        clean_sentence,
        mode,
        marked_sentence,
        force_refresh=bool(force),
    )
    if not isinstance(raw_parsed, dict):
        raise ReaderAlternativesError("رد Groq غير صالح لتوليد البدائل.", status_code=502, limit_type="invalid_json")

    pos, items = _sanitize_alternatives_payload(raw_parsed, clean_target, clean_sentence, mode)
    if not items:
        raise ReaderAlternativesError(
            "لم يرجع النموذج بدائل صالحة لهذا السياق. جرّب التوليد مجدداً.",
            status_code=502,
            limit_type="empty",
        )

    model_used = str(raw_parsed.get("_model") or "")
    await asyncio.to_thread(
        _save_cached_alternatives,
        cache_key,
        clean_target,
        clean_sentence,
        sent_hash,
        mode,
        pos,
        items,
        "groq",
        model_used,
    )

    return {
        "target_text": clean_target,
        "sentence_text": clean_sentence,
        "mode": mode,
        "pos": pos,
        "items": items,
        "provider": "groq",
        "model": model_used,
        "cached": False,
    }
