"""Sentence Memorizer service:
1. Pure-Python deterministic German sentence splitter (5 clean modes, 0ms)
2. Permanent SQLite storage (`memory_sentences` + `memory_sentence_splits`)
3. Single fast Groq-first (Gemini-fallback) structured JSON contextual analyzer
"""

from __future__ import annotations

import json
import logging
import re
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

from app.db import _ensure_memory_sentences_tables, get_db
from app.services.review_generator import _call_gemini_json, _call_groq_json

logger = logging.getLogger("sentence_memorizer")

ALLOWED_SPLIT_MODES = ("natural", "punctuation", "conjunctions", "words_3", "words_4")

GERMAN_CLAUSE_STARTERS = frozenset(
    {
        "und",
        "oder",
        "aber",
        "denn",
        "sondern",
        "weil",
        "dass",
        "wenn",
        "obwohl",
        "während",
        "bevor",
        "nachdem",
        "damit",
        "sodass",
        "falls",
        "ob",
        "als",
        "bis",
        "seit",
        "da",
    }
)

_PURE_PUNCT_RE = re.compile(r"^[,.;:!?–—\-\(\)\[\]\"'„“‚‘«»]+$")
_PUNCT_BOUNDARY_RE = re.compile(r"(?:\s*[–—]+|[,.;:?!]+)(?=\s|$)")
_SENTENCE_END_PUNCT_RE = re.compile(r"(?:\s*[–—]+|[.:?!]+)(?=\s|$)")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def normalize_split_mode(mode: str | None) -> str:
    m = (mode or "natural").strip().lower()
    return m if m in ALLOWED_SPLIT_MODES else "natural"


def _attach_lonely_punct(tokens: List[str]) -> List[str]:
    merged: List[str] = []
    for tok in tokens:
        t = tok.strip()
        if not t:
            continue
        if _PURE_PUNCT_RE.match(t):
            if merged:
                merged[-1] = f"{merged[-1]} {t}"
            else:
                merged.append(t)
        else:
            merged.append(t)
    return merged


def _split_fixed_words(text: str, width: int) -> List[str]:
    raw_tokens = _attach_lonely_punct(text.split())
    if not raw_tokens:
        return []
    chunks: List[List[str]] = [
        raw_tokens[i : i + width] for i in range(0, len(raw_tokens), width)
    ]
    if len(chunks) >= 2 and len(chunks[-1]) == 1:
        chunks[-2].extend(chunks[-1])
        chunks.pop()
    return [" ".join(c) for c in chunks]


def _split_by_punctuation(text: str) -> List[str]:
    raw_chunks: List[str] = []
    last = 0
    for m in _PUNCT_BOUNDARY_RE.finditer(text):
        end = m.end()
        part = text[last:end].strip()
        if part:
            if _PURE_PUNCT_RE.match(part) and raw_chunks:
                raw_chunks[-1] = f"{raw_chunks[-1]} {part}"
            else:
                raw_chunks.append(part)
        last = end
    tail = text[last:].strip()
    if tail:
        if _PURE_PUNCT_RE.match(tail) and raw_chunks:
            raw_chunks[-1] = f"{raw_chunks[-1]} {tail}"
        else:
            raw_chunks.append(tail)
    return [re.sub(r"\s+", " ", c).strip() for c in raw_chunks if c.strip()]


def _split_by_conjunctions(text: str) -> List[str]:
    # First break cleanly at sentence endings (. ? ! : or standalone –/—), then before clause starters
    coarse: List[str] = []
    last = 0
    for m in _SENTENCE_END_PUNCT_RE.finditer(text):
        end = m.end()
        part = text[last:end].strip()
        if part:
            coarse.append(part)
        last = end
    tail = text[last:].strip()
    if tail:
        coarse.append(tail)

    chunks: List[str] = []
    for segment in coarse:
        tokens = _attach_lonely_punct(segment.split())
        if not tokens:
            continue
        cur: List[str] = []
        for idx, tok in enumerate(tokens):
            bare = re.sub(r"^[,.;:!?\"'„“‚‘«»\(]+|[,.;:!?\"'„“‚‘«»\)]+$", "", tok).lower()
            if idx > 0 and bare in GERMAN_CLAUSE_STARTERS and cur:
                chunks.append(" ".join(cur))
                cur = [tok]
            else:
                cur.append(tok)
        if cur:
            joined = " ".join(cur)
            if _PURE_PUNCT_RE.match(joined) and chunks:
                chunks[-1] = f"{chunks[-1]} {joined}"
            else:
                chunks.append(joined)
    return [re.sub(r"\s+", " ", c).strip() for c in chunks if c.strip()]


def _split_natural(text: str) -> List[str]:
    punct_segments = _split_by_punctuation(text)
    chunks: List[str] = []
    for seg in punct_segments:
        tokens = _attach_lonely_punct(seg.split())
        if not tokens:
            continue
        cur: List[str] = []
        for idx, tok in enumerate(tokens):
            bare = re.sub(r"^[,.;:!?\"'„“‚‘«»\(]+|[,.;:!?\"'„“‚‘«»\)]+$", "", tok).lower()
            if idx > 0 and bare in GERMAN_CLAUSE_STARTERS and cur:
                chunks.append(" ".join(cur))
                cur = [tok]
            else:
                cur.append(tok)
        if cur:
            joined = " ".join(cur)
            if _PURE_PUNCT_RE.match(joined) and chunks:
                chunks[-1] = f"{chunks[-1]} {joined}"
            else:
                chunks.append(joined)
    return [re.sub(r"\s+", " ", c).strip() for c in chunks if c.strip()]


def split_german_sentence(text_de: str, split_mode: str = "natural") -> List[str]:
    """Deterministically splits German text into memorable chunks in 0ms."""
    clean = " ".join(str(text_de or "").split())
    if not clean:
        return []
    mode = normalize_split_mode(split_mode)
    if mode == "words_3":
        return _split_fixed_words(clean, 3)
    if mode == "words_4":
        return _split_fixed_words(clean, 4)
    if mode == "punctuation":
        return _split_by_punctuation(clean)
    if mode == "conjunctions":
        return _split_by_conjunctions(clean)
    return _split_natural(clean)


def _call_groq_first_then_gemini(prompt: str, system_prompt: str) -> Tuple[Dict[str, Any], str]:
    groq_res = _call_groq_json(prompt, system_prompt)
    if isinstance(groq_res, dict):
        return groq_res, "groq"

    gemini_res = _call_gemini_json(prompt, system_prompt)
    if isinstance(gemini_res, dict):
        return gemini_res, "gemini"

    raise RuntimeError("تعذر تحليل الجملة بالذكاء الاصطناعي حالياً (Groq/Gemini). حاول مرة أخرى بعد قليل.")


def _align_chunk_translations(chunks: List[str], raw_chunk_translations: Any) -> List[Dict[str, str]]:
    ar_by_idx: Dict[int, str] = {}
    if isinstance(raw_chunk_translations, list):
        for i, item in enumerate(raw_chunk_translations):
            if isinstance(item, dict):
                try:
                    idx = int(item.get("idx", i))
                except Exception:
                    idx = i
                ar_by_idx[idx] = " ".join(str(item.get("ar") or item.get("translation_ar") or "").split())
            elif isinstance(item, str):
                ar_by_idx[i] = " ".join(item.split())
    return [
        {"de": chunk_de, "ar": ar_by_idx.get(idx, "")}
        for idx, chunk_de in enumerate(chunks)
    ]


def _normalize_glossary(raw_glossary: Any) -> List[Dict[str, str]]:
    if not isinstance(raw_glossary, list):
        return []
    out: List[Dict[str, str]] = []
    seen: set[str] = set()
    for entry in raw_glossary:
        if not isinstance(entry, dict):
            continue
        w_de = " ".join(str(entry.get("word_de") or "").split())
        lemma_de = " ".join(str(entry.get("lemma_de") or w_de).split())
        m_ar = " ".join(str(entry.get("meaning_ar") or "").split())
        if not w_de or not m_ar:
            continue
        dedup_k = w_de.lower()
        if dedup_k in seen:
            continue
        seen.add(dedup_k)
        out.append({"word_de": w_de, "lemma_de": lemma_de, "meaning_ar": m_ar})
    return out


def _serialize_sentence_row(
    row: Any,
    splits_map: Dict[str, List[Dict[str, str]]],
) -> Dict[str, Any]:
    default_mode = normalize_split_mode(row["default_split_mode"])
    try:
        glossary = json.loads(row["glossary_json"] or "[]")
        if not isinstance(glossary, list):
            glossary = []
    except Exception:
        glossary = []

    chunks = splits_map.get(default_mode)
    if chunks is None:
        # Fallback cleanly using deterministic splitter if default split row wasn't stored
        chunks = [{"de": c, "ar": ""} for c in split_german_sentence(row["text_de"], default_mode)]

    return {
        "id": int(row["id"]),
        "text_de": str(row["text_de"]),
        "full_translation_ar": str(row["full_translation_ar"]),
        "default_split_mode": default_mode,
        "glossary": glossary,
        "tag": str(row["tag"] or ""),
        "created_at": str(row["created_at"]),
        "chunks": chunks,
        "splits": splits_map,
        "cached_modes": list(splits_map.keys()),
    }


def list_memory_sentences() -> List[Dict[str, Any]]:
    with get_db() as conn:
        _ensure_memory_sentences_tables(conn)
        rows = conn.execute(
            """
            SELECT id, text_de, full_translation_ar, default_split_mode, glossary_json, tag, created_at
            FROM memory_sentences
            ORDER BY id DESC
            """
        ).fetchall()
        split_rows = conn.execute(
            """
            SELECT sentence_id, split_mode, chunks_json
            FROM memory_sentence_splits
            """
        ).fetchall()

    splits_by_sid: Dict[int, Dict[str, List[Dict[str, str]]]] = {}
    for sr in split_rows:
        sid = int(sr["sentence_id"])
        mode = normalize_split_mode(sr["split_mode"])
        try:
            parsed = json.loads(sr["chunks_json"] or "[]")
            if not isinstance(parsed, list):
                parsed = []
        except Exception:
            parsed = []
        splits_by_sid.setdefault(sid, {})[mode] = parsed

    return [_serialize_sentence_row(r, splits_by_sid.get(int(r["id"]), {})) for r in rows]


def _analyze_new_sentence_prompt(text_de: str, chunks: List[str]) -> Tuple[str, str]:
    system_prompt = (
        "Du bist ein präziser Deutsch-Arabisch-Sprachcoach für arabische Lernende.\n"
        "Analysiere den gegebenen deutschen Text und seine exakten Teilabschnitte (chunks) "
        "und antworte AUSSCHLIESSLICH als gültiges JSON-Objekt mit diesen drei Schlüsseln:\n"
        "1. \"full_translation_ar\": Natürliche, präzise arabische Gesamtübersetzung des ganzen Textes.\n"
        "2. \"chunk_translations\": Array von Objekten {\"idx\": <int>, \"ar\": \"...\"} — genau EIN Eintrag pro Chunk "
        "in derselben Reihenfolge, mit kontextgenauer arabischer Bedeutung dieses Teilabschnitts.\n"
        "3. \"glossary\": Geordnetes Array von Objekten {\"word_de\": \"...\", \"lemma_de\": \"...\", \"meaning_ar\": \"...\"} "
        "für jedes wichtige Wort bzw. jeden wichtigen Ausdruck im Satz mit seiner EXAKTEN arabischen Bedeutung in genau diesem Kontext "
        "(z. B. steht -> \"مكتوب / وارد في النص\", im Glauben -> \"في الدين\")."
    )
    numbered = [{"idx": i, "de": c} for i, c in enumerate(chunks)]
    user_prompt = (
        f"Gesamttext:\n{text_de}\n\n"
        f"Exakte Chunks ({len(chunks)}):\n{json.dumps(numbered, ensure_ascii=False)}"
    )
    return user_prompt, system_prompt


def _translate_split_chunks_prompt(
    text_de: str,
    full_translation_ar: str,
    chunks: List[str],
) -> Tuple[str, str]:
    system_prompt = (
        "Du bist ein präziser Deutsch-Arabisch-Übersetzer.\n"
        "Übersetze jeden gegebenen deutschen Teilabschnitt (chunk) genau passend zum Gesamtkontext ins Arabische.\n"
        "Antworte AUSSCHLIESSLICH als JSON: {\"chunk_translations\": [{\"idx\": 0, \"ar\": \"...\"}]}"
    )
    numbered = [{"idx": i, "de": c} for i, c in enumerate(chunks)]
    user_prompt = (
        f"Gesamttext DE: {text_de}\n"
        f"Gesamtübersetzung AR: {full_translation_ar}\n"
        f"Chunks ({len(chunks)}):\n{json.dumps(numbered, ensure_ascii=False)}"
    )
    return user_prompt, system_prompt


def create_memory_sentence(
    text_de: str,
    split_mode: str = "natural",
    tag: str = "",
) -> Dict[str, Any]:
    clean_text = " ".join(str(text_de or "").split())
    if not clean_text:
        raise ValueError("يرجى إدخال نص ألماني غير فارغ.")
    mode = normalize_split_mode(split_mode)
    clean_tag = " ".join(str(tag or "").split())[:80]
    t0 = time.perf_counter()

    chunks = split_german_sentence(clean_text, mode)
    prompt, system_prompt = _analyze_new_sentence_prompt(clean_text, chunks)
    parsed, provider = _call_groq_first_then_gemini(prompt, system_prompt)

    full_ar = " ".join(str(parsed.get("full_translation_ar") or "").split())
    if not full_ar:
        raise RuntimeError("لم يَرجع نموذج الذكاء الاصطناعي ترجمة عربية صالحة.")

    aligned_chunks = _align_chunk_translations(chunks, parsed.get("chunk_translations"))
    glossary = _normalize_glossary(parsed.get("glossary"))
    now_iso = _utc_now_iso()

    with get_db() as conn:
        _ensure_memory_sentences_tables(conn)
        cur = conn.execute(
            """
            INSERT INTO memory_sentences (
                text_de, full_translation_ar, default_split_mode, glossary_json, tag, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                clean_text,
                full_ar,
                mode,
                json.dumps(glossary, ensure_ascii=False),
                clean_tag,
                now_iso,
            ),
        )
        sid = int(cur.lastrowid)
        conn.execute(
            """
            INSERT INTO memory_sentence_splits (sentence_id, split_mode, chunks_json, created_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(sentence_id, split_mode) DO UPDATE SET
                chunks_json = excluded.chunks_json,
                created_at = excluded.created_at
            """,
            (sid, mode, json.dumps(aligned_chunks, ensure_ascii=False), now_iso),
        )
        row = conn.execute(
            "SELECT * FROM memory_sentences WHERE id = ?",
            (sid,),
        ).fetchone()

    item = _serialize_sentence_row(row, {mode: aligned_chunks})
    item["provider"] = provider
    item["elapsed_ms"] = int((time.perf_counter() - t0) * 1000)
    return item


def split_or_get_cached_sentence(sentence_id: int, split_mode: str) -> Dict[str, Any]:
    mode = normalize_split_mode(split_mode)
    t0 = time.perf_counter()

    with get_db() as conn:
        _ensure_memory_sentences_tables(conn)
        sent_row = conn.execute(
            "SELECT * FROM memory_sentences WHERE id = ?",
            (sentence_id,),
        ).fetchone()
        if not sent_row:
            raise KeyError(f"Memory sentence {sentence_id} not found")

        split_row = conn.execute(
            """
            SELECT chunks_json
            FROM memory_sentence_splits
            WHERE sentence_id = ? AND split_mode = ?
            """,
            (sentence_id, mode),
        ).fetchone()

        if split_row:
            try:
                cached_chunks = json.loads(split_row["chunks_json"] or "[]")
            except Exception:
                cached_chunks = []
            conn.execute(
                "UPDATE memory_sentences SET default_split_mode = ? WHERE id = ?",
                (mode, sentence_id),
            )
            return {
                "id": sentence_id,
                "split_mode": mode,
                "chunks": cached_chunks,
                "cached": True,
                "provider": "cache",
                "elapsed_ms": int((time.perf_counter() - t0) * 1000),
            }

        text_de = str(sent_row["text_de"])
        full_ar = str(sent_row["full_translation_ar"])

    chunks = split_german_sentence(text_de, mode)
    prompt, system_prompt = _translate_split_chunks_prompt(text_de, full_ar, chunks)
    parsed, provider = _call_groq_first_then_gemini(prompt, system_prompt)
    aligned_chunks = _align_chunk_translations(chunks, parsed.get("chunk_translations"))
    now_iso = _utc_now_iso()

    with get_db() as conn:
        _ensure_memory_sentences_tables(conn)
        conn.execute(
            """
            INSERT INTO memory_sentence_splits (sentence_id, split_mode, chunks_json, created_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(sentence_id, split_mode) DO UPDATE SET
                chunks_json = excluded.chunks_json,
                created_at = excluded.created_at
            """,
            (sentence_id, mode, json.dumps(aligned_chunks, ensure_ascii=False), now_iso),
        )
        conn.execute(
            "UPDATE memory_sentences SET default_split_mode = ? WHERE id = ?",
            (mode, sentence_id),
        )

    return {
        "id": sentence_id,
        "split_mode": mode,
        "chunks": aligned_chunks,
        "cached": False,
        "provider": provider,
        "elapsed_ms": int((time.perf_counter() - t0) * 1000),
    }


def delete_memory_sentence(sentence_id: int) -> bool:
    with get_db() as conn:
        _ensure_memory_sentences_tables(conn)
        row = conn.execute(
            "SELECT id FROM memory_sentences WHERE id = ?",
            (sentence_id,),
        ).fetchone()
        if not row:
            return False
        conn.execute(
            "DELETE FROM memory_sentence_splits WHERE sentence_id = ?",
            (sentence_id,),
        )
        conn.execute(
            "DELETE FROM memory_sentences WHERE id = ?",
            (sentence_id,),
        )
    return True
