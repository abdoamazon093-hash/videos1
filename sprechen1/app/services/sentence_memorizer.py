"""Sentence Memorizer service:
1. Google-Docs-style manual line-by-line splitter (`manual` default) + 5 auto-split presets (0ms)
2. Permanent SQLite storage (`memory_sentences`, `memory_sentence_splits`, `memory_chunk_translations`)
3. Smart low-API Groq-first (Gemini-fallback) analyzer & unlimited re-split/edit engine
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from app.db import _ensure_memory_sentences_tables, get_db
from app.services.reader_service import READER_COLOR_PALETTE, _validate_reader_color
from app.services.review_generator import _call_gemini_json, _call_groq_json

logger = logging.getLogger("sentence_memorizer")

ALLOWED_SPLIT_MODES = ("manual", "natural", "punctuation", "conjunctions", "words_3", "words_4")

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


def normalize_split_mode(mode: str | None, default: str = "manual") -> str:
    m = (mode or default).strip().lower()
    return m if m in ALLOWED_SPLIT_MODES else default


def extract_manual_lines(raw_text: str) -> List[str]:
    """Splits text strictly by user line breaks, trimming each line and dropping blank lines."""
    lines: List[str] = []
    for raw_line in str(raw_text or "").splitlines():
        clean_line = " ".join(raw_line.split()).strip()
        if clean_line:
            lines.append(clean_line)
    return lines


def normalize_full_text_from_lines(lines: List[str]) -> str:
    """Joins manual lines into one clean German sentence/paragraph without stray spaces before punctuation."""
    joined = " ".join(" ".join(str(ln or "").split()) for ln in lines if str(ln or "").strip())
    joined = re.sub(r"\s+([,.;:!?])", r"\1", joined)
    return re.sub(r"\s+", " ", joined).strip()


def build_manual_lines_text(lines: List[str]) -> str:
    return "\n".join(lines)


def _sentence_hash(text_de: str) -> str:
    norm = normalize_full_text_from_lines([text_de]).lower()
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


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
    mode = normalize_split_mode(split_mode, default="natural")
    if mode == "manual":
        return extract_manual_lines(text_de)
    clean = normalize_full_text_from_lines(extract_manual_lines(text_de))
    if not clean:
        return []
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


def _get_cached_chunk_translations(conn: Any, s_hash: str, chunks: List[str]) -> Dict[str, str]:
    if not chunks:
        return {}
    rows = conn.execute(
        """
        SELECT chunk_de, translation_ar
        FROM memory_chunk_translations
        WHERE sentence_hash = ?
        """,
        (s_hash,),
    ).fetchall()
    by_chunk = {str(r["chunk_de"]): str(r["translation_ar"]) for r in rows if r["translation_ar"]}
    return {ch: by_chunk[ch] for ch in chunks if ch in by_chunk}


def _save_cached_chunk_translations(
    conn: Any,
    s_hash: str,
    aligned_chunks: List[Dict[str, str]],
    now_iso: str,
) -> None:
    rows = [
        (s_hash, ch["de"], ch["ar"], now_iso)
        for ch in aligned_chunks
        if ch.get("de") and ch.get("ar")
    ]
    if rows:
        conn.executemany(
            """
            INSERT INTO memory_chunk_translations (sentence_hash, chunk_de, translation_ar, created_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(sentence_hash, chunk_de) DO UPDATE SET
                translation_ar = excluded.translation_ar,
                created_at = excluded.created_at
            """,
            rows,
        )


def _row_to_highlight_dict(row: Any) -> Dict[str, Any]:
    return {
        "id": int(row["id"]),
        "sentence_id": int(row["sentence_id"]),
        "target_scope": str(row["target_scope"] or "full"),
        "chunk_index": int(row["chunk_index"]),
        "start_offset": int(row["start_offset"]),
        "end_offset": int(row["end_offset"]),
        "selected_text": str(row["selected_text"] or ""),
        "color": str(row["color"] or "yellow"),
        "created_at": str(row["created_at"] or ""),
        "updated_at": str(row["updated_at"] or row["created_at"] or ""),
    }


def _get_highlights_for_sentence(conn: Any, sentence_id: int) -> List[Dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT id, sentence_id, target_scope, chunk_index, start_offset, end_offset,
               selected_text, color, created_at, updated_at
        FROM memory_sentence_highlights
        WHERE sentence_id = ?
        ORDER BY start_offset ASC, id ASC
        """,
        (sentence_id,),
    ).fetchall()
    return [_row_to_highlight_dict(r) for r in rows]


def _trim_span_whitespace(text: str, start: int, end: int) -> Optional[Tuple[int, int]]:
    s = max(0, int(start))
    e = min(len(text), int(end))
    while s < e and text[s].isspace():
        s += 1
    while e > s and text[e - 1].isspace():
        e -= 1
    return (s, e) if s < e else None


def _map_lines_into_full_text(lines: List[str], full_text: str) -> List[Tuple[int, int]]:
    spans: List[Tuple[int, int]] = []
    cursor = 0
    for line in lines:
        clean = str(line or "")
        if not clean:
            spans.append((cursor, cursor))
            continue
        pos = full_text.find(clean, cursor)
        if pos >= 0:
            spans.append((pos, pos + len(clean)))
            cursor = pos + len(clean)
        else:
            pattern = r"\s*".join(re.escape(part) for part in clean.split())
            m = re.search(pattern, full_text[cursor:]) if pattern else None
            if m:
                s = cursor + m.start()
                e = cursor + m.end()
                spans.append((s, e))
                cursor = e
            else:
                spans.append((-1, -1))
    return spans


def _find_closest_substring(haystack: str, needle: str, prefer_pos: int) -> int:
    if not haystack or not needle:
        return -1
    positions: List[int] = []
    start = 0
    while True:
        idx = haystack.find(needle, start)
        if idx < 0:
            break
        positions.append(idx)
        start = idx + 1
    if not positions:
        return -1
    return min(positions, key=lambda p: abs(p - prefer_pos))


def _serialize_sentence_row(
    row: Any,
    splits_map: Dict[str, List[Dict[str, str]]],
    highlights: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    default_mode = normalize_split_mode(row["default_split_mode"], default="manual")
    try:
        glossary = json.loads(row["glossary_json"] or "[]")
        if not isinstance(glossary, list):
            glossary = []
    except Exception:
        glossary = []

    manual_lines_text = str(row["manual_lines_text"] or "").strip() if "manual_lines_text" in row.keys() else ""
    if not manual_lines_text:
        manual_chunks = splits_map.get("manual")
        if manual_chunks:
            manual_lines_text = "\n".join(str(c.get("de") or "") for c in manual_chunks if c.get("de"))
        else:
            manual_lines_text = str(row["text_de"])

    chunks = splits_map.get(default_mode)
    if chunks is None:
        raw_src = manual_lines_text if default_mode == "manual" else str(row["text_de"])
        chunks = [{"de": c, "ar": ""} for c in split_german_sentence(raw_src, default_mode)]

    updated_at = str(row["updated_at"] or row["created_at"]) if "updated_at" in row.keys() else str(row["created_at"])

    return {
        "id": int(row["id"]),
        "text_de": str(row["text_de"]),
        "manual_lines_text": manual_lines_text,
        "full_translation_ar": str(row["full_translation_ar"]),
        "default_split_mode": default_mode,
        "glossary": glossary,
        "tag": str(row["tag"] or ""),
        "created_at": str(row["created_at"]),
        "updated_at": updated_at,
        "chunks": chunks,
        "splits": splits_map,
        "cached_modes": list(splits_map.keys()),
        "highlights": list(highlights) if highlights is not None else [],
    }


def list_memory_sentences() -> List[Dict[str, Any]]:
    with get_db() as conn:
        _ensure_memory_sentences_tables(conn)
        rows = conn.execute(
            """
            SELECT id, text_de, manual_lines_text, full_translation_ar, default_split_mode,
                   glossary_json, tag, created_at, updated_at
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
        hl_rows = conn.execute(
            """
            SELECT id, sentence_id, target_scope, chunk_index, start_offset, end_offset,
                   selected_text, color, created_at, updated_at
            FROM memory_sentence_highlights
            ORDER BY sentence_id ASC, start_offset ASC, id ASC
            """
        ).fetchall()

    splits_by_sid: Dict[int, Dict[str, List[Dict[str, str]]]] = {}
    for sr in split_rows:
        sid = int(sr["sentence_id"])
        mode = normalize_split_mode(sr["split_mode"], default="manual")
        try:
            parsed = json.loads(sr["chunks_json"] or "[]")
            if not isinstance(parsed, list):
                parsed = []
        except Exception:
            parsed = []
        splits_by_sid.setdefault(sid, {})[mode] = parsed

    highlights_by_sid: Dict[int, List[Dict[str, Any]]] = {}
    for hr in hl_rows:
        sid = int(hr["sentence_id"])
        highlights_by_sid.setdefault(sid, []).append(_row_to_highlight_dict(hr))

    return [
        _serialize_sentence_row(
            r,
            splits_by_sid.get(int(r["id"]), {}),
            highlights_by_sid.get(int(r["id"]), []),
        )
        for r in rows
    ]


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


def _translate_indexed_chunks_prompt(
    text_de: str,
    full_translation_ar: str,
    indexed_chunks: List[Tuple[int, str]],
) -> Tuple[str, str]:
    system_prompt = (
        "Du bist ein präziser Deutsch-Arabisch-Übersetzer.\n"
        "Übersetze jeden gegebenen deutschen Teilabschnitt (chunk) genau passend zum Gesamtkontext ins Arabische.\n"
        "Antworte AUSSCHLIESSLICH als JSON: {\"chunk_translations\": [{\"idx\": <int>, \"ar\": \"...\"}]}"
    )
    numbered = [{"idx": idx, "de": chunk_de} for idx, chunk_de in indexed_chunks]
    user_prompt = (
        f"Gesamttext DE: {text_de}\n"
        f"Gesamtübersetzung AR: {full_translation_ar}\n"
        f"Chunks ({len(indexed_chunks)}):\n{json.dumps(numbered, ensure_ascii=False)}"
    )
    return user_prompt, system_prompt


def _translate_only_missing_chunks(
    text_de: str,
    full_translation_ar: str,
    chunks: List[str],
    cached_by_text: Dict[str, str],
) -> Tuple[List[Dict[str, str]], str]:
    missing_indexed: List[Tuple[int, str]] = [
        (i, ch) for i, ch in enumerate(chunks) if not cached_by_text.get(ch)
    ]
    if not missing_indexed:
        return (
            [{"de": ch, "ar": cached_by_text.get(ch, "")} for ch in chunks],
            "cache",
        )

    prompt, sys_prompt = _translate_indexed_chunks_prompt(
        text_de=text_de,
        full_translation_ar=full_translation_ar,
        indexed_chunks=missing_indexed,
    )
    parsed, provider = _call_groq_first_then_gemini(prompt, sys_prompt)
    raw_ct = parsed.get("chunk_translations")
    returned_by_idx: Dict[int, str] = {}
    if isinstance(raw_ct, list):
        for pos, entry in enumerate(raw_ct):
            if isinstance(entry, dict):
                try:
                    idx = int(entry.get("idx", missing_indexed[pos][0] if pos < len(missing_indexed) else pos))
                except Exception:
                    idx = missing_indexed[pos][0] if pos < len(missing_indexed) else pos
                returned_by_idx[idx] = " ".join(str(entry.get("ar") or entry.get("translation_ar") or "").split())
            elif isinstance(entry, str) and pos < len(missing_indexed):
                returned_by_idx[missing_indexed[pos][0]] = " ".join(entry.split())

    aligned: List[Dict[str, str]] = []
    for i, ch in enumerate(chunks):
        ar_val = cached_by_text.get(ch) or returned_by_idx.get(i, "")
        aligned.append({"de": ch, "ar": ar_val})
    return aligned, provider


def create_memory_sentence(
    text_de: str,
    split_mode: str = "manual",
    tag: str = "",
) -> Dict[str, Any]:
    manual_lines = extract_manual_lines(text_de)
    if not manual_lines:
        raise ValueError("يرجى إدخال نص ألماني غير فارغ.")

    mode = normalize_split_mode(split_mode, default="manual")
    normalized_full_de = normalize_full_text_from_lines(manual_lines)
    manual_lines_text = build_manual_lines_text(manual_lines)
    clean_tag = " ".join(str(tag or "").split())[:80]
    t0 = time.perf_counter()

    chunks = manual_lines if mode == "manual" else split_german_sentence(normalized_full_de, mode)
    prompt, system_prompt = _analyze_new_sentence_prompt(normalized_full_de, chunks)
    parsed, provider = _call_groq_first_then_gemini(prompt, system_prompt)

    full_ar = " ".join(str(parsed.get("full_translation_ar") or "").split())
    if not full_ar:
        raise RuntimeError("لم يَرجع نموذج الذكاء الاصطناعي ترجمة عربية صالحة.")

    aligned_chunks = _align_chunk_translations(chunks, parsed.get("chunk_translations"))
    glossary = _normalize_glossary(parsed.get("glossary"))
    now_iso = _utc_now_iso()
    s_hash = _sentence_hash(normalized_full_de)

    with get_db() as conn:
        _ensure_memory_sentences_tables(conn)
        cur = conn.execute(
            """
            INSERT INTO memory_sentences (
                text_de, manual_lines_text, full_translation_ar, default_split_mode,
                glossary_json, tag, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                normalized_full_de,
                manual_lines_text,
                full_ar,
                mode,
                json.dumps(glossary, ensure_ascii=False),
                clean_tag,
                now_iso,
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
        _save_cached_chunk_translations(conn, s_hash, aligned_chunks, now_iso)
        row = conn.execute("SELECT * FROM memory_sentences WHERE id = ?", (sid,)).fetchone()

    item = _serialize_sentence_row(row, {mode: aligned_chunks}, [])
    item["provider"] = provider
    item["elapsed_ms"] = int((time.perf_counter() - t0) * 1000)
    return item


def _remap_highlights_on_edit(
    conn: Any,
    sentence_id: int,
    old_full_de: str,
    old_lines: List[str],
    new_full_de: str,
    new_lines: List[str],
    resplit_only: bool,
    now_iso: str,
) -> None:
    """Keeps full and chunk highlights aligned after merge (`دمج`), manual re-split, or text edits."""
    existing = conn.execute(
        """
        SELECT id, target_scope, chunk_index, start_offset, end_offset, selected_text, color, created_at
        FROM memory_sentence_highlights
        WHERE sentence_id = ?
        ORDER BY id ASC
        """,
        (sentence_id,),
    ).fetchall()
    if not existing:
        return

    old_spans = _map_lines_into_full_text(old_lines, old_full_de)
    new_spans = _map_lines_into_full_text(new_lines, new_full_de)

    conn.execute("DELETE FROM memory_sentence_highlights WHERE sentence_id = ?", (sentence_id,))

    remapped_rows: List[Tuple[int, str, int, int, int, str, str, str, str]] = []

    for h in existing:
        scope = str(h["target_scope"] or "full")
        c_idx = int(h["chunk_index"])
        h_start = int(h["start_offset"])
        h_end = int(h["end_offset"])
        sel_text = str(h["selected_text"] or "")
        color = str(h["color"] or "yellow")
        created_at = str(h["created_at"] or now_iso)

        if scope == "full":
            if 0 <= h_start < h_end <= len(new_full_de) and new_full_de[h_start:h_end] == sel_text:
                remapped_rows.append((sentence_id, "full", -1, h_start, h_end, sel_text, color, created_at, now_iso))
            else:
                pos = _find_closest_substring(new_full_de, sel_text, h_start)
                if pos >= 0:
                    remapped_rows.append((sentence_id, "full", -1, pos, pos + len(sel_text), sel_text, color, created_at, now_iso))
            continue

        if resplit_only and 0 <= c_idx < len(old_spans) and old_spans[c_idx][0] >= 0:
            old_line_s, _ = old_spans[c_idx]
            abs_s = old_line_s + h_start
            abs_e = old_line_s + h_end
            matched_any = False
            for new_idx, (ns, ne) in enumerate(new_spans):
                if ns < 0 or ne <= ns:
                    continue
                inter_s = max(abs_s, ns)
                inter_e = min(abs_e, ne)
                if inter_s < inter_e:
                    rel_s = inter_s - ns
                    rel_e = inter_e - ns
                    trimmed = _trim_span_whitespace(new_lines[new_idx], rel_s, rel_e)
                    if trimmed:
                        rs, re_ = trimmed
                        remapped_rows.append(
                            (
                                sentence_id,
                                "chunk",
                                new_idx,
                                rs,
                                re_,
                                new_lines[new_idx][rs:re_],
                                color,
                                created_at,
                                now_iso,
                            )
                        )
                        matched_any = True
            if matched_any:
                continue

        # Fallback for edited text or unaligned line boundaries: match exact text in chunks
        if 0 <= c_idx < len(new_lines) and 0 <= h_start < h_end <= len(new_lines[c_idx]) and new_lines[c_idx][h_start:h_end] == sel_text:
            remapped_rows.append((sentence_id, "chunk", c_idx, h_start, h_end, sel_text, color, created_at, now_iso))
            continue
        if sel_text:
            for new_idx, ln in enumerate(new_lines):
                pos = _find_closest_substring(ln, sel_text, h_start if new_idx == c_idx else 0)
                if pos >= 0:
                    remapped_rows.append((sentence_id, "chunk", new_idx, pos, pos + len(sel_text), sel_text, color, created_at, now_iso))
                    break

    if remapped_rows:
        conn.executemany(
            """
            INSERT INTO memory_sentence_highlights (
                sentence_id, target_scope, chunk_index, start_offset, end_offset,
                selected_text, color, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            remapped_rows,
        )


def edit_memory_sentence(
    sentence_id: int,
    raw_text_de: str,
    tag: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Unlimited re-split & edit endpoint:
    - Case A (Re-split only: same normalized words, only line breaks changed):
      Reuses existing full_translation_ar and glossary_json, reuses memory_chunk_translations
      for unchanged lines (0ms), and translates ONLY new/changed lines in 1 tiny LLM call.
    - Case B (Text edited: words added/changed/removed):
      Refreshes full_translation_ar, glossary_json, and line translations cleanly in 1 LLM call.
    """
    new_lines = extract_manual_lines(raw_text_de)
    if not new_lines:
        raise ValueError("يرجى إدخال نص ألماني غير فارغ.")

    new_full_de = normalize_full_text_from_lines(new_lines)
    new_manual_lines_text = build_manual_lines_text(new_lines)
    new_hash = _sentence_hash(new_full_de)
    t0 = time.perf_counter()

    with get_db() as conn:
        _ensure_memory_sentences_tables(conn)
        sent_row = conn.execute(
            "SELECT * FROM memory_sentences WHERE id = ?",
            (sentence_id,),
        ).fetchone()
        if not sent_row:
            raise KeyError(f"Memory sentence {sentence_id} not found")

        old_full_de = str(sent_row["text_de"])
        old_hash = _sentence_hash(old_full_de)
        old_full_ar = str(sent_row["full_translation_ar"])
        old_glossary_json = str(sent_row["glossary_json"] or "[]")
        old_default_mode = normalize_split_mode(sent_row["default_split_mode"], default="manual")
        old_split_row = conn.execute(
            "SELECT chunks_json FROM memory_sentence_splits WHERE sentence_id = ? AND split_mode = ?",
            (sentence_id, old_default_mode),
        ).fetchone()
        old_lines: List[str] = []
        if old_split_row:
            try:
                old_parsed = json.loads(old_split_row["chunks_json"] or "[]")
                if isinstance(old_parsed, list):
                    old_lines = [str(c.get("de") or "") for c in old_parsed if isinstance(c, dict) and c.get("de")]
            except Exception:
                old_lines = []
        if not old_lines:
            raw_old_manual = str(sent_row["manual_lines_text"] or old_full_de) if "manual_lines_text" in sent_row.keys() else old_full_de
            old_lines = extract_manual_lines(raw_old_manual)
        new_tag = (
            " ".join(str(tag or "").split())[:80]
            if tag is not None
            else str(sent_row["tag"] or "")
        )
        resplit_only = (old_hash == new_hash)
        cached_by_text = _get_cached_chunk_translations(conn, new_hash, new_lines) if resplit_only else {}

    if resplit_only:
        aligned_chunks, provider = _translate_only_missing_chunks(
            text_de=new_full_de,
            full_translation_ar=old_full_ar,
            chunks=new_lines,
            cached_by_text=cached_by_text,
        )
        final_full_ar = old_full_ar
        final_glossary_json = old_glossary_json
    else:
        prompt, sys_prompt = _analyze_new_sentence_prompt(new_full_de, new_lines)
        parsed, provider = _call_groq_first_then_gemini(prompt, sys_prompt)
        final_full_ar = " ".join(str(parsed.get("full_translation_ar") or "").split())
        if not final_full_ar:
            raise RuntimeError("لم يَرجع نموذج الذكاء الاصطناعي ترجمة عربية صالحة.")
        aligned_chunks = _align_chunk_translations(new_lines, parsed.get("chunk_translations"))
        glossary = _normalize_glossary(parsed.get("glossary"))
        final_glossary_json = json.dumps(glossary, ensure_ascii=False)

    now_iso = _utc_now_iso()
    with get_db() as conn:
        _ensure_memory_sentences_tables(conn)
        conn.execute(
            """
            UPDATE memory_sentences
            SET text_de = ?,
                manual_lines_text = ?,
                full_translation_ar = ?,
                default_split_mode = 'manual',
                glossary_json = ?,
                tag = ?,
                updated_at = ?
            WHERE id = ?
            """,
            (
                new_full_de,
                new_manual_lines_text,
                final_full_ar,
                final_glossary_json,
                new_tag,
                now_iso,
                sentence_id,
            ),
        )
        if not resplit_only:
            conn.execute(
                "DELETE FROM memory_sentence_splits WHERE sentence_id = ? AND split_mode != 'manual'",
                (sentence_id,),
            )
        conn.execute(
            """
            INSERT INTO memory_sentence_splits (sentence_id, split_mode, chunks_json, created_at)
            VALUES (?, 'manual', ?, ?)
            ON CONFLICT(sentence_id, split_mode) DO UPDATE SET
                chunks_json = excluded.chunks_json,
                created_at = excluded.created_at
            """,
            (sentence_id, json.dumps(aligned_chunks, ensure_ascii=False), now_iso),
        )
        _save_cached_chunk_translations(conn, new_hash, aligned_chunks, now_iso)
        _remap_highlights_on_edit(
            conn=conn,
            sentence_id=sentence_id,
            old_full_de=old_full_de,
            old_lines=old_lines,
            new_full_de=new_full_de,
            new_lines=new_lines,
            resplit_only=resplit_only,
            now_iso=now_iso,
        )
        row = conn.execute("SELECT * FROM memory_sentences WHERE id = ?", (sentence_id,)).fetchone()
        split_rows = conn.execute(
            "SELECT split_mode, chunks_json FROM memory_sentence_splits WHERE sentence_id = ?",
            (sentence_id,),
        ).fetchall()
        highlights = _get_highlights_for_sentence(conn, sentence_id)

    splits_map: Dict[str, List[Dict[str, str]]] = {}
    for sr in split_rows:
        try:
            splits_map[normalize_split_mode(sr["split_mode"], default="manual")] = json.loads(sr["chunks_json"] or "[]")
        except Exception:
            pass

    item = _serialize_sentence_row(row, splits_map, highlights)
    item["provider"] = provider
    item["resplit_only"] = resplit_only
    item["elapsed_ms"] = int((time.perf_counter() - t0) * 1000)
    return item


def split_or_get_cached_sentence(sentence_id: int, split_mode: str) -> Dict[str, Any]:
    mode = normalize_split_mode(split_mode, default="natural")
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
        manual_lines_text = str(sent_row["manual_lines_text"] or text_de) if "manual_lines_text" in sent_row.keys() else text_de
        full_ar = str(sent_row["full_translation_ar"])
        s_hash = _sentence_hash(text_de)
        raw_src = manual_lines_text if mode == "manual" else text_de
        chunks = split_german_sentence(raw_src, mode)
        cached_by_text = _get_cached_chunk_translations(conn, s_hash, chunks)

    aligned_chunks, provider = _translate_only_missing_chunks(
        text_de=text_de,
        full_translation_ar=full_ar,
        chunks=chunks,
        cached_by_text=cached_by_text,
    )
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
        _save_cached_chunk_translations(conn, s_hash, aligned_chunks, now_iso)

    return {
        "id": sentence_id,
        "split_mode": mode,
        "chunks": aligned_chunks,
        "cached": provider == "cache",
        "provider": provider,
        "elapsed_ms": int((time.perf_counter() - t0) * 1000),
    }


def list_sentence_highlights(sentence_id: int) -> Optional[List[Dict[str, Any]]]:
    with get_db() as conn:
        _ensure_memory_sentences_tables(conn)
        sent = conn.execute("SELECT id FROM memory_sentences WHERE id = ?", (sentence_id,)).fetchone()
        if not sent:
            return None
        return _get_highlights_for_sentence(conn, sentence_id)


def _resolve_target_text_for_highlight(
    conn: Any,
    sent_row: Any,
    target_scope: str,
    chunk_index: int,
) -> Tuple[str, int, str]:
    scope = (target_scope or "full").strip().lower()
    if scope not in ("full", "chunk"):
        raise ValueError(f"Unsupported highlight target_scope: {target_scope!r}")
    if scope == "full":
        return str(sent_row["text_de"]), -1, "full"

    default_mode = normalize_split_mode(sent_row["default_split_mode"], default="manual")
    split_row = conn.execute(
        "SELECT chunks_json FROM memory_sentence_splits WHERE sentence_id = ? AND split_mode = ?",
        (int(sent_row["id"]), default_mode),
    ).fetchone()
    chunks: List[Dict[str, str]] = []
    if split_row:
        try:
            parsed = json.loads(split_row["chunks_json"] or "[]")
            if isinstance(parsed, list):
                chunks = [c for c in parsed if isinstance(c, dict)]
        except Exception:
            chunks = []
    if not chunks:
        raw_src = str(sent_row["manual_lines_text"] or sent_row["text_de"]) if "manual_lines_text" in sent_row.keys() else str(sent_row["text_de"])
        chunks = [{"de": c, "ar": ""} for c in split_german_sentence(raw_src, default_mode)]

    if chunk_index < 0 or chunk_index >= len(chunks):
        raise ValueError(f"Invalid chunk_index {chunk_index} for sentence {sent_row['id']}")
    return str(chunks[chunk_index].get("de") or ""), chunk_index, "chunk"


def create_or_update_sentence_highlight(
    sentence_id: int,
    target_scope: str,
    chunk_index: int,
    start_offset: int,
    end_offset: int,
    selected_text: str = "",
    color: str = "yellow",
) -> Dict[str, Any]:
    clean_color = _validate_reader_color(color, default="yellow")
    now_iso = _utc_now_iso()

    with get_db() as conn:
        _ensure_memory_sentences_tables(conn)
        sent_row = conn.execute(
            "SELECT * FROM memory_sentences WHERE id = ?",
            (sentence_id,),
        ).fetchone()
        if not sent_row:
            raise KeyError(f"Memory sentence {sentence_id} not found")

        target_text, norm_chunk_idx, norm_scope = _resolve_target_text_for_highlight(
            conn=conn,
            sent_row=sent_row,
            target_scope=target_scope,
            chunk_index=chunk_index,
        )
        if start_offset < 0 or end_offset > len(target_text) or start_offset >= end_offset:
            raise ValueError("Invalid highlight character offsets")

        trimmed = _trim_span_whitespace(target_text, start_offset, end_offset)
        if not trimmed:
            raise ValueError("Highlight selection cannot be empty")
        s_off, e_off = trimmed
        exact_selected = target_text[s_off:e_off]

        existing_rows = conn.execute(
            """
            SELECT id, start_offset, end_offset, color, created_at
            FROM memory_sentence_highlights
            WHERE sentence_id = ? AND target_scope = ? AND chunk_index = ?
            ORDER BY start_offset ASC, id ASC
            """,
            (sentence_id, norm_scope, norm_chunk_idx),
        ).fetchall()

        exact_row = next(
            (r for r in existing_rows if int(r["start_offset"]) == s_off and int(r["end_offset"]) == e_off),
            None,
        )
        overlapping = [
            r
            for r in existing_rows
            if int(r["start_offset"]) < e_off and int(r["end_offset"]) > s_off
        ]

        if exact_row is not None and len(overlapping) == 1:
            hl_id = int(exact_row["id"])
            conn.execute(
                """
                UPDATE memory_sentence_highlights
                SET color = ?, selected_text = ?, updated_at = ?
                WHERE id = ?
                """,
                (clean_color, exact_selected, now_iso, hl_id),
            )
        else:
            split_remainders: List[Tuple[int, str, int, int, int, str, str, str, str]] = []
            for r in overlapping:
                r_s = int(r["start_offset"])
                r_e = int(r["end_offset"])
                r_color = str(r["color"] or "yellow")
                r_created = str(r["created_at"] or now_iso)
                if r_s < s_off:
                    left_t = _trim_span_whitespace(target_text, r_s, s_off)
                    if left_t:
                        ls, le = left_t
                        split_remainders.append(
                            (sentence_id, norm_scope, norm_chunk_idx, ls, le, target_text[ls:le], r_color, r_created, now_iso)
                        )
                if r_e > e_off:
                    right_t = _trim_span_whitespace(target_text, e_off, r_e)
                    if right_t:
                        rs, re_ = right_t
                        split_remainders.append(
                            (sentence_id, norm_scope, norm_chunk_idx, rs, re_, target_text[rs:re_], r_color, r_created, now_iso)
                        )
                conn.execute("DELETE FROM memory_sentence_highlights WHERE id = ?", (int(r["id"]),))

            if split_remainders:
                conn.executemany(
                    """
                    INSERT INTO memory_sentence_highlights (
                        sentence_id, target_scope, chunk_index, start_offset, end_offset,
                        selected_text, color, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    split_remainders,
                )

            cur = conn.execute(
                """
                INSERT INTO memory_sentence_highlights (
                    sentence_id, target_scope, chunk_index, start_offset, end_offset,
                    selected_text, color, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (sentence_id, norm_scope, norm_chunk_idx, s_off, e_off, exact_selected, clean_color, now_iso, now_iso),
            )
            hl_id = int(cur.lastrowid)

        hl_row = conn.execute(
            """
            SELECT id, sentence_id, target_scope, chunk_index, start_offset, end_offset,
                   selected_text, color, created_at, updated_at
            FROM memory_sentence_highlights
            WHERE id = ?
            """,
            (hl_id,),
        ).fetchone()
        all_hls = _get_highlights_for_sentence(conn, sentence_id)

    return {
        "highlight": _row_to_highlight_dict(hl_row),
        "highlights": all_hls,
    }


def update_sentence_highlight_color(highlight_id: int, color: str) -> Optional[Dict[str, Any]]:
    clean_color = _validate_reader_color(color, default="yellow")
    now_iso = _utc_now_iso()
    with get_db() as conn:
        _ensure_memory_sentences_tables(conn)
        row = conn.execute(
            "SELECT id, sentence_id FROM memory_sentence_highlights WHERE id = ?",
            (highlight_id,),
        ).fetchone()
        if not row:
            return None
        sid = int(row["sentence_id"])
        conn.execute(
            "UPDATE memory_sentence_highlights SET color = ?, updated_at = ? WHERE id = ?",
            (clean_color, now_iso, highlight_id),
        )
        updated_row = conn.execute(
            """
            SELECT id, sentence_id, target_scope, chunk_index, start_offset, end_offset,
                   selected_text, color, created_at, updated_at
            FROM memory_sentence_highlights
            WHERE id = ?
            """,
            (highlight_id,),
        ).fetchone()
        all_hls = _get_highlights_for_sentence(conn, sid)

    return {
        "highlight": _row_to_highlight_dict(updated_row),
        "highlights": all_hls,
    }


def delete_sentence_highlight(highlight_id: int) -> Optional[Dict[str, Any]]:
    with get_db() as conn:
        _ensure_memory_sentences_tables(conn)
        row = conn.execute(
            "SELECT id, sentence_id FROM memory_sentence_highlights WHERE id = ?",
            (highlight_id,),
        ).fetchone()
        if not row:
            return None
        sid = int(row["sentence_id"])
        conn.execute("DELETE FROM memory_sentence_highlights WHERE id = ?", (highlight_id,))
        all_hls = _get_highlights_for_sentence(conn, sid)
    return {
        "deleted": True,
        "id": highlight_id,
        "sentence_id": sid,
        "highlights": all_hls,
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
            "DELETE FROM memory_sentence_highlights WHERE sentence_id = ?",
            (sentence_id,),
        )
        conn.execute(
            "DELETE FROM memory_sentence_splits WHERE sentence_id = ?",
            (sentence_id,),
        )
        conn.execute(
            "DELETE FROM memory_sentences WHERE id = ?",
            (sentence_id,),
        )
    return True
