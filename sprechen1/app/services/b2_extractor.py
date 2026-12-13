"""B2 Vocabulary Extractor from arbitrary German text:
1. Paragraph/sentence chunking (<= 2500 chars, max 8 chunks)
2. Groq-first (20s timeout, strict JSON) + Gemini fallback CEFR B2 extraction
3. Normalized duplicate detection against existing `sprechen.db` `vocabulary_words`
4. Direct creation of new Vocab Tutor documents with 5-word-batch enrichment
5. UTF-8-BOM CSV (Excel-safe Arabic) & clean TXT study sheet export
"""

from __future__ import annotations

import csv
import io
import json
import logging
import os
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

import httpx

from app.db import get_db
from app.services.case_classifier import classify_case
from app.services.extractor import clean_for_tts, clean_for_youglish
from app.services.review_generator import (
    GROQ_CANDIDATE_MODELS,
    GROQ_CHAT_URL,
    _call_gemini_json,
    _resolve_coach_db_path,
    _resolve_groq_api_key,
    _strip_think_and_fences,
)
from app.services.synonym_analyzer import SYNONYM_SCHEMA_VERSION
from app.services.usage_analyzer import USAGE_SCHEMA_VERSION

logger = logging.getLogger("b2_extractor")

MAX_CHUNK_CHARS = 2500
MAX_TEXT_CHUNKS = 8
ENRICH_BATCH_SIZE = 5

_DEFAULT_A1_A2_STOPWORDS = frozenset(
    {
        "ich", "du", "er", "sie", "es", "wir", "ihr", "man", "haben", "sein", "werden",
        "gehen", "kommen", "machen", "sagen", "sehen", "geben", "nehmen", "finden",
        "haus", "gut", "groß", "klein", "neu", "alt", "weil", "aber", "und", "oder",
        "denn", "dass", "wenn", "mit", "von", "für", "auf", "in", "an", "zu", "der",
        "die", "das", "ein", "eine", "nicht", "auch", "noch", "schon", "sehr", "viel",
    }
)


def normalize_lemma_key(raw_word: str) -> str:
    """Normalizes German headword/lemma by stripping articles, plural notation, '/', and case tags."""
    w = str(raw_word or "").strip()
    if not w:
        return ""
    w = re.sub(r"^\d+[\.\)\-]\s*", "", w)
    w = re.sub(r"\([^)]*\)", " ", w)
    w = re.sub(r"\+\s*(AKK|DAT|GEN|NOM)\b\.?", "", w, flags=re.IGNORECASE)
    w = w.replace("+", " ")
    # Strip plural suffixes like ", -e", ', "-e', ", -en", ", Sg.", ", Pl."
    w = re.sub(r",.*$", "", w)
    w = w.replace("/", "")
    w = re.sub(r"^(der|die|das|ein|eine|sich)\s+", "", w, flags=re.IGNORECASE)
    w = re.sub(r"\s+", " ", w).strip().lower()
    return w


def _chunk_german_text(text_de: str, max_chars: int = MAX_CHUNK_CHARS, max_chunks: int = MAX_TEXT_CHUNKS) -> List[str]:
    clean = str(text_de or "").replace("\r\n", "\n").strip()
    if not clean:
        return []
    paragraphs = [re.sub(r"[ \t]+", " ", p).strip() for p in re.split(r"\n\s*\n+", clean) if p.strip()]
    units: List[str] = []
    for p in paragraphs:
        if len(p) <= max_chars:
            units.append(p)
        else:
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", p) if s.strip()]
            for s in sents:
                if len(s) <= max_chars:
                    units.append(s)
                else:
                    # Hard-split oversized run-on line by words
                    words = s.split(" ")
                    cur = ""
                    for wd in words:
                        if len(cur) + len(wd) + 1 <= max_chars:
                            cur = f"{cur} {wd}".strip()
                        else:
                            if cur:
                                units.append(cur)
                            cur = wd[:max_chars]
                    if cur:
                        units.append(cur)

    chunks: List[str] = []
    cur_chunk = ""
    for u in units:
        if not cur_chunk:
            cur_chunk = u
        elif len(cur_chunk) + 2 + len(u) <= max_chars:
            cur_chunk = f"{cur_chunk}\n\n{u}"
        else:
            chunks.append(cur_chunk)
            if len(chunks) >= max_chunks:
                return chunks
            cur_chunk = u
    if cur_chunk and len(chunks) < max_chunks:
        chunks.append(cur_chunk)
    return chunks


def _call_groq_b2_json(prompt: str, system_prompt: str) -> Optional[Dict[str, Any]]:
    api_key = _resolve_groq_api_key()
    if not api_key:
        return None
    for model in GROQ_CANDIDATE_MODELS:
        try:
            with httpx.Client(timeout=20.0) as client:
                resp = client.post(
                    GROQ_CHAT_URL,
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": model,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": prompt},
                        ],
                        "temperature": 0.2,
                        "response_format": {"type": "json_object"},
                    },
                )
            if resp.status_code != 200:
                logger.warning("Groq model %s returned HTTP %s", model, resp.status_code)
                continue
            raw_text = (
                resp.json()
                .get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
            )
            parsed = json.loads(_strip_think_and_fences(raw_text))
            if isinstance(parsed, dict):
                return parsed
        except Exception as exc:
            logger.warning("Groq B2 extractor call failed on %s: %s", model, exc)
            continue
    return None


def _call_b2_llm_json(prompt: str, system_prompt: str) -> Tuple[Dict[str, Any], str]:
    groq_res = _call_groq_b2_json(prompt, system_prompt)
    if isinstance(groq_res, dict):
        return groq_res, "groq"

    gemini_res = _call_gemini_json(prompt, system_prompt)
    if isinstance(gemini_res, dict):
        return gemini_res, "gemini"

    raise RuntimeError("تعذر استخراج المفردات بالذكاء الاصطناعي حالياً (Groq/Gemini). حاول مرة أخرى بعد قليل.")


def _load_existing_vocab_lookup() -> Dict[str, str]:
    """Builds normalized lemma -> existing document title map from sprechen.db."""
    lookup: Dict[str, str] = {}
    with get_db() as conn:
        rows = conn.execute(
            """
            SELECT w.word, w.spoken_word, d.title AS doc_title
            FROM vocabulary_words w
            JOIN documents d ON w.document_id = d.id
            ORDER BY d.id ASC, w.id ASC
            """
        ).fetchall()
    for r in rows:
        doc_title = str(r["doc_title"] or "")
        for candidate in (r["word"], r["spoken_word"]):
            k = normalize_lemma_key(str(candidate or ""))
            if k and k not in lookup:
                lookup[k] = doc_title
            # Also index bare verb/headword without trailing preposition phrase (e.g. "ankommen auf" -> "ankommen")
            if k and " " in k:
                head = k.split(" ", 1)[0]
                if len(head) >= 4 and head not in _DEFAULT_A1_A2_STOPWORDS and head not in lookup:
                    lookup[head] = doc_title
    return lookup


def _load_clips_status_lookup(coach_db_path: Optional[Path] = None) -> Dict[str, Dict[str, bool]]:
    """Reads german_coach.db clips strictly read-only to flag in_clipboard / is_super_starred."""
    db_path = coach_db_path or _resolve_coach_db_path()
    if not db_path.is_file():
        return {}
    status_map: Dict[str, Dict[str, bool]] = {}
    conn = None
    try:
        conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True, timeout=1.5)
        conn.row_factory = sqlite3.Row
        clip_cols = {r[1] for r in conn.execute("PRAGMA table_info(clips)").fetchall()}
        special_expr = "COALESCE(is_special, 0) AS is_special" if "is_special" in clip_cols else "0 AS is_special"
        rows = conn.execute(
            f"SELECT text, {special_expr} FROM clips"
        ).fetchall()
        for r in rows:
            raw_t = str(r["text"] or "").strip()
            if not raw_t:
                continue
            sp = bool(r["is_special"])
            for k in (raw_t.lower(), normalize_lemma_key(raw_t)):
                if k:
                    prev = status_map.get(k)
                    status_map[k] = {
                        "in_clipboard": True,
                        "is_super_starred": bool((prev and prev["is_super_starred"]) or sp),
                    }
    except Exception as exc:
        logger.debug("Could not read clips status lookup from %s: %s", db_path, exc)
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
    return status_map


def enrich_vocab_items_with_live_status(
    items: List[Dict[str, Any]],
    coach_db_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Refreshes already_in_db, existing_doc_title, in_clipboard & is_super_starred on cached/extracted items (0ms)."""
    existing_lookup = _load_existing_vocab_lookup()
    clips_lookup = _load_clips_status_lookup(coach_db_path=coach_db_path)
    out: List[Dict[str, Any]] = []
    for idx, raw in enumerate(items):
        it = dict(raw)
        word_de = str(it.get("word_de") or "").strip()
        norm_k = str(it.get("lemma_key") or "") or normalize_lemma_key(word_de)
        existing_doc = existing_lookup.get(norm_k) or existing_lookup.get(normalize_lemma_key(word_de)) or ""
        if not existing_doc and " " in norm_k:
            head = norm_k.split(" ", 1)[0]
            if len(head) >= 4:
                existing_doc = existing_lookup.get(head, "")
        clip_st = (
            clips_lookup.get(word_de.lower())
            or clips_lookup.get(norm_k)
            or {"in_clipboard": False, "is_super_starred": False}
        )
        it["appearance_index"] = int(it["appearance_index"]) if "appearance_index" in it else idx
        it["already_in_db"] = bool(existing_doc)
        it["existing_doc_title"] = existing_doc
        it["in_clipboard"] = bool(clip_st["in_clipboard"])
        it["is_super_starred"] = bool(clip_st["is_super_starred"])
        out.append(it)
    return out


def _normalize_target_levels(
    levels: Optional[List[str]] = None,
    include_b1_plus: bool = True,
    include_c1: bool = True,
) -> List[str]:
    if levels:
        cleaned = []
        for lv in levels:
            u = str(lv or "").strip().upper()
            if u in ("C1", "B2", "B1+") and u not in cleaned:
                cleaned.append(u)
        if cleaned:
            return cleaned
    chosen = ["B2"]
    if include_c1:
        chosen.insert(0, "C1")
    if include_b1_plus:
        chosen.append("B1+")
    return chosen


def _build_extract_prompts(
    chunk_text: str,
    include_b1_plus: bool = True,
    include_c1: bool = True,
    levels: Optional[List[str]] = None,
) -> Tuple[str, str]:
    target_levels = _normalize_target_levels(levels, include_b1_plus=include_b1_plus, include_c1=include_c1)
    level_desc = ", ".join(target_levels)

    system_prompt = (
        "Du bist ein präziser Deutsch-als-Fremdsprache-Experte (Goethe-Institut CEFR-Prüfer).\n"
        f"Extrahiere aus dem gegebenen deutschen Text anspruchsvolle Vokabeln und idiomatische Ausdrücke für die Niveaus: {level_desc} "
        "(Schwerpunkt klar auf B2 und C1; plus nützliche gehobene B1+-Prüfungswörter und Verben mit Präposition).\n"
        "STRENGE REGELN:\n"
        "1. Nomen IMMER mit Artikel und Pluralendung angeben (z. B. 'der Abstand, \"-e', 'die Maßnahme, -n').\n"
        "2. Verben im Infinitiv (trennbare Verben optional mit '/', z. B. 'ab/brechen') PLUS 'perfekt' (z. B. 'hat abgebrochen'); Verben mit fester Präposition inkl. Kasus angeben (z. B. 'ankommen auf + Akk.').\n"
        "3. Adjektive, Adverbien und gehobene Ausdrücke/Redewendungen in Grundform.\n"
        "4. SCHLIESSE STRIKT AUS: einfache A1/A2-Grundwörter (z. B. gehen, Haus, gut, haben, sein, weil, aber, groß, machen, Tag, Jahr) sowie Eigennamen (Personen, Städte, Länder).\n"
        "5. Tagge jedes Wort exakt mit 'cefr_level': 'C1', 'B2' oder 'B1+'.\n"
        "6. Für jedes Wort gib die EXAKTE kontextpassende arabische Bedeutung ('meaning_ar') und den kurzen Originalsatz aus dem Text ('source_sentence_de') an.\n"
        "Antworte AUSSCHLIESSLICH als gültiges JSON-Objekt:\n"
        '{"items": [{"word_de": "...", "lemma_key": "...", "part_of_speech": "noun|verb|adjective|adverb|expression", "cefr_level": "B2", "perfekt": "", "meaning_ar": "...", "source_sentence_de": "..."}]}'
    )
    user_prompt = f"Deutscher Text:\n{chunk_text}"
    return user_prompt, system_prompt


def extract_b2_vocabulary(
    text_de: str,
    include_b1_plus: bool = True,
    include_c1: bool = True,
    levels: Optional[List[str]] = None,
) -> Dict[str, Any]:
    chunks = _chunk_german_text(text_de)
    if not chunks:
        raise ValueError("يرجى لصق نص ألماني غير فارغ لاستخراج المفردات.")

    allowed_levels = set(_normalize_target_levels(levels, include_b1_plus=include_b1_plus, include_c1=include_c1))
    extracted: List[Dict[str, Any]] = []
    seen_keys: set[str] = set()
    providers_used: List[str] = []

    for chunk in chunks:
        prompt, sys_prompt = _build_extract_prompts(
            chunk,
            include_b1_plus=include_b1_plus,
            include_c1=include_c1,
            levels=levels,
        )
        parsed, prov = _call_b2_llm_json(prompt, sys_prompt)
        if prov not in providers_used:
            providers_used.append(prov)
        raw_items = parsed.get("items") if isinstance(parsed.get("items"), list) else []
        for entry in raw_items:
            if not isinstance(entry, dict):
                continue
            word_de = " ".join(str(entry.get("word_de") or "").split())
            meaning_ar = " ".join(str(entry.get("meaning_ar") or "").split())
            if not word_de or not meaning_ar:
                continue
            raw_lemma = " ".join(str(entry.get("lemma_key") or word_de).split())
            norm_k = normalize_lemma_key(raw_lemma) or normalize_lemma_key(word_de)
            if not norm_k or norm_k in _DEFAULT_A1_A2_STOPWORDS or norm_k in seen_keys:
                continue

            pos = str(entry.get("part_of_speech") or "other").strip().lower()
            if pos not in ("noun", "verb", "adjective", "adverb", "expression"):
                pos = "expression" if " " in norm_k else "other"
            cefr = str(entry.get("cefr_level") or "B2").strip().upper()
            if cefr == "B1":
                cefr = "B1+"
            if cefr not in ("B1+", "B2", "C1"):
                cefr = "B2"
            if cefr not in allowed_levels and levels:
                continue

            seen_keys.add(norm_k)
            perfekt = " ".join(str(entry.get("perfekt") or "").split())
            src_sent = " ".join(str(entry.get("source_sentence_de") or "").split())

            extracted.append(
                {
                    "appearance_index": len(extracted),
                    "word_de": word_de,
                    "spoken_word": clean_for_tts(word_de) or word_de,
                    "lemma_key": norm_k,
                    "part_of_speech": pos,
                    "cefr_level": cefr,
                    "perfekt": perfekt,
                    "meaning_ar": meaning_ar,
                    "source_sentence_de": src_sent,
                }
            )

    enriched = enrich_vocab_items_with_live_status(extracted)
    new_count = sum(1 for it in enriched if not it["already_in_db"])
    dup_count = len(enriched) - new_count
    return {
        "items": enriched,
        "total_extracted": len(enriched),
        "new_count": new_count,
        "duplicate_count": dup_count,
        "chunks_processed": len(chunks),
        "provider": providers_used[0] if providers_used else "groq",
    }


def _enrich_b2_batch_5(batch_items: List[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
    """Enriches up to 5 newly inserted B2 words with quick_example DE+AR, register/frequency, and ranked synonyms."""
    if not batch_items:
        return {}
    specs = [
        {
            "idx": i,
            "word_de": it["word_de"],
            "meaning_ar": it["meaning_ar"],
            "pos": it.get("part_of_speech", "other"),
            "source_sentence_de": it.get("source_sentence_de", ""),
        }
        for i, it in enumerate(batch_items)
    ]
    system_prompt = (
        "Du bist ein präziser Deutsch-Arabisch-Sprachcoach für B2-Lernende.\n"
        "Erstelle für jedes Wort in der Liste ein kompaktes JSON-Objekt mit:\n"
        "- 'idx': gleiche Nummer wie im Input\n"
        "- 'frequency': 'daily' | 'medium' | 'rare'\n"
        "- 'context': 'street' | 'work' | 'both'\n"
        "- 'headword_usage_pct': Zahl 40..99\n"
        "- 'spoken_note': kurzer arabischer Gebrauchshinweis (max 12 Wörter)\n"
        "- 'quick_example': natürlicher deutscher B2-Beispielsatz (7-12 Wörter) mit dem Wort\n"
        "- 'quick_example_ar': präzise arabische Übersetzung von quick_example\n"
        "- 'synonyms': Liste mit 2 bis 3 deutschen Synonymen/Alternativen als Objekte: "
        '{"synonym": "...", "meaning_ar": "...", "match_pct": 85, "register": "both|work|street", "fits_here": true, "example_de": "...", "example_ar": "..."}\n'
        'Antworte AUSSCHLIESSLICH als JSON: {"items": [...]}'
    )
    user_prompt = f"Wörter ({len(specs)}):\n{json.dumps(specs, ensure_ascii=False)}"
    parsed, _ = _call_b2_llm_json(user_prompt, system_prompt)
    raw_list = parsed.get("items") if isinstance(parsed.get("items"), list) else []

    out: Dict[int, Dict[str, Any]] = {}
    for pos, entry in enumerate(raw_list):
        if not isinstance(entry, dict):
            continue
        try:
            idx = int(entry.get("idx", pos))
        except Exception:
            idx = pos
        if not (0 <= idx < len(batch_items)):
            continue
        freq = str(entry.get("frequency") or "medium").lower()
        if freq not in ("daily", "medium", "rare"):
            freq = "medium"
        ctx = str(entry.get("context") or "both").lower()
        if ctx not in ("street", "work", "both"):
            ctx = "both"
        try:
            pct = max(20, min(99, int(entry.get("headword_usage_pct") or 80)))
        except Exception:
            pct = 80

        q_ex = " ".join(str(entry.get("quick_example") or "").split())
        q_ar = " ".join(str(entry.get("quick_example_ar") or "").split())
        if not q_ex:
            q_ex = " ".join(str(batch_items[idx].get("source_sentence_de") or "").split())
        spoken_note = " ".join(str(entry.get("spoken_note") or "").split()) or "مفردة B2 مهمة في السياق العام والعملي."

        syns_clean: List[Dict[str, Any]] = []
        raw_syns = entry.get("synonyms") if isinstance(entry.get("synonyms"), list) else []
        for s_item in raw_syns[:3]:
            if not isinstance(s_item, dict):
                continue
            s_de = " ".join(str(s_item.get("synonym") or "").split())
            s_ar = " ".join(str(s_item.get("meaning_ar") or "").split())
            if not s_de:
                continue
            reg = str(s_item.get("register") or "both").lower()
            if reg not in ("street", "work", "both"):
                reg = "both"
            try:
                m_pct = max(30, min(99, int(s_item.get("match_pct") or 80)))
            except Exception:
                m_pct = 80
            syns_clean.append(
                {
                    "synonym": s_de,
                    "meaning_ar": s_ar,
                    "match_pct": m_pct,
                    "register": reg,
                    "register_ar": "شارع" if reg == "street" else ("عمل" if reg == "work" else "شارع وعمل"),
                    "fits_here": bool(s_item.get("fits_here", True)),
                    "fit_label_ar": "تركب هنا" if s_item.get("fits_here", True) else "لسياق تاني",
                    "example_de": " ".join(str(s_item.get("example_de") or "").split()),
                    "example_ar": " ".join(str(s_item.get("example_ar") or "").split()),
                }
            )

        out[idx] = {
            "usage_meta": {
                "usage_schema_version": USAGE_SCHEMA_VERSION,
                "frequency": freq,
                "context": ctx,
                "headword_usage_pct": pct,
                "spoken_note": spoken_note,
                "headword_pos": batch_items[idx].get("part_of_speech", "other"),
                "quick_example": q_ex,
                "quick_example_ar": q_ar,
                "street_mode": "original_is_natural",
            },
            "synonym_meta": {
                "synonym_schema_version": SYNONYM_SCHEMA_VERSION,
                "items": syns_clean,
            },
            "synonym_names": [s["synonym"] for s in syns_clean],
        }
    return out


def create_document_from_extracted(
    title: str,
    items: List[Dict[str, Any]],
    enrich_cards: bool = True,
) -> Dict[str, Any]:
    clean_title = " ".join(str(title or "").split())
    if not clean_title:
        raise ValueError("يرجى إدخال عنوان للملف الجديد.")
    valid_items = [it for it in items if isinstance(it, dict) and str(it.get("word_de") or "").strip()]
    if not valid_items:
        raise ValueError("يرجى تحديد كلمة واحدة على الأقل للحفظ.")

    normalized_items: List[Dict[str, Any]] = []
    for it in valid_items:
        w_de = " ".join(str(it.get("word_de") or "").split())
        m_ar = " ".join(str(it.get("meaning_ar") or "").split()) or "—"
        pos = str(it.get("part_of_speech") or "other").strip().lower()
        perf = " ".join(str(it.get("perfekt") or "").split())
        src_sent = " ".join(str(it.get("source_sentence_de") or "").split())
        spoken = clean_for_tts(w_de) or w_de
        yg = clean_for_youglish(spoken) or spoken
        is_verb = pos == "verb" or bool(perf)
        g_case = classify_case("", w_de, is_verb)
        normalized_items.append(
            {
                "word_de": w_de,
                "spoken_word": spoken,
                "youglish_query": yg,
                "meaning_ar": m_ar,
                "part_of_speech": pos,
                "perfekt": perf,
                "is_verb": is_verb,
                "grammatical_case": g_case,
                "source_sentence_de": src_sent,
            }
        )

    enrich_by_global_idx: Dict[int, Dict[str, Any]] = {}
    if enrich_cards:
        for start in range(0, len(normalized_items), ENRICH_BATCH_SIZE):
            batch = normalized_items[start : start + ENRICH_BATCH_SIZE]
            try:
                batch_res = _enrich_b2_batch_5(batch)
                for local_i, val in batch_res.items():
                    enrich_by_global_idx[start + local_i] = val
            except Exception as exc:
                logger.warning("B2 batch enrichment failed cleanly (falling back to basic cards): %s", exc)

    safe_slug = re.sub(r"[^A-Za-z0-9_\-]+", "_", clean_title).strip("_") or "b2_extract"
    filename = f"{safe_slug[:60]}.txt"
    enriched_count = 0

    with get_db() as conn:
        d_cur = conn.execute(
            "INSERT INTO documents (title, filename, file_type, total_words) VALUES (?, ?, ?, ?)",
            (clean_title[:160], filename, "b2_extract", len(normalized_items)),
        )
        doc_id = int(d_cur.lastrowid)

        for idx, it in enumerate(normalized_items):
            enr = enrich_by_global_idx.get(idx)
            usage_json = ""
            syn_meta_json = ""
            syn_names: List[str] = []
            q_ex = it["source_sentence_de"]
            q_ar = ""

            if enr:
                enriched_count += 1
                usage_meta = enr["usage_meta"]
                syn_meta = enr["synonym_meta"]
                syn_names = enr["synonym_names"]
                usage_json = json.dumps(usage_meta, ensure_ascii=False)
                syn_meta_json = json.dumps(syn_meta, ensure_ascii=False)
                q_ex = usage_meta.get("quick_example") or q_ex
                q_ar = usage_meta.get("quick_example_ar") or ""
            elif q_ex:
                usage_json = json.dumps(
                    {
                        "usage_schema_version": USAGE_SCHEMA_VERSION,
                        "frequency": "medium",
                        "context": "both",
                        "headword_usage_pct": 85,
                        "spoken_note": "كلمة B2 مستخرجة من النص.",
                        "headword_pos": it["part_of_speech"],
                        "quick_example": q_ex,
                        "quick_example_ar": it["meaning_ar"],
                        "street_mode": "original_is_natural",
                    },
                    ensure_ascii=False,
                )

            w_cur = conn.execute(
                """
                INSERT INTO vocabulary_words (
                    document_id, page_number, word, spoken_word, youglish_query,
                    arabic, synonym, synonym_list_json, synonym_meta_json,
                    is_verb, perfekt, praeteritum, grammatical_case, usage_meta_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_id,
                    (idx // 20) + 1,
                    it["word_de"],
                    it["spoken_word"],
                    it["youglish_query"],
                    it["meaning_ar"],
                    " / ".join(syn_names),
                    json.dumps(syn_names, ensure_ascii=False),
                    syn_meta_json,
                    1 if it["is_verb"] else 0,
                    it["perfekt"],
                    "",
                    it["grammatical_case"],
                    usage_json,
                ),
            )
            word_db_id = int(w_cur.lastrowid)
            if q_ex:
                conn.execute(
                    """
                    INSERT INTO word_examples (word_id, tag, de_sentence, ar_sentence, order_index)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (word_db_id, "مثال", q_ex, q_ar or it["meaning_ar"], 0),
                )

    return {
        "doc_id": doc_id,
        "title": clean_title[:160],
        "inserted_count": len(normalized_items),
        "enriched_count": enriched_count,
    }


def build_export_payload(title: str, fmt: str, items: List[Dict[str, Any]]) -> Tuple[bytes, str, str]:
    clean_title = " ".join(str(title or "B2_Vocabulary").split()) or "B2_Vocabulary"
    safe_stem = re.sub(r'[\\/:*?"<>|]+', "_", clean_title).strip() or "B2_Vocabulary"
    fmt_low = (fmt or "csv").strip().lower()
    if fmt_low not in ("csv", "txt"):
        raise ValueError("صيغة التصدير يجب أن تكون csv أو txt.")

    if fmt_low == "csv":
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["Word (DE)", "Level", "Perfekt", "Meaning (AR)", "Context Sentence (DE)"])
        for it in items:
            if not isinstance(it, dict):
                continue
            writer.writerow(
                [
                    str(it.get("word_de") or "").strip(),
                    str(it.get("cefr_level") or "B2").strip(),
                    str(it.get("perfekt") or "").strip(),
                    str(it.get("meaning_ar") or "").strip(),
                    str(it.get("source_sentence_de") or "").strip(),
                ]
            )
        content_bytes = buf.getvalue().encode("utf-8-sig")
        return content_bytes, "text/csv; charset=utf-8", f"{safe_stem}.csv"

    lines = [f"# {clean_title} — B2 Vocabulary Study Sheet", ""]
    for idx, it in enumerate(items, start=1):
        if not isinstance(it, dict):
            continue
        w = str(it.get("word_de") or "").strip()
        lvl = str(it.get("cefr_level") or "B2").strip()
        perf = str(it.get("perfekt") or "").strip()
        ar = str(it.get("meaning_ar") or "").strip()
        sent = str(it.get("source_sentence_de") or "").strip()
        perf_part = f" (Perfekt: {perf})" if perf else ""
        lines.append(f"{idx}. [{lvl}] {w}{perf_part} — {ar}")
        if sent:
            lines.append(f"   Beispiel: {sent}")
    content_bytes = ("\n".join(lines) + "\n").encode("utf-8")
    return content_bytes, "text/plain; charset=utf-8", f"{safe_stem}.txt"


def build_content_disposition(filename: str) -> str:
    ascii_fallback = re.sub(r"[^A-Za-z0-9._\-]+", "_", filename).strip("_") or "b2_vocabulary.txt"
    return f"attachment; filename=\"{ascii_fallback}\"; filename*=UTF-8''{quote(filename)}"
