"""
Offline Local Backfill & Zero-Gemini Groq Rich-Card Enricher for Glossar Words.

Responsibilities:
1. 100% offline zero-API backfill (`backfill_glossar_entries_offline`):
   - Reuses validated Arabic meanings, usage metadata, prepositions, synonyms,
     examples, and rich cards already stored in:
     * `sprechen.db` (`vocabulary_words`, `word_examples`, `translation_cache`, `context_word_translations`)
     * `german_coach.db` read-only (`clips`, `word_meanings_cache`, `translation_cache`)
     * Offline dictionaries (`OFFLINE_GERMAN_ARABIC_DICT`, `german_idioms`, `lookup_known_preposition`,
       and `rule_based_full_check`).
   - Leaves truly unknown entries with `arabic = ""` (never writes German text as fake Arabic).
2. On-demand section-scoped & per-card Groq enrichment (`enrich_glossar_words_with_groq`):
   - Strictly uses `videos1/app/groq_client.py` (`post_groq_chat_json`) — ZERO Gemini calls.
   - Enriches batches (default 4 words/request) or single card (`↻` re-audit / `✨` enrich),
     returning full rich-card parity fields (`arabic`, `extra_meanings_ar`, `usage_meta`,
     `preposition_meta`, `synonym_meta` with multi-meaning `' / '`, A1-C1 `word_examples`,
     `rich_card_json`), and persists every completed chunk immediately to SQLite.
   - Propagates structured rate-limit details (`retry_after_sec`, `limit_type`) cleanly.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from app.services.case_classifier import classify_case
from app.services.extractor import clean_for_tts, clean_for_youglish
from app.services.gemini_enricher import (
    OFFLINE_GERMAN_ARABIC_DICT,
    rule_based_full_check,
)
from app.services.preposition_analyzer import (
    is_preposition_meta_valid_v3,
    lookup_known_preposition,
    normalize_preposition_meta,
)
from app.services.review_generator import _resolve_coach_db_path, _resolve_groq_api_key
from app.services.synonym_analyzer import (
    is_synonym_meta_valid,
    normalize_synonym_meta_list,
)
from app.services.usage_analyzer import (
    has_arabic_chars,
    is_usage_meta_valid_v6,
    normalize_usage_meta,
)

# Load shared root `videos1/app` modules cleanly via importlib so package name `app`
# never collides with `sprechen1/app` already bound in sys.modules.
import importlib.util as _importlib_util

_VIDEOS1_APP_DIR = Path(__file__).resolve().parents[3] / "app"


def _load_root_app_module(module_basename: str):
    mod_key = f"_videos1_shared_{module_basename}"
    if mod_key in sys.modules:
        return sys.modules[mod_key]
    file_path = _VIDEOS1_APP_DIR / f"{module_basename}.py"
    spec = _importlib_util.spec_from_file_location(mod_key, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load shared module: {file_path}")
    mod = _importlib_util.module_from_spec(spec)
    sys.modules[mod_key] = mod
    spec.loader.exec_module(mod)
    return mod


_IDIOMS_MOD = _load_root_app_module("german_idioms")
_GROQ_MOD = _load_root_app_module("groq_client")

is_poisoned_literal_translation = _IDIOMS_MOD.is_poisoned_literal_translation
lookup_german_idiom = _IDIOMS_MOD.lookup_german_idiom
GroqCallError = _GROQ_MOD.GroqCallError
post_groq_chat_json = _GROQ_MOD.post_groq_chat_json


GREEK_CHAR_RE = re.compile(r"[\u0370-\u03FF\u1F00-\u1FFF]")


def _coerce_scalar_text(val: Any, default: str = "") -> str:
    """Coerce scalar values to str while rejecting dict/list/container objects."""
    if val is None or isinstance(val, (dict, list, tuple, set, bytes)):
        return default
    if isinstance(val, str):
        return val.strip()
    return str(val).strip()


def _strip_greek_text(val: Any) -> str:
    if val is None or isinstance(val, (dict, list, tuple, set, bytes)):
        return ""
    return re.sub(r"\s+", " ", GREEK_CHAR_RE.sub("", str(val))).strip()


def _is_valid_arabic_meaning(text: Any, raw_german: str = "") -> bool:
    if not isinstance(text, str):
        return False
    clean = _strip_greek_text(text)
    if not clean or not has_arabic_chars(clean):
        return False
    low = clean.lower()
    if low in {"---", "n/a", "none", "?", "-"}:
        return False
    if raw_german and low == raw_german.strip().lower():
        return False
    if raw_german and is_poisoned_literal_translation(raw_german, clean):
        return False
    return True


def _candidate_lookup_keys(raw_word: str) -> List[str]:
    """
    Generate ordered lookup keys for a Glossar word:
    e.g. `zu/treffen` -> ['zu/treffen', 'zutreffen']
         `der Anspruch, ¨-e` -> ['der anspruch, ¨-e', 'der anspruch', 'anspruch']
         `berichten über + A` -> ['berichten über + a', 'berichten über', 'berichten']
    """
    w = _strip_greek_text(raw_word).strip()
    if not w:
        return []

    keys: List[str] = []

    def _add(k: str) -> None:
        kl = re.sub(r"\s+", " ", (k or "").strip()).lower()
        if kl and kl not in keys:
            keys.append(kl)

    _add(w)
    # Remove comma-plural suffix
    no_plural = re.sub(r",.*$", "", w).strip()
    _add(no_plural)
    # Remove + A / + D / + G / + N and parens
    no_case = re.sub(r"\+\s*[ADGN]\b", "", no_plural, flags=re.IGNORECASE)
    no_case = re.sub(r"\([^)]*\)", " ", no_case)
    no_case = re.sub(r"\s+", " ", no_case).strip()
    _add(no_case)
    # Join separable verb `/`
    if "/" in w:
        _add(w.replace("/", ""))
    if "/" in no_case:
        _add(no_case.replace("/", ""))
    # Spoken clean form (strips article/separable/case cleanly)
    tts_clean = clean_for_tts(w)
    _add(tts_clean)
    # Strip definite article `der/die/das`
    for base in [no_plural, no_case, tts_clean]:
        stripped = re.sub(r"^(?:der|die|das|ein|eine)\s+", "", base, flags=re.IGNORECASE).strip()
        _add(stripped)
    # Strip trailing preposition if verb + prep (e.g. `berichten über` -> `berichten`)
    parts = tts_clean.split()
    if len(parts) >= 2 and parts[-1].lower() in {
        "über", "auf", "mit", "von", "für", "gegen", "bei", "aus", "nach", "zu", "an", "in", "vor", "unter"
    }:
        _add(" ".join(parts[:-1]))

    return keys


def _safe_json_loads(raw: Any, default: Any) -> Any:
    if isinstance(raw, (dict, list)):
        return raw
    if not raw or not isinstance(raw, str):
        return default
    try:
        parsed = json.loads(raw)
        return parsed
    except Exception:
        return default


def _normalize_synonym_list(raw_list: Any, fallback_syn_str: Any = "") -> List[str]:
    candidates: List[str] = []
    if isinstance(raw_list, list):
        for item in raw_list:
            if isinstance(item, dict):
                tok = _strip_greek_text(item.get("word") or item.get("synonym") or "")
            elif isinstance(item, str):
                tok = _strip_greek_text(item)
            else:
                tok = ""
            if tok:
                candidates.append(tok)
    elif isinstance(raw_list, str) and raw_list.strip():
        candidates.extend(_strip_greek_text(p) for p in re.split(r"[,/]+", raw_list) if _strip_greek_text(p))

    if not candidates and isinstance(fallback_syn_str, str) and fallback_syn_str.strip():
        candidates.extend(_strip_greek_text(p) for p in re.split(r"[,/]+", fallback_syn_str) if _strip_greek_text(p))

    seen = set()
    out: List[str] = []
    for cand in candidates:
        low = cand.lower()
        if low not in seen:
            seen.add(low)
            out.append(cand)
    return out


def _normalize_extra_meanings(raw_list: Any, primary_ar: str) -> List[str]:
    if isinstance(raw_list, str):
        items = [x.strip() for x in re.split(r"[,،/;\n]+", raw_list) if x.strip()]
    elif isinstance(raw_list, list):
        items = []
        for x in raw_list:
            if isinstance(x, str):
                s = x.strip()
            elif isinstance(x, dict):
                s = _coerce_scalar_text(x.get("ar") or x.get("meaning") or x.get("arabic") or "")
            else:
                s = ""
            if s:
                items.append(s)
    else:
        return []
    prim_low = (primary_ar or "").strip().lower()
    seen = set()
    out: List[str] = []
    for item in items:
        clean = _strip_greek_text(item)
        if not clean or not has_arabic_chars(clean):
            continue
        low = clean.lower()
        if low == prim_low or low in seen:
            continue
        seen.add(low)
        out.append(clean)
        if len(out) >= 4:
            break
    return out


def _normalize_examples_list(raw_examples: Any, raw_word: str = "") -> List[Dict[str, str]]:
    if not isinstance(raw_examples, list):
        return []
    out: List[Dict[str, str]] = []
    seen_de = set()
    for ex in raw_examples:
        if not isinstance(ex, dict):
            continue
        lvl = str(ex.get("tag") or ex.get("level") or ex.get("cefr") or "B2").strip().upper()
        if lvl not in {"A1", "A2", "B1", "B2", "C1"}:
            lvl = str(ex.get("tag") or "B2").strip() or "B2"
        de = _strip_greek_text(ex.get("de") or ex.get("de_sentence") or ex.get("sentence_de") or ex.get("example_de") or "")
        ar = _strip_greek_text(ex.get("ar") or ex.get("ar_sentence") or ex.get("sentence_ar") or ex.get("example_ar") or "")
        if not de or not has_arabic_chars(ar):
            continue
        key = de.lower()
        if key in seen_de:
            continue
        seen_de.add(key)
        out.append({"tag": lvl, "de": de, "ar": ar})
        if len(out) >= 5:
            break
    return out


def _table_columns(conn: sqlite3.Connection, table_name: str) -> set[str]:
    try:
        rows = conn.execute(f'PRAGMA table_info("{table_name}")').fetchall()
        return {str(r[1]).lower() for r in rows}
    except Exception:
        return set()


def _load_local_knowledge_index(
    conn: sqlite3.Connection,
    coach_db_path: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Build a combined read-only in-memory dictionary from:
    - `sprechen.db` (`vocabulary_words`, `word_examples`, `translation_cache`, `context_word_translations`)
    - `german_coach.db` (`clips`, `word_meanings_cache`, `translation_cache`)
    Pass `coach_db_path=""` to skip reading external `german_coach.db` in isolated tests.
    """
    index: Dict[str, Dict[str, Any]] = {}

    def _register_entry(raw_term: str, payload: Dict[str, Any], priority: int) -> None:
        keys = _candidate_lookup_keys(raw_term)
        if not keys:
            return
        for k in keys[:3]:
            existing = index.get(k)
            if existing is None or priority >= existing.get("_priority", 0):
                merged = dict(payload)
                merged["_priority"] = priority
                index[k] = merged

    # 1. Existing sprechen.db examples per word_id
    examples_by_word_id: Dict[int, List[Dict[str, str]]] = {}
    try:
        ex_rows = conn.execute(
            "SELECT word_id, tag, de_sentence, ar_sentence FROM word_examples ORDER BY order_index ASC, id ASC"
        ).fetchall()
        for row in ex_rows:
            wid = row["word_id"]
            de_s = _strip_greek_text(row["de_sentence"] or "")
            ar_s = _strip_greek_text(row["ar_sentence"] or "")
            if de_s and ar_s:
                examples_by_word_id.setdefault(wid, []).append({
                    "tag": _coerce_scalar_text(row["tag"], "B2") or "B2",
                    "de": de_s,
                    "ar": ar_s,
                })
    except Exception:
        pass

    # 2. Existing sprechen.db `vocabulary_words`
    try:
        vw_rows = conn.execute(
            """
            SELECT id, word, spoken_word, arabic, synonym, synonym_list_json, synonym_meta_json,
                   is_verb, perfekt, praeteritum, grammatical_case, usage_meta_json,
                   preposition_meta_json, extra_meanings_ar_json, grammar_note, rich_card_json
            FROM vocabulary_words
            WHERE arabic IS NOT NULL AND TRIM(arabic) != ''
            ORDER BY id DESC
            """
        ).fetchall()
        for r in vw_rows:
            ar = _coerce_scalar_text(r["arabic"])
            w = _coerce_scalar_text(r["word"])
            if not _is_valid_arabic_meaning(ar, w):
                continue
            rich_obj = _safe_json_loads(r["rich_card_json"], {})
            if not isinstance(rich_obj, dict):
                rich_obj = {}
            prio = 70
            if r["usage_meta_json"] or rich_obj:
                prio = 90
            syn_str = _coerce_scalar_text(r["synonym"])
            syn_list = _normalize_synonym_list(_safe_json_loads(r["synonym_list_json"], []), syn_str)
            syn_meta_raw = _safe_json_loads(r["synonym_meta_json"], None)
            usage_meta_raw = _safe_json_loads(r["usage_meta_json"], None)
            prep_meta_raw = _safe_json_loads(r["preposition_meta_json"], None)
            _register_entry(
                w,
                {
                    "arabic": ar,
                    "extra_meanings_ar": _normalize_extra_meanings(
                        _safe_json_loads(r["extra_meanings_ar_json"], [])
                        or rich_obj.get("extra_meanings_ar"),
                        ar,
                    ),
                    "synonym": syn_str,
                    "synonym_list": syn_list,
                    "synonym_meta": syn_meta_raw if isinstance(syn_meta_raw, list) else None,
                    "usage_meta": usage_meta_raw if isinstance(usage_meta_raw, dict) else None,
                    "preposition_meta": prep_meta_raw if isinstance(prep_meta_raw, dict) else None,
                    "is_verb": bool(r["is_verb"]),
                    "perfekt": _coerce_scalar_text(r["perfekt"]),
                    "praeteritum": _coerce_scalar_text(r["praeteritum"]),
                    "grammatical_case": _coerce_scalar_text(r["grammatical_case"], "none") or "none",
                    "grammar_note": _coerce_scalar_text(r["grammar_note"]),
                    "examples": examples_by_word_id.get(r["id"], []),
                    "rich_card": rich_obj or None,
                    "source": "vocabulary_words",
                },
                priority=prio,
            )
    except Exception:
        pass

    # 3. `sprechen.db` `translation_cache` (supports both production and legacy schemas)
    try:
        tc_cols = _table_columns(conn, "translation_cache")
        if "source_text" in tc_cols and "arabic_translation" in tc_cols:
            tc_rows = conn.execute(
                "SELECT source_text, arabic_translation FROM translation_cache"
            ).fetchall()
            for r in tc_rows:
                q = _coerce_scalar_text(r["source_text"])
                ar = _coerce_scalar_text(r["arabic_translation"])
                if _is_valid_arabic_meaning(ar, q):
                    _register_entry(
                        q,
                        {
                            "arabic": ar,
                            "source": "sprechen_translation_cache",
                        },
                        priority=45,
                    )
        elif "query_de" in tc_cols and "meaning_ar" in tc_cols:
            tc_rows = conn.execute(
                "SELECT query_de, meaning_ar, is_verb, perfekt, praeteritum, synonym, synonym_list_json FROM translation_cache"
            ).fetchall()
            for r in tc_rows:
                q = _coerce_scalar_text(r["query_de"])
                ar = _coerce_scalar_text(r["meaning_ar"])
                if _is_valid_arabic_meaning(ar, q):
                    syn_str = _coerce_scalar_text(r["synonym"])
                    _register_entry(
                        q,
                        {
                            "arabic": ar,
                            "is_verb": bool(r["is_verb"]),
                            "perfekt": _coerce_scalar_text(r["perfekt"]),
                            "praeteritum": _coerce_scalar_text(r["praeteritum"]),
                            "synonym": syn_str,
                            "synonym_list": _normalize_synonym_list(_safe_json_loads(r["synonym_list_json"], []), syn_str),
                            "source": "sprechen_translation_cache",
                        },
                        priority=45,
                    )
    except Exception:
        pass

    # `sprechen.db` `context_word_translations` (supports both `word` and `word_de`)
    try:
        cwt_cols = _table_columns(conn, "context_word_translations")
        word_col = "word" if "word" in cwt_cols else ("word_de" if "word_de" in cwt_cols else "")
        if word_col and "context_meaning_ar" in cwt_cols:
            extra_sel = ", other_meanings_ar" if "other_meanings_ar" in cwt_cols else ""
            cwt_rows = conn.execute(
                f"SELECT {word_col} AS word_term, context_meaning_ar{extra_sel} FROM context_word_translations"
            ).fetchall()
            for r in cwt_rows:
                q = _coerce_scalar_text(r["word_term"])
                ar = _coerce_scalar_text(r["context_meaning_ar"])
                if _is_valid_arabic_meaning(ar, q):
                    other_raw = _coerce_scalar_text(r["other_meanings_ar"]) if extra_sel else ""
                    _register_entry(
                        q,
                        {
                            "arabic": ar,
                            "extra_meanings_ar": _normalize_extra_meanings(other_raw, ar),
                            "source": "context_word_translations",
                        },
                        priority=40,
                    )
    except Exception:
        pass

    # 4. External `german_coach.db` read-only (`clips`, `word_meanings_cache`, `translation_cache`)
    resolved_coach = _resolve_coach_db_path() if coach_db_path is None else coach_db_path
    if resolved_coach and os.path.exists(resolved_coach):
        coach_conn: Optional[sqlite3.Connection] = None
        try:
            coach_conn = sqlite3.connect(f"file:{resolved_coach}?mode=ro", uri=True, timeout=5.0)
            coach_conn.row_factory = sqlite3.Row

            clip_cols = _table_columns(coach_conn, "clips")
            if clip_cols and "text" in clip_cols and "arabic_meaning" in clip_cols:
                order_parts = []
                if "updated_at" in clip_cols:
                    order_parts.append("updated_at DESC")
                if "id" in clip_cols:
                    order_parts.append("id DESC")
                order_sql = f"ORDER BY {', '.join(order_parts)}" if order_parts else ""
                clip_rows = coach_conn.execute(
                    f"""
                    SELECT *
                    FROM clips
                    WHERE arabic_meaning IS NOT NULL AND TRIM(arabic_meaning) != ''
                    {order_sql}
                    """
                ).fetchall()
                for r in clip_rows:
                    r_keys = set(r.keys())
                    txt = _coerce_scalar_text(r["text"])
                    lemma = _coerce_scalar_text(r["lemma"]) if "lemma" in r_keys else ""
                    ar = _coerce_scalar_text(r["arabic_meaning"])
                    if not _is_valid_arabic_meaning(ar, txt or lemma):
                        continue
                    rich_obj = _safe_json_loads(r["rich_card_json"], {}) if "rich_card_json" in r_keys else {}
                    if not isinstance(rich_obj, dict):
                        rich_obj = {}
                    um = _safe_json_loads(r["usage_meta_json"], None) if "usage_meta_json" in r_keys else None
                    if not isinstance(um, dict):
                        um = rich_obj.get("usage_meta") if isinstance(rich_obj.get("usage_meta"), dict) else None
                    pm = _safe_json_loads(r["preposition_meta_json"], None) if "preposition_meta_json" in r_keys else None
                    if not isinstance(pm, dict):
                        pm = rich_obj.get("preposition_meta") if isinstance(rich_obj.get("preposition_meta"), dict) else None
                    sm = _safe_json_loads(r["synonym_meta_json"], None) if "synonym_meta_json" in r_keys else None
                    if not isinstance(sm, list):
                        sm = rich_obj.get("synonym_meta") if isinstance(rich_obj.get("synonym_meta"), list) else None
                    raw_syns = _safe_json_loads(r["synonyms_json"], []) if "synonyms_json" in r_keys else []
                    if not raw_syns and isinstance(rich_obj.get("synonyms"), list):
                        raw_syns = rich_obj.get("synonyms")
                    syn_list = _normalize_synonym_list(raw_syns)
                    extra_ar = _normalize_extra_meanings(rich_obj.get("extra_meanings_ar"), ar)

                    ex_combined: List[Dict[str, str]] = []
                    raw_ex_col = _safe_json_loads(r["examples_json"], []) if "examples_json" in r_keys else []
                    for src_ex in (
                        raw_ex_col,
                        rich_obj.get("examples") or [],
                        rich_obj.get("extra_examples") or [],
                    ):
                        ex_combined.extend(_normalize_examples_list(src_ex))

                    perf_val = _coerce_scalar_text(r["perfekt"]) if "perfekt" in r_keys else ""
                    if not perf_val:
                        perf_val = _coerce_scalar_text(rich_obj.get("perfekt"))
                    praet_val = _coerce_scalar_text(r["praeteritum"]) if "praeteritum" in r_keys else ""
                    if not praet_val:
                        praet_val = _coerce_scalar_text(rich_obj.get("praeteritum"))

                    payload = {
                        "arabic": ar,
                        "extra_meanings_ar": extra_ar,
                        "usage_meta": um,
                        "preposition_meta": pm,
                        "synonym_meta": sm,
                        "synonym": ", ".join(syn_list),
                        "synonym_list": syn_list,
                        "perfekt": perf_val,
                        "praeteritum": praet_val,
                        "examples": _normalize_examples_list(ex_combined),
                        "rich_card": rich_obj or None,
                        "source": "german_coach_clips",
                    }
                    prio = 95 if rich_obj else 75
                    for term in (txt, lemma):
                        if term:
                            _register_entry(term, payload, priority=prio)

            wmc_cols = _table_columns(coach_conn, "word_meanings_cache")
            if wmc_cols and "arabic_meaning" in wmc_cols:
                wmc_rows = coach_conn.execute("SELECT * FROM word_meanings_cache").fetchall()
                for r in wmc_rows:
                    r_keys = set(r.keys())
                    txt = _coerce_scalar_text(
                        (r["text"] if "text" in r_keys else None)
                        or (r["german_word"] if "german_word" in r_keys else None)
                        or (r["key_lower"] if "key_lower" in r_keys else None)
                        or (r["word_lower"] if "word_lower" in r_keys else None)
                    )
                    ar = _coerce_scalar_text(r["arabic_meaning"])
                    if not _is_valid_arabic_meaning(ar, txt):
                        continue
                    rich_obj = _safe_json_loads(r["rich_card_json"], {}) if "rich_card_json" in r_keys else {}
                    if not isinstance(rich_obj, dict):
                        rich_obj = {}
                    raw_syns = _safe_json_loads(r["synonyms_json"], []) if "synonyms_json" in r_keys else []
                    syn_list = _normalize_synonym_list(raw_syns)
                    ex_raw = _safe_json_loads(r["examples_json"], []) if "examples_json" in r_keys else []
                    extra_ex = rich_obj.get("extra_examples") if isinstance(rich_obj.get("extra_examples"), list) else []
                    _register_entry(
                        txt,
                        {
                            "arabic": ar,
                            "extra_meanings_ar": _normalize_extra_meanings(rich_obj.get("extra_meanings_ar"), ar),
                            "usage_meta": rich_obj.get("usage_meta") if isinstance(rich_obj.get("usage_meta"), dict) else None,
                            "preposition_meta": rich_obj.get("preposition_meta") if isinstance(rich_obj.get("preposition_meta"), dict) else None,
                            "synonym_meta": rich_obj.get("synonym_meta") if isinstance(rich_obj.get("synonym_meta"), list) else None,
                            "synonym": ", ".join(syn_list),
                            "synonym_list": syn_list,
                            "examples": _normalize_examples_list((ex_raw if isinstance(ex_raw, list) else []) + extra_ex),
                            "rich_card": rich_obj or None,
                            "source": "word_meanings_cache",
                        },
                        priority=65,
                    )

            gc_tc_cols = _table_columns(coach_conn, "translation_cache")
            if "source_text" in gc_tc_cols and "arabic_translation" in gc_tc_cols:
                for r in coach_conn.execute("SELECT source_text, arabic_translation FROM translation_cache").fetchall():
                    q = _coerce_scalar_text(r["source_text"])
                    ar = _coerce_scalar_text(r["arabic_translation"])
                    if _is_valid_arabic_meaning(ar, q):
                        _register_entry(
                            q,
                            {
                                "arabic": ar,
                                "source": "german_coach_translation_cache",
                            },
                            priority=42,
                        )
        except Exception:
            pass
        finally:
            if coach_conn is not None:
                try:
                    coach_conn.close()
                except Exception:
                    pass

    return index


def backfill_glossar_entries_offline(
    conn: sqlite3.Connection,
    entries: List[Dict[str, Any]],
    *,
    coach_db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Zero-API offline enrichment pass over parsed Glossar entries.
    Mutates each entry dict in-place with locally resolved Arabic meanings,
    grammar info, prepositions, examples, and rich card metadata where found.
    Unknown entries remain with `arabic = ""`.
    """
    local_idx = _load_local_knowledge_index(conn, coach_db_path=coach_db_path)
    matched_count = 0

    for entry in entries:
        entry.setdefault("arabic", "")
        word = entry.get("word") or ""
        spoken = entry.get("spoken_word") or clean_for_tts(word)
        keys = _candidate_lookup_keys(word)

        hit: Optional[Dict[str, Any]] = None
        for k in keys:
            if k in local_idx:
                hit = local_idx[k]
                break

        # Rule-based grammar check: returns tuple (is_verb, perfekt, praeteritum, arabic)
        rb_is_verb, rb_perfekt, rb_praet, rb_arabic = rule_based_full_check(spoken or word)
        if not entry.get("is_verb") and rb_is_verb:
            entry["is_verb"] = True
        if not entry.get("perfekt") and rb_perfekt:
            entry["perfekt"] = rb_perfekt
        if not entry.get("praeteritum") and rb_praet:
            entry["praeteritum"] = rb_praet
        if (entry.get("grammatical_case") or "none") == "none":
            det_case = classify_case(word)
            if det_case and det_case != "none":
                entry["grammatical_case"] = det_case

        # Known preposition rule lookup
        known_pm = lookup_known_preposition(word) or lookup_known_preposition(spoken)
        if known_pm:
            entry["preposition_meta"] = known_pm

        if hit and _is_valid_arabic_meaning(hit.get("arabic"), word):
            matched_count += 1
            entry["arabic"] = _strip_greek_text(hit["arabic"])
            if hit.get("extra_meanings_ar"):
                norm_em = _normalize_extra_meanings(hit["extra_meanings_ar"], entry["arabic"])
                if norm_em:
                    entry["extra_meanings_ar"] = norm_em
            syn_str_hit = _coerce_scalar_text(hit.get("synonym"))
            if syn_str_hit:
                entry["synonym"] = syn_str_hit
            clean_syn_list = _normalize_synonym_list(hit.get("synonym_list"), syn_str_hit)
            if clean_syn_list:
                entry["synonym_list"] = clean_syn_list
                if not entry.get("synonym"):
                    entry["synonym"] = ", ".join(clean_syn_list)
            elif isinstance(hit.get("synonym_meta"), list):
                meta_syns = _normalize_synonym_list(hit["synonym_meta"])
                if meta_syns:
                    entry["synonym_list"] = meta_syns
                    if not entry.get("synonym"):
                        entry["synonym"] = ", ".join(meta_syns)
            perf_hit = _coerce_scalar_text(hit.get("perfekt"))
            if perf_hit and not entry.get("perfekt"):
                entry["perfekt"] = perf_hit
            praet_hit = _coerce_scalar_text(hit.get("praeteritum"))
            if praet_hit and not entry.get("praeteritum"):
                entry["praeteritum"] = praet_hit
            if hit.get("usage_meta"):
                norm_u = normalize_usage_meta(hit["usage_meta"], word=word, arabic=entry["arabic"])
                if norm_u:
                    entry["usage_meta"] = norm_u
            if hit.get("preposition_meta"):
                norm_p = normalize_preposition_meta(hit["preposition_meta"], word=word, arabic=entry["arabic"])
                if norm_p:
                    entry["preposition_meta"] = norm_p
            if isinstance(hit.get("synonym_meta"), list):
                norm_s = normalize_synonym_meta_list(
                    hit["synonym_meta"],
                    entry.get("synonym_list") or [],
                    headword=word,
                )
                if norm_s:
                    entry["synonym_meta"] = norm_s
            norm_ex = _normalize_examples_list(hit.get("examples"), raw_word=word)
            if norm_ex:
                entry["examples"] = norm_ex
            if isinstance(hit.get("rich_card"), dict) and hit["rich_card"]:
                entry["rich_card"] = hit["rich_card"]
            continue

        # Fallback 1: German idioms table (`lookup_german_idiom` returns a metadata dict or None)
        idiom_ar = ""
        idiom_hit: Optional[Dict[str, Any]] = None
        cand_terms: List[str] = []
        for raw_c in (spoken, word, re.sub(r",.*$", "", word).strip(), *keys):
            c_clean = _coerce_scalar_text(raw_c)
            if c_clean and c_clean not in cand_terms:
                cand_terms.append(c_clean)
        for cand in cand_terms:
            res_idiom = lookup_german_idiom(cand)
            if isinstance(res_idiom, dict):
                cand_ar = _strip_greek_text(res_idiom.get("arabic") or "")
                if _is_valid_arabic_meaning(cand_ar, word):
                    idiom_hit = res_idiom
                    idiom_ar = cand_ar
                    break
            elif isinstance(res_idiom, str) and _is_valid_arabic_meaning(res_idiom, word):
                idiom_ar = _strip_greek_text(res_idiom)
                break
        if idiom_ar:
            matched_count += 1
            entry["arabic"] = idiom_ar
            if idiom_hit:
                norm_em = _normalize_extra_meanings(idiom_hit.get("extra_meanings_ar"), idiom_ar)
                if norm_em and not entry.get("extra_meanings_ar"):
                    entry["extra_meanings_ar"] = norm_em
                idiom_syns = _normalize_synonym_list(idiom_hit.get("synonyms"))
                if idiom_syns and not entry.get("synonym_list"):
                    entry["synonym_list"] = idiom_syns
                    if not entry.get("synonym"):
                        entry["synonym"] = ", ".join(idiom_syns)
                idiom_note = _strip_greek_text(idiom_hit.get("grammar_note") or "")
                if idiom_note and not entry.get("grammar_note"):
                    entry["grammar_note"] = idiom_note
                ex_de = _strip_greek_text(idiom_hit.get("example_de") or "")
                ex_ar = _strip_greek_text(idiom_hit.get("example_ar") or "")
                if ex_de and ex_ar and not entry.get("examples"):
                    idiom_ex = _normalize_examples_list([{"tag": "B2", "de": ex_de, "ar": ex_ar}], raw_word=word)
                    if idiom_ex:
                        entry["examples"] = idiom_ex
            continue

        # Fallback 2: Offline compact DE-AR dictionary
        dict_ar = ""
        for k in keys:
            if k in OFFLINE_GERMAN_ARABIC_DICT:
                dict_entry = OFFLINE_GERMAN_ARABIC_DICT[k]
                cand_ar = _strip_greek_text(dict_entry.get("ar", "")) if isinstance(dict_entry, dict) else _strip_greek_text(dict_entry)
                if _is_valid_arabic_meaning(cand_ar, word):
                    dict_ar = cand_ar
                    if isinstance(dict_entry, dict):
                        perf_d = _coerce_scalar_text(dict_entry.get("perf"))
                        praet_d = _coerce_scalar_text(dict_entry.get("praet"))
                        if not entry.get("perfekt") and perf_d:
                            entry["perfekt"] = perf_d
                        if not entry.get("praeteritum") and praet_d:
                            entry["praeteritum"] = praet_d
                    break
        if not dict_ar and isinstance(rb_arabic, str) and _is_valid_arabic_meaning(rb_arabic, word):
            dict_ar = _strip_greek_text(rb_arabic)
        if dict_ar:
            matched_count += 1
            entry["arabic"] = dict_ar

    return {
        "total": len(entries),
        "matched_offline": matched_count,
        "pending_arabic": len(entries) - matched_count,
    }


def _build_glossar_batch_prompt(items: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    item_lines = []
    for idx, it in enumerate(items, 1):
        meta_bits = []
        if it.get("exam_unit"):
            meta_bits.append(str(it["exam_unit"]))
        if it.get("skill"):
            meta_bits.append(str(it["skill"]))
        if it.get("teil"):
            meta_bits.append(str(it["teil"]))
        if it.get("grammar_note"):
            meta_bits.append(f"Grammar: {it['grammar_note']}")
        ctx = f" ({' | '.join(meta_bits)})" if meta_bits else ""
        item_lines.append(f"{idx}. id={it['id']} | word={it['word']}{ctx}")

    system_msg = (
        "You are an expert German-to-Arabic (clear Egyptian/standard Arabic) B2 lexicographer.\n"
        "Return ONLY valid JSON: {\"items\": [...]}.\n"
        "STRICT RULES:\n"
        "1. NEVER output Greek letters anywhere. All meanings, notes, nuances, and translations MUST be accurate Arabic.\n"
        "2. For idioms or multi-word expressions, give the true idiomatic Arabic meaning, NEVER literal word-for-word nonsense.\n"
        "3. `arabic`: accurate primary Arabic meaning.\n"
        "4. `extra_meanings_ar`: array of 1-3 other common Arabic meanings ONLY if the word genuinely has multiple distinct uses, otherwise [].\n"
        "5. `grammar_note_ar`: concise helpful Arabic note preserving article/plural/separable verb/case info when useful.\n"
        "6. `is_verb` (bool), `perfekt` (e.g. \"hat zugetroffen\"), `praeteritum` (e.g. \"traf zu\"), `grammatical_case` (\"none\"|\"akk\"|\"dat\"|\"both\").\n"
        "7. `usage_meta`: object matching:\n"
        "   - `frequency`: \"high\"|\"medium\"|\"low\"\n"
        "   - `context`: \"daily\"|\"work\"|\"formal\"\n"
        "   - `headword_pos`: \"verb\"|\"noun\"|\"adjective\"|\"phrase\"\n"
        "   - `headword_usage_pct`: int 1-100\n"
        "   - `spoken_note`: short Egyptian Arabic usage tip (max 9 Arabic words, NEVER generic fluff)\n"
        "   - `quick_example`: natural conjugated B2 German sentence using the target word\n"
        "   - `quick_example_ar`: accurate Arabic translation of `quick_example`\n"
        "   - `street_mode`: \"original_is_natural\" | \"street_preferred\" | \"both_fine\"\n"
        "   - `street_alternative`: null if original_is_natural, else everyday spoken German alternative\n"
        "   - `street_usage_pct`: int 40-95 (if street_alternative present)\n"
        "   - `street_note_ar`: short Egyptian comparison note (if street_alternative present)\n"
        "8. `preposition_meta`: object matching:\n"
        "   - `usage_mode`: \"prep_required\"|\"direct_only\"|\"both\"\n"
        "   - `direct_pattern`, `direct_note_ar`, `direct_example`, `direct_example_ar` (when direct_only or both)\n"
        "   - `items`: array of {\"preposition\": \"über\", \"case\": \"Akkusativ\", \"case_short\": \"A\", \"strength\": \"required\"|\"common\", "
        "\"formula\": \"über (+A)\", \"when_ar\": \"...\", \"mini_example\": \"Conjugated DE sentence\", \"mini_example_ar\": \"Arabic translation\"}\n"
        "9. `synonym_meta`: 2 to 3 real German synonyms, each with:\n"
        "   - `word`: German synonym (same POS)\n"
        "   - `meaning_ar`: Arabic multi-meaning formatted with ` / ` (e.g. \"يبلغ / يخبر / يقدم تقريراً\")\n"
        "   - `pos`: \"verb\"|\"noun\"|\"adjective\"|\"phrase\"\n"
        "   - `match_pct`: int 70-95\n"
        "   - `register`: \"daily\"|\"street\"|\"work\"\n"
        "   - `fits_main_sentence`: true if it swaps cleanly into `quick_example`, else false\n"
        "   - `swapped_example`, `swapped_example_ar`: required when `fits_main_sentence` is true\n"
        "   - `own_example`, `own_example_ar`: required when `fits_main_sentence` is false\n"
        "   - `nuance_ar`: short Egyptian Arabic usage difference\n"
        "10. `examples`: 4 concise natural sentences across levels `[{\"tag\": \"A2\", \"de\": \"...\", \"ar\": \"...\"}, B1, B2, C1]`."
    )

    user_msg = (
        "Enrich these German B2 Glossar entries with full Arabic rich-card data:\n\n"
        + "\n".join(item_lines)
        + "\n\nRespond with JSON key \"items\" matching every `id` and `word` above."
    )
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


def _build_validated_rich_update(
    db_row: Dict[str, Any],
    ai_item: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    raw_word = (db_row.get("word") or "").strip()
    arabic = _strip_greek_text(ai_item.get("arabic") or "")
    if not _is_valid_arabic_meaning(arabic, raw_word):
        return None

    extra_meanings = _normalize_extra_meanings(ai_item.get("extra_meanings_ar"), arabic)
    existing_note = (db_row.get("grammar_note") or "").strip()
    ai_note = _strip_greek_text(ai_item.get("grammar_note_ar") or ai_item.get("grammar_note") or "")
    if existing_note and ai_note and ai_note not in existing_note:
        grammar_note = existing_note
    else:
        grammar_note = existing_note or ai_note

    is_verb = bool(ai_item.get("is_verb")) or bool(db_row.get("is_verb"))
    perfekt = _strip_greek_text(ai_item.get("perfekt") or db_row.get("perfekt") or "")
    praeteritum = _strip_greek_text(ai_item.get("praeteritum") or db_row.get("praeteritum") or "")
    gcase_raw = str(ai_item.get("grammatical_case") or db_row.get("grammatical_case") or "none").strip().lower()
    case_norm_map = {"akkusativ": "akk", "akk": "akk", "dativ": "dat", "dat": "dat", "both": "both", "wechsel": "both"}
    gcase = case_norm_map.get(gcase_raw, classify_case(raw_word) or "none")

    # Normalize usage_meta into Schema v6, adapting common alias keys if returned
    raw_u = ai_item.get("usage_meta") if isinstance(ai_item.get("usage_meta"), dict) else None
    usage_meta = None
    if raw_u:
        u_in = dict(raw_u)
        if not u_in.get("quick_example") and u_in.get("example_de"):
            u_in["quick_example"] = u_in["example_de"]
        if not u_in.get("quick_example_ar") and u_in.get("example_ar"):
            u_in["quick_example_ar"] = u_in["example_ar"]
        if not u_in.get("spoken_note") and u_in.get("spoken_tip_ar"):
            u_in["spoken_note"] = u_in["spoken_tip_ar"]
        for k in ("spoken_note", "quick_example", "quick_example_ar", "street_note_ar"):
            if u_in.get(k):
                u_in[k] = _strip_greek_text(u_in[k])
        usage_meta = normalize_usage_meta(u_in, word=raw_word, arabic=arabic)
        if not is_usage_meta_valid_v6(usage_meta, raw_word):
            usage_meta = None

    # Normalize preposition_meta into Schema v3
    prep_meta = lookup_known_preposition(raw_word) or lookup_known_preposition(clean_for_tts(raw_word))
    if not prep_meta and isinstance(ai_item.get("preposition_meta"), dict):
        p_in = dict(ai_item["preposition_meta"])
        if "items" not in p_in and isinstance(p_in.get("prepositions"), list):
            converted_items = []
            for p_it in p_in["prepositions"]:
                if isinstance(p_it, dict):
                    prep_tok = p_it.get("preposition") or p_it.get("prep") or ""
                    cs = str(p_it.get("case_short") or p_it.get("case") or "A").strip()[:1].upper()
                    converted_items.append({
                        "preposition": prep_tok,
                        "case": p_it.get("case") or ("Dativ" if cs == "D" else "Akkusativ"),
                        "case_short": cs or "A",
                        "strength": p_it.get("strength") or "required",
                        "formula": p_it.get("formula") or f"{prep_tok} (+{cs})",
                        "when_ar": _strip_greek_text(p_it.get("when_ar") or p_it.get("meaning_ar") or arabic),
                        "mini_example": _strip_greek_text(p_it.get("mini_example") or p_it.get("example_de") or ""),
                        "mini_example_ar": _strip_greek_text(p_it.get("mini_example_ar") or p_it.get("example_ar") or ""),
                    })
            p_in["items"] = converted_items
        prep_meta = normalize_preposition_meta(p_in, word=raw_word, arabic=arabic)
        if prep_meta and not is_preposition_meta_valid_v3(prep_meta):
            prep_meta = None

    # Normalize synonyms individually so one imperfect synonym doesn't drop all others
    raw_syns = ai_item.get("synonym_meta") if isinstance(ai_item.get("synonym_meta"), list) else []
    q_ex = (usage_meta or {}).get("quick_example", "") if isinstance(usage_meta, dict) else ""
    u_pos = (usage_meta or {}).get("headword_pos", "") if isinstance(usage_meta, dict) else ""

    synonym_meta: List[Dict[str, Any]] = []
    seen_syn = set()
    for s in raw_syns:
        if not isinstance(s, dict):
            continue
        s_copy = dict(s)
        sw = _strip_greek_text(s_copy.get("word") or s_copy.get("synonym") or "")
        if not sw or sw.lower() in seen_syn:
            continue
        s_copy["word"] = sw
        if not s_copy.get("meaning_ar") and s_copy.get("arabic"):
            s_copy["meaning_ar"] = _strip_greek_text(s_copy["arabic"])
        elif s_copy.get("meaning_ar"):
            s_copy["meaning_ar"] = _strip_greek_text(s_copy["meaning_ar"])
        if s_copy.get("match_pct") is None and s_copy.get("similarity_pct") is not None:
            s_copy["match_pct"] = s_copy["similarity_pct"]
        for tk in ("swapped_example", "swapped_example_ar", "own_example", "own_example_ar", "nuance_ar"):
            if s_copy.get(tk):
                s_copy[tk] = _strip_greek_text(s_copy[tk])
        norm_single = normalize_synonym_meta_list(
            [s_copy],
            [sw],
            headword=raw_word,
            headword_pos=u_pos,
            quick_example=q_ex,
        )
        if norm_single and is_synonym_meta_valid(norm_single, [sw], headword=raw_word, headword_pos=u_pos, quick_example=q_ex):
            entry_norm = dict(norm_single[0])
            if s_copy.get("nuance_ar"):
                entry_norm["nuance_ar"] = s_copy["nuance_ar"]
            synonym_meta.append(entry_norm)
            seen_syn.add(sw.lower())
        if len(synonym_meta) >= 3:
            break

    syn_list_clean = [s["word"] for s in synonym_meta if s.get("word")]
    primary_syn = ", ".join(syn_list_clean)

    examples = _normalize_examples_list(ai_item.get("examples") or [], raw_word=raw_word)
    if isinstance(usage_meta, dict) and usage_meta.get("quick_example") and has_arabic_chars(usage_meta.get("quick_example_ar", "")):
        has_same = any(e["de"].lower() == usage_meta["quick_example"].lower() for e in examples)
        if not has_same and len(examples) < 5:
            examples.append({
                "tag": "B2",
                "de": usage_meta["quick_example"],
                "ar": usage_meta["quick_example_ar"],
            })

    rich_card = {
        "schema_version": 2,
        "word": raw_word,
        "spoken_word": db_row.get("spoken_word") or clean_for_tts(raw_word),
        "arabic": arabic,
        "extra_meanings_ar": extra_meanings,
        "grammar_note": grammar_note,
        "is_verb": is_verb,
        "perfekt": perfekt,
        "praeteritum": praeteritum,
        "grammatical_case": gcase,
        "usage_meta": usage_meta,
        "preposition_meta": prep_meta,
        "synonym_meta": synonym_meta,
        "extra_examples": examples,
        "source": "groq_glossar_enricher",
    }

    return {
        "id": int(db_row["id"]),
        "arabic": arabic,
        "extra_meanings_ar": extra_meanings,
        "grammar_note": grammar_note,
        "is_verb": is_verb,
        "perfekt": perfekt,
        "praeteritum": praeteritum,
        "grammatical_case": gcase,
        "synonym": primary_syn,
        "synonym_list": syn_list_clean,
        "usage_meta": usage_meta,
        "preposition_meta": prep_meta,
        "synonym_meta": synonym_meta,
        "examples": examples,
        "rich_card": rich_card,
    }


def _save_enriched_item_to_db(conn: sqlite3.Connection, upd: Dict[str, Any]) -> None:
    wid = int(upd["id"])
    conn.execute(
        """
        UPDATE vocabulary_words
        SET arabic = ?,
            synonym = ?,
            synonym_list_json = ?,
            synonym_meta_json = ?,
            is_verb = ?,
            perfekt = ?,
            praeteritum = ?,
            grammatical_case = ?,
            usage_meta_json = ?,
            preposition_meta_json = ?,
            extra_meanings_ar_json = ?,
            grammar_note = ?,
            rich_card_json = ?
        WHERE id = ?
        """,
        (
            _coerce_scalar_text(upd.get("arabic")),
            _coerce_scalar_text(upd.get("synonym")),
            json.dumps(upd["synonym_list"] if isinstance(upd.get("synonym_list"), list) else [], ensure_ascii=False),
            json.dumps(upd["synonym_meta"], ensure_ascii=False) if upd.get("synonym_meta") else "",
            1 if upd.get("is_verb") else 0,
            _coerce_scalar_text(upd.get("perfekt")),
            _coerce_scalar_text(upd.get("praeteritum")),
            _coerce_scalar_text(upd.get("grammatical_case"), "none") or "none",
            json.dumps(upd["usage_meta"], ensure_ascii=False) if upd.get("usage_meta") else "",
            json.dumps(upd["preposition_meta"], ensure_ascii=False) if upd.get("preposition_meta") else "",
            json.dumps(upd["extra_meanings_ar"] if isinstance(upd.get("extra_meanings_ar"), list) else [], ensure_ascii=False),
            _coerce_scalar_text(upd.get("grammar_note")),
            json.dumps(upd["rich_card"], ensure_ascii=False) if upd.get("rich_card") else "",
            wid,
        ),
    )
    if upd.get("examples"):
        conn.execute("DELETE FROM word_examples WHERE word_id = ?", (wid,))
        for idx, ex in enumerate(upd["examples"]):
            if not isinstance(ex, dict):
                continue
            de_s = _coerce_scalar_text(ex.get("de") or ex.get("sentence_de") or ex.get("de_sentence"))
            ar_s = _coerce_scalar_text(ex.get("ar") or ex.get("sentence_ar") or ex.get("ar_sentence"))
            tag_s = _coerce_scalar_text(ex.get("tag") or ex.get("level"), "B2") or "B2"
            if de_s and ar_s:
                conn.execute(
                    "INSERT INTO word_examples (word_id, tag, de_sentence, ar_sentence, order_index) VALUES (?, ?, ?, ?, ?)",
                    (wid, tag_s, de_s, ar_s, idx),
                )


def enrich_glossar_words_with_groq(
    conn: sqlite3.Connection,
    word_rows: List[Dict[str, Any]],
    *,
    chunk_size: int = 4,
    api_key: Optional[str] = None,
    groq_caller: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Enrich a scoped list of `vocabulary_words` rows using Groq ONLY (zero Gemini).
    Commits each completed chunk to SQLite immediately so partial progress is
    never lost if a rate limit occurs.
    """
    if not word_rows:
        return {
            "status": "ok",
            "enriched_count": 0,
            "failed_count": 0,
            "remaining_count": 0,
            "items": [],
        }

    key = api_key if api_key is not None else _resolve_groq_api_key()
    if not key:
        return {
            "status": "missing_key",
            "error": "GROQ_API_KEY is not configured.",
            "enriched_count": 0,
            "failed_count": len(word_rows),
            "remaining_count": len(word_rows),
            "items": [],
        }

    caller = groq_caller or post_groq_chat_json
    batch_sz = max(1, min(6, int(chunk_size or 4)))

    enriched_items: List[Dict[str, Any]] = []
    failed_count = 0

    for start in range(0, len(word_rows), batch_sz):
        chunk = word_rows[start : start + batch_sz]
        messages = _build_glossar_batch_prompt(chunk)
        try:
            resp = caller(
                key,
                messages,
                temperature=0.2,
                timeout_sec=35.0,
                max_tokens=3200,
                min_tokens_headroom=1400,
                max_inline_wait_sec=18.0,
            )
        except GroqCallError as gce:
            remaining = len(word_rows) - start
            return {
                "status": "rate_limited" if gce.status_code == 429 else "error",
                "status_code": gce.status_code,
                "retry_after_sec": int(getattr(gce, "retry_after_sec", 0) or 0),
                "limit_type": str(getattr(gce, "limit_type", "unknown") or "unknown"),
                "error": str(gce),
                "enriched_count": len(enriched_items),
                "failed_count": failed_count,
                "remaining_count": remaining,
                "items": enriched_items,
            }
        except Exception as exc:
            remaining = len(word_rows) - start
            return {
                "status": "error",
                "error": str(exc),
                "enriched_count": len(enriched_items),
                "failed_count": failed_count,
                "remaining_count": remaining,
                "items": enriched_items,
            }

        ai_list = resp.get("items") if isinstance(resp, dict) else None
        if not isinstance(ai_list, list):
            failed_count += len(chunk)
            continue

        by_id: Dict[int, Dict[str, Any]] = {}
        by_word: Dict[str, Dict[str, Any]] = {}
        for ai in ai_list:
            if not isinstance(ai, dict):
                continue
            if ai.get("id") is not None:
                try:
                    by_id[int(ai["id"])] = ai
                except Exception:
                    pass
            if ai.get("word"):
                by_word[str(ai["word"]).strip().lower()] = ai

        for idx_in_chunk, row in enumerate(chunk):
            rid = int(row["id"])
            ai = by_id.get(rid) or by_word.get(str(row.get("word") or "").strip().lower())
            if ai is None and idx_in_chunk < len(ai_list) and isinstance(ai_list[idx_in_chunk], dict):
                ai = ai_list[idx_in_chunk]
            if not isinstance(ai, dict):
                failed_count += 1
                continue
            upd = _build_validated_rich_update(row, ai)
            if not upd:
                failed_count += 1
                continue
            _save_enriched_item_to_db(conn, upd)
            enriched_items.append(upd)

        conn.commit()

    return {
        "status": "ok",
        "enriched_count": len(enriched_items),
        "failed_count": failed_count,
        "remaining_count": 0,
        "items": enriched_items,
    }
