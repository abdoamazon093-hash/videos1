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


def _strip_greek_text(val: str) -> str:
    if not val:
        return ""
    return re.sub(r"\s+", " ", GREEK_CHAR_RE.sub("", str(val))).strip()


def _is_valid_arabic_meaning(text: str, raw_german: str = "") -> bool:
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


def _normalize_extra_meanings(raw_list: Any, primary_ar: str) -> List[str]:
    if isinstance(raw_list, str):
        items = [x.strip() for x in re.split(r"[,،/;\n]+", raw_list) if x.strip()]
    elif isinstance(raw_list, list):
        items = [str(x or "").strip() for x in raw_list if str(x or "").strip()]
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
            examples_by_word_id.setdefault(wid, []).append({
                "tag": row["tag"] or "B2",
                "de": row["de_sentence"] or "",
                "ar": row["ar_sentence"] or "",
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
            ar = (r["arabic"] or "").strip()
            w = (r["word"] or "").strip()
            if not _is_valid_arabic_meaning(ar, w):
                continue
            rich_obj = _safe_json_loads(r["rich_card_json"], {})
            prio = 70
            if r["usage_meta_json"] or (isinstance(rich_obj, dict) and rich_obj):
                prio = 90
            _register_entry(
                w,
                {
                    "arabic": ar,
                    "extra_meanings_ar": _normalize_extra_meanings(
                        _safe_json_loads(r["extra_meanings_ar_json"], [])
                        or (rich_obj.get("extra_meanings_ar") if isinstance(rich_obj, dict) else []),
                        ar,
                    ),
                    "synonym": r["synonym"] or "",
                    "synonym_list": _safe_json_loads(r["synonym_list_json"], []),
                    "synonym_meta": _safe_json_loads(r["synonym_meta_json"], None),
                    "usage_meta": _safe_json_loads(r["usage_meta_json"], None),
                    "preposition_meta": _safe_json_loads(r["preposition_meta_json"], None),
                    "is_verb": bool(r["is_verb"]),
                    "perfekt": r["perfekt"] or "",
                    "praeteritum": r["praeteritum"] or "",
                    "grammatical_case": r["grammatical_case"] or "none",
                    "grammar_note": r["grammar_note"] or "",
                    "examples": examples_by_word_id.get(r["id"], []),
                    "rich_card": rich_obj if isinstance(rich_obj, dict) else None,
                    "source": "vocabulary_words",
                },
                priority=prio,
            )
    except Exception:
        pass

    # 3. `sprechen.db` `translation_cache` & `context_word_translations`
    try:
        tc_rows = conn.execute(
            "SELECT query_de, meaning_ar, is_verb, perfekt, praeteritum, synonym, synonym_list_json FROM translation_cache"
        ).fetchall()
        for r in tc_rows:
            q = (r["query_de"] or "").strip()
            ar = (r["meaning_ar"] or "").strip()
            if _is_valid_arabic_meaning(ar, q):
                _register_entry(
                    q,
                    {
                        "arabic": ar,
                        "is_verb": bool(r["is_verb"]),
                        "perfekt": r["perfekt"] or "",
                        "praeteritum": r["praeteritum"] or "",
                        "synonym": r["synonym"] or "",
                        "synonym_list": _safe_json_loads(r["synonym_list_json"], []),
                        "source": "sprechen_translation_cache",
                    },
                    priority=45,
                )
    except Exception:
        pass

    try:
        cwt_rows = conn.execute(
            "SELECT word_de, context_meaning_ar, other_meanings_ar FROM context_word_translations"
        ).fetchall()
        for r in cwt_rows:
            q = (r["word_de"] or "").strip()
            ar = (r["context_meaning_ar"] or "").strip()
            if _is_valid_arabic_meaning(ar, q):
                _register_entry(
                    q,
                    {
                        "arabic": ar,
                        "extra_meanings_ar": _normalize_extra_meanings(r["other_meanings_ar"] or "", ar),
                        "source": "context_word_translations",
                    },
                    priority=40,
                )
    except Exception:
        pass

    # 4. External `german_coach.db` read-only (`clips` + `word_meanings_cache`)
    resolved_coach = _resolve_coach_db_path() if coach_db_path is None else coach_db_path
    if resolved_coach and os.path.exists(resolved_coach):
        coach_conn: Optional[sqlite3.Connection] = None
        try:
            coach_conn = sqlite3.connect(f"file:{resolved_coach}?mode=ro", uri=True, timeout=5.0)
            coach_conn.row_factory = sqlite3.Row

            clip_rows = coach_conn.execute(
                """
                SELECT text, lemma, arabic_meaning, rich_card_json, usage_meta_json,
                       preposition_meta_json, synonym_meta_json, examples_json, synonyms_json,
                       perfekt, praeteritum
                FROM clips
                WHERE arabic_meaning IS NOT NULL AND TRIM(arabic_meaning) != ''
                ORDER BY updated_at DESC, id DESC
                """
            ).fetchall()
            for r in clip_rows:
                txt = (r["text"] or "").strip()
                lemma = (r["lemma"] or "").strip()
                ar = (r["arabic_meaning"] or "").strip()
                if not _is_valid_arabic_meaning(ar, txt or lemma):
                    continue
                rich_obj = _safe_json_loads(r["rich_card_json"], {})
                if not isinstance(rich_obj, dict):
                    rich_obj = {}
                um = _safe_json_loads(r["usage_meta_json"], None) or rich_obj.get("usage_meta")
                pm = _safe_json_loads(r["preposition_meta_json"], None) or rich_obj.get("preposition_meta")
                sm = _safe_json_loads(r["synonym_meta_json"], None) or rich_obj.get("synonym_meta")
                syn_list = _safe_json_loads(r["synonyms_json"], [])
                extra_ar = _normalize_extra_meanings(rich_obj.get("extra_meanings_ar"), ar)

                # Merge examples from clips (`examples_json` + `rich_card_json.extra_examples`)
                ex_combined: List[Dict[str, str]] = []
                for src_ex in (
                    _safe_json_loads(r["examples_json"], []),
                    rich_obj.get("examples") or [],
                    rich_obj.get("extra_examples") or [],
                ):
                    ex_combined.extend(_normalize_examples_list(src_ex))

                payload = {
                    "arabic": ar,
                    "extra_meanings_ar": extra_ar,
                    "usage_meta": um,
                    "preposition_meta": pm,
                    "synonym_meta": sm,
                    "synonym_list": syn_list if isinstance(syn_list, list) else [],
                    "perfekt": r["perfekt"] or rich_obj.get("perfekt") or "",
                    "praeteritum": r["praeteritum"] or rich_obj.get("praeteritum") or "",
                    "examples": _normalize_examples_list(ex_combined),
                    "rich_card": rich_obj or None,
                    "source": "german_coach_clips",
                }
                prio = 95 if rich_obj else 75
                for term in (txt, lemma):
                    if term:
                        _register_entry(term, payload, priority=prio)

            wmc_rows = coach_conn.execute(
                "SELECT key_lower, text, arabic_meaning, examples_json, synonyms_json, rich_card_json FROM word_meanings_cache"
            ).fetchall()
            for r in wmc_rows:
                txt = (r["text"] or r["key_lower"] or "").strip()
                ar = (r["arabic_meaning"] or "").strip()
                if not _is_valid_arabic_meaning(ar, txt):
                    continue
                rich_obj = _safe_json_loads(r["rich_card_json"], {})
                if not isinstance(rich_obj, dict):
                    rich_obj = {}
                _register_entry(
                    txt,
                    {
                        "arabic": ar,
                        "extra_meanings_ar": _normalize_extra_meanings(rich_obj.get("extra_meanings_ar"), ar),
                        "usage_meta": rich_obj.get("usage_meta"),
                        "preposition_meta": rich_obj.get("preposition_meta"),
                        "synonym_meta": rich_obj.get("synonym_meta"),
                        "synonym_list": _safe_json_loads(r["synonyms_json"], []),
                        "examples": _normalize_examples_list(
                            _safe_json_loads(r["examples_json"], []) + (rich_obj.get("extra_examples") or [])
                        ),
                        "rich_card": rich_obj or None,
                        "source": "word_meanings_cache",
                    },
                    priority=65,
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

        if hit and _is_valid_arabic_meaning(hit.get("arabic", ""), word):
            matched_count += 1
            entry["arabic"] = hit["arabic"]
            if hit.get("extra_meanings_ar"):
                entry["extra_meanings_ar"] = hit["extra_meanings_ar"]
            if hit.get("synonym"):
                entry["synonym"] = hit["synonym"]
            if hit.get("synonym_list"):
                entry["synonym_list"] = hit["synonym_list"]
            elif hit.get("synonym_meta") and isinstance(hit["synonym_meta"], list):
                entry["synonym_list"] = [
                    (sm.get("word") or sm.get("synonym"))
                    for sm in hit["synonym_meta"]
                    if isinstance(sm, dict) and (sm.get("word") or sm.get("synonym"))
                ]
            if hit.get("perfekt") and not entry.get("perfekt"):
                entry["perfekt"] = hit["perfekt"]
            if hit.get("praeteritum") and not entry.get("praeteritum"):
                entry["praeteritum"] = hit["praeteritum"]
            if hit.get("usage_meta"):
                norm_u = normalize_usage_meta(hit["usage_meta"], word=word, arabic=hit["arabic"])
                if norm_u:
                    entry["usage_meta"] = norm_u
            if hit.get("preposition_meta"):
                norm_p = normalize_preposition_meta(hit["preposition_meta"], word=word, arabic=hit["arabic"])
                if norm_p:
                    entry["preposition_meta"] = norm_p
            if hit.get("synonym_meta") and isinstance(hit["synonym_meta"], list):
                norm_s = normalize_synonym_meta_list(
                    hit["synonym_meta"],
                    entry.get("synonym_list") or [],
                    headword=word,
                )
                if norm_s:
                    entry["synonym_meta"] = norm_s
            if hit.get("examples"):
                entry["examples"] = hit["examples"]
            if hit.get("rich_card"):
                entry["rich_card"] = hit["rich_card"]
            continue

        # Fallback 1: German idioms table
        idiom_ar = None
        for cand in (spoken, word, re.sub(r",.*$", "", word).strip()):
            res_idiom = lookup_german_idiom(cand)
            if res_idiom and _is_valid_arabic_meaning(res_idiom, word):
                idiom_ar = res_idiom
                break
        if idiom_ar:
            matched_count += 1
            entry["arabic"] = idiom_ar
            continue

        # Fallback 2: Offline compact DE-AR dictionary
        dict_ar = None
        for k in keys:
            if k in OFFLINE_GERMAN_ARABIC_DICT:
                dict_entry = OFFLINE_GERMAN_ARABIC_DICT[k]
                cand_ar = dict_entry.get("ar", "") if isinstance(dict_entry, dict) else str(dict_entry or "")
                if _is_valid_arabic_meaning(cand_ar, word):
                    dict_ar = cand_ar
                    if isinstance(dict_entry, dict):
                        if not entry.get("perfekt") and dict_entry.get("perf"):
                            entry["perfekt"] = dict_entry["perf"]
                        if not entry.get("praeteritum") and dict_entry.get("praet"):
                            entry["praeteritum"] = dict_entry["praet"]
                    break
        if not dict_ar and rb_arabic and _is_valid_arabic_meaning(rb_arabic, word):
            dict_ar = rb_arabic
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
            upd["arabic"],
            upd["synonym"],
            json.dumps(upd["synonym_list"], ensure_ascii=False),
            json.dumps(upd["synonym_meta"], ensure_ascii=False) if upd["synonym_meta"] else "",
            1 if upd["is_verb"] else 0,
            upd["perfekt"],
            upd["praeteritum"],
            upd["grammatical_case"],
            json.dumps(upd["usage_meta"], ensure_ascii=False) if upd["usage_meta"] else "",
            json.dumps(upd["preposition_meta"], ensure_ascii=False) if upd["preposition_meta"] else "",
            json.dumps(upd["extra_meanings_ar"], ensure_ascii=False),
            upd["grammar_note"],
            json.dumps(upd["rich_card"], ensure_ascii=False),
            wid,
        ),
    )
    if upd.get("examples"):
        conn.execute("DELETE FROM word_examples WHERE word_id = ?", (wid,))
        for idx, ex in enumerate(upd["examples"]):
            conn.execute(
                "INSERT INTO word_examples (word_id, tag, de_sentence, ar_sentence, order_index) VALUES (?, ?, ?, ?, ?)",
                (wid, ex.get("tag", "B2"), ex.get("de", ""), ex.get("ar", ""), idx),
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
