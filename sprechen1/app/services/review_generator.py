"""Fast Groq-first (Gemini-fallback) generator & permanent SQLite cache for:
1. Smart 10-word review dialogues (`group_review_dialogues`)
2. Quality-gated per-card & 5-card batch review sentences (`word_review_sentences`)
   sourcing recycled target words from Starred (`★ مميز`) + Clipboard (`clips` in german_coach.db)
   using a Least-Used + Neighbor Cooldown candidate window and strict anti-copy-paste guardrails.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
from dotenv import dotenv_values
from google import genai
from google.genai import types

from app import config as app_config
from app.db import (
    get_all_clipboard_item_sentences,
    get_db,
    save_clipboard_item_sentence,
)
from app.services.example_generator import CANDIDATE_MODELS, _clean_json_output
from app.services.gemini_keys import (
    GeminiRateLimitError,
    generate_with_key_rotation,
    is_rate_limit_error,
    live_request_guard,
    parse_configured_keys,
)

logger = logging.getLogger("review_generator")

GEMINI_RATE_LIMIT_SHORT_AR = "تم الوصول للحد المؤقت لـ Gemini، جرّب بعد دقيقة"

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
MAX_REVIEW_BATCH_SIZE = 5
COOLDOWN_NEIGHBOR_WINDOW = 6
CANDIDATE_WINDOW_SIZE = 10

# Verified strong large models active on account (no weak 8b/deprecated fallbacks for German authoring)
_DEFAULT_GROQ_MODELS = ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"]
_env_groq_model = os.getenv("GROQ_REVIEW_MODEL", "").strip()
GROQ_CANDIDATE_MODELS = [
    m for m in dict.fromkeys(([_env_groq_model] if _env_groq_model else []) + _DEFAULT_GROQ_MODELS)
    if m and "8b" not in m.lower()
]

_STOPWORDS_DE = frozenset({
    "ich", "du", "er", "sie", "es", "wir", "ihr", "man", "mich", "mir", "dich", "dir",
    "sich", "uns", "euch", "der", "die", "das", "den", "dem", "des", "ein", "eine",
    "einen", "einem", "einer", "eines", "kein", "keine", "und", "oder", "aber", "denn",
    "weil", "dass", "wenn", "ob", "als", "wie", "zu", "in", "im", "an", "am", "auf",
    "aus", "bei", "mit", "nach", "von", "vom", "vor", "für", "über", "unter", "durch",
    "um", "ist", "sind", "war", "waren", "bin", "bist", "hat", "haben", "hatte", "wird",
    "werden", "kann", "können", "muss", "müssen", "soll", "will", "hier", "da", "dort",
    "nicht", "auch", "noch", "schon", "mal", "sehr", "nur", "jetzt", "heute", "nun",
    "endlich",
})


def _resolve_groq_api_key() -> str:
    key = (getattr(app_config, "GROQ_API_KEY", "") or os.getenv("GROQ_API_KEY", "")).strip()
    if key:
        return key
    sibling_env = Path(app_config.BASE_DIR).parent / "german_coach" / ".env"
    if sibling_env.is_file():
        try:
            vals = dotenv_values(sibling_env)
            return str(vals.get("GROQ_API_KEY") or "").strip()
        except Exception:
            return ""
    return ""


def _resolve_coach_db_path() -> Path:
    override = os.getenv("COACH_DB_PATH", "").strip()
    if override:
        return Path(override)
    return Path(app_config.BASE_DIR).parent / "german_coach" / "data" / "german_coach.db"


def _german_sort_key(text: str) -> Tuple[str, str]:
    t = (text or "").lower().strip()
    for art in ("der ", "die ", "das "):
        if t.startswith(art):
            t = t[len(art):].strip()
            break
    if t.startswith("sich "):
        t = t[5:].strip() + " sich"
    elif ", sich" in t:
        t = t.replace(", sich", "").strip() + " sich"
    t = t.lstrip("#")
    t_clean = re.sub(r"[/()\-\–,\.]", "", t).strip()
    norm = (
        t_clean.replace("ä", "a")
        .replace("ö", "o")
        .replace("ü", "u")
        .replace("ß", "ss")
    )
    return (norm, t_clean)


def _strip_think_and_fences(raw_text: str) -> str:
    no_think = re.sub(r"<think>.*?</think>", "", str(raw_text or ""), flags=re.S | re.I).strip()
    return _clean_json_output(no_think)


def _call_groq_json(prompt: str, system_prompt: str) -> Optional[Dict[str, Any]]:
    api_key = _resolve_groq_api_key()
    if not api_key:
        return None
    for model in GROQ_CANDIDATE_MODELS:
        try:
            with httpx.Client(timeout=15.0) as client:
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
                        "temperature": 0.4,
                        "response_format": {"type": "json_object"},
                    },
                )
            if resp.status_code != 200:
                logger.warning("Groq model %s returned HTTP %s", model, resp.status_code)
                continue
            data = resp.json()
            raw_text = (
                data.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
            )
            cleaned = _strip_think_and_fences(raw_text)
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict):
                return parsed
        except Exception as exc:
            logger.warning("Groq model %s failed: %s", model, exc)
            continue
    return None


def _is_transient_quota_or_overload(err: Optional[Exception]) -> bool:
    if err is None:
        return False
    if isinstance(err, GeminiRateLimitError) or is_rate_limit_error(err):
        return True
    s = str(err).upper()
    return "503" in s or "UNAVAILABLE" in s or "OVERLOADED" in s


def _call_gemini_json(prompt: str, system_prompt: str) -> Optional[Dict[str, Any]]:
    gemini_key = getattr(app_config, "GEMINI_API_KEY", "") or os.getenv("GEMINI_API_KEY", "")
    if not parse_configured_keys(gemini_key):
        return None

    full_prompt = f"{system_prompt}\n\n{prompt}"
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        temperature=0.35,
    )
    with live_request_guard():
        raw_text, err = generate_with_key_rotation(
            gemini_key,
            CANDIDATE_MODELS[:2],
            lambda k: genai.Client(api_key=k, http_options=types.HttpOptions(timeout=18000)),
            contents=full_prompt,
            config=config,
            logger_obj=logger,
            raise_on_rate_limit=False,
        )
    if not raw_text:
        if _is_transient_quota_or_overload(err):
            raise GeminiRateLimitError(GEMINI_RATE_LIMIT_SHORT_AR)
        return None
    parsed = json.loads(_strip_think_and_fences(raw_text))
    return parsed if isinstance(parsed, dict) else None


def _call_llm_json_gemini_first(prompt: str, system_prompt: str) -> Tuple[Dict[str, Any], str]:
    gemini_res = _call_gemini_json(prompt, system_prompt)
    if gemini_res is not None:
        return gemini_res, "gemini"

    groq_res = _call_groq_json(prompt, system_prompt)
    if groq_res is not None:
        return groq_res, "groq"

    raise RuntimeError("تعذر توليد جمل المراجعة عبر Gemini حالياً. حاول مرة أخرى بعد قليل.")


def _call_llm_json_groq_first(prompt: str, system_prompt: str) -> Tuple[Dict[str, Any], str]:
    groq_res = _call_groq_json(prompt, system_prompt)
    if groq_res is not None:
        return groq_res, "groq"

    gemini_res = _call_gemini_json(prompt, system_prompt)
    if gemini_res is not None:
        return gemini_res, "gemini"

    raise RuntimeError("تعذر توليد المحتوى عبر Groq أو Gemini حالياً. حاول مرة أخرى بعد قليل.")


def _call_llm_json_gemini_first_with_groq_fallback(
    prompt: str,
    system_prompt: str,
) -> Tuple[Dict[str, Any], str]:
    rate_err: Optional[GeminiRateLimitError] = None
    try:
        gemini_res = _call_gemini_json(prompt, system_prompt)
        if gemini_res is not None:
            return gemini_res, "gemini"
    except GeminiRateLimitError as rle:
        rate_err = rle
        logger.warning("Gemini rate-limited during clip sentence generation; falling back to Groq: %s", rle)
    except Exception as exc:
        logger.warning("Gemini failed during clip sentence generation; falling back to Groq: %s", exc)

    groq_res = _call_groq_json(prompt, system_prompt)
    if groq_res is not None:
        return groq_res, "groq"

    if rate_err is not None:
        raise rate_err
    raise RuntimeError("تعذر توليد جملة الحافظة عبر Gemini أو Groq حالياً. حاول مرة أخرى بعد قليل.")


def _fetch_doc_words_with_progress(doc_id: int) -> List[Dict[str, Any]]:
    with get_db() as conn:
        rows = conn.execute(
            """
            SELECT w.id, w.document_id, w.page_number, w.word, w.arabic, w.is_special,
                   w.usage_meta_json,
                   COALESCE(p.is_learned, 0) AS is_learned,
                   COALESCE(p.is_review, 0) AS is_review,
                   (
                       SELECT e.de_sentence
                       FROM word_examples e
                       WHERE e.word_id = w.id
                       ORDER BY e.id ASC
                       LIMIT 1
                   ) AS first_example_de,
                   (
                       SELECT e.ar_sentence
                       FROM word_examples e
                       WHERE e.word_id = w.id
                       ORDER BY e.id ASC
                       LIMIT 1
                   ) AS first_example_ar
            FROM vocabulary_words w
            LEFT JOIN user_progress p ON w.id = p.word_id
            WHERE w.document_id = ?
            ORDER BY w.page_number ASC, w.id ASC
            """,
            (doc_id,),
        ).fetchall()
    result: List[Dict[str, Any]] = []
    for r in rows:
        d = dict(r)
        quick_ex = ""
        quick_ar = ""
        try:
            meta = json.loads(d.get("usage_meta_json") or "{}")
            if isinstance(meta, dict):
                quick_ex = str(meta.get("quick_example") or "").strip()
                quick_ar = str(meta.get("quick_example_ar") or "").strip()
                if not quick_ex:
                    quick_ex = str(meta.get("street_example") or "").strip()
                    quick_ar = str(meta.get("street_example_ar") or "").strip()
        except Exception:
            quick_ex = ""
            quick_ar = ""
        if not quick_ex:
            quick_ex = str(d.get("first_example_de") or "").strip()
            quick_ar = str(d.get("first_example_ar") or "").strip()
        elif not quick_ar:
            quick_ar = str(d.get("first_example_ar") or "").strip()
        d["existing_example"] = quick_ex
        d["existing_example_ar"] = quick_ar
        result.append(d)
    return result


def _order_doc_rows(all_rows: List[Dict[str, Any]], sort: str = "alpha") -> List[Dict[str, Any]]:
    if sort == "alpha_desc":
        return sorted(all_rows, key=lambda r: _german_sort_key(r["word"]), reverse=True)
    if sort == "original":
        return list(all_rows)
    return sorted(all_rows, key=lambda r: _german_sort_key(r["word"]))


def _normalize_dedup_key(text: str) -> str:
    clean = re.sub(r"^[•\-\*→➜📌\s]+", "", str(text or "")).strip().lower()
    clean = re.sub(r"\s+", " ", clean)
    return clean


def _clean_clipboard_phrase(raw_text: str) -> str:
    txt = str(raw_text or "")
    # Strip trailing/inline UI icons or separators copied accidentally (e.g. "mittels 🔊 —")
    txt = re.sub(r"[🔊📌⭐🔁⚡▶◀⏹✕—–]+", " ", txt)
    txt = re.sub(r"^[•\-\*→➜📌\d\.\)\s]+", "", txt).strip()
    txt = re.sub(r"\s+", " ", txt)
    if not txt or len(txt) < 2:
        return ""
    if not re.search(r"[A-Za-zÄÖÜäöüß]{2,}", txt):
        return ""
    # Skip multi-sentence paragraphs or long sentences
    if len(re.findall(r"[.!?](?:\s|$)", txt)) > 1:
        return ""
    words = [w for w in txt.split(" ") if w]
    if not (1 <= len(words) <= 5):
        return ""
    return txt.rstrip(".!?;:,")


def _fetch_clipboard_phrases_readonly(coach_db_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    db_path = coach_db_path or _resolve_coach_db_path()
    if not db_path.is_file():
        return []
    conn = None
    try:
        conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True, timeout=2.0)
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT id, text, arabic_meaning FROM clips ORDER BY id ASC"
        ).fetchall()
    except Exception as exc:
        logger.warning("Could not read clipboard clips from %s: %s", db_path, exc)
        return []
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    items: List[Dict[str, Any]] = []
    for r in rows:
        phrase = _clean_clipboard_phrase(r["text"])
        if not phrase:
            continue
        items.append(
            {
                "word_id": None,
                "clip_id": int(r["id"]),
                "headword": phrase,
                "arabic": str(r["arabic_meaning"] or "").strip(),
                "source": "clipboard",
            }
        )
    return items


def build_recycled_target_pool(
    ordered_rows: List[Dict[str, Any]],
    coach_db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Builds the deterministic Clipboard-First target pool:
    1. Part 1 (`clipboard`): practical 1-5 word phrases from german_coach.db `clips` (read-only URI).
    2. Part 2 (`starred`): `is_special = 1` words in current document ordered by card position,
       deduplicated against Part 1.
    3. Fallback ONLY if both empty: unmastered (`not is_learned`) words in document order.
    """
    pool: List[Dict[str, Any]] = []
    seen_keys: set[str] = set()
    starred_count = 0
    clipboard_count = 0

    for clip in _fetch_clipboard_phrases_readonly(coach_db_path=coach_db_path):
        key = _normalize_dedup_key(clip["headword"])
        if not key or key in seen_keys:
            continue
        seen_keys.add(key)
        clipboard_count += 1
        pool.append(clip)

    for row in ordered_rows:
        if not row.get("is_special"):
            continue
        key = _normalize_dedup_key(row["word"])
        if not key or key in seen_keys:
            continue
        seen_keys.add(key)
        starred_count += 1
        pool.append(
            {
                "word_id": int(row["id"]),
                "clip_id": None,
                "headword": str(row["word"]).strip(),
                "arabic": str(row.get("arabic") or "").strip(),
                "source": "starred",
            }
        )

    if not pool:
        for row in ordered_rows:
            if row.get("is_learned"):
                continue
            key = _normalize_dedup_key(row["word"])
            if not key or key in seen_keys:
                continue
            seen_keys.add(key)
            pool.append(
                {
                    "word_id": int(row["id"]),
                    "clip_id": None,
                    "headword": str(row["word"]).strip(),
                    "arabic": str(row.get("arabic") or "").strip(),
                    "source": "unmastered",
                }
            )

    return {
        "pool": pool,
        "starred_count": starred_count,
        "clipboard_count": clipboard_count,
    }


def assign_round_robin_targets(
    pool: List[Dict[str, Any]],
    card_index: int,
    target_headword: str,
) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Deterministically picks primary + 1 immediate fallback target for `card_index`."""
    n = len(pool)
    if n == 0:
        return None, None
    target_key = _normalize_dedup_key(target_headword)

    primary = None
    primary_pos = -1
    for offset in range(n):
        pos = (card_index + offset) % n
        cand = pool[pos]
        if _normalize_dedup_key(cand["headword"]) != target_key:
            primary = cand
            primary_pos = pos
            break

    fallback = None
    if primary is not None and n > 1:
        for offset in range(1, n):
            pos = (primary_pos + offset) % n
            cand = pool[pos]
            ck = _normalize_dedup_key(cand["headword"])
            if ck != target_key and ck != _normalize_dedup_key(primary["headword"]):
                fallback = cand
                break

    return primary, fallback


def _pick_recycled_difficult_words(
    all_rows: List[Dict[str, Any]],
    exclude_ids: set[int],
    limit: int,
    prefer_before_ids: Optional[set[int]] = None,
) -> List[Dict[str, Any]]:
    """Selects unlearned words, prioritizing is_special first, then is_review."""
    candidates: List[Tuple[int, int, Dict[str, Any]]] = []
    for idx, row in enumerate(all_rows):
        wid = int(row["id"])
        if wid in exclude_ids or bool(row.get("is_learned")):
            continue
        if prefer_before_ids is not None and wid not in prefer_before_ids:
            continue
        priority = 0 if row.get("is_special") else (1 if row.get("is_review") else 2)
        candidates.append((priority, idx, row))
    candidates.sort(key=lambda item: (item[0], item[1]))
    return [item[2] for item in candidates[:limit]]


def _serialize_group_row(row: Any, cached: bool = True) -> Dict[str, Any]:
    dialogue = json.loads(row["dialogue_json"] or "{}")
    return {
        "id": row["id"],
        "doc_id": row["doc_id"],
        "group_index": row["group_index"],
        "start_pos": row["start_pos"],
        "end_pos": row["end_pos"],
        "word_ids": json.loads(row["word_ids_json"] or "[]"),
        "recycled_word_ids": json.loads(row["recycled_word_ids_json"] or "[]"),
        "title_ar": dialogue.get("title_ar", ""),
        "lines": dialogue.get("lines", []),
        "used_words": dialogue.get("used_words", []),
        "provider": row["provider"] or "",
        "created_at": row["created_at"],
        "cached": cached,
    }


def get_cached_group_reviews(doc_id: int) -> List[Dict[str, Any]]:
    with get_db() as conn:
        rows = conn.execute(
            """
            SELECT * FROM group_review_dialogues
            WHERE doc_id = ?
            ORDER BY group_index ASC
            """,
            (doc_id,),
        ).fetchall()
    return [_serialize_group_row(r, cached=True) for r in rows]


def get_or_create_group_review(
    doc_id: int,
    group_index: int,
    force_refresh: bool = False,
    word_ids: Optional[List[int]] = None,
    sort: str = "alpha",
) -> Dict[str, Any]:
    if group_index < 0:
        raise ValueError("group_index must be >= 0")

    if not force_refresh:
        with get_db() as conn:
            cached_row = conn.execute(
                "SELECT * FROM group_review_dialogues WHERE doc_id = ? AND group_index = ?",
                (doc_id, group_index),
            ).fetchone()
        if cached_row:
            return _serialize_group_row(cached_row, cached=True)

    all_rows = _fetch_doc_words_with_progress(doc_id)
    if not all_rows:
        raise ValueError("Document has no words.")

    ordered = _order_doc_rows(all_rows, sort=sort)
    by_id = {int(r["id"]): r for r in ordered}
    pos_by_id = {int(r["id"]): idx for idx, r in enumerate(ordered)}

    if word_ids:
        current_slice = [by_id[int(wid)] for wid in word_ids if int(wid) in by_id][:10]
    else:
        start_idx = group_index * 10
        current_slice = ordered[start_idx : start_idx + 10]

    if not current_slice:
        raise ValueError("No words found for requested group_index.")

    current_ids = [int(r["id"]) for r in current_slice]
    current_id_set = set(current_ids)
    min_pos = min(pos_by_id[wid] for wid in current_ids)
    start_pos = group_index * 10 + 1
    end_pos = start_pos + len(current_slice) - 1

    earlier_ids = {int(r["id"]) for idx, r in enumerate(ordered) if idx < min_pos}
    recycled = _pick_recycled_difficult_words(
        ordered,
        exclude_ids=current_id_set,
        limit=4,
        prefer_before_ids=earlier_ids if earlier_ids else None,
    )
    if len(recycled) < 3:
        extra = _pick_recycled_difficult_words(
            ordered,
            exclude_ids=current_id_set | {int(r["id"]) for r in recycled},
            limit=4 - len(recycled),
            prefer_before_ids=None,
        )
        recycled.extend(extra)

    recycled_ids = [int(r["id"]) for r in recycled]
    current_payload = [
        {"word_id": int(r["id"]), "headword": r["word"], "arabic": r["arabic"], "kind": "current"}
        for r in current_slice
    ]
    recycled_payload = [
        {"word_id": int(r["id"]), "headword": r["word"], "arabic": r["arabic"], "kind": "recycled"}
        for r in recycled
    ]

    system_prompt = (
        "Du bist ein erfahrener Deutschlehrer (B2). Erstelle einen kurzen, natürlichen, "
        "alltagsnahen deutschen Dialog (5 bis 6 kurze Sätze) mit klarem Arabisch. "
        "Antworte AUSSCHLIESSLICH als valides JSON-Objekt."
    )
    user_prompt = (
        f"Schreibe einen kurzen natürlichen Alltagsdialog (5-6 kurze Zeilen, Sprecher z.B. 'Sara' und 'Omar') auf B2-Niveau.\n"
        f"Integriere so viele dieser aktuellen 10 Lernwörter wie möglich natürlich:\n"
        f"{json.dumps(current_payload, ensure_ascii=False)}\n\n"
        f"Baue außerdem möglichst 2-4 dieser früheren schwierigen Wörter zur Wiederholung ein:\n"
        f"{json.dumps(recycled_payload, ensure_ascii=False)}\n\n"
        f"Regeln:\n"
        f"- Keine künstlichen oder steifen Sätze.\n"
        f"- Für jedes tatsächlich verwendete Wort aus den Listen gib in 'used_words' die exakte Wortform im Dialogtext ('forms_in_text') an.\n"
        f"- Gib NUR dieses JSON zurück:\n"
        f'{{"title_ar": "عنوان قصير بالعربي للحوار", '
        f'"lines": [{{"speaker": "Sara", "de": "...", "ar": "..."}}], '
        f'"used_words": [{{"word_id": 123, "headword": "...", "forms_in_text": ["..."], "kind": "current"}}]}}'
    )

    parsed, provider = _call_llm_json_groq_first(user_prompt, system_prompt)
    lines_raw = parsed.get("lines") if isinstance(parsed.get("lines"), list) else []
    clean_lines = [
        {
            "speaker": str(ln.get("speaker") or f"S{idx + 1}").strip()[:24],
            "de": str(ln.get("de") or "").strip(),
            "ar": str(ln.get("ar") or "").strip(),
        }
        for idx, ln in enumerate(lines_raw)
        if isinstance(ln, dict) and str(ln.get("de") or "").strip()
    ][:8]
    if not clean_lines:
        raise RuntimeError("Generated dialogue contained no valid German lines.")

    valid_lookup = {int(r["id"]): r for r in (current_slice + recycled)}
    used_raw = parsed.get("used_words") if isinstance(parsed.get("used_words"), list) else []
    clean_used: List[Dict[str, Any]] = []
    seen_used = set()
    for uw in used_raw:
        if not isinstance(uw, dict):
            continue
        try:
            wid = int(uw.get("word_id"))
        except Exception:
            continue
        if wid not in valid_lookup or wid in seen_used:
            continue
        seen_used.add(wid)
        forms = [
            str(f).strip()
            for f in (uw.get("forms_in_text") or [])
            if isinstance(f, str) and str(f).strip()
        ]
        if not forms:
            forms = [valid_lookup[wid]["word"]]
        clean_used.append(
            {
                "word_id": wid,
                "headword": valid_lookup[wid]["word"],
                "forms_in_text": forms,
                "kind": "recycled" if wid in set(recycled_ids) else "current",
            }
        )

    if not clean_used:
        for r in current_slice:
            clean_used.append(
                {
                    "word_id": int(r["id"]),
                    "headword": r["word"],
                    "forms_in_text": [r["word"]],
                    "kind": "current",
                }
            )
        for r in recycled:
            clean_used.append(
                {
                    "word_id": int(r["id"]),
                    "headword": r["word"],
                    "forms_in_text": [r["word"]],
                    "kind": "recycled",
                }
            )

    dialogue_obj = {
        "title_ar": str(parsed.get("title_ar") or f"حوار مراجعة ذكية ({start_pos}–{end_pos})").strip(),
        "lines": clean_lines,
        "used_words": clean_used,
    }

    with get_db() as conn:
        conn.execute(
            """
            INSERT INTO group_review_dialogues (
                doc_id, group_index, start_pos, end_pos,
                word_ids_json, recycled_word_ids_json, dialogue_json, provider
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(doc_id, group_index) DO UPDATE SET
                start_pos = excluded.start_pos,
                end_pos = excluded.end_pos,
                word_ids_json = excluded.word_ids_json,
                recycled_word_ids_json = excluded.recycled_word_ids_json,
                dialogue_json = excluded.dialogue_json,
                provider = excluded.provider,
                created_at = CURRENT_TIMESTAMP
            """,
            (
                doc_id,
                group_index,
                start_pos,
                end_pos,
                json.dumps(current_ids),
                json.dumps(recycled_ids),
                json.dumps(dialogue_obj, ensure_ascii=False),
                provider,
            ),
        )
        saved = conn.execute(
            "SELECT * FROM group_review_dialogues WHERE doc_id = ? AND group_index = ?",
            (doc_id, group_index),
        ).fetchone()

    return _serialize_group_row(saved, cached=False)


def _serialize_word_review_row(row: Any, cached: bool = True, elapsed_ms: int = 0) -> Dict[str, Any]:
    return {
        "word_id": row["word_id"],
        "doc_id": row["doc_id"],
        "sentence_de": row["sentence_de"],
        "sentence_ar": row["sentence_ar"],
        "recycled_words": json.loads(row["recycled_words_json"] or "[]"),
        "provider": row["provider"] or "",
        "created_at": row["created_at"],
        "cached": cached,
        "elapsed_ms": elapsed_ms,
    }


def get_cached_word_review_sentences(doc_id: int) -> Dict[int, Dict[str, Any]]:
    with get_db() as conn:
        rows = conn.execute(
            "SELECT * FROM word_review_sentences WHERE doc_id = ?",
            (doc_id,),
        ).fetchall()
    return {int(r["word_id"]): _serialize_word_review_row(r, cached=True) for r in rows}


def get_review_sentence_stats(
    doc_id: int,
    sort: str = "alpha",
    coach_db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    all_rows = _fetch_doc_words_with_progress(doc_id)
    ordered = _order_doc_rows(all_rows, sort=sort)
    pool_info = build_recycled_target_pool(ordered, coach_db_path=coach_db_path)
    with get_db() as conn:
        cached_count = conn.execute(
            "SELECT COUNT(*) FROM word_review_sentences WHERE doc_id = ?",
            (doc_id,),
        ).fetchone()[0]
    return {
        "doc_id": doc_id,
        "total_words": len(ordered),
        "cached_count": int(cached_count),
        "starred_pool_count": pool_info["starred_count"],
        "clipboard_pool_count": pool_info["clipboard_count"],
        "pool_total_count": len(pool_info["pool"]),
    }


def _tokenize_alpha(text: str) -> List[str]:
    return re.findall(r"[a-zäöüß]+", str(text or "").lower())


def _content_tokens(text: str) -> set[str]:
    return {t for t in _tokenize_alpha(text) if len(t) >= 3 and t not in _STOPWORDS_DE}


def has_high_example_overlap(sentence_de: str, existing_example: str) -> bool:
    """Detects lazy copy-pasting or clause-gluing onto an existing example sentence."""
    cand_raw = _tokenize_alpha(sentence_de)
    ex_raw = _tokenize_alpha(existing_example)
    if not cand_raw or not ex_raw:
        return False

    # 1. Shared opening prefix of 5+ raw tokens, or 2+ opening tokens when sentence keeps same subject+modal structure
    if len(cand_raw) >= 5 and len(ex_raw) >= 5 and cand_raw[:5] == ex_raw[:5]:
        return True
    if len(cand_raw) >= 3 and len(ex_raw) >= 3 and cand_raw[:2] == ex_raw[:2]:
        # Same starter ("Wir können ...", "Das Projekt ...") with shared target verb/noun indicates template copy
        if len(set(cand_raw) & set(ex_raw)) >= 3:
            return True

    # 2. High content-word overlap (>= 65% of the shorter sentence's content words)
    cand_c = _content_tokens(sentence_de)
    ex_c = _content_tokens(existing_example)
    if cand_c and ex_c:
        shared_c = cand_c & ex_c
        ratio_c = len(shared_c) / float(min(len(cand_c), len(ex_c)))
        if len(shared_c) >= 2 and ratio_c >= 0.65:
            return True

    # 3. High overall token containment (>= 65% when >= 4 tokens match)
    cand_set = set(cand_raw)
    ex_set = set(ex_raw)
    shared_raw = cand_set & ex_set
    ratio_raw = len(shared_raw) / float(min(len(cand_set), len(ex_set)))
    if len(shared_raw) >= 4 and ratio_raw >= 0.65:
        return True

    return False


def _sentence_contains_target_headword(sentence_de: str, target_word: str) -> bool:
    """Verifies that the generated sentence actually uses the card's target word (never forgets it)."""
    s_low = str(sentence_de or "").lower()
    if not s_low:
        return False
    tw = str(target_word or "").lower().strip()
    tw = re.sub(r"\([^)]*\)", " ", tw)
    # Handle slash variants like "ab/kürzen" or "erfahren / erleben"
    first_alt = tw.split(",")[0].strip()
    if " / " in first_alt:
        first_alt = first_alt.split(" / ")[0].strip()
    # Strip article/reflexive helper tokens
    tokens = [
        tok for tok in re.findall(r"[a-zäöüß/]+", first_alt)
        if tok not in {"der", "die", "das", "ein", "eine", "sich", "etwas", "jemandem", "jemanden", "jdm", "jdn"}
    ]
    if not tokens:
        return True
    for tok in tokens:
        if "/" in tok:
            # Separable verb like "ab/kürzen" -> accept whole ("abkürz") OR root after "/" ("kürz") + prefix
            parts = [p for p in tok.split("/") if p]
            joined = "".join(parts)
            stem = parts[-1][: min(5, max(4, len(parts[-1]) - 1))] if parts else ""
            pref = parts[0] if len(parts) > 1 else ""
            if joined[: min(6, len(joined))] in s_low or (stem and pref and stem in s_low and re.search(rf"\b{re.escape(pref)}\b", s_low)):
                continue
            return False
        root = tok[: min(6, max(4, len(tok) - 2))] if len(tok) >= 5 else tok
        if tok in s_low or root in s_low:
            continue
        # Handle separable-verb inflections (e.g. abzuarbeiten, abgearbeitet, arbeitete ... ab)
        sep_matched = False
        for pfx in ("zurück", "zusammen", "vorbei", "auf", "aus", "bei", "ein", "mit", "nach", "vor", "ab", "an", "um", "zu"):
            if tok.startswith(pfx) and len(tok) - len(pfx) >= 4:
                base_stem = tok[len(pfx):][:4]
                if base_stem in s_low and pfx in s_low:
                    sep_matched = True
                    break
        if sep_matched:
            continue
        return False
    return True


def _sentence_contains_candidate(sentence_de: str, cand: Dict[str, Any], form: str) -> bool:
    s_low = str(sentence_de or "").lower()
    if not s_low:
        return False
    s_norm = s_low.replace("/", "")
    f_raw = str(form or "").lower().strip()
    if len(f_raw) >= 2 and f_raw != "infinitiv" and (f_raw in s_low or f_raw.replace("/", "") in s_norm):
        return True
    f_clean = re.sub(r"[^a-zäöüß\s]", "", f_raw).strip()
    if len(f_clean) >= 2 and f_clean != "infinitiv" and (f_clean in s_low or f_clean in s_norm):
        return True
    hw = re.sub(r"^(der|die|das|sich)\s+", "", str(cand.get("headword") or "").lower()).strip()
    hw_main = hw.replace("/", "").split(",")[0].strip()
    if len(hw_main) >= 3 and (hw_main in s_low or hw_main in s_norm):
        return True
    if len(hw_main) >= 6 and (hw_main[:5] in s_low or hw_main[:5] in s_norm):
        return True
    return False


def _load_doc_recycled_usage(
    doc_id: int,
    exclude_word_ids: Optional[set[int]] = None,
) -> Tuple[Dict[str, int], Dict[int, str]]:
    """Returns (usage_counts_by_key, primary_key_by_word_id) from existing doc cache."""
    excl = exclude_word_ids or set()
    usage_counts: Dict[str, int] = {}
    key_by_wid: Dict[int, str] = {}
    with get_db() as conn:
        rows = conn.execute(
            "SELECT word_id, recycled_words_json FROM word_review_sentences WHERE doc_id = ?",
            (doc_id,),
        ).fetchall()
    for r in rows:
        wid = int(r["word_id"])
        try:
            items = json.loads(r["recycled_words_json"] or "[]")
        except Exception:
            items = []
        if not isinstance(items, list) or not items:
            continue
        first_key = _normalize_dedup_key(items[0].get("headword", "")) if isinstance(items[0], dict) else ""
        if first_key:
            key_by_wid[wid] = first_key
        if wid in excl:
            continue
        for it in items[:1]:
            if not isinstance(it, dict):
                continue
            k = _normalize_dedup_key(it.get("headword", ""))
            if k:
                usage_counts[k] = usage_counts.get(k, 0) + 1
    return usage_counts, key_by_wid


def select_candidate_window(
    pool: List[Dict[str, Any]],
    card_index: int,
    target_headword: str,
    usage_counts: Dict[str, int],
    key_by_wid: Dict[int, str],
    ordered_rows: List[Dict[str, Any]],
    extra_cooldown_keys: Optional[set[str]] = None,
    window_size: int = CANDIDATE_WINDOW_SIZE,
) -> List[Dict[str, Any]]:
    """
    Selects top 8-10 recycled candidates using:
    1) Neighbor Cooldown (`min(6, max(1, len(pool) - 1))` previous cards + batch recent picks)
    2) Lowest usage count in current document
    3) Deterministic pool order (Starred first, then Clipboard)
    """
    n = len(pool)
    if n == 0:
        return []

    target_key = _normalize_dedup_key(target_headword)
    cooldown_n = min(COOLDOWN_NEIGHBOR_WINDOW, max(1, n - 1)) if n > 1 else 0
    cooldown_keys: set[str] = set(extra_cooldown_keys or set())

    start_pos = max(0, card_index - cooldown_n)
    for pos in range(start_pos, min(card_index, len(ordered_rows))):
        neighbor_wid = int(ordered_rows[pos]["id"])
        k = key_by_wid.get(neighbor_wid)
        if k:
            cooldown_keys.add(k)

    scored: List[Tuple[int, int, int, Dict[str, Any]]] = []
    for pool_idx, cand in enumerate(pool):
        ck = _normalize_dedup_key(cand["headword"])
        if not ck or ck == target_key:
            continue
        in_cooldown = 1 if ck in cooldown_keys else 0
        used_n = usage_counts.get(ck, 0)
        scored.append((in_cooldown, used_n, pool_idx, cand))

    scored.sort(key=lambda item: (item[0], item[1], item[2]))
    chosen = [dict(item[3]) for item in scored[:window_size]]
    for i, cand in enumerate(chosen, start=1):
        cand["cand_id"] = i
    return chosen


def _extract_matching_form_from_sentence(
    sentence_de: str,
    cand: Dict[str, Any],
    raw_form: str,
    target_headword: str = "",
) -> str:
    """Finds the actual recycled word surface form inside sentence_de, never the target word."""
    cand_hw = str(cand.get("headword") or "").strip()
    target_clean = re.sub(r"^(der|die|das|sich)\s+", "", _normalize_dedup_key(target_headword)).replace("/", "")
    rf = str(raw_form or "").strip()
    rf_norm = rf.lower().replace("/", "")

    # Accept model-supplied form only if it looks related to candidate and is NOT the target headword
    cand_stem = re.sub(r"^(der|die|das|sich)\s+", "", cand_hw.lower()).replace("/", "").split(",")[0].strip()
    if rf and rf.lower() in sentence_de.lower():
        if not (target_clean and rf_norm == target_clean and target_clean not in cand_stem):
            if cand_stem[:4] in rf_norm or rf_norm[:4] in cand_stem:
                return rf

    # Otherwise scan tokens in sentence_de matching candidate's main root (>= 4 chars)
    if len(cand_stem) >= 4:
        root = cand_stem[: min(6, max(4, len(cand_stem) - 2))]
        for tok in re.findall(r"[A-Za-zÄÖÜäöüß]+", sentence_de):
            tl = tok.lower()
            if tl == target_clean:
                continue
            if cand_stem in tl or tl.startswith(root):
                return tok
    return cand_hw


def _build_recycled_entry(
    chosen_cand: Dict[str, Any],
    form: str,
    sentence_de: str = "",
    target_headword: str = "",
) -> Dict[str, Any]:
    resolved_form = (
        _extract_matching_form_from_sentence(sentence_de, chosen_cand, form, target_headword)
        if sentence_de
        else (form or chosen_cand["headword"]).strip()
    )
    return {
        "word_id": chosen_cand.get("word_id"),
        "clip_id": chosen_cand.get("clip_id"),
        "headword": chosen_cand["headword"],
        "arabic": chosen_cand.get("arabic", ""),
        "form_in_sentence": resolved_form,
        "source": chosen_cand.get("source", "starred"),
    }


def _resolve_chosen_candidate(
    entry: Dict[str, Any],
    candidates: List[Dict[str, Any]],
    sentence_de: str,
    forbidden_keys: Optional[set[str]] = None,
    target_headword: str = "",
) -> Optional[Dict[str, Any]]:
    """Resolves AT MOST ONE valid candidate from LLM output; respects naturalness & cooldown."""
    if not candidates:
        return None
    forb = forbidden_keys or set()

    # Check explicit naturalness gate if provided
    nat_raw = entry.get("naturalness")
    if nat_raw is not None:
        try:
            if int(nat_raw) < 5:
                return None
        except Exception:
            pass

    cand_by_num = {int(c["cand_id"]): c for c in candidates if c.get("cand_id") is not None}
    cand_by_wid = {int(c["word_id"]): c for c in candidates if c.get("word_id") is not None}
    cand_by_key = {_normalize_dedup_key(c["headword"]): c for c in candidates}

    chosen_cand: Optional[Dict[str, Any]] = None
    form = str(entry.get("recycled_form_in_sentence") or entry.get("form_in_sentence") or "").strip()

    # Handle explicit null in new schema (`used_cand_id` key present and None)
    if "used_cand_id" in entry:
        raw_cid = entry.get("used_cand_id")
        if raw_cid is None:
            return None
        try:
            chosen_cand = cand_by_num.get(int(raw_cid))
        except Exception:
            chosen_cand = None

    # Backward-compatibility with older single/mock schemas (`used_candidates` / `used_source`)
    if chosen_cand is None and isinstance(entry.get("used_candidates"), list):
        for uc in entry["used_candidates"]:
            if not isinstance(uc, dict):
                continue
            wid_val = uc.get("word_id")
            if wid_val is not None:
                try:
                    c_hit = cand_by_wid.get(int(wid_val))
                    if c_hit:
                        chosen_cand = c_hit
                        form = str(uc.get("recycled_form_in_sentence") or uc.get("form_in_sentence") or form).strip()
                        break
                except Exception:
                    pass
            hk = _normalize_dedup_key(uc.get("headword", ""))
            if hk and hk in cand_by_key:
                chosen_cand = cand_by_key[hk]
                form = str(uc.get("recycled_form_in_sentence") or uc.get("form_in_sentence") or form).strip()
                break

    if chosen_cand is None and "used_source" in entry:
        us = str(entry.get("used_source") or "").strip().lower()
        if us == "none":
            return None
        if us == "fallback" and len(candidates) > 1:
            chosen_cand = candidates[1]
        elif us == "primary":
            chosen_cand = candidates[0]

    if chosen_cand is None:
        return None

    ck = _normalize_dedup_key(chosen_cand["headword"])
    if ck in forb:
        return None
    if not _sentence_contains_candidate(sentence_de, chosen_cand, form):
        return None

    return _build_recycled_entry(chosen_cand, form, sentence_de=sentence_de, target_headword=target_headword)


def _single_system_prompt() -> str:
    return (
        "Du bist ein muttersprachlicher Deutschlehrer (B2-Alltagssprache). "
        "Schreibe genau EINEN kurzen, lebendigen deutschen Alltagssatz (7 bis 12 Wörter MAX) "
        "mit natürlicher arabischer Übersetzung. Antworte AUSSCHLIESSLICH als valides JSON."
    )


def _single_user_prompt(spec: Dict[str, Any], retry_hint: str = "") -> str:
    extra = f"\nWICHTIGE KORREKTUR:\n{retry_hint}\n" if retry_hint else ""
    return (
        f"Aufgabe:\n{json.dumps(spec, ensure_ascii=False)}\n\n"
        f"Strenge Qualitätsregeln:\n"
        f"1. Verwende das Zielwort 'headword' natürlich in einer klaren Alltagssituation (Arbeit, Telefonat, Alltag, Café).\n"
        f"2. MAXIMAL EIN (1) Wiederholungswort aus 'candidates': Wähle GENAU den einen Kandidaten ('used_cand_id'), der inhaltlich wirklich natürlich passt. NIEMALS zwei Wiederholungswörter zusammenstopfen!\n"
        f"3. Kein Flickwerk: Bewerte 'naturalness' (1-10). Wenn KEINER der Kandidaten ohne Zwang passt, setze 'used_cand_id': null.\n"
        f"4. STRENGES KOPIER-VERBOT: 'forbidden_existing_example' ist TABU! Übernimm weder Satzanfang (erste 2 Wörter), Hauptnomen noch Situation daraus — erfinde eine völlig NEUE Alltagssituation.\n"
        f"5. Kurz & merkfähig: 7 bis 12 Wörter MAX, echtes gesprochenes Deutsch. KEINE steifen Floskeln ('keine Sorge'), KEINE Adverb-Häufungen ('ohnehin schon im Vorhinein').\n"
        f"6. Gib in 'recycled_form_in_sentence' die exakte gebeugte Form des WIEDERHOLUNGSWORTES ('used_cand_id') im Satz an (NICHT das Zielwort!).{extra}\n"
        f'Gib NUR dieses JSON zurück:\n'
        f'{{"sentence_de": "...", "sentence_ar": "...", "used_cand_id": 1, "recycled_form_in_sentence": "...", "naturalness": 9}}'
    )


def get_or_create_word_review_sentence(
    word_id: int,
    force_refresh: bool = False,
    sort: str = "alpha",
    coach_db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    if not force_refresh:
        with get_db() as conn:
            cached = conn.execute(
                "SELECT * FROM word_review_sentences WHERE word_id = ?",
                (word_id,),
            ).fetchone()
        if cached:
            return _serialize_word_review_row(cached, cached=True, elapsed_ms=int((time.perf_counter() - t0) * 1000))

    with get_db() as conn:
        target = conn.execute(
            "SELECT id, document_id, word, arabic FROM vocabulary_words WHERE id = ?",
            (word_id,),
        ).fetchone()
    if not target:
        raise KeyError("Word not found")

    doc_id = int(target["document_id"])
    all_rows = _fetch_doc_words_with_progress(doc_id)
    ordered = _order_doc_rows(all_rows, sort=sort)
    by_id = {int(r["id"]): r for r in ordered}
    idx_map = {int(r["id"]): idx for idx, r in enumerate(ordered)}
    card_index = idx_map.get(word_id, 0)
    existing_example = str((by_id.get(word_id) or {}).get("existing_example") or "").strip()

    pool_info = build_recycled_target_pool(ordered, coach_db_path=coach_db_path)
    usage_counts, key_by_wid = _load_doc_recycled_usage(doc_id, exclude_word_ids={word_id})
    candidates = select_candidate_window(
        pool=pool_info["pool"],
        card_index=card_index,
        target_headword=target["word"],
        usage_counts=usage_counts,
        key_by_wid=key_by_wid,
        ordered_rows=ordered,
    )

    spec: Dict[str, Any] = {
        "word_id": word_id,
        "headword": target["word"],
        "arabic": target["arabic"],
        "forbidden_existing_example": existing_example,
        "candidates": [
            {
                "cand_id": c["cand_id"],
                "headword": c["headword"],
                "arabic": c["arabic"],
                "source": c["source"],
            }
            for c in candidates
        ],
    }

    system_prompt = _single_system_prompt()
    sentence_de = ""
    sentence_ar = ""
    recycled_words: List[Dict[str, Any]] = []
    provider = "gemini"
    retry_hint = ""

    for attempt in range(2):
        parsed, provider = _call_llm_json_gemini_first(_single_user_prompt(spec, retry_hint), system_prompt)
        s_de = str(parsed.get("sentence_de") or "").strip()
        s_ar = str(parsed.get("sentence_ar") or "").strip()
        if not s_de:
            retry_hint = "Der Satz darf nicht leer sein und muss 7 bis 12 Wörter haben."
            continue
        if not _sentence_contains_target_headword(s_de, target["word"]):
            retry_hint = (
                f"Der letzte Satz '{s_de}' hat das Zielwort '{target['word']}' vergessen! "
                f"Verwende '{target['word']}' unbedingt explizit im Satz!"
            )
            continue
        if has_high_example_overlap(s_de, existing_example):
            retry_hint = (
                f"Der letzte Satz '{s_de}' ähnelt '{existing_example}' zu stark! "
                "Schreibe eine völlig andere Alltagssituation mit anderen Nomen."
            )
            continue
        sentence_de = s_de
        sentence_ar = s_ar
        chosen = _resolve_chosen_candidate(parsed, candidates, sentence_de, target_headword=target["word"])
        recycled_words = [chosen] if chosen is not None else []
        break

    if not sentence_de:
        raise RuntimeError("Generated review sentence failed quality/anti-copy-paste guardrails.")

    with get_db() as conn:
        conn.execute(
            """
            INSERT INTO word_review_sentences (
                word_id, doc_id, sentence_de, sentence_ar, recycled_words_json, provider
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(word_id) DO UPDATE SET
                doc_id = excluded.doc_id,
                sentence_de = excluded.sentence_de,
                sentence_ar = excluded.sentence_ar,
                recycled_words_json = excluded.recycled_words_json,
                provider = excluded.provider,
                created_at = CURRENT_TIMESTAMP
            """,
            (
                word_id,
                doc_id,
                sentence_de,
                sentence_ar,
                json.dumps(recycled_words[:1], ensure_ascii=False),
                provider,
            ),
        )
        saved = conn.execute(
            "SELECT * FROM word_review_sentences WHERE word_id = ?",
            (word_id,),
        ).fetchone()

    return _serialize_word_review_row(saved, cached=False, elapsed_ms=int((time.perf_counter() - t0) * 1000))


def _batch_system_prompt() -> str:
    return (
        "Du bist ein muttersprachlicher Deutschlehrer (B2-Alltagssprache). "
        "Schreibe für JEDES Zielwort genau EINEN kurzen, lebendigen Alltagssatz (7 bis 12 Wörter MAX) "
        "mit natürlicher arabischer Übersetzung. Antworte AUSSCHLIESSLICH als valides JSON."
    )


def _batch_user_prompt(batch_specs: List[Dict[str, Any]], retry_hint: str = "") -> str:
    extra = f"\nWICHTIGE KORREKTUR:\n{retry_hint}\n" if retry_hint else ""
    return (
        f"Aufgabenliste ({len(batch_specs)} Wörter):\n"
        f"{json.dumps(batch_specs, ensure_ascii=False)}\n\n"
        f"Strenge Qualitätsregeln pro Eintrag:\n"
        f"1. ZWINGEND PFLICHT: Jeder Satz MUSS sein eigenes Zielwort 'headword' klar und deutlich enthalten (als Hauptverb, Nomen oder Ausdruck — NIEMALS weglassen!).\n"
        f"2. MAXIMAL EIN (1) Wiederholungswort aus 'candidates' ('used_cand_id'): Wähle den EINEN Kandidaten, der inhaltlich wirklich natürlich zum 'headword' passt. NIEMALS zwei Wiederholungswörter zusammenstopfen!\n"
        f"3. KEINE Wiederholung innerhalb der Liste: Benutze NICHT dasselbe Wiederholungswort bei zwei Wörtern in dieser Liste!\n"
        f"4. Kein Flickwerk: Bewerte 'naturalness' (1-10). Wenn kein Kandidat natürlich zum 'headword' passt, setze 'used_cand_id': null.\n"
        f"5. STRENGES KOPIER-VERBOT: 'forbidden_existing_example' ist TABU! Übernimm weder Satzanfang (erste 2 Wörter), Hauptnomen noch Situation daraus — erfinde eine völlig NEUE Alltagssituation.\n"
        f"6. Kurz & merkfähig: 7 bis 12 Wörter MAX pro Satz, lebendig gesprochen; KEINE Adverb-Häufungen ('ohnehin schon im Vorhinein') und KEINE Floskeln ('keine Sorge').\n"
        f"7. Gib in 'recycled_form_in_sentence' die exakte gebeugte Form des WIEDERHOLUNGSWORTES ('used_cand_id') im Satz an (NICHT das Zielwort!).{extra}\n"
        f'Gib NUR dieses JSON zurück:\n'
        f'{{"items": [{{"word_id": 1, "sentence_de": "...", "sentence_ar": "...", "used_cand_id": 1, "recycled_form_in_sentence": "...", "naturalness": 9}}]}}'
    )


def get_or_create_word_review_sentences_batch(
    doc_id: int,
    word_ids: List[int],
    force_refresh: bool = False,
    sort: str = "alpha",
    coach_db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    clean_ids: List[int] = []
    seen = set()
    for raw_id in word_ids:
        wid = int(raw_id)
        if wid not in seen:
            seen.add(wid)
            clean_ids.append(wid)
        if len(clean_ids) >= MAX_REVIEW_BATCH_SIZE:
            break

    if not clean_ids:
        return {"doc_id": doc_id, "items": {}, "generated_count": 0, "cached_count": 0, "provider": "cache", "elapsed_ms": 0}

    all_rows = _fetch_doc_words_with_progress(doc_id)
    if not all_rows:
        raise KeyError("Document not found")

    ordered = _order_doc_rows(all_rows, sort=sort)
    by_id = {int(r["id"]): r for r in ordered}
    idx_map = {int(r["id"]): idx for idx, r in enumerate(ordered)}
    valid_ids = [wid for wid in clean_ids if wid in by_id]

    result_items: Dict[str, Dict[str, Any]] = {}
    missing_ids: List[int] = []

    if not force_refresh:
        placeholders = ",".join("?" for _ in valid_ids)
        with get_db() as conn:
            cached_rows = conn.execute(
                f"SELECT * FROM word_review_sentences WHERE doc_id = ? AND word_id IN ({placeholders})",
                [doc_id, *valid_ids],
            ).fetchall()
        cached_map = {int(r["word_id"]): _serialize_word_review_row(r, cached=True) for r in cached_rows}
        for wid in valid_ids:
            if wid in cached_map:
                result_items[str(wid)] = cached_map[wid]
            else:
                missing_ids.append(wid)
    else:
        missing_ids = list(valid_ids)

    cached_count = len(result_items)
    if not missing_ids:
        return {
            "doc_id": doc_id,
            "items": result_items,
            "generated_count": 0,
            "cached_count": cached_count,
            "provider": "cache",
            "elapsed_ms": int((time.perf_counter() - t0) * 1000),
        }

    pool_info = build_recycled_target_pool(ordered, coach_db_path=coach_db_path)
    pool = pool_info["pool"]
    usage_counts, key_by_wid = _load_doc_recycled_usage(doc_id, exclude_word_ids=set(missing_ids))

    # Reserve each card's candidate window using neighbor cooldown + temporary intra-batch rotation
    batch_recent_keys: set[str] = set()
    batch_specs: List[Dict[str, Any]] = []
    candidates_by_wid: Dict[int, List[Dict[str, Any]]] = {}

    for wid in missing_ids:
        row = by_id[wid]
        card_idx = idx_map.get(wid, 0)
        cands = select_candidate_window(
            pool=pool,
            card_index=card_idx,
            target_headword=row["word"],
            usage_counts=usage_counts,
            key_by_wid=key_by_wid,
            ordered_rows=ordered,
            extra_cooldown_keys=batch_recent_keys,
        )
        candidates_by_wid[wid] = cands
        # Reserve top candidate temporarily so consecutive cards in the same batch naturally spread out
        if cands:
            top_k = _normalize_dedup_key(cands[0]["headword"])
            batch_recent_keys.add(top_k)
            usage_counts[top_k] = usage_counts.get(top_k, 0) + 1

        batch_specs.append(
            {
                "word_id": wid,
                "headword": row["word"],
                "arabic": row["arabic"],
                "forbidden_existing_example": row.get("existing_example", ""),
                "candidates": [
                    {
                        "cand_id": c["cand_id"],
                        "headword": c["headword"],
                        "arabic": c["arabic"],
                        "source": c["source"],
                    }
                    for c in cands
                ],
            }
        )

    parsed, provider = _call_llm_json_gemini_first(_batch_user_prompt(batch_specs), _batch_system_prompt())
    raw_items = parsed.get("items") if isinstance(parsed.get("items"), list) else []

    accepted_by_wid: Dict[int, Tuple[str, str, List[Dict[str, Any]]]] = {}
    batch_used_recycled: set[str] = set()
    missing_set = set(missing_ids)

    def _consume_entries(entries: List[Any], enforce_overlap: bool = True) -> None:
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            try:
                wid = int(entry.get("word_id"))
            except Exception:
                continue
            if wid not in missing_set or wid in accepted_by_wid:
                continue
            s_de = str(entry.get("sentence_de") or "").strip()
            s_ar = str(entry.get("sentence_ar") or "").strip()
            if not s_de:
                continue
            target_hw = str(by_id[wid]["word"] or "")
            if enforce_overlap and not _sentence_contains_target_headword(s_de, target_hw):
                continue
            existing_ex = str(by_id[wid].get("existing_example") or "")
            if enforce_overlap and has_high_example_overlap(s_de, existing_ex):
                continue
            chosen = _resolve_chosen_candidate(
                entry,
                candidates_by_wid.get(wid, []),
                s_de,
                forbidden_keys=batch_used_recycled,
                target_headword=by_id[wid]["word"],
            )
            if chosen is not None:
                batch_used_recycled.add(_normalize_dedup_key(chosen["headword"]))
            accepted_by_wid[wid] = (s_de, s_ar, [chosen] if chosen is not None else [])

    _consume_entries(raw_items, enforce_overlap=True)

    # Targeted 1-time retry ONLY for cards rejected by overlap guardrail or missing from batch response
    retry_ids = [wid for wid in missing_ids if wid not in accepted_by_wid]
    if retry_ids:
        retry_specs: List[Dict[str, Any]] = []
        for wid in retry_ids:
            row = by_id[wid]
            filtered_cands = [
                c for c in candidates_by_wid.get(wid, [])
                if _normalize_dedup_key(c["headword"]) not in batch_used_recycled
            ]
            for i, c in enumerate(filtered_cands, start=1):
                c["cand_id"] = i
            candidates_by_wid[wid] = filtered_cands
            retry_specs.append(
                {
                    "word_id": wid,
                    "headword": row["word"],
                    "arabic": row["arabic"],
                    "forbidden_existing_example": row.get("existing_example", ""),
                    "candidates": [
                        {
                            "cand_id": c["cand_id"],
                            "headword": c["headword"],
                            "arabic": c["arabic"],
                            "source": c["source"],
                        }
                        for c in filtered_cands
                    ],
                }
            )
        retry_hint = (
            "Schreibe für diese Wörter völlig NEUE Alltagssätze, verwende das eigene 'headword' "
            "ZWINGEND in jedem Satz, und ohne jede Ähnlichkeit zu 'forbidden_existing_example'."
        )
        parsed_retry, provider = _call_llm_json_gemini_first(
            _batch_user_prompt(retry_specs, retry_hint),
            _batch_system_prompt(),
        )
        raw_retry = parsed_retry.get("items") if isinstance(parsed_retry.get("items"), list) else []
        _consume_entries(raw_retry, enforce_overlap=True)

    to_save: List[Tuple[int, int, str, str, str, str]] = [
        (wid, doc_id, vals[0], vals[1], json.dumps(vals[2][:1], ensure_ascii=False), provider)
        for wid, vals in accepted_by_wid.items()
    ]

    if to_save:
        saved_wids = [item[0] for item in to_save]
        with get_db() as conn:
            conn.executemany(
                """
                INSERT INTO word_review_sentences (
                    word_id, doc_id, sentence_de, sentence_ar, recycled_words_json, provider
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(word_id) DO UPDATE SET
                    doc_id = excluded.doc_id,
                    sentence_de = excluded.sentence_de,
                    sentence_ar = excluded.sentence_ar,
                    recycled_words_json = excluded.recycled_words_json,
                    provider = excluded.provider,
                    created_at = CURRENT_TIMESTAMP
                """,
                to_save,
            )
            placeholders = ",".join("?" for _ in saved_wids)
            saved_rows = conn.execute(
                f"SELECT * FROM word_review_sentences WHERE word_id IN ({placeholders})",
                saved_wids,
            ).fetchall()
        for r in saved_rows:
            result_items[str(r["word_id"])] = _serialize_word_review_row(r, cached=False)

    return {
        "doc_id": doc_id,
        "items": result_items,
        "generated_count": len(to_save),
        "cached_count": cached_count,
        "provider": provider,
        "elapsed_ms": int((time.perf_counter() - t0) * 1000),
    }


def _clean_clip_display_word(raw_text: str) -> str:
    txt = str(raw_text or "")
    txt = re.sub(r"[🔊📌⭐🔁⚡▶◀⏹✕]+", " ", txt)
    txt = re.sub(r"[\r\n]+", " ", txt)
    txt = re.sub(r"^[•\-\*→➜📌\d\.\)\s]+", "", txt).strip()
    txt = re.sub(r"[\s—–]+$", "", txt).strip()
    txt = re.sub(r"\s+", " ", txt)
    if not txt or len(txt) < 2:
        return ""
    if not re.search(r"[A-Za-zÄÖÜäöüß]{2,}", txt):
        return ""
    return txt


def _normalize_clip_key(text_de: str) -> str:
    cleaned = _clean_clip_display_word(text_de)
    base = cleaned if cleaned else str(text_de or "")
    return " ".join(base.split()).lower()


def _is_usable_clip_sentence(sent_de: str, word_de: str) -> bool:
    s = " ".join(str(sent_de or "").split()).strip()
    if not s:
        return False
    if len(s.split(" ")) < 3:
        return False
    if _normalize_clip_key(s) == _normalize_clip_key(word_de):
        return False
    return True


def _extract_existing_clip_sentence(
    usage_meta_json: str,
    examples_json: str,
    word_de: str,
) -> Tuple[str, str]:
    try:
        um = json.loads(usage_meta_json or "{}")
        if isinstance(um, dict):
            for de_k, ar_k in (("quick_example", "quick_example_ar"), ("street_example", "street_example_ar")):
                s_de = " ".join(str(um.get(de_k) or "").split())
                s_ar = " ".join(str(um.get(ar_k) or "").split())
                if _is_usable_clip_sentence(s_de, word_de):
                    return s_de, s_ar
    except Exception:
        pass

    try:
        arr = json.loads(examples_json or "[]")
        if isinstance(arr, list):
            for ex in arr:
                if not isinstance(ex, dict):
                    continue
                s_de = " ".join(str(ex.get("de") or ex.get("german") or "").split())
                s_ar = " ".join(str(ex.get("ar") or ex.get("arabic") or "").split())
                if _is_usable_clip_sentence(s_de, word_de):
                    return s_de, s_ar
    except Exception:
        pass

    return "", ""


def _is_clip_already_full_sentence(word_de: str) -> bool:
    txt = " ".join(str(word_de or "").split()).strip()
    if not txt or not re.search(r"[A-Za-zÄÖÜäöüß]{2,}", txt):
        return False
    words = [w for w in txt.split(" ") if w]
    if len(words) >= 4:
        return True
    return len(words) >= 2 and bool(re.search(r"[.?!]$", txt))


def _fetch_clipboard_rotation_items(
    cached_clips_map: Optional[Dict[str, Dict[str, str]]] = None,
    coach_db_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    db_path = coach_db_path or _resolve_coach_db_path()
    if not db_path.is_file():
        return []
    cache = cached_clips_map if cached_clips_map is not None else get_all_clipboard_item_sentences()
    conn = None
    try:
        conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True, timeout=2.0)
        conn.row_factory = sqlite3.Row
        clip_cols = {r[1] for r in conn.execute("PRAGMA table_info(clips)").fetchall()}
        special_expr = "COALESCE(is_special, 0) AS is_special" if "is_special" in clip_cols else "0 AS is_special"
        rows = conn.execute(
            f"SELECT id, text, arabic_meaning, examples_json, usage_meta_json, {special_expr} FROM clips ORDER BY id ASC"
        ).fetchall()
    except Exception as exc:
        logger.warning("Could not read clipboard clips for rotation pool from %s: %s", db_path, exc)
        return []
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    items: List[Dict[str, Any]] = []
    seen_keys: set[str] = set()
    for r in rows:
        word_de = _clean_clip_display_word(r["text"])
        if not word_de:
            continue
        key = _normalize_clip_key(word_de)
        if not key or key in seen_keys:
            continue
        seen_keys.add(key)

        meaning_ar = " ".join(str(r["arabic_meaning"] or "").split())
        is_special_clip = bool(r["is_special"])
        cached = cache.get(key)
        if cached and cached.get("sentence_de"):
            sent_de = str(cached["sentence_de"]).strip()
            sent_ar = str(cached.get("sentence_ar") or "").strip()
            needs_sentence = False
        else:
            sent_de, sent_ar = _extract_existing_clip_sentence(
                str(r["usage_meta_json"] or ""),
                str(r["examples_json"] or ""),
                word_de,
            )
            if not sent_de and _is_clip_already_full_sentence(word_de):
                sent_de = word_de
                sent_ar = meaning_ar
                needs_sentence = False
            else:
                needs_sentence = not bool(sent_de)

        items.append(
            {
                "key": key,
                "clip_id": int(r["id"]),
                "word_id": None,
                "source": "clipboard",
                "is_special": is_special_clip,
                "word_de": word_de,
                "meaning_ar": meaning_ar,
                "sentence_de": sent_de,
                "sentence_ar": sent_ar,
                "needs_sentence": needs_sentence,
            }
        )
    return items


def get_rotation_pool(
    doc_id: int,
    source: str = "all",
    sort: str = "alpha",
    coach_db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Returns an instant (0ms, zero API calls) deterministic rotating review pool
    built from Clipboard (`german_coach.db` clips, read-only) + Starred (`★ مميز` in `sprechen.db`).
    """
    with get_db() as conn:
        doc = conn.execute("SELECT id FROM documents WHERE id = ?", (doc_id,)).fetchone()
        if not doc:
            raise KeyError(f"Document {doc_id} not found")

    src = (source or "all").strip().lower()
    if src not in ("all", "clipboard", "starred"):
        src = "all"

    cached_clips_map = get_all_clipboard_item_sentences()
    clip_items = _fetch_clipboard_rotation_items(cached_clips_map, coach_db_path=coach_db_path)

    ordered_doc = _order_doc_rows(_fetch_doc_words_with_progress(doc_id), sort=sort)
    starred_items: List[Dict[str, Any]] = []
    seen_starred: set[str] = set()
    for r in ordered_doc:
        if not bool(r.get("is_special")):
            continue
        word_de = " ".join(str(r.get("word") or "").split())
        key = _normalize_clip_key(word_de)
        if not word_de or not key or key in seen_starred:
            continue
        seen_starred.add(key)
        starred_items.append(
            {
                "key": key,
                "clip_id": None,
                "word_id": int(r["id"]),
                "source": "starred",
                "word_de": word_de,
                "meaning_ar": " ".join(str(r.get("arabic") or "").split()),
                "sentence_de": " ".join(str(r.get("existing_example") or "").split()),
                "sentence_ar": " ".join(str(r.get("existing_example_ar") or "").split()),
                "needs_sentence": False,
            }
        )

    starred_clip_items = [dict(it, source="starred") for it in clip_items if it.get("is_special")]
    combined_starred: List[Dict[str, Any]] = []
    merged_star_keys: set[str] = set()
    for st in starred_items:
        merged_star_keys.add(st["key"])
        combined_starred.append(st)
    for sc in starred_clip_items:
        if sc["key"] not in merged_star_keys:
            merged_star_keys.add(sc["key"])
            combined_starred.append(sc)

    if src == "clipboard":
        final_items = list(clip_items)
    elif src == "starred":
        final_items = list(combined_starred)
    else:
        merged_by_key: Dict[str, int] = {}
        final_items = []
        for it in clip_items:
            merged_by_key[it["key"]] = len(final_items)
            final_items.append(it)
        for st in starred_items:
            existing_idx = merged_by_key.get(st["key"])
            if existing_idx is None:
                merged_by_key[st["key"]] = len(final_items)
                final_items.append(st)
            else:
                prev = final_items[existing_idx]
                if not prev.get("sentence_de") and st.get("sentence_de"):
                    final_items[existing_idx] = st

    clipboard_in_list = sum(1 for it in final_items if it["source"] == "clipboard")
    starred_in_list = sum(1 for it in final_items if it["source"] == "starred")
    missing_clip_sentences = sum(1 for it in clip_items if it.get("needs_sentence"))

    return {
        "doc_id": doc_id,
        "source": src,
        "items": final_items,
        "counts": {
            "total": len(final_items),
            "clipboard": clipboard_in_list,
            "starred": starred_in_list,
            "total_clipboard": len(clip_items),
            "total_starred": len(combined_starred),
            "missing_clip_sentences": missing_clip_sentences,
        },
    }


def _clip_sentence_system_prompt() -> str:
    return (
        "Du bist ein muttersprachlicher Deutschlehrer (B2-Niveau).\n"
        "Schreibe für jeden gegebenen deutschen Ausdruck aus der Merkliste genau EINEN kurzen, "
        "natürlichen Alltagssatz oder Büro-Satz auf Deutsch (7 bis 12 Wörter MAX) und eine präzise "
        "arabische Übersetzung.\n"
        "REGELN:\n"
        "1. Der Satz muss das Zielwort ('word_de') natürlich und grammatisch korrekt enthalten.\n"
        "2. Keine künstlichen oder gestelzten Konstruktionen, keine Füllfloskeln.\n"
        "3. Antworte NUR als gültiges JSON: "
        '{"items": [{"clip_key": "...", "sentence_de": "...", "sentence_ar": "..."}]}'
    )


def generate_missing_clip_sentences(
    doc_id: int = 1,
    clip_key: Optional[str] = None,
    force: bool = False,
    coach_db_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Generates & permanently caches B2 German + Arabic sentences ONLY for clipboard items
    that currently lack an example sentence (`needs_sentence=True`), up to 5 clips per Gemini call
    (or regenerates 1 single clip when `clip_key` + `force=True` are passed).
    """
    t0 = time.perf_counter()
    cached_map = get_all_clipboard_item_sentences()
    clip_items = _fetch_clipboard_rotation_items(cached_map, coach_db_path=coach_db_path)

    if clip_key:
        norm_key = _normalize_clip_key(clip_key)
        match = next((it for it in clip_items if it["key"] == norm_key), None)
        if not match:
            raise KeyError(f"Clip '{clip_key}' not found")
        if not force and not match["needs_sentence"] and norm_key in cached_map:
            cached = cached_map[norm_key]
            missing_left = sum(1 for it in clip_items if it.get("needs_sentence"))
            return {
                "doc_id": doc_id,
                "items": [
                    {
                        **match,
                        "sentence_de": cached["sentence_de"],
                        "sentence_ar": cached.get("sentence_ar", ""),
                        "needs_sentence": False,
                    }
                ],
                "generated_count": 0,
                "remaining_missing": missing_left,
                "provider": "cache",
                "elapsed_ms": int((time.perf_counter() - t0) * 1000),
            }
        targets = [match]
    else:
        missing_all = [it for it in clip_items if it.get("needs_sentence")]
        if not missing_all:
            return {
                "doc_id": doc_id,
                "items": [],
                "generated_count": 0,
                "remaining_missing": 0,
                "provider": "cache",
                "elapsed_ms": int((time.perf_counter() - t0) * 1000),
            }
        targets = missing_all[:MAX_REVIEW_BATCH_SIZE]

    specs = [
        {
            "clip_key": t["key"],
            "word_de": t["word_de"],
            "meaning_ar": t["meaning_ar"],
        }
        for t in targets
    ]
    user_prompt = (
        "Schreibe für diese Ausdrücke je genau 1 kurzen, lebendigen deutschen B2-Alltagssatz "
        "(7–12 Wörter) + passende arabische Übersetzung:\n"
        + json.dumps(specs, ensure_ascii=False)
    )
    parsed, provider = _call_llm_json_gemini_first_with_groq_fallback(
        user_prompt,
        _clip_sentence_system_prompt(),
    )
    raw_items = parsed.get("items") if isinstance(parsed.get("items"), list) else []
    target_by_key = {t["key"]: t for t in targets}
    saved_items: List[Dict[str, Any]] = []

    for entry in raw_items:
        if not isinstance(entry, dict):
            continue
        k = _normalize_clip_key(str(entry.get("clip_key") or ""))
        if not k or k not in target_by_key:
            continue
        s_de = " ".join(str(entry.get("sentence_de") or "").split())
        s_ar = " ".join(str(entry.get("sentence_ar") or "").split())
        if not s_de:
            continue
        orig = target_by_key[k]
        save_clipboard_item_sentence(
            clip_key=k,
            text_de=orig["word_de"],
            meaning_ar=orig["meaning_ar"],
            sentence_de=s_de,
            sentence_ar=s_ar,
            provider=provider,
        )
        saved_items.append(
            {
                **orig,
                "sentence_de": s_de,
                "sentence_ar": s_ar,
                "needs_sentence": False,
                "provider": provider,
            }
        )

    if not saved_items:
        raise RuntimeError("تعذر استخراج جمل صالحة لعناصر الحافظة. حاول مرة أخرى.")

    refreshed = _fetch_clipboard_rotation_items(coach_db_path=coach_db_path)
    remaining_missing = sum(1 for it in refreshed if it.get("needs_sentence"))
    return {
        "doc_id": doc_id,
        "items": saved_items,
        "generated_count": len(saved_items),
        "remaining_missing": remaining_missing,
        "provider": provider,
        "elapsed_ms": int((time.perf_counter() - t0) * 1000),
    }
