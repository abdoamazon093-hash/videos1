"""Fast Groq-first (Gemini-fallback) generator & permanent SQLite cache for:
1. Smart 10-word review dialogues (`group_review_dialogues`)
2. Organized Round-Robin per-card & 10-card batch review sentences (`word_review_sentences`)
   sourcing recycled target words from Starred (`★ مميز`) + Clipboard (`clips` in german_coach.db).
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
from app.db import get_db
from app.services.example_generator import CANDIDATE_MODELS, _clean_json_output
from app.services.gemini_keys import (
    generate_with_key_rotation,
    live_request_guard,
    parse_configured_keys,
)

logger = logging.getLogger("review_generator")

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
# Verified active models on account: openai/gpt-oss-120b (~850ms), qwen/qwen3.8-27b (~650ms), openai/gpt-oss-20b (~700ms)
GROQ_CANDIDATE_MODELS = [
    m for m in dict.fromkeys([
        os.getenv("GROQ_REVIEW_MODEL", "").strip() or "openai/gpt-oss-120b",
        "qwen/qwen3.8-27b",
        "openai/gpt-oss-20b",
    ])
    if m
]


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
            with httpx.Client(timeout=12.0) as client:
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
                        "temperature": 0.3,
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


def _call_gemini_json(prompt: str, system_prompt: str) -> Optional[Dict[str, Any]]:
    gemini_key = getattr(app_config, "GEMINI_API_KEY", "") or os.getenv("GEMINI_API_KEY", "")
    if not parse_configured_keys(gemini_key):
        return None

    full_prompt = f"{system_prompt}\n\n{prompt}"
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        temperature=0.3,
    )
    with live_request_guard():
        raw_text, _ = generate_with_key_rotation(
            gemini_key,
            CANDIDATE_MODELS[:2],
            lambda k: genai.Client(api_key=k, http_options=types.HttpOptions(timeout=8000)),
            contents=full_prompt,
            config=config,
            logger_obj=logger,
        )
    if not raw_text:
        return None
    parsed = json.loads(_strip_think_and_fences(raw_text))
    return parsed if isinstance(parsed, dict) else None


def _call_llm_json_groq_first(prompt: str, system_prompt: str) -> Tuple[Dict[str, Any], str]:
    groq_res = _call_groq_json(prompt, system_prompt)
    if groq_res is not None:
        return groq_res, "groq"

    gemini_res = _call_gemini_json(prompt, system_prompt)
    if gemini_res is not None:
        return gemini_res, "gemini"

    raise RuntimeError("تعذر توليد المحتوى عبر Groq أو Gemini حالياً. حاول مرة أخرى بعد قليل.")


def _fetch_doc_words_with_progress(doc_id: int) -> List[Dict[str, Any]]:
    with get_db() as conn:
        rows = conn.execute(
            """
            SELECT w.id, w.document_id, w.page_number, w.word, w.arabic, w.is_special,
                   COALESCE(p.is_learned, 0) AS is_learned,
                   COALESCE(p.is_review, 0) AS is_review
            FROM vocabulary_words w
            LEFT JOIN user_progress p ON w.id = p.word_id
            WHERE w.document_id = ?
            ORDER BY w.page_number ASC, w.id ASC
            """,
            (doc_id,),
        ).fetchall()
    return [dict(r) for r in rows]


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
    txt = re.sub(r"^[•\-\*→➜📌\d\.\)\s]+", "", str(raw_text or "")).strip()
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
    Builds the strict deterministic Round-Robin target pool:
    1. Part 1 (`starred`): all `is_special = 1` words in current document ordered by card position.
    2. Part 2 (`clipboard`): practical 1-5 word phrases from german_coach.db `clips` (read-only URI),
       deduplicated against Part 1.
    3. Fallback ONLY if both empty: unmastered (`not is_learned`) words in document order.
    """
    pool: List[Dict[str, Any]] = []
    seen_keys: set[str] = set()
    starred_count = 0
    clipboard_count = 0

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

    for clip in _fetch_clipboard_phrases_readonly(coach_db_path=coach_db_path):
        key = _normalize_dedup_key(clip["headword"])
        if not key or key in seen_keys:
            continue
        seen_keys.add(key)
        clipboard_count += 1
        pool.append(clip)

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


def _build_recycled_entry(chosen_cand: Dict[str, Any], form: str) -> Dict[str, Any]:
    return {
        "word_id": chosen_cand.get("word_id"),
        "clip_id": chosen_cand.get("clip_id"),
        "headword": chosen_cand["headword"],
        "arabic": chosen_cand.get("arabic", ""),
        "form_in_sentence": (form or chosen_cand["headword"]).strip(),
        "source": chosen_cand.get("source", "starred"),
    }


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
    idx_map = {int(r["id"]): idx for idx, r in enumerate(ordered)}
    card_index = idx_map.get(word_id, 0)

    pool_info = build_recycled_target_pool(ordered, coach_db_path=coach_db_path)
    primary, fallback = assign_round_robin_targets(pool_info["pool"], card_index, target["word"])

    target_spec: Dict[str, Any] = {
        "word_id": word_id,
        "headword": target["word"],
        "arabic": target["arabic"],
    }
    if primary:
        target_spec["primary_recycled"] = {
            "headword": primary["headword"],
            "arabic": primary["arabic"],
            "source": primary["source"],
        }
    if fallback:
        target_spec["fallback_recycled"] = {
            "headword": fallback["headword"],
            "arabic": fallback["arabic"],
            "source": fallback["source"],
        }

    system_prompt = (
        "Du bist ein erfahrener Deutschlehrer (B2). Bilde genau EINEN kurzen, "
        "natürlichen deutschen Alltagssatz (7-14 Wörter) mit klarer arabischer Übersetzung. "
        "Antworte AUSSCHLIESSLICH als valides JSON-Objekt."
    )
    user_prompt = (
        f"Aufgabe:\n{json.dumps(target_spec, ensure_ascii=False)}\n\n"
        f"Regeln:\n"
        f"- Verwende das Zielwort 'headword' natürlich im Satz.\n"
        f"- Baue bevorzugt 'primary_recycled' in denselben Satz ein (benutze 'fallback_recycled' NUR, falls 'primary_recycled' inhaltlich gar nicht passt).\n"
        f"- Satzlänge: 7 bis 14 Wörter, alltagsnah, grammatikalisch sauber.\n"
        f"- Gib NUR dieses JSON zurück:\n"
        f'{{"sentence_de": "...", "sentence_ar": "...", "used_source": "primary", "form_in_sentence": "..."}}'
    )

    parsed, provider = _call_llm_json_groq_first(user_prompt, system_prompt)
    sentence_de = str(parsed.get("sentence_de") or "").strip()
    sentence_ar = str(parsed.get("sentence_ar") or "").strip()
    if not sentence_de:
        raise RuntimeError("Generated review sentence was empty.")

    used_source = str(parsed.get("used_source") or "").strip().lower()
    form = str(parsed.get("form_in_sentence") or "").strip()

    recycled_words: List[Dict[str, Any]] = []
    if used_source == "fallback" and fallback is not None:
        recycled_words.append(_build_recycled_entry(fallback, form))
    elif primary is not None and used_source != "none":
        recycled_words.append(_build_recycled_entry(primary, form))
    elif fallback is not None and used_source != "none":
        recycled_words.append(_build_recycled_entry(fallback, form))

    # Backward-compatibility with callers returning used_candidates list
    if not recycled_words and isinstance(parsed.get("used_candidates"), list) and parsed["used_candidates"]:
        c0 = parsed["used_candidates"][0]
        if isinstance(c0, dict) and primary is not None:
            recycled_words.append(_build_recycled_entry(primary, str(c0.get("form_in_sentence") or "")))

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
                json.dumps(recycled_words, ensure_ascii=False),
                provider,
            ),
        )
        saved = conn.execute(
            "SELECT * FROM word_review_sentences WHERE word_id = ?",
            (word_id,),
        ).fetchone()

    return _serialize_word_review_row(saved, cached=False, elapsed_ms=int((time.perf_counter() - t0) * 1000))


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
        if len(clean_ids) >= 10:
            break

    if not clean_ids:
        return {"doc_id": doc_id, "items": {}, "generated_count": 0, "cached_count": 0, "provider": "cache", "elapsed_ms": 0}

    all_rows = _fetch_doc_words_with_progress(doc_id)
    if not all_rows:
        raise ValueError("Document has no words.")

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

    batch_specs: List[Dict[str, Any]] = []
    assignment_by_wid: Dict[int, Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]] = {}
    for wid in missing_ids:
        row = by_id[wid]
        card_idx = idx_map.get(wid, 0)
        primary, fallback = assign_round_robin_targets(pool, card_idx, row["word"])
        assignment_by_wid[wid] = (primary, fallback)
        spec: Dict[str, Any] = {
            "word_id": wid,
            "headword": row["word"],
            "arabic": row["arabic"],
        }
        if primary:
            spec["primary_recycled"] = {
                "headword": primary["headword"],
                "arabic": primary["arabic"],
            }
        if fallback:
            spec["fallback_recycled"] = {
                "headword": fallback["headword"],
                "arabic": fallback["arabic"],
            }
        batch_specs.append(spec)

    system_prompt = (
        "Du bist ein erfahrener Deutschlehrer (B2). Erstelle für JEDES Zielwort genau EINEN kurzen, "
        "natürlichen deutschen Alltagssatz (7-14 Wörter) mit klarer arabischer Übersetzung. "
        "Antworte AUSSCHLIESSLICH als valides JSON-Objekt."
    )
    user_prompt = (
        f"Aufgabenliste ({len(batch_specs)} Wörter):\n"
        f"{json.dumps(batch_specs, ensure_ascii=False)}\n\n"
        f"Regeln pro Eintrag:\n"
        f"- Verwende das Zielwort 'headword' natürlich im Satz.\n"
        f"- Baue bevorzugt 'primary_recycled' in denselben Satz ein (nur falls es gar nicht passt, nimm 'fallback_recycled').\n"
        f"- Satzlänge: 7 bis 14 Wörter, alltagsnah.\n"
        f"- Gib NUR dieses JSON zurück:\n"
        f'{{"items": [{{"word_id": 1, "sentence_de": "...", "sentence_ar": "...", "used_source": "primary", "form_in_sentence": "..."}}]}}'
    )

    parsed, provider = _call_llm_json_groq_first(user_prompt, system_prompt)
    raw_items = parsed.get("items") if isinstance(parsed.get("items"), list) else []

    to_save: List[Tuple[int, int, str, str, str, str]] = []
    missing_set = set(missing_ids)
    seen_gen = set()

    for entry in raw_items:
        if not isinstance(entry, dict):
            continue
        try:
            wid = int(entry.get("word_id"))
        except Exception:
            continue
        if wid not in missing_set or wid in seen_gen:
            continue
        s_de = str(entry.get("sentence_de") or "").strip()
        s_ar = str(entry.get("sentence_ar") or "").strip()
        if not s_de:
            continue
        seen_gen.add(wid)
        primary, fallback = assignment_by_wid.get(wid, (None, None))
        used_src = str(entry.get("used_source") or "").strip().lower()
        form = str(entry.get("form_in_sentence") or "").strip()
        rec_list: List[Dict[str, Any]] = []
        if used_src == "fallback" and fallback is not None:
            rec_list.append(_build_recycled_entry(fallback, form))
        elif primary is not None and used_src != "none":
            rec_list.append(_build_recycled_entry(primary, form))
        elif fallback is not None and used_src != "none":
            rec_list.append(_build_recycled_entry(fallback, form))

        to_save.append((wid, doc_id, s_de, s_ar, json.dumps(rec_list, ensure_ascii=False), provider))

    if to_save:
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
            placeholders = ",".join("?" for _ in seen_gen)
            saved_rows = conn.execute(
                f"SELECT * FROM word_review_sentences WHERE word_id IN ({placeholders})",
                list(seen_gen),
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
