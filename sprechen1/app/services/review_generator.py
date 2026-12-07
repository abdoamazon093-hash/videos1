"""Groq-first (Gemini-fallback) generator & permanent SQLite cache for:
1. Smart 10-word review dialogues (`group_review_dialogues`)
2. Optional per-card difficult-word review sentences (`word_review_sentences`)

Never called in background loops — strictly on manual user request.
"""

from __future__ import annotations

import json
import logging
import os
import re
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
DEFAULT_GROQ_MODEL = os.getenv("GROQ_REVIEW_MODEL", "llama-3.3-70b-versatile").strip() or "llama-3.3-70b-versatile"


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


def _call_groq_json(prompt: str, system_prompt: str) -> Optional[Dict[str, Any]]:
    api_key = _resolve_groq_api_key()
    if not api_key:
        return None
    try:
        with httpx.Client(timeout=18.0) as client:
            resp = client.post(
                GROQ_CHAT_URL,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": DEFAULT_GROQ_MODEL,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.35,
                    "response_format": {"type": "json_object"},
                },
            )
        if resp.status_code != 200:
            logger.warning("Groq review request returned HTTP %s", resp.status_code)
            return None
        data = resp.json()
        raw_text = (
            data.get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
        )
        cleaned = _clean_json_output(raw_text)
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except Exception as exc:
        logger.warning("Groq review generation failed, will try fallback: %s", exc)
        return None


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
        raw_text, _ = generate_with_key_rotation(
            gemini_key,
            CANDIDATE_MODELS,
            lambda k: genai.Client(api_key=k, http_options=types.HttpOptions(timeout=15000)),
            contents=full_prompt,
            config=config,
            logger_obj=logger,
        )
    if not raw_text:
        return None
    parsed = json.loads(_clean_json_output(raw_text))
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

    if sort == "alpha_desc":
        ordered = sorted(all_rows, key=lambda r: _german_sort_key(r["word"]), reverse=True)
    elif sort == "original":
        ordered = list(all_rows)
    else:
        ordered = sorted(all_rows, key=lambda r: _german_sort_key(r["word"]))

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


def _serialize_word_review_row(row: Any, cached: bool = True) -> Dict[str, Any]:
    return {
        "word_id": row["word_id"],
        "doc_id": row["doc_id"],
        "sentence_de": row["sentence_de"],
        "sentence_ar": row["sentence_ar"],
        "recycled_words": json.loads(row["recycled_words_json"] or "[]"),
        "provider": row["provider"] or "",
        "created_at": row["created_at"],
        "cached": cached,
    }


def get_cached_word_review_sentences(doc_id: int) -> Dict[int, Dict[str, Any]]:
    with get_db() as conn:
        rows = conn.execute(
            "SELECT * FROM word_review_sentences WHERE doc_id = ?",
            (doc_id,),
        ).fetchall()
    return {int(r["word_id"]): _serialize_word_review_row(r, cached=True) for r in rows}


def get_or_create_word_review_sentence(
    word_id: int,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    if not force_refresh:
        with get_db() as conn:
            cached = conn.execute(
                "SELECT * FROM word_review_sentences WHERE word_id = ?",
                (word_id,),
            ).fetchone()
        if cached:
            return _serialize_word_review_row(cached, cached=True)

    with get_db() as conn:
        target = conn.execute(
            "SELECT id, document_id, word, arabic FROM vocabulary_words WHERE id = ?",
            (word_id,),
        ).fetchone()
    if not target:
        raise KeyError("Word not found")

    doc_id = int(target["document_id"])
    all_rows = _fetch_doc_words_with_progress(doc_id)
    pool = _pick_recycled_difficult_words(all_rows, exclude_ids={word_id}, limit=8)
    pool_by_id = {int(r["id"]): r for r in pool}
    pool_payload = [
        {"word_id": int(r["id"]), "headword": r["word"], "arabic": r["arabic"]}
        for r in pool
    ]

    system_prompt = (
        "Du bist ein erfahrener Deutschlehrer (B2). Bilde genau EINEN kurzen, "
        "natürlichen deutschen Alltagssatz (8-15 Wörter) mit klarer arabischer Übersetzung. "
        "Antworte AUSSCHLIESSLICH als valides JSON-Objekt."
    )
    user_prompt = (
        f"Zielwort (MUSS natürlich im Satz vorkommen): \"{target['word']}\" ({target['arabic']})\n"
        f"Kandidaten zur Wiederholung (wähle NUR 1 oder 2 Wörter aus, die wirklich natürlich in denselben Kontext passen; erzwinge nichts!):\n"
        f"{json.dumps(pool_payload, ensure_ascii=False)}\n\n"
        f"Regeln:\n"
        f"- Genau EIN kurzer, natürlicher Alltagssatz (8 bis 15 Wörter).\n"
        f"- Gib NUR dieses JSON zurück:\n"
        f'{{"sentence_de": "...", "sentence_ar": "...", '
        f'"used_candidates": [{{"word_id": 45, "headword": "...", "form_in_sentence": "..."}}]}}'
    )

    parsed, provider = _call_llm_json_groq_first(user_prompt, system_prompt)
    sentence_de = str(parsed.get("sentence_de") or "").strip()
    sentence_ar = str(parsed.get("sentence_ar") or "").strip()
    if not sentence_de:
        raise RuntimeError("Generated review sentence was empty.")

    raw_cands = parsed.get("used_candidates") if isinstance(parsed.get("used_candidates"), list) else []
    recycled_words: List[Dict[str, Any]] = []
    seen_ids = set()
    for cand in raw_cands:
        if not isinstance(cand, dict):
            continue
        try:
            cid = int(cand.get("word_id"))
        except Exception:
            continue
        if cid not in pool_by_id or cid in seen_ids:
            continue
        seen_ids.add(cid)
        form = str(cand.get("form_in_sentence") or pool_by_id[cid]["word"]).strip()
        recycled_words.append(
            {
                "word_id": cid,
                "headword": pool_by_id[cid]["word"],
                "arabic": pool_by_id[cid]["arabic"],
                "form_in_sentence": form,
            }
        )
        if len(recycled_words) >= 2:
            break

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

    return _serialize_word_review_row(saved, cached=False)
