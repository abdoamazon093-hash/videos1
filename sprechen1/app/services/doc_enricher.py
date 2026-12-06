"""
Resumable, single-flight background enrichment coordinator for Vocab Tutor (`sprechen1`).
Ensures newly uploaded documents (and legacy incomplete documents) receive full 3-stage enrichment:
  1. usage_meta_json (headword_usage_pct, quick_example, register, street_alternative)
  2. preposition_meta_json (fixed prepositions vs Akk/Dat pattern guide)
  3. synonym_meta_json (Schema v3 meaning_ar, POS lock, match_pct, same-sentence swap)
"""
import asyncio
import json
import logging
import threading
import time
from typing import Any, Dict, List

from app.db import get_db
from app.services.case_classifier import split_synonyms_and_case
from app.services.preposition_analyzer import (
    enrich_preposition_batch_ai,
    is_preposition_meta_valid_v3,
)
from app.services.synonym_analyzer import (
    SYNONYM_SCHEMA_VERSION,
    enrich_synonym_batch_ai,
    is_synonym_meta_valid,
)
from app.services.usage_analyzer import (
    enrich_usage_batch_ai,
    is_usage_meta_valid_v6,
    is_usage_meta_valid_v7,
)

logger = logging.getLogger("doc_enricher")

_JOBS_LOCK = threading.Lock()
_ACTIVE_JOBS: Dict[int, str] = {}  # doc_id -> "running" | "done"


def _clean_syn_list(raw_syn: str, raw_syn_list_json: str, word: str, is_verb: bool) -> List[str]:
    try:
        parsed_list = json.loads(raw_syn_list_json or "[]")
        if not isinstance(parsed_list, list):
            parsed_list = []
    except Exception:
        parsed_list = []
    _, cleaned, _ = split_synonyms_and_case(
        raw_synonym=raw_syn or "",
        raw_syn_list=parsed_list if parsed_list else None,
        word=word,
        is_verb=is_verb,
    )
    return cleaned


def get_document_enrichment_status(doc_id: int) -> Dict[str, Any]:
    """Computes live enrichment progress directly from SQLite plus single-flight job state."""
    with get_db() as conn:
        rows = conn.execute(
            """
            SELECT id, word, is_verb, synonym, synonym_list_json,
                   COALESCE(usage_meta_json, '') AS usage_meta_json,
                   COALESCE(preposition_meta_json, '') AS preposition_meta_json,
                   COALESCE(synonym_meta_json, '') AS synonym_meta_json
            FROM vocabulary_words
            WHERE document_id = ?
            """,
            (doc_id,),
        ).fetchall()

    total = len(rows)
    if total == 0:
        with _JOBS_LOCK:
            job_state = _ACTIVE_JOBS.get(doc_id, "done")
        return {
            "doc_id": doc_id,
            "total": 0,
            "usage_done": 0,
            "prep_done": 0,
            "synonym_done": 0,
            "pct": 100,
            "state": job_state,
        }

    usage_done = 0
    prep_done = 0
    synonym_done = 0

    for r in rows:
        word = r["word"]
        u_q = ""
        u_pos = ""
        if r["usage_meta_json"]:
            try:
                u_p = json.loads(r["usage_meta_json"])
                if is_usage_meta_valid_v6(u_p, word) and (u_p.get("headword_usage_pct") or 0) > 0:
                    usage_done += 1
                    u_q = str(u_p.get("quick_example") or "").strip()
                    u_pos = str(u_p.get("headword_pos") or "").strip()
            except Exception:
                pass

        if r["preposition_meta_json"]:
            try:
                p_p = json.loads(r["preposition_meta_json"])
                if is_preposition_meta_valid_v3(p_p):
                    prep_done += 1
            except Exception:
                pass

        syn_list = _clean_syn_list(r["synonym"], r["synonym_list_json"], word, bool(r["is_verb"]))
        if not syn_list:
            synonym_done += 1
        elif r["synonym_meta_json"]:
            try:
                s_p = json.loads(r["synonym_meta_json"])
                if is_synonym_meta_valid(
                    s_p,
                    syn_list,
                    headword=word,
                    headword_pos=u_pos,
                    quick_example=u_q,
                ):
                    synonym_done += 1
            except Exception:
                pass

    total_steps = total * 3
    done_steps = usage_done + prep_done + synonym_done
    pct = min(100, max(0, int((done_steps * 100) / total_steps))) if total_steps > 0 else 100

    with _JOBS_LOCK:
        active_state = _ACTIVE_JOBS.get(doc_id)
    state = "running" if active_state == "running" else "done"

    return {
        "doc_id": doc_id,
        "total": total,
        "usage_done": usage_done,
        "prep_done": prep_done,
        "synonym_done": synonym_done,
        "pct": pct,
        "state": state,
    }


def run_full_document_enrichment_sync(
    doc_id: int,
    batch_size: int = 12,
    delay_seconds: float = 1.5,
    upgrade_syn_to_v3: bool = False,
) -> Dict[str, Any]:
    """
    Runs paced, resumable 3-stage enrichment ONLY on missing/invalid items of doc_id,
    committing SQLite after every small batch. Safe to call directly in background or CLI.
    """
    with get_db() as conn:
        rows = conn.execute(
            """
            SELECT id, word, arabic, is_verb, synonym, synonym_list_json,
                   COALESCE(usage_meta_json, '') AS usage_meta_json,
                   COALESCE(preposition_meta_json, '') AS preposition_meta_json,
                   COALESCE(synonym_meta_json, '') AS synonym_meta_json
            FROM vocabulary_words
            WHERE document_id = ?
            ORDER BY id ASC
            """,
            (doc_id,),
        ).fetchall()

    # Stage 1: usage_meta + headword_usage_pct
    usage_queue: List[Dict[str, Any]] = []
    for r in rows:
        valid_u = False
        if r["usage_meta_json"]:
            try:
                parsed = json.loads(r["usage_meta_json"])
                valid_u = is_usage_meta_valid_v6(parsed, r["word"]) and (parsed.get("headword_usage_pct") or 0) > 0
            except Exception:
                valid_u = False
        if not valid_u:
            usage_queue.append({"id": r["id"], "word": r["word"], "arabic": r["arabic"]})

    usage_saved = 0
    for i in range(0, len(usage_queue), batch_size):
        chunk = usage_queue[i:i + batch_size]
        res = enrich_usage_batch_ai(chunk)
        if not res and delay_seconds > 0:
            time.sleep(min(4.0, delay_seconds * 2))
            res = enrich_usage_batch_ai(chunk)
        if res:
            with get_db() as conn:
                for wid, meta in res.items():
                    if isinstance(meta, dict) and is_usage_meta_valid_v6(meta, next((c["word"] for c in chunk if c["id"] == int(wid)), "")):
                        conn.execute(
                            "UPDATE vocabulary_words SET usage_meta_json = ? WHERE id = ?",
                            (json.dumps(meta, ensure_ascii=False), int(wid)),
                        )
                        usage_saved += 1
        if delay_seconds > 0 and i + batch_size < len(usage_queue):
            time.sleep(delay_seconds)

    # Stage 2: preposition_meta
    with get_db() as conn:
        rows_after_usage = conn.execute(
            """
            SELECT id, word, arabic, is_verb, synonym, synonym_list_json,
                   COALESCE(usage_meta_json, '') AS usage_meta_json,
                   COALESCE(preposition_meta_json, '') AS preposition_meta_json,
                   COALESCE(synonym_meta_json, '') AS synonym_meta_json
            FROM vocabulary_words
            WHERE document_id = ?
            ORDER BY id ASC
            """,
            (doc_id,),
        ).fetchall()

    prep_queue: List[Dict[str, Any]] = []
    for r in rows_after_usage:
        valid_p = False
        if r["preposition_meta_json"]:
            try:
                valid_p = is_preposition_meta_valid_v3(json.loads(r["preposition_meta_json"]))
            except Exception:
                valid_p = False
        if not valid_p:
            prep_queue.append({"id": r["id"], "word": r["word"], "arabic": r["arabic"]})

    prep_saved = 0
    for i in range(0, len(prep_queue), batch_size):
        chunk = prep_queue[i:i + batch_size]
        res = enrich_preposition_batch_ai(chunk)
        if not res and delay_seconds > 0:
            time.sleep(min(4.0, delay_seconds * 2))
            res = enrich_preposition_batch_ai(chunk)
        if res:
            with get_db() as conn:
                for wid, meta in res.items():
                    if isinstance(meta, dict) and is_preposition_meta_valid_v3(meta):
                        conn.execute(
                            "UPDATE vocabulary_words SET preposition_meta_json = ? WHERE id = ?",
                            (json.dumps(meta, ensure_ascii=False), int(wid)),
                        )
                        prep_saved += 1
        if delay_seconds > 0 and i + batch_size < len(prep_queue):
            time.sleep(delay_seconds)

    # Stage 3: synonym_meta (Schema v3 strict validation)
    syn_queue: List[Dict[str, Any]] = []
    syn_info: Dict[int, Dict[str, Any]] = {}
    for r in rows_after_usage:
        syn_list = _clean_syn_list(r["synonym"], r["synonym_list_json"], r["word"], bool(r["is_verb"]))
        if not syn_list:
            continue
        u_q = ""
        u_pos = ""
        if r["usage_meta_json"]:
            try:
                u_p = json.loads(r["usage_meta_json"])
                if is_usage_meta_valid_v7(u_p, r["word"]):
                    u_q = str(u_p.get("quick_example") or "").strip()
                    u_pos = str(u_p.get("headword_pos") or "").strip()
            except Exception:
                pass

        valid_s = False
        if r["synonym_meta_json"]:
            try:
                s_p = json.loads(r["synonym_meta_json"])
                valid_s = is_synonym_meta_valid(s_p, syn_list, headword=r["word"], headword_pos=u_pos, quick_example=u_q)
                if valid_s and upgrade_syn_to_v3:
                    valid_s = all(isinstance(x, dict) and x.get("schema_version") == SYNONYM_SCHEMA_VERSION for x in s_p)
            except Exception:
                valid_s = False

        if not valid_s:
            item = {
                "id": r["id"],
                "word": r["word"],
                "arabic": r["arabic"],
                "headword_pos": u_pos,
                "quick_example": u_q,
                "synonyms": syn_list,
            }
            syn_queue.append(item)
            syn_info[r["id"]] = item

    syn_saved = 0
    syn_batch = max(1, min(batch_size, 6))
    for i in range(0, len(syn_queue), syn_batch):
        chunk = syn_queue[i:i + syn_batch]
        res = enrich_synonym_batch_ai(chunk)
        if not res and delay_seconds > 0:
            time.sleep(min(4.0, delay_seconds * 2))
            res = enrich_synonym_batch_ai(chunk)
        if res:
            with get_db() as conn:
                for wid, meta_list in res.items():
                    info = syn_info.get(int(wid))
                    if info and is_synonym_meta_valid(
                        meta_list,
                        info["synonyms"],
                        headword=info["word"],
                        headword_pos=info["headword_pos"],
                        quick_example=info["quick_example"],
                    ):
                        conn.execute(
                            "UPDATE vocabulary_words SET synonym_meta_json = ? WHERE id = ?",
                            (json.dumps(meta_list, ensure_ascii=False), int(wid)),
                        )
                        syn_saved += 1
        if delay_seconds > 0 and i + syn_batch < len(syn_queue):
            time.sleep(delay_seconds)

    return {
        "doc_id": doc_id,
        "usage_saved": usage_saved,
        "prep_saved": prep_saved,
        "syn_saved": syn_saved,
    }


async def _background_enrich_job(doc_id: int) -> None:
    try:
        logger.info(f"[doc_enricher] Starting full background enrichment for doc_id={doc_id}")
        summary = await asyncio.to_thread(run_full_document_enrichment_sync, doc_id, 12, 1.5)
        logger.info(f"[doc_enricher] Finished doc_id={doc_id}: {summary}")
    except Exception as exc:
        logger.warning(f"[doc_enricher] Background enrichment error for doc_id={doc_id}: {exc}")
    finally:
        with _JOBS_LOCK:
            _ACTIVE_JOBS[doc_id] = "done"


def schedule_document_enrichment(doc_id: int) -> bool:
    """Schedules single-flight non-blocking full enrichment for doc_id."""
    with _JOBS_LOCK:
        if _ACTIVE_JOBS.get(doc_id) == "running":
            return False
        _ACTIVE_JOBS[doc_id] = "running"

    try:
        loop = asyncio.get_running_loop()
        loop.create_task(_background_enrich_job(doc_id))
        return True
    except RuntimeError:
        t = threading.Thread(
            target=lambda: _run_thread_fallback(doc_id),
            daemon=True,
        )
        t.start()
        return True


def _run_thread_fallback(doc_id: int) -> None:
    try:
        run_full_document_enrichment_sync(doc_id, 12, 1.5)
    finally:
        with _JOBS_LOCK:
            _ACTIVE_JOBS[doc_id] = "done"
