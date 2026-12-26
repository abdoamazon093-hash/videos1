import re
import json
import asyncio
import logging
from typing import Optional, List, Dict, Any
from fastapi import APIRouter, Body, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from app.config import COACH_URL
from app.db import get_db
from app.services.case_classifier import classify_case, split_synonyms_and_case
from app.services.example_generator import generate_ai_example
from app.services.fast_media import get_or_create_tts_audio, quick_translate_de_to_ar, translate_text_fast
from app.services.gemini_keys import GeminiRateLimitError
from app.services.glossar_importer import summarize_glossar_sections
from app.services.glossar_enricher import enrich_glossar_words_with_groq
from app.services.review_generator import (
    generate_missing_clip_sentences,
    get_cached_group_reviews,
    get_cached_word_review_sentences,
    get_or_create_group_review,
    get_or_create_word_review_sentence,
    get_or_create_word_review_sentences_batch,
    get_review_sentence_stats,
    get_rotation_pool,
)

router = APIRouter(prefix="/api", tags=["vocabulary"])
logger = logging.getLogger(__name__)


class GenerateExampleRequest(BaseModel):
    word: str
    meaning: Optional[str] = ""
    level: Optional[str] = "B2"
    previousExamples: Optional[List[str]] = []


class CustomExampleRequest(BaseModel):
    de: str
    ar: Optional[str] = ""


class WordSpecialUpdateRequest(BaseModel):
    is_special: Optional[bool] = None


class SyncSpecialFromClipRequest(BaseModel):
    text: Optional[str] = ""
    is_special: bool = False
    clear_all: bool = False


class BulkProgressSync(BaseModel):
    learned_ids: List[int] = []
    review_ids: List[int] = []


class GroupReviewGenerateRequest(BaseModel):
    word_ids: Optional[List[int]] = None
    sort: Optional[str] = "alpha"


class BatchReviewSentencesRequest(BaseModel):
    word_ids: List[int]
    force_refresh: bool = False
    sort: Optional[str] = "alpha"


class GenerateMissingClipsRequest(BaseModel):
    clip_key: Optional[str] = None
    force: bool = False
    doc_id: int = 1


class EnrichSectionBatchRequest(BaseModel):
    exam_unit: str = ""
    skill: str = ""
    teil: str = ""
    word_ids: Optional[List[int]] = None
    mode: str = "missing"
    limit: int = 8
    chunk_size: int = 4


class EnrichSingleCardRequest(BaseModel):
    force: bool = True


def _serialize_vocab_word_row(
    r: Any,
    ex_map: Dict[int, List[Dict[str, str]]],
    *,
    is_clip_doc: bool,
    is_usage_meta_valid_v6: Any,
    is_preposition_meta_valid_v3: Any,
    is_synonym_meta_valid: Any,
    tip_re: Any,
) -> Dict[str, Any]:
    wid = r["id"]
    keys = r.keys()
    is_v = bool(r["is_verb"])
    raw_syn_list = json.loads(r["synonym_list_json"] or "[]")
    clean_syn_str, syn_list, c_case = split_synonyms_and_case(
        raw_synonym=r["synonym"],
        raw_syn_list=raw_syn_list,
        word=r["word"],
        is_verb=is_v,
        explicit_case=r["grammatical_case"] if "grammatical_case" in keys else "",
    )
    raw_usage = r["usage_meta_json"] if "usage_meta_json" in keys else ""
    usage_meta = None
    if raw_usage:
        try:
            parsed_usage = json.loads(raw_usage)
            if is_usage_meta_valid_v6(parsed_usage, r["word"]):
                usage_meta = parsed_usage
        except Exception:
            usage_meta = None
    raw_prep = r["preposition_meta_json"] if "preposition_meta_json" in keys else ""
    preposition_meta = None
    if raw_prep:
        try:
            parsed_prep = json.loads(raw_prep)
            if is_preposition_meta_valid_v3(parsed_prep):
                if parsed_prep.get("pattern_tip_ar"):
                    tip = tip_re.sub(r"([\u0600-\u06FF])([A-Za-zÄÖÜäöüß])", r"\1 \2", str(parsed_prep["pattern_tip_ar"]))
                    tip = tip_re.sub(r"([A-Za-zÄÖÜäöüß])([\u0600-\u06FF])", r"\1 \2", tip)
                    parsed_prep["pattern_tip_ar"] = tip_re.sub(r"\bspruch\s+haben\b", "Anspruch haben", tip, flags=tip_re.IGNORECASE)
                preposition_meta = parsed_prep
        except Exception:
            preposition_meta = None
    raw_deep = r["deep_explain_json"] if "deep_explain_json" in keys else ""
    deep_explain = None
    if raw_deep:
        try:
            deep_explain = json.loads(raw_deep)
        except Exception:
            deep_explain = None
    raw_syn_meta = r["synonym_meta_json"] if "synonym_meta_json" in keys else ""
    synonym_meta = None
    if raw_syn_meta and syn_list:
        try:
            parsed_syn_meta = json.loads(raw_syn_meta)
            u_q = usage_meta.get("quick_example", "") if isinstance(usage_meta, dict) else ""
            u_pos = usage_meta.get("headword_pos", "") if isinstance(usage_meta, dict) else ""
            if is_synonym_meta_valid(
                parsed_syn_meta,
                syn_list,
                headword=r["word"],
                headword_pos=u_pos,
                quick_example=u_q,
            ):
                synonym_meta = parsed_syn_meta
        except Exception:
            synonym_meta = None

    extra_meanings_ar: List[str] = []
    if "extra_meanings_ar_json" in keys and r["extra_meanings_ar_json"]:
        try:
            parsed_em = json.loads(r["extra_meanings_ar_json"])
            if isinstance(parsed_em, list):
                extra_meanings_ar = [str(x).strip() for x in parsed_em if str(x).strip()]
        except Exception:
            extra_meanings_ar = []

    rich_card = None
    if "rich_card_json" in keys and r["rich_card_json"]:
        try:
            parsed_rc = json.loads(r["rich_card_json"])
            if isinstance(parsed_rc, dict):
                rich_card = parsed_rc
        except Exception:
            rich_card = None

    w_str = r["word"] or ""
    non_sep_parts = {"der", "die", "das", "ein", "eine", "einer", "eines", "einem", "einen", "dem", "den", "des", "und", "oder", "bzw", "man", "frau"}
    sep_matches = re.findall(r"\b([a-zäöüß]{2,8})/([a-zäöüß]{3,})\b", w_str)
    is_separable = any(l not in non_sep_parts and rt not in non_sep_parts for l, rt in sep_matches)

    return {
        "id": wid,
        "document_id": r["document_id"],
        "page": r["page_number"],
        "word": w_str,
        "spokenWord": r["spoken_word"],
        "youglishQuery": r["youglish_query"],
        "arabic": r["arabic"],
        "synonym": clean_syn_str,
        "synonymList": syn_list,
        "synonym_meta": synonym_meta,
        "grammatical_case": c_case,
        "is_verb": is_v,
        "is_separable": is_separable,
        "perfekt": r["perfekt"] or "",
        "praeteritum": r["praeteritum"] or "" if "praeteritum" in keys else "",
        "is_learned": bool(r["is_learned"]),
        "is_review": bool(r["is_review"]),
        "is_special": bool(r["is_special"]) if "is_special" in keys else False,
        "from_clipboard": is_clip_doc,
        "usage_meta": usage_meta,
        "preposition_meta": preposition_meta,
        "deep_explain": deep_explain,
        "custom_example_de": r["custom_example_de"],
        "custom_example_ar": r["custom_example_ar"],
        "examples": ex_map.get(wid, []),
        "exam_unit": r["exam_unit"] or "" if "exam_unit" in keys else "",
        "skill": r["skill"] or "" if "skill" in keys else "",
        "teil": r["teil"] or "" if "teil" in keys else "",
        "book_page": r["book_page"] or "" if "book_page" in keys else "",
        "extra_meanings_ar": extra_meanings_ar,
        "grammar_note": r["grammar_note"] or "" if "grammar_note" in keys else "",
        "rich_card": rich_card,
    }


def german_sort_key(text: str):
    """
    Standard German DIN 5007-1 alphabetical sort key.
    Handles German umlauts (ä->a, ö->o, ü->u, ß->ss), strips articles & reflexive 'sich'.
    """
    t = (text or "").lower().strip()
    for art in ["der ", "die ", "das "]:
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


@router.get("/documents/{document_id}/words")
def get_document_words(
    document_id: int,
    page: Optional[str] = Query("all"),
    status: Optional[str] = Query("all"),
    sort: Optional[str] = Query("alpha"),
    q: Optional[str] = Query(""),
    exam_unit: Optional[str] = Query("all"),
    skill: Optional[str] = Query("all"),
    teil: Optional[str] = Query("all"),
):
    """
    Returns vocabulary words for a given document with filtering & sorting:
    - sort: 'alpha' (A-Z starting from 1, default), 'alpha_desc' (Z-A), 'original' (document order)
    - page: 'all' or specific page number
    - status: 'all', 'verbs', 'learned', 'review', 'unlearned'
    - exam_unit / skill / teil: Glossar hierarchy filters ('all' or specific section)
    - q: search query across word, spoken_word, arabic, synonym, perfekt, section, or word number
    """
    with get_db() as conn:
        doc = conn.execute("SELECT * FROM documents WHERE id = ?", (document_id,)).fetchone()
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found")

        doc_dict = dict(doc)
        doc_format = doc_dict.get("doc_format") or "standard"

        sql = """
            SELECT w.*, 
                   COALESCE(p.is_learned, 0) as is_learned,
                   COALESCE(p.is_review, 0) as is_review,
                   p.custom_example_de,
                   p.custom_example_ar
            FROM vocabulary_words w
            LEFT JOIN user_progress p ON w.id = p.word_id
            WHERE w.document_id = ?
            ORDER BY w.page_number ASC, w.id ASC
        """
        words_rows = conn.execute(sql, (document_id,)).fetchall()

        if not words_rows:
            return {
                "document": doc_dict,
                "doc_format": doc_format,
                "glossar_sections": None,
                "words": [],
                "total_count": 0,
            }

        word_ids = [r["id"] for r in words_rows]
        placeholders = ",".join("?" for _ in word_ids)
        ex_rows = conn.execute(f"""
            SELECT word_id, tag, de_sentence, ar_sentence
            FROM word_examples
            WHERE word_id IN ({placeholders})
            ORDER BY word_id, order_index
        """, word_ids).fetchall()

        ex_map = {}
        for e in ex_rows:
            wid = e["word_id"]
            if wid not in ex_map:
                ex_map[wid] = []
            ex_map[wid].append({
                "tag": e["tag"],
                "de": e["de_sentence"],
                "ar": e["ar_sentence"]
            })

        from app.services.usage_analyzer import is_usage_meta_valid_v6
        from app.services.preposition_analyzer import is_preposition_meta_valid_v3
        from app.services.synonym_analyzer import is_synonym_meta_valid
        import re as _re_tip

        is_clip_doc = bool(doc["filename"] == "__smart_clipboard__" or doc["file_type"] == "clipboard")
        all_items = [
            _serialize_vocab_word_row(
                r,
                ex_map,
                is_clip_doc=is_clip_doc,
                is_usage_meta_valid_v6=is_usage_meta_valid_v6,
                is_preposition_meta_valid_v3=is_preposition_meta_valid_v3,
                is_synonym_meta_valid=is_synonym_meta_valid,
                tip_re=_re_tip,
            )
            for r in words_rows
        ]

        glossar_sections = None
        if doc_format == "glossar" or any(it.get("exam_unit") or it.get("skill") for it in all_items):
            if doc_format == "standard" and any(it.get("exam_unit") for it in all_items):
                doc_format = "glossar"
            glossar_sections = summarize_glossar_sections(all_items)

        # Apply sorting and numbering
        if sort == "akk_only":
            all_items = [it for it in all_items if it["grammatical_case"] == "akk"]
            all_items.sort(key=lambda x: german_sort_key(x["word"]))
            for idx, it in enumerate(all_items, 1):
                it["page_word_num"] = idx
                it["alpha_num"] = idx
        elif sort == "dat_only":
            all_items = [it for it in all_items if it["grammatical_case"] == "dat"]
            all_items.sort(key=lambda x: german_sort_key(x["word"]))
            for idx, it in enumerate(all_items, 1):
                it["page_word_num"] = idx
                it["alpha_num"] = idx
        elif sort == "both_only":
            all_items = [it for it in all_items if it["grammatical_case"] == "both"]
            all_items.sort(key=lambda x: german_sort_key(x["word"]))
            for idx, it in enumerate(all_items, 1):
                it["page_word_num"] = idx
                it["alpha_num"] = idx
        elif sort == "akk_then_dat":
            case_rank = {"akk": 0, "both": 1, "dat": 2, "none": 3}
            all_items.sort(key=lambda x: (case_rank.get(x["grammatical_case"], 3), german_sort_key(x["word"])))
            for idx, it in enumerate(all_items, 1):
                it["page_word_num"] = idx
                it["alpha_num"] = idx
        elif sort == "original":
            all_items.sort(key=lambda x: (x["page"], x["id"]))
            p_counters = {}
            for it in all_items:
                p = it["page"]
                p_counters[p] = p_counters.get(p, 0) + 1
                it["page_word_num"] = p_counters[p]
                it["alpha_num"] = p_counters[p]
        elif sort == "alpha_desc":
            all_items.sort(key=lambda x: german_sort_key(x["word"]), reverse=True)
            for idx, it in enumerate(all_items, 1):
                it["page_word_num"] = idx
                it["alpha_num"] = idx
        else: # default: "alpha"
            all_items.sort(key=lambda x: german_sort_key(x["word"]))
            for idx, it in enumerate(all_items, 1):
                it["page_word_num"] = idx
                it["alpha_num"] = idx

        # If a single page is requested:
        if page != "all" and page.isdigit():
            target_p = int(page)
            filtered_items = [it for it in all_items if it["page"] == target_p]
            if sort == "original":
                for idx, it in enumerate(filtered_items, 1):
                    it["page_word_num"] = idx
        else:
            filtered_items = all_items

        # Glossar structured hierarchy filtering
        if exam_unit and exam_unit != "all":
            eu_low = exam_unit.strip().lower()
            filtered_items = [it for it in filtered_items if (it.get("exam_unit") or "").strip().lower() == eu_low]
        if skill and skill != "all":
            sk_low = skill.strip().lower()
            filtered_items = [it for it in filtered_items if (it.get("skill") or "").strip().lower() == sk_low]
        if teil and teil != "all":
            tl_low = teil.strip().lower()
            filtered_items = [it for it in filtered_items if (it.get("teil") or "").strip().lower() == tl_low]

        if status == "verbs":
            filtered_items = [it for it in filtered_items if it["is_verb"] or it["perfekt"]]
        elif status == "learned":
            filtered_items = [it for it in filtered_items if it["is_learned"]]
        elif status == "review":
            filtered_items = [it for it in filtered_items if it["is_review"]]
        elif status == "unlearned":
            filtered_items = [it for it in filtered_items if not it["is_learned"]]
        elif status == "akk":
            filtered_items = [it for it in filtered_items if it["grammatical_case"] in ("akk", "both")]
        elif status == "dat":
            filtered_items = [it for it in filtered_items if it["grammatical_case"] in ("dat", "both")]
        elif status == "both":
            filtered_items = [it for it in filtered_items if it["grammatical_case"] == "both"]

        if q and q.strip():
            q_clean = q.strip().lower().replace("#", "")
            filtered_items = [
                it for it in filtered_items
                if q_clean in it["word"].lower()
                or q_clean in it["spokenWord"].lower()
                or q_clean in it["arabic"].lower()
                or q_clean in it["synonym"].lower()
                or q_clean in it["perfekt"].lower()
                or q_clean in (it.get("grammar_note") or "").lower()
                or q_clean in (it.get("exam_unit") or "").lower()
                or q_clean in (it.get("skill") or "").lower()
                or q_clean in (it.get("teil") or "").lower()
                or any(q_clean in em.lower() for em in (it.get("extra_meanings_ar") or []))
                or str(it["page_word_num"]) == q_clean
                or str(it["id"]) == q_clean
            ]

        return {
            "document": doc_dict,
            "doc_format": doc_format,
            "glossar_sections": glossar_sections,
            "words": filtered_items,
            "total_count": len(filtered_items)
        }


def _fetch_serialized_words_by_ids(conn: Any, document_id: int, word_ids: List[int]) -> List[Dict[str, Any]]:
    if not word_ids:
        return []
    doc = conn.execute("SELECT * FROM documents WHERE id = ?", (document_id,)).fetchone()
    if not doc:
        return []
    is_clip_doc = bool(doc["filename"] == "__smart_clipboard__" or doc["file_type"] == "clipboard")
    placeholders = ",".join("?" for _ in word_ids)
    rows = conn.execute(
        f"""
        SELECT w.*,
               COALESCE(p.is_learned, 0) as is_learned,
               COALESCE(p.is_review, 0) as is_review,
               p.custom_example_de,
               p.custom_example_ar
        FROM vocabulary_words w
        LEFT JOIN user_progress p ON w.id = p.word_id
        WHERE w.id IN ({placeholders})
        """,
        word_ids,
    ).fetchall()
    ex_rows = conn.execute(
        f"""
        SELECT word_id, tag, de_sentence, ar_sentence
        FROM word_examples
        WHERE word_id IN ({placeholders})
        ORDER BY word_id, order_index
        """,
        word_ids,
    ).fetchall()
    ex_map: Dict[int, List[Dict[str, str]]] = {}
    for e in ex_rows:
        ex_map.setdefault(e["word_id"], []).append({
            "tag": e["tag"],
            "de": e["de_sentence"],
            "ar": e["ar_sentence"],
        })

    from app.services.usage_analyzer import is_usage_meta_valid_v6
    from app.services.preposition_analyzer import is_preposition_meta_valid_v3
    from app.services.synonym_analyzer import is_synonym_meta_valid
    import re as _re_tip

    by_id = {}
    for r in rows:
        item = _serialize_vocab_word_row(
            r,
            ex_map,
            is_clip_doc=is_clip_doc,
            is_usage_meta_valid_v6=is_usage_meta_valid_v6,
            is_preposition_meta_valid_v3=is_preposition_meta_valid_v3,
            is_synonym_meta_valid=is_synonym_meta_valid,
            tip_re=_re_tip,
        )
        by_id[item["id"]] = item
    return [by_id[wid] for wid in word_ids if wid in by_id]


@router.post("/words/{word_id}/enrich-rich")
def enrich_single_word_rich(
    word_id: int,
    payload: EnrichSingleCardRequest = Body(default_factory=EnrichSingleCardRequest),
):
    """Enrich or re-audit a single Vocab Tutor / Glossar word via Groq ONLY (zero Gemini)."""
    with get_db() as conn:
        row = conn.execute("SELECT * FROM vocabulary_words WHERE id = ?", (word_id,)).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Word not found")

        row_dict = dict(row)
        if not payload.force and row_dict.get("arabic") and row_dict.get("rich_card_json"):
            items = _fetch_serialized_words_by_ids(conn, int(row_dict["document_id"]), [word_id])
            return {"status": "ok", "word": items[0] if items else None, "cached": True}

        res = enrich_glossar_words_with_groq(conn, [row_dict], chunk_size=1)
        if res["status"] == "rate_limited":
            retry_sec = int(res.get("retry_after_sec") or 0)
            return JSONResponse(
                status_code=429,
                content={
                    "status": "rate_limited",
                    "detail": res.get("error") or "Rate limited",
                    "retry_after_sec": retry_sec,
                    "limit_type": res.get("limit_type") or "unknown",
                },
                headers={"Retry-After": str(retry_sec)} if retry_sec > 0 else {},
            )
        if res["status"] == "missing_key":
            raise HTTPException(status_code=503, detail=res.get("error") or "GROQ_API_KEY missing")
        if res["enriched_count"] == 0:
            raise HTTPException(status_code=502, detail=res.get("error") or "Failed to enrich card via Groq")

        items = _fetch_serialized_words_by_ids(conn, int(row_dict["document_id"]), [word_id])
        return {"status": "ok", "word": items[0] if items else None}


@router.post("/documents/{document_id}/enrich-section-batch")
def enrich_document_section_batch(
    document_id: int,
    payload: EnrichSectionBatchRequest = Body(default_factory=EnrichSectionBatchRequest),
):
    """
    Rate-limit-resilient, section-scoped Groq rich-card enrichment for Glossar
    sections (`Modelltest / Skill / Teil`) or explicit `word_ids`. ZERO Gemini calls.
    """
    with get_db() as conn:
        doc = conn.execute("SELECT id FROM documents WHERE id = ?", (document_id,)).fetchone()
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found")

        clauses = ["document_id = ?"]
        params: List[Any] = [document_id]

        if payload.word_ids:
            clean_ids = [int(wid) for wid in payload.word_ids if int(wid) > 0][:60]
            if not clean_ids:
                return {"status": "ok", "enriched_count": 0, "remaining_count": 0, "items": []}
            ph = ",".join("?" for _ in clean_ids)
            clauses.append(f"id IN ({ph})")
            params.extend(clean_ids)
        else:
            if payload.exam_unit and payload.exam_unit != "all":
                clauses.append("LOWER(COALESCE(exam_unit, '')) = LOWER(?)")
                params.append(payload.exam_unit.strip())
            if payload.skill and payload.skill != "all":
                clauses.append("LOWER(COALESCE(skill, '')) = LOWER(?)")
                params.append(payload.skill.strip())
            if payload.teil and payload.teil != "all":
                clauses.append("LOWER(COALESCE(teil, '')) = LOWER(?)")
                params.append(payload.teil.strip())

        if (payload.mode or "missing") != "reaudit" and not payload.word_ids:
            clauses.append("(COALESCE(TRIM(arabic), '') = '' OR COALESCE(TRIM(rich_card_json), '') = '')")

        limit_n = max(1, min(60, int(payload.limit or 8)))
        where_sql = " AND ".join(clauses)
        rows = conn.execute(
            f"""
            SELECT * FROM vocabulary_words
            WHERE {where_sql}
            ORDER BY CASE WHEN COALESCE(TRIM(arabic), '') = '' THEN 0 ELSE 1 END, page_number ASC, id ASC
            LIMIT ?
            """,
            (*params, limit_n),
        ).fetchall()

        if not rows:
            return {
                "status": "ok",
                "enriched_count": 0,
                "failed_count": 0,
                "remaining_count": 0,
                "items": [],
            }

        res = enrich_glossar_words_with_groq(
            conn,
            [dict(r) for r in rows],
            chunk_size=max(1, min(6, int(payload.chunk_size or 4))),
        )
        updated_ids = [int(it["id"]) for it in (res.get("items") or []) if it.get("id")]
        serialized_items = _fetch_serialized_words_by_ids(conn, document_id, updated_ids)

        if res["status"] == "rate_limited" and len(serialized_items) == 0:
            retry_sec = int(res.get("retry_after_sec") or 0)
            return JSONResponse(
                status_code=429,
                content={
                    "status": "rate_limited",
                    "detail": res.get("error") or "Rate limited",
                    "retry_after_sec": retry_sec,
                    "limit_type": res.get("limit_type") or "unknown",
                    "enriched_count": 0,
                    "remaining_count": int(res.get("remaining_count") or len(rows)),
                    "items": [],
                },
                headers={"Retry-After": str(retry_sec)} if retry_sec > 0 else {},
            )

        if res["status"] == "missing_key":
            raise HTTPException(status_code=503, detail=res.get("error") or "GROQ_API_KEY missing")

        return {
            "status": res["status"],
            "partial": bool(res["status"] == "rate_limited" and len(serialized_items) > 0),
            "retry_after_sec": int(res.get("retry_after_sec") or 0),
            "limit_type": str(res.get("limit_type") or "unknown"),
            "error": res.get("error") or "",
            "enriched_count": len(serialized_items),
            "failed_count": int(res.get("failed_count") or 0),
            "remaining_count": int(res.get("remaining_count") or 0),
            "items": serialized_items,
        }


@router.post("/words/{word_id}/learned")
def toggle_learned(word_id: int, state: Optional[bool] = Query(None)):
    with get_db() as conn:
        prog = conn.execute("SELECT * FROM user_progress WHERE word_id = ?", (word_id,)).fetchone()
        if state is not None:
            new_val = 1 if state else 0
        elif prog:
            new_val = 0 if prog["is_learned"] else 1
        else:
            new_val = 1

        if prog:
            conn.execute("UPDATE user_progress SET is_learned = ?, updated_at = CURRENT_TIMESTAMP WHERE word_id = ?", (new_val, word_id))
        else:
            conn.execute("INSERT INTO user_progress (word_id, is_learned, is_review) VALUES (?, ?, 0)", (word_id, new_val))
        return {"word_id": word_id, "is_learned": bool(new_val)}


@router.post("/words/{word_id}/review")
def toggle_review(word_id: int, state: Optional[bool] = Query(None)):
    with get_db() as conn:
        prog = conn.execute("SELECT * FROM user_progress WHERE word_id = ?", (word_id,)).fetchone()
        if state is not None:
            new_val = 1 if state else 0
        elif prog:
            new_val = 0 if prog["is_review"] else 1
        else:
            new_val = 1

        if prog:
            conn.execute("UPDATE user_progress SET is_review = ?, updated_at = CURRENT_TIMESTAMP WHERE word_id = ?", (new_val, word_id))
        else:
            conn.execute("INSERT INTO user_progress (word_id, is_learned, is_review) VALUES (?, 0, ?)", (word_id, new_val))
        return {"word_id": word_id, "is_review": bool(new_val)}


def _normalize_german_key(val: str) -> str:
    return (val or "").replace("/", "").strip().lower()


@router.post("/words/{word_id}/special")
def toggle_word_special(
    word_id: int,
    state: Optional[bool] = Query(None),
    payload: Optional[WordSpecialUpdateRequest] = None,
):
    """Persists is_special on vocabulary_words (and any matching duplicate words across docs)."""
    with get_db() as conn:
        row = conn.execute(
            "SELECT id, word, spoken_word, COALESCE(is_special, 0) AS is_special FROM vocabulary_words WHERE id = ?",
            (word_id,),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Word not found")

        desired = state if state is not None else (payload.is_special if payload is not None else None)
        new_val = (0 if row["is_special"] else 1) if desired is None else (1 if desired else 0)

        w_lower = (row["word"] or "").strip().lower()
        sw_lower = (row["spoken_word"] or "").strip().lower()
        norm_key = _normalize_german_key(row["spoken_word"] or row["word"])

        conn.execute(
            """
            UPDATE vocabulary_words
            SET is_special = ?
            WHERE id = ?
               OR lower(word) = ?
               OR lower(spoken_word) = ?
               OR replace(lower(word), '/', '') = ?
               OR replace(lower(spoken_word), '/', '') = ?
            """,
            (new_val, word_id, w_lower, sw_lower, norm_key, norm_key),
        )
        return {
            "word_id": word_id,
            "word": row["word"],
            "spoken_word": row["spoken_word"],
            "is_special": bool(new_val),
        }


@router.post("/vocab/sync-special")
def sync_special_from_clip(payload: SyncSpecialFromClipRequest):
    """Receives is_special sync updates from German Coach / shared Clipboard."""
    with get_db() as conn:
        if payload.clear_all:
            cur = conn.execute("UPDATE vocabulary_words SET is_special = 0 WHERE COALESCE(is_special, 0) != 0")
            return {"status": "ok", "updated": cur.rowcount, "is_special": False}

        raw = (payload.text or "").strip()
        if not raw:
            return {"status": "ok", "updated": 0, "is_special": bool(payload.is_special)}

        raw_lower = raw.lower()
        norm_key = _normalize_german_key(raw)
        val = 1 if payload.is_special else 0
        cur = conn.execute(
            """
            UPDATE vocabulary_words
            SET is_special = ?
            WHERE lower(word) = ?
               OR lower(spoken_word) = ?
               OR replace(lower(word), '/', '') = ?
               OR replace(lower(spoken_word), '/', '') = ?
            """,
            (val, raw_lower, raw_lower, norm_key, norm_key),
        )
        return {"status": "ok", "updated": cur.rowcount, "is_special": bool(payload.is_special)}


@router.post("/words/{word_id}/custom-example")
def set_custom_example(word_id: int, payload: CustomExampleRequest):
    with get_db() as conn:
        prog = conn.execute("SELECT * FROM user_progress WHERE word_id = ?", (word_id,)).fetchone()
        if prog:
            conn.execute("""
                UPDATE user_progress
                SET custom_example_de = ?, custom_example_ar = ?, updated_at = CURRENT_TIMESTAMP
                WHERE word_id = ?
            """, (payload.de.strip(), (payload.ar or "").strip(), word_id))
        else:
            conn.execute("""
                INSERT INTO user_progress (word_id, is_learned, is_review, custom_example_de, custom_example_ar)
                VALUES (?, 0, 0, ?, ?)
            """, (word_id, payload.de.strip(), (payload.ar or "").strip()))
        return {"status": "success", "word_id": word_id, "custom_example_de": payload.de, "custom_example_ar": payload.ar}


@router.post("/documents/{document_id}/reset-progress")
def reset_progress(document_id: int):
    with get_db() as conn:
        conn.execute("""
            DELETE FROM user_progress 
            WHERE word_id IN (SELECT id FROM vocabulary_words WHERE document_id = ?)
        """, (document_id,))
        return {"status": "success", "message": f"Progress reset for document {document_id}"}


@router.post("/documents/{document_id}/clear-review")
def clear_document_review(document_id: int):
    """Clears all review marks for words in the specified document."""
    with get_db() as conn:
        conn.execute("""
            UPDATE user_progress 
            SET is_review = 0, updated_at = CURRENT_TIMESTAMP
            WHERE word_id IN (SELECT id FROM vocabulary_words WHERE document_id = ?)
        """, (document_id,))
        return {"status": "success", "message": f"Review list cleared for document {document_id}"}


@router.post("/documents/{document_id}/sync-progress")
def sync_document_progress(document_id: int, payload: BulkProgressSync):
    """Synchronizes client-side localStorage progress into SQLite."""
    with get_db() as conn:
        doc_words = set(r["id"] for r in conn.execute("SELECT id FROM vocabulary_words WHERE document_id = ?", (document_id,)).fetchall())
        for wid in payload.learned_ids:
            if wid in doc_words:
                conn.execute("""
                    INSERT INTO user_progress (word_id, is_learned, is_review)
                    VALUES (?, 1, 0)
                    ON CONFLICT(word_id) DO UPDATE SET is_learned = 1, updated_at = CURRENT_TIMESTAMP
                """, (wid,))
        for wid in payload.review_ids:
            if wid in doc_words:
                conn.execute("""
                    INSERT INTO user_progress (word_id, is_learned, is_review)
                    VALUES (?, 0, 1)
                    ON CONFLICT(word_id) DO UPDATE SET is_review = 1, updated_at = CURRENT_TIMESTAMP
                """, (wid,))
        return {"status": "success", "synced_learned": len(payload.learned_ids), "synced_review": len(payload.review_ids)}


@router.post("/documents/{document_id}/mark-all-learned")
def mark_all_learned(document_id: int):
    with get_db() as conn:
        words = conn.execute("SELECT id FROM vocabulary_words WHERE document_id = ?", (document_id,)).fetchall()
        for w in words:
            conn.execute("""
                INSERT INTO user_progress (word_id, is_learned, is_review)
                VALUES (?, 1, 0)
                ON CONFLICT(word_id) DO UPDATE SET is_learned = 1, updated_at = CURRENT_TIMESTAMP
            """, (w["id"],))
        return {"status": "success", "marked_count": len(words)}


@router.post("/vocab/generate-example")
def api_generate_example(payload: GenerateExampleRequest):
    """Generates an authentic German contextual example for a word at a specific CEFR level using Gemini."""
    try:
        return generate_ai_example(
            word=payload.word,
            meaning=payload.meaning or "",
            level=payload.level or "B2",
            previous_examples=payload.previousExamples or [],
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except RuntimeError as re:
        logger.error(f"Generate example runtime failure: {re}")
        raise HTTPException(status_code=503, detail=str(re))
    except Exception as e:
        logger.error(f"Unexpected error in api_generate_example: {e}")
        raise HTTPException(status_code=500, detail="Failed to generate example sentence.")


class WordLookupRequest(BaseModel):
    word: str


@router.post("/word")
async def api_word_lookup(payload: WordLookupRequest):
    """
    Looks up a German word or phrase meaning in the local vocabulary database,
    or falls back to the dynamic German Coach dictionary API.
    """
    clean_word = payload.word.strip()
    if not clean_word:
        raise HTTPException(status_code=400, detail="Word cannot be empty")

    clean_lower = clean_word.lower()

    # 1. Check local vocabulary database
    try:
        with get_db() as conn:
            row = conn.execute(
                """
                SELECT word, spoken_word, arabic
                FROM vocabulary_words
                WHERE lower(word) = ? OR lower(spoken_word) = ?
                LIMIT 1
                """,
                (clean_lower, clean_lower)
            ).fetchone()

            if row:
                return {
                    "word": clean_word,
                    "german_word": row["word"] or row["spoken_word"],
                    "arabic_meaning": row["arabic"],
                    "cached": True
                }
    except Exception as dbe:
        logger.warning(f"Local vocab db lookup failed for {clean_word}: {dbe}")

    # 2. Fast Tier 1 (SQLite translation_cache) + Tier 2 (non-Gemini quick translate)
    try:
        fast_res = await quick_translate_de_to_ar(clean_word)
        if fast_res.get("arabic_meaning"):
            return {
                "word": clean_word,
                "german_word": clean_word,
                "arabic_meaning": fast_res["arabic_meaning"],
                "cached": bool(fast_res.get("cached")),
                "source": fast_res.get("source", "quick_translate"),
                "elapsed_ms": fast_res.get("elapsed_ms", 0),
            }
    except Exception as fe:
        logger.warning(f"Fast word lookup fallback error for {clean_word}: {fe}")

    # 3. Last-resort fallback to dynamic German Coach dictionary if available
    from app.services.gemini_keys import RATE_LIMIT_ARABIC_MSG, live_request_guard
    try:
        import httpx
        from app.main import _resolve_coach_url
        with live_request_guard():
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.post(f"{_resolve_coach_url()}/api/word", json={"word": clean_word})
                if resp.status_code == 200:
                    return resp.json()
                if resp.status_code == 429:
                    raise HTTPException(status_code=429, detail=RATE_LIMIT_ARABIC_MSG)
    except HTTPException:
        raise
    except Exception:
        pass

    return {
        "word": clean_word,
        "german_word": clean_word,
        "arabic_meaning": "",
        "cached": False
    }


class AddFromClipboardRequest(BaseModel):
    text: str
    arabic: Optional[str] = ""
    label: Optional[str] = "مضافة من الحافظة"
    document_id: Optional[int] = None
    is_special: bool = False
    usage_meta: Optional[Dict[str, Any]] = None
    preposition_meta: Optional[Dict[str, Any]] = None


class UsageBatchRequest(BaseModel):
    word_ids: List[int]


@router.post("/vocab/usage-meta/batch")
async def enrich_vocab_usage_batch(payload: UsageBatchRequest):
    """
    Returns Real-Life Native Usage, Starter Example, & Work-vs-Street metadata (Schema v6) for requested word_ids.
    NEVER overwrites SQLite with dummy fallbacks — only validated v6 entries are saved.
    """
    from app.services.usage_analyzer import enrich_usage_batch_ai, is_usage_meta_valid_v6
    clean_ids = [int(wid) for wid in (payload.word_ids or []) if isinstance(wid, int) or str(wid).isdigit()][:15]
    if not clean_ids:
        return {"usage_map": {}}

    usage_map: Dict[str, Any] = {}
    missing_items: List[Dict[str, Any]] = []
    word_by_id: Dict[int, str] = {}

    with get_db() as conn:
        placeholders = ",".join("?" for _ in clean_ids)
        rows = conn.execute(
            f"SELECT id, word, arabic, COALESCE(usage_meta_json, '') AS usage_meta_json FROM vocabulary_words WHERE id IN ({placeholders})",
            clean_ids
        ).fetchall()

        for r in rows:
            wid = r["id"]
            word_by_id[wid] = r["word"]
            raw = r["usage_meta_json"]
            if raw:
                try:
                    parsed = json.loads(raw)
                    if is_usage_meta_valid_v6(parsed, r["word"]):
                        usage_map[str(wid)] = parsed
                        continue
                except Exception:
                    pass
            missing_items.append({"id": wid, "word": r["word"], "arabic": r["arabic"]})

    if missing_items:
        from app.services.gemini_keys import is_live_priority_active
        if is_live_priority_active():
            return {"usage_map": usage_map, "deferred": True}
        enriched = await asyncio.to_thread(enrich_usage_batch_ai, missing_items)
        with get_db() as conn:
            for wid, meta in enriched.items():
                if not isinstance(meta, dict):
                    continue
                if not is_usage_meta_valid_v6(meta, word_by_id.get(int(wid), "")):
                    continue
                meta_json = json.dumps(meta, ensure_ascii=False)
                conn.execute(
                    "UPDATE vocabulary_words SET usage_meta_json = ? WHERE id = ?",
                    (meta_json, wid)
                )
                usage_map[str(wid)] = meta

    return {"usage_map": usage_map}


@router.post("/vocab/synonym-meta/batch")
async def enrich_vocab_synonym_batch(payload: UsageBatchRequest):
    """
    Returns permanently cached Schema v2 Synonym Metadata (meaning_ar, POS lock, match %, register,
    same-sentence drop-in swap) for requested word_ids. NEVER saves dummy fallbacks.
    """
    from app.services.synonym_analyzer import enrich_synonym_batch_ai, is_synonym_meta_valid
    from app.services.usage_analyzer import is_usage_meta_valid_v7
    clean_ids = [int(wid) for wid in (payload.word_ids or []) if isinstance(wid, int) or str(wid).isdigit()][:20]
    if not clean_ids:
        return {"synonym_map": {}}

    syn_map: Dict[str, Any] = {}
    missing_items: List[Dict[str, Any]] = []
    info_by_id: Dict[int, Dict[str, Any]] = {}

    with get_db() as conn:
        placeholders = ",".join("?" for _ in clean_ids)
        rows = conn.execute(
            f"""
            SELECT id, word, arabic, synonym_list_json,
                   COALESCE(usage_meta_json, '') AS usage_meta_json,
                   COALESCE(synonym_meta_json, '') AS synonym_meta_json
            FROM vocabulary_words
            WHERE id IN ({placeholders})
            """,
            clean_ids,
        ).fetchall()

        for r in rows:
            wid = r["id"]
            try:
                syn_list = [str(s).strip() for s in json.loads(r["synonym_list_json"] or "[]") if str(s).strip()]
            except Exception:
                syn_list = []
            if not syn_list:
                continue

            u_q = ""
            u_pos = ""
            if r["usage_meta_json"]:
                try:
                    u_parsed = json.loads(r["usage_meta_json"])
                    if is_usage_meta_valid_v7(u_parsed, r["word"]):
                        u_q = str(u_parsed.get("quick_example") or "").strip()
                        u_pos = str(u_parsed.get("headword_pos") or "").strip()
                except Exception:
                    pass

            info_by_id[wid] = {
                "word": r["word"],
                "headword_pos": u_pos,
                "quick_example": u_q,
                "synonyms": syn_list,
            }
            raw = r["synonym_meta_json"]
            if raw:
                try:
                    parsed = json.loads(raw)
                    if is_synonym_meta_valid(
                        parsed,
                        syn_list,
                        headword=r["word"],
                        headword_pos=u_pos,
                        quick_example=u_q,
                    ):
                        syn_map[str(wid)] = parsed
                        continue
                except Exception:
                    pass
            missing_items.append({
                "id": wid,
                "word": r["word"],
                "arabic": r["arabic"],
                "headword_pos": u_pos,
                "quick_example": u_q,
                "synonyms": syn_list,
            })

    if missing_items:
        from app.services.gemini_keys import is_live_priority_active
        if is_live_priority_active():
            return {"synonym_map": syn_map, "deferred": True}
        enriched = await asyncio.to_thread(enrich_synonym_batch_ai, missing_items)
        with get_db() as conn:
            for wid, meta_list in enriched.items():
                info = info_by_id.get(int(wid))
                if not info or not is_synonym_meta_valid(
                    meta_list,
                    info["synonyms"],
                    headword=info["word"],
                    headword_pos=info["headword_pos"],
                    quick_example=info["quick_example"],
                ):
                    continue
                meta_json = json.dumps(meta_list, ensure_ascii=False)
                conn.execute(
                    "UPDATE vocabulary_words SET synonym_meta_json = ? WHERE id = ?",
                    (meta_json, wid),
                )
                syn_map[str(wid)] = meta_list

    return {"synonym_map": syn_map}


@router.post("/vocab/preposition-meta/batch")
async def enrich_vocab_preposition_batch(payload: UsageBatchRequest):
    """
    Returns Fixed Prepositions & Smart Pattern Guide metadata for requested word_ids,
    strictly distinguishing fixed prepositions from plain Akkusativ/Dativ objects and caching in SQLite.
    """
    from app.services.preposition_analyzer import enrich_preposition_batch_ai, is_preposition_meta_valid_v3
    clean_ids = [int(wid) for wid in (payload.word_ids or []) if isinstance(wid, int) or str(wid).isdigit()][:25]
    if not clean_ids:
        return {"preposition_map": {}}

    prep_map: Dict[str, Any] = {}
    missing_items: List[Dict[str, Any]] = []

    with get_db() as conn:
        placeholders = ",".join("?" for _ in clean_ids)
        rows = conn.execute(
            f"SELECT id, word, arabic, COALESCE(preposition_meta_json, '') AS preposition_meta_json FROM vocabulary_words WHERE id IN ({placeholders})",
            clean_ids
        ).fetchall()

        for r in rows:
            wid = r["id"]
            raw = r["preposition_meta_json"]
            if raw:
                try:
                    parsed = json.loads(raw)
                    if is_preposition_meta_valid_v3(parsed):
                        prep_map[str(wid)] = parsed
                        continue
                except Exception:
                    pass
            missing_items.append({"id": wid, "word": r["word"], "arabic": r["arabic"]})

    if missing_items:
        from app.services.gemini_keys import is_live_priority_active
        # Keep instant curated dictionary lookups working even if AI batch defers
        ai_check = [it for it in missing_items]
        if is_live_priority_active():
            from app.services.preposition_analyzer import lookup_known_preposition
            with get_db() as conn:
                for it in ai_check:
                    curated = lookup_known_preposition(it["word"])
                    if curated and is_preposition_meta_valid_v3(curated):
                        conn.execute(
                            "UPDATE vocabulary_words SET preposition_meta_json = ? WHERE id = ?",
                            (json.dumps(curated, ensure_ascii=False), it["id"]),
                        )
                        prep_map[str(it["id"])] = curated
            return {"preposition_map": prep_map, "deferred": True}
        enriched = await asyncio.to_thread(enrich_preposition_batch_ai, missing_items)
        with get_db() as conn:
            for wid, meta in enriched.items():
                if not is_preposition_meta_valid_v3(meta):
                    continue
                meta_json = json.dumps(meta, ensure_ascii=False)
                conn.execute(
                    "UPDATE vocabulary_words SET preposition_meta_json = ? WHERE id = ?",
                    (meta_json, wid)
                )
                prep_map[str(wid)] = meta

    return {"preposition_map": prep_map}


@router.post("/words/{word_id}/explain-deeper")
async def explain_word_deeper(word_id: int):
    """
    Returns permanent SQLite-cached deep Arabic explanation ('فهمني أكتر') for a vocabulary word.
    Generates via Gemini on first click and caches permanently in deep_explain_json.
    """
    from app.services.preposition_analyzer import generate_deep_explain
    with get_db() as conn:
        row = conn.execute(
            """
            SELECT id, word, arabic,
                   COALESCE(preposition_meta_json, '') AS preposition_meta_json,
                   COALESCE(deep_explain_json, '') AS deep_explain_json
            FROM vocabulary_words
            WHERE id = ?
            """,
            (word_id,),
        ).fetchone()
        if not row:
            raise HTTPException(status_code=404, detail="Word not found")

        raw_deep = row["deep_explain_json"]
        if raw_deep:
            try:
                parsed = json.loads(raw_deep)
                if isinstance(parsed, dict) and parsed.get("summary_ar"):
                    return {"word_id": word_id, "deep_explain": parsed, "cached": True}
            except Exception:
                pass

        prep_meta = None
        if row["preposition_meta_json"]:
            try:
                prep_meta = json.loads(row["preposition_meta_json"])
            except Exception:
                prep_meta = None

    generated = await asyncio.to_thread(generate_deep_explain, row["word"], row["arabic"], prep_meta)
    with get_db() as conn:
        conn.execute(
            "UPDATE vocabulary_words SET deep_explain_json = ? WHERE id = ?",
            (json.dumps(generated, ensure_ascii=False), word_id),
        )
    return {"word_id": word_id, "deep_explain": generated, "cached": False}


@router.post("/vocab/add-from-clipboard")
async def add_from_clipboard_endpoint(payload: AddFromClipboardRequest):
    """
    Saves a word or phrase from the smart clipboard into the Vocab Tutor dictionary.
    Handles deduplication, upgrading to is_special without duplicating or downgrading,
    persistent storage in the dedicated smart clipboard document, and returns full word card data.
    """
    from app.services.usage_analyzer import normalize_usage_meta, enrich_usage_batch_ai
    from app.services.preposition_analyzer import normalize_preposition_meta, enrich_preposition_batch_ai, is_preposition_meta_valid_v3
    from app.services.fast_media import is_poisoned_literal_translation, lookup_german_idiom
    clean_text = payload.text.strip()
    if not clean_text:
        raise HTTPException(status_code=400, detail="Text cannot be empty")

    clean_arabic = (payload.arabic or "").strip()
    idiom_hit = lookup_german_idiom(clean_text)
    if idiom_hit and idiom_hit.get("arabic") and (not clean_arabic or is_poisoned_literal_translation(clean_text, clean_arabic)):
        clean_arabic = str(idiom_hit["arabic"])
    elif clean_arabic and is_poisoned_literal_translation(clean_text, clean_arabic):
        clean_arabic = ""
    clean_lower = clean_text.lower()
    req_special = bool(payload.is_special)
    usage_meta = normalize_usage_meta(payload.usage_meta, clean_text, clean_arabic) if payload.usage_meta else None
    preposition_meta = normalize_preposition_meta(payload.preposition_meta, clean_text) if payload.preposition_meta else None

    # If Arabic meaning is missing, attempt quick dictionary lookup
    if not clean_arabic or not usage_meta or not preposition_meta:
        try:
            import httpx
            async with httpx.AsyncClient(timeout=2.5) as client:
                res = await client.post(f"{COACH_URL.rstrip('/')}/api/word", json={"word": clean_text})
                if res.status_code == 200:
                    data = res.json()
                    if not clean_arabic:
                        clean_arabic = data.get("arabic_meaning", "").strip()
                    if not usage_meta and data.get("usage_meta"):
                        usage_meta = normalize_usage_meta(data["usage_meta"], clean_text, clean_arabic)
                    if not preposition_meta and data.get("preposition_meta"):
                        preposition_meta = normalize_preposition_meta(data["preposition_meta"], clean_text)
        except Exception:
            pass

    if not usage_meta:
        try:
            res_map = await asyncio.to_thread(enrich_usage_batch_ai, [{"id": 0, "word": clean_text, "arabic": clean_arabic}])
            usage_meta = res_map.get(0)
        except Exception:
            usage_meta = None

    if not preposition_meta:
        try:
            prep_res = await asyncio.to_thread(enrich_preposition_batch_ai, [{"id": 0, "word": clean_text, "arabic": clean_arabic}])
            preposition_meta = prep_res.get(0)
        except Exception:
            preposition_meta = None

    usage_meta_json = json.dumps(usage_meta, ensure_ascii=False) if isinstance(usage_meta, dict) else ""
    prep_meta_json = json.dumps(preposition_meta, ensure_ascii=False) if isinstance(preposition_meta, dict) else ""

    with get_db() as conn:
        # 1. Deduplication check across all vocabulary_words
        existing = conn.execute(
            """
            SELECT id, document_id, word, spoken_word, arabic,
                   COALESCE(is_special, 0) AS is_special,
                   COALESCE(usage_meta_json, '') AS usage_meta_json,
                   COALESCE(preposition_meta_json, '') AS preposition_meta_json
            FROM vocabulary_words
            WHERE lower(word) = ? OR lower(spoken_word) = ?
            LIMIT 1
            """,
            (clean_lower, clean_lower)
        ).fetchone()

        if existing:
            prev_special = bool(existing["is_special"])
            upgraded = False
            if req_special and not prev_special:
                conn.execute(
                    "UPDATE vocabulary_words SET is_special = 1 WHERE id = ?",
                    (existing["id"],)
                )
                upgraded = True
            if usage_meta_json and not existing["usage_meta_json"]:
                conn.execute(
                    "UPDATE vocabulary_words SET usage_meta_json = ? WHERE id = ?",
                    (usage_meta_json, existing["id"])
                )
            existing_prep = None
            if existing["preposition_meta_json"]:
                try:
                    parsed_ep = json.loads(existing["preposition_meta_json"])
                    if is_preposition_meta_valid_v3(parsed_ep):
                        existing_prep = parsed_ep
                except Exception:
                    existing_prep = None
            if prep_meta_json and not existing_prep:
                conn.execute(
                    "UPDATE vocabulary_words SET preposition_meta_json = ? WHERE id = ?",
                    (prep_meta_json, existing["id"])
                )
            existing_dict = dict(existing)
            existing_dict["is_special"] = bool(prev_special or req_special)
            existing_dict["spokenWord"] = existing_dict.get("spoken_word", existing_dict["word"])
            if existing["usage_meta_json"]:
                try:
                    existing_dict["usage_meta"] = json.loads(existing["usage_meta_json"])
                except Exception:
                    existing_dict["usage_meta"] = usage_meta
            else:
                existing_dict["usage_meta"] = usage_meta
            existing_dict["preposition_meta"] = existing_prep or preposition_meta
            return {
                "status": "already_exists",
                "exists": True,
                "upgraded_to_special": upgraded,
                "word": existing_dict,
                "message": (
                    f"تمت ترقية '{existing['word']}' إلى مميز جداً!"
                    if upgraded
                    else f"الكلمة '{existing['word']}' موجودة بالفعل في القاموس!"
                )
            }

        # 2. Get or create dedicated Smart Clipboard Document
        clip_doc = conn.execute(
            "SELECT id, title FROM documents WHERE filename = '__smart_clipboard__' LIMIT 1"
        ).fetchone()

        if not clip_doc:
            cursor = conn.execute(
                """
                INSERT INTO documents (title, filename, file_type, total_words)
                VALUES (?, ?, ?, 0)
                """,
                ("📌 كلمات الحافظة الذكية (Smart Clipboard)", "__smart_clipboard__", "clipboard")
            )
            clip_doc_id = cursor.lastrowid
        else:
            clip_doc_id = clip_doc["id"]

        # 3. Classify case and verb properties
        case_info = classify_case(clean_text)
        is_verb = 1 if (clean_text.endswith("en") or clean_text.endswith("ern") or clean_text.endswith("eln")) else 0

        cursor = conn.execute(
            """
            INSERT INTO vocabulary_words (
                document_id, page_number, word, spoken_word, youglish_query,
                arabic, synonym, synonym_list_json, is_verb, perfekt,
                created_at, praeteritum, grammatical_case, is_special, usage_meta_json, preposition_meta_json
            ) VALUES (?, 1, ?, ?, ?, ?, '', '[]', ?, '', CURRENT_TIMESTAMP, '', ?, ?, ?, ?)
            """,
            (
                clip_doc_id,
                clean_text,
                clean_text,
                clean_text,
                clean_arabic,
                is_verb,
                case_info,
                1 if req_special else 0,
                usage_meta_json,
                prep_meta_json
            )
        )
        new_word_id = cursor.lastrowid

        # 4. Update total_words count in documents
        conn.execute(
            """
            UPDATE documents
            SET total_words = (SELECT COUNT(*) FROM vocabulary_words WHERE document_id = documents.id)
            WHERE id = ?
            """,
            (clip_doc_id,)
        )

        word_data = {
            "id": new_word_id,
            "document_id": clip_doc_id,
            "page": 1,
            "word": clean_text,
            "spokenWord": clean_text,
            "spoken_word": clean_text,
            "youglishQuery": clean_text,
            "arabic": clean_arabic,
            "is_verb": bool(is_verb),
            "perfekt": "",
            "praeteritum": "",
            "grammatical_case": case_info,
            "synonym": "",
            "synonyms": "",
            "synonymList": [],
            "examples": [],
            "from_clipboard": True,
            "is_special": req_special,
            "usage_meta": usage_meta,
            "preposition_meta": preposition_meta,
            "is_learned": False,
            "is_review": False
        }

        return {
            "status": "added",
            "exists": False,
            "upgraded_to_special": False,
            "word": word_data,
            "message": f"تمت إضافة '{clean_text}' إلى القاموس والحافظة بنجاح!"
        }


class QuickTranslateRequest(BaseModel):
    text: str
    source: str = "de"
    target: str = "ar"
    context_sentence: str = ""


@router.post("/translate/quick")
@router.post("/vocab/quick-translate")
async def api_quick_translate(payload: QuickTranslateRequest):
    """Near-instant SQLite-cached & context-aware bidirectional translation (Groq-first, ZERO Gemini)."""
    clean_text = (payload.text or "").strip()
    if not clean_text:
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    return await quick_translate_de_to_ar(
        clean_text,
        source_lang=payload.source or "de",
        target_lang=payload.target or "ar",
        context_sentence=payload.context_sentence or "",
    )


@router.post("/translate/direct")
async def api_direct_translate(payload: QuickTranslateRequest):
    """Zero-Gemini instant bidirectional translation (DE <-> AR) via MyMemory + SQLite cache."""
    clean_text = (payload.text or "").strip()
    if not clean_text:
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    sl = (payload.source or "de").strip().lower()
    tl = (payload.target or "ar").strip().lower()
    if sl not in ("de", "ar") or tl not in ("de", "ar") or sl == tl:
        raise HTTPException(status_code=400, detail="Invalid language pair")
    return await translate_text_fast(clean_text, source_lang=sl, target_lang=tl)


@router.get("/tts")
@router.get("/vocab/tts")
async def api_tts_audio(
    text: str = Query(..., min_length=1, max_length=500),
    lang: str = Query(default="de"),
    voice: str = Query(default="default"),
    rate: str = Query(default="1.0"),
):
    """Serves disk-cached MP3 pronunciation (DE or AR, ZERO Gemini) with immutable browser cache headers."""
    try:
        res = await get_or_create_tts_audio(text, lang=lang, voice=voice, rate=rate)
        return FileResponse(
            path=str(res["path"]),
            media_type="audio/mpeg",
            headers={
                "Cache-Control": "public, max-age=31536000, immutable",
                "X-TTS-Cache": "HIT" if res.get("cached") else "MISS",
                "X-TTS-Lang": res.get("lang", "de"),
            },
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.warning(f"TTS fetch failed for {text!r}: {e}")
        raise HTTPException(status_code=503, detail="TTS service temporarily unavailable")


@router.get("/documents/{document_id}/group-reviews")
def list_cached_group_reviews(document_id: int):
    """Returns permanently cached 10-word review dialogues for a document (0ms, zero API calls)."""
    with get_db() as conn:
        doc = conn.execute("SELECT id FROM documents WHERE id = ?", (document_id,)).fetchone()
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found")
    return {"doc_id": document_id, "items": get_cached_group_reviews(document_id)}


@router.post("/documents/{document_id}/group-reviews/{group_index}")
def create_or_get_group_review_endpoint(
    document_id: int,
    group_index: int,
    force_refresh: bool = Query(default=False),
    payload: Optional[GroupReviewGenerateRequest] = None,
):
    """Returns cached 10-word review dialogue or generates one via Groq-first (Gemini fallback)."""
    with get_db() as conn:
        doc = conn.execute("SELECT id FROM documents WHERE id = ?", (document_id,)).fetchone()
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found")
    try:
        word_ids = payload.word_ids if payload else None
        sort_mode = (payload.sort if payload and payload.sort else "alpha")
        return get_or_create_group_review(
            doc_id=document_id,
            group_index=group_index,
            force_refresh=force_refresh,
            word_ids=word_ids,
            sort=sort_mode,
        )
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        logger.warning(f"Group review generation failed for doc={document_id}, group={group_index}: {e}")
        raise HTTPException(status_code=503, detail=str(e))


@router.get("/documents/{document_id}/review-sentences")
def list_cached_review_sentences(document_id: int):
    """Returns permanently cached per-card review sentences for a document (0ms, zero API calls)."""
    with get_db() as conn:
        doc = conn.execute("SELECT id FROM documents WHERE id = ?", (document_id,)).fetchone()
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found")
    return {"doc_id": document_id, "items": get_cached_word_review_sentences(document_id)}


@router.get("/documents/{document_id}/review-sentences/stats")
def review_sentences_stats_endpoint(
    document_id: int,
    sort: str = Query(default="alpha"),
):
    """Returns review-sentence readiness stats and target pool breakdown (0 API calls)."""
    try:
        return get_review_sentence_stats(doc_id=document_id, sort=sort)
    except KeyError:
        raise HTTPException(status_code=404, detail="Document not found")


@router.post("/documents/{document_id}/review-sentences/batch")
def create_or_get_review_sentences_batch_endpoint(
    document_id: int,
    req: BatchReviewSentencesRequest,
):
    """Batch-generates up to 5 high-quality cached per-card review sentences in one Gemini-first LLM call."""
    if not req.word_ids:
        return {
            "doc_id": document_id,
            "items": {},
            "generated_count": 0,
            "cached_count": 0,
            "provider": "cache",
            "elapsed_ms": 0,
        }
    try:
        return get_or_create_word_review_sentences_batch(
            doc_id=document_id,
            word_ids=req.word_ids[:5],
            force_refresh=req.force_refresh,
            sort=req.sort or "alpha",
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="Document not found")
    except GeminiRateLimitError as rle:
        raise HTTPException(status_code=429, detail=str(rle))
    except Exception as e:
        logger.warning(f"Batch review sentence generation failed for doc_id={document_id}: {e}")
        raise HTTPException(status_code=503, detail=str(e))


@router.post("/words/{word_id}/review-sentence")
def create_or_get_word_review_sentence_endpoint(
    word_id: int,
    force_refresh: bool = Query(default=False),
    sort: str = Query(default="alpha"),
):
    """Returns cached per-card difficult-word review sentence or generates via Gemini-first."""
    try:
        return get_or_create_word_review_sentence(
            word_id=word_id,
            force_refresh=force_refresh,
            sort=sort,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="Word not found")
    except GeminiRateLimitError as rle:
        raise HTTPException(status_code=429, detail=str(rle))
    except Exception as e:
        logger.warning(f"Word review sentence generation failed for word_id={word_id}: {e}")
        raise HTTPException(status_code=503, detail=str(e))


@router.get("/documents/{document_id}/rotation-pool")
def get_document_rotation_pool_endpoint(
    document_id: int,
    source: str = Query(default="all"),
    sort: str = Query(default="alpha"),
):
    """Returns the 0ms deterministic rotating review pool (Clipboard + Starred) for a document."""
    try:
        return get_rotation_pool(doc_id=document_id, source=source, sort=sort)
    except KeyError:
        raise HTTPException(status_code=404, detail="Document not found")


@router.post("/rotation-pool/generate-missing-clips")
def generate_missing_clips_endpoint(req: Optional[GenerateMissingClipsRequest] = None):
    """Generates and permanently caches sentences ONLY for clipboard items missing an example (max 5/call)."""
    payload = req or GenerateMissingClipsRequest()
    try:
        return generate_missing_clip_sentences(
            doc_id=payload.doc_id,
            clip_key=payload.clip_key,
            force=payload.force,
        )
    except KeyError as ke:
        raise HTTPException(status_code=404, detail=str(ke))
    except GeminiRateLimitError as rle:
        raise HTTPException(status_code=429, detail=str(rle))
    except Exception as e:
        logger.warning(f"Missing clip sentence generation failed: {e}")
        raise HTTPException(status_code=503, detail=str(e))



