"""Context-aware Goethe-Zertifikat B2 Sprechen Teil 1 Option Expander (Groq-only, SQLite-cached, ZERO Gemini)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.db import _ensure_reader_tables, get_db
from app.services.fast_media import (
    _GROQ_MOD,
    _dehyphenate_german_text,
    _resolve_groq_api_key,
)

logger = logging.getLogger("reader_b2_expander")

B2_EXP_CACHE_SCHEMA_VERSION = "v1"
MAX_SELECTED_CHARS = 1500
MAX_TITLE_CHARS = 240
MAX_EXCLUDE_SENTENCES = 60

ALLOWED_B2_SECTIONS = frozenset(
    {
        "clarification",
        "everyday",
        "example",
        "advantages",
        "disadvantages",
        "evaluation",
        "questions",
    }
)

LIST_SECTION_KEYS = (
    "clarification",
    "everyday",
    "example",
    "advantages",
    "disadvantages",
    "evaluation",
)

SECTION_META: Dict[str, Dict[str, str]] = {
    "clarification": {
        "label_ar": "التوضيح",
        "tab": "genauer",
        "prompt_desc": (
            "A) التوضيح (Was bedeutet das?): 3-4 standalone natural B2 sentences explaining concretely what the chosen option means "
            "(starting naturally with phrases like 'Damit meine ich, dass ...', 'Konkret bedeutet das, dass ...', or 'Genauer gesagt ...')."
        ),
    },
    "everyday": {
        "label_ar": "في اليوم العادي",
        "tab": "genauer",
        "prompt_desc": (
            "B) في اليوم العادي (Im Alltag): 3-4 standalone natural B2 sentences describing how a person puts this option into practice in daily life "
            "(fitting 'Im Alltag funktioniert das ganz einfach: ...' / 'In der Praxis ...')."
        ),
    },
    "example": {
        "label_ar": "مثال واقعي",
        "tab": "genauer",
        "prompt_desc": (
            "C) مثال واقعي (Alltagsbeispiel): 3-4 concrete, vivid everyday B2 examples illustrating this exact option "
            "(fitting 'Ein gutes Beispiel aus dem Alltag ist ...' / 'Ein klares Beispiel dafür ist ...')."
        ),
    },
    "advantages": {
        "label_ar": "المميزات",
        "tab": "vorteile",
        "prompt_desc": (
            "المميزات (Vorteile): distinct advantage sentences anchored to this option & parent theme, "
            "fitting smoothly after 'Ein großer Vorteil ist, dass ...' / 'Außerdem ...' / 'Ein weiterer Pluspunkt ist, dass ...'."
        ),
    },
    "disadvantages": {
        "label_ar": "العيوب",
        "tab": "nachteile",
        "prompt_desc": (
            "العيوب (Nachteile): distinct disadvantage sentences anchored to this option & parent theme, "
            "fitting smoothly after 'Ein Problem ist, dass ...' / 'Hinzu kommt, dass ...' / 'Allerdings muss man bedenken, dass ...'."
        ),
    },
    "evaluation": {
        "label_ar": "التقييم",
        "tab": "nachteile",
        "prompt_desc": (
            "التقييم (Bewertung): 2-3 natural Goethe B2 weighing sentences evaluating the pros vs. cons directly tied to those disadvantages "
            "(e.g., 'Trotzdem überwiegen die Vorteile, weil ...', 'Wenn man alles abwägt, lohnt sich diese Möglichkeit dennoch, da ...')."
        ),
    },
    "questions": {
        "label_ar": "أسئلة بعد العرض",
        "tab": "nachfragen",
        "prompt_desc": (
            "أسئلة بعد العرض (Nachfragen): 3 realistic examiner/partner follow-up questions tailored specifically to THIS chosen option, "
            "each paired with a short practical B2 answer cue."
        ),
    },
}

GROQ_B2_EXPANDER_MODELS = tuple(
    m
    for m in dict.fromkeys(
        [
            os.getenv("GROQ_B2_EXPANDER_MODEL", "").strip(),
            *getattr(_GROQ_MOD, "DEFAULT_GROQ_RICH_MODELS", ("openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b")),
        ]
    )
    if m
)

_RE_UND_ODER = re.compile(r"\b(?:und|bzw\.?)\s*/\s*oder\b", re.IGNORECASE)
_RE_SLASH_PAIR = re.compile(r"([A-Za-zÄÖÜäöüß0-9-]+)\s*/\s*([A-Za-zÄÖÜäöüß0-9-]+)")
_RE_SPACE_BEFORE_PUNCT = re.compile(r"\s+([.,;:!?])")
_RE_HTML_TAG = re.compile(r"</?(?:b|strong|i|em|u|span|mark)\b[^>]*>", re.IGNORECASE)


class ReaderB2ExpanderError(RuntimeError):
    """Structured error preserving HTTP status and rate-limit metadata."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 503,
        retry_after_sec: float = 0.0,
        limit_type: str = "error",
    ) -> None:
        super().__init__(message)
        self.status_code = int(status_code)
        self.retry_after_sec = max(0.0, float(retry_after_sec or 0.0))
        self.limit_type = str(limit_type or "error")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _collapse_ws(text: str) -> str:
    return " ".join(_dehyphenate_german_text(str(text or "")).split()).strip()


def sanitize_b2_german_sentence(raw_text: str) -> str:
    """Normalizes a generated B2 German sentence and deterministically eliminates '/' alternative clutter."""
    txt = str(raw_text or "")
    txt = _RE_HTML_TAG.sub("", txt)
    txt = re.sub(r"\*\*([^*]+)\*\*", r"\1", txt)
    txt = re.sub(r"__([^_]+)__", r"\1", txt)
    txt = _collapse_ws(txt)
    if not txt:
        return ""

    txt = _RE_UND_ODER.sub("oder", txt)
    # Collapse spaced or tight slash word-alternatives cleanly to the first natural word
    for _ in range(8):
        nxt = _RE_SLASH_PAIR.sub(r"\1", txt)
        if nxt == txt:
            break
        txt = nxt
    if "/" in txt:
        txt = re.sub(r"\s*/\s*[^,;:.!?]+", "", txt)
        txt = txt.replace("/", " ")
    txt = _RE_SPACE_BEFORE_PUNCT.sub(r"\1", txt)
    txt = " ".join(txt.split()).strip()
    return txt


def _norm_compare_key(text: str) -> str:
    cleaned = sanitize_b2_german_sentence(text).casefold()
    cleaned = re.sub(r"[^\w\säöüß]", "", cleaned)
    return " ".join(cleaned.split())


def _is_duplicate_sentence(candidate: str, existing_norms: set[str]) -> bool:
    cand_norm = _norm_compare_key(candidate)
    if not cand_norm:
        return True
    if cand_norm in existing_norms:
        return True
    cand_tokens = set(cand_norm.split())
    if len(cand_tokens) >= 5:
        for ex in existing_norms:
            ex_tokens = set(ex.split())
            if not ex_tokens:
                continue
            overlap = len(cand_tokens & ex_tokens) / max(len(cand_tokens), len(ex_tokens))
            if overlap >= 0.88:
                return True
    return False


def _make_item_id(section_key: str, text_de: str) -> str:
    digest = hashlib.sha1(f"{section_key}::{_norm_compare_key(text_de)}".encode("utf-8")).hexdigest()[:12]
    return f"{section_key}_{digest}"


def build_b2_expansion_cache_key(
    selected_text: str,
    topic_title: str = "",
    option_title: str = "",
) -> str:
    """Deterministic SQLite cache key anchored to normalized topic + option + selected text."""
    norm_topic = _collapse_ws(topic_title).casefold()
    norm_option = _collapse_ws(option_title).casefold()
    norm_sel = _collapse_ws(selected_text).casefold()
    digest = hashlib.sha256(f"{norm_topic}||{norm_option}||{norm_sel}".encode("utf-8")).hexdigest()
    return f"{B2_EXP_CACHE_SCHEMA_VERSION}::{digest}"


def _normalize_inputs(
    selected_text: str,
    topic_title: str = "",
    option_title: str = "",
    doc_title: str = "",
) -> Tuple[str, str, str, str]:
    clean_sel = _collapse_ws(selected_text)
    if not clean_sel:
        raise ValueError("النص المحدد لتفصيل B2 فارغ.")
    if len(clean_sel) > MAX_SELECTED_CHARS:
        clean_sel = clean_sel[:MAX_SELECTED_CHARS].rsplit(" ", 1)[0].strip() or clean_sel[:MAX_SELECTED_CHARS]

    clean_topic = _collapse_ws(topic_title)[:MAX_TITLE_CHARS]
    clean_opt = _collapse_ws(option_title)[:MAX_TITLE_CHARS]
    clean_doc = _collapse_ws(doc_title)[:MAX_TITLE_CHARS]
    return clean_sel, clean_topic, clean_opt, clean_doc


def _sanitize_sentence_items(
    raw_entries: Any,
    section_key: str,
    *,
    seen_norms: Optional[set[str]] = None,
    max_items: int = 12,
    default_angle: str = "",
) -> List[Dict[str, str]]:
    if seen_norms is None:
        seen_norms = set()
    items: List[Dict[str, str]] = []
    if not isinstance(raw_entries, list):
        return items

    def _push_one(raw_de: Any, raw_ar: Any, angle_str: str = "") -> None:
        if len(items) >= max_items:
            return
        de = sanitize_b2_german_sentence(str(raw_de or ""))
        if not de or len(de) < 8:
            return
        if _is_duplicate_sentence(de, seen_norms):
            return
        seen_norms.add(_norm_compare_key(de))
        ar = _collapse_ws(str(raw_ar or ""))
        entry: Dict[str, str] = {
            "id": _make_item_id(section_key, de),
            "de": de,
            "ar": ar,
        }
        clean_angle = _collapse_ws(angle_str)[:120]
        if clean_angle:
            entry["angle"] = clean_angle
        items.append(entry)

    for raw in raw_entries:
        if len(items) >= max_items:
            break
        if isinstance(raw, str):
            _push_one(raw, "", default_angle)
            continue
        if not isinstance(raw, dict):
            continue
        # Support grouped angle objects {"angle": "...", "sentences": [...]}
        if isinstance(raw.get("sentences"), list):
            ang = str(raw.get("angle") or raw.get("title") or raw.get("label") or default_angle)
            for sub in raw["sentences"]:
                if isinstance(sub, dict):
                    _push_one(sub.get("de") or sub.get("sentence") or sub.get("text"), sub.get("ar") or sub.get("meaning_ar"), ang)
                elif isinstance(sub, str):
                    _push_one(sub, "", ang)
            continue
        ang = str(raw.get("angle") or raw.get("title") or default_angle)
        _push_one(
            raw.get("de") or raw.get("sentence") or raw.get("text") or raw.get("sentence_de"),
            raw.get("ar") or raw.get("meaning_ar") or raw.get("translation_ar") or raw.get("sentence_ar"),
            ang,
        )

    return items


def _sanitize_question_items(
    raw_entries: Any,
    *,
    seen_norms: Optional[set[str]] = None,
    max_items: int = 8,
) -> List[Dict[str, str]]:
    if seen_norms is None:
        seen_norms = set()
    items: List[Dict[str, str]] = []
    if not isinstance(raw_entries, list):
        return items

    for raw in raw_entries:
        if len(items) >= max_items:
            break
        if not isinstance(raw, dict):
            continue
        q_de = sanitize_b2_german_sentence(str(raw.get("question_de") or raw.get("q_de") or raw.get("question") or ""))
        a_de = sanitize_b2_german_sentence(str(raw.get("answer_de") or raw.get("a_de") or raw.get("answer") or ""))
        if not q_de or not a_de:
            continue
        if _is_duplicate_sentence(q_de, seen_norms):
            continue
        seen_norms.add(_norm_compare_key(q_de))
        q_ar = _collapse_ws(str(raw.get("question_ar") or raw.get("q_ar") or ""))
        a_ar = _collapse_ws(str(raw.get("answer_ar") or raw.get("a_ar") or ""))
        items.append(
            {
                "id": _make_item_id("questions", q_de),
                "question_de": q_de,
                "question_ar": q_ar,
                "answer_de": a_de,
                "answer_ar": a_ar,
            }
        )
    return items


def _sanitize_b2_expansion_payload(raw_parsed: Dict[str, Any]) -> Dict[str, List[Dict[str, str]]]:
    raw_sec = raw_parsed.get("sections") if isinstance(raw_parsed.get("sections"), dict) else raw_parsed
    if not isinstance(raw_sec, dict):
        return {}

    global_seen: set[str] = set()
    sections: Dict[str, List[Dict[str, str]]] = {}

    for key in ("clarification", "everyday", "example"):
        sections[key] = _sanitize_sentence_items(raw_sec.get(key), key, seen_norms=global_seen, max_items=6)

    sections["advantages"] = _sanitize_sentence_items(raw_sec.get("advantages"), "advantages", seen_norms=global_seen, max_items=12)
    sections["disadvantages"] = _sanitize_sentence_items(raw_sec.get("disadvantages"), "disadvantages", seen_norms=global_seen, max_items=12)
    sections["evaluation"] = _sanitize_sentence_items(raw_sec.get("evaluation"), "evaluation", seen_norms=global_seen, max_items=6)
    sections["questions"] = _sanitize_question_items(raw_sec.get("questions"), seen_norms=global_seen, max_items=6)

    return sections


def _get_cached_b2_expansion(cache_key: str) -> Optional[Dict[str, Any]]:
    with get_db() as conn:
        _ensure_reader_tables(conn)
        row = conn.execute(
            """
            SELECT topic_title, option_title, selected_text, result_json, provider, model
            FROM reader_b2_expansion_cache
            WHERE cache_key = ?
            """,
            (cache_key,),
        ).fetchone()
        if not row or not row["result_json"]:
            return None
        try:
            payload = json.loads(row["result_json"])
        except Exception:
            return None
        sections = payload.get("sections") if isinstance(payload, dict) else None
        if not isinstance(sections, dict):
            return None
        if not any(isinstance(sections.get(k), list) and sections[k] for k in ALLOWED_B2_SECTIONS):
            return None
        return {
            "cache_key": cache_key,
            "topic_title": str(row["topic_title"] or ""),
            "option_title": str(row["option_title"] or ""),
            "selected_text": str(row["selected_text"] or ""),
            "sections": sections,
            "provider": str(row["provider"] or "groq"),
            "model": str(row["model"] or ""),
            "cached": True,
        }


def _save_cached_b2_expansion(
    cache_key: str,
    topic_title: str,
    option_title: str,
    selected_text: str,
    sections: Dict[str, Any],
    provider: str = "groq",
    model: str = "",
) -> None:
    now = _utc_now_iso()
    result_json = json.dumps({"sections": sections}, ensure_ascii=False, separators=(",", ":"))
    with get_db() as conn:
        _ensure_reader_tables(conn)
        conn.execute(
            """
            INSERT INTO reader_b2_expansion_cache (
                cache_key, topic_title, option_title, selected_text,
                result_json, provider, model, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(cache_key) DO UPDATE SET
                topic_title = excluded.topic_title,
                option_title = excluded.option_title,
                selected_text = excluded.selected_text,
                result_json = excluded.result_json,
                provider = excluded.provider,
                model = excluded.model,
                updated_at = excluded.updated_at
            """,
            (
                cache_key,
                topic_title,
                option_title,
                selected_text,
                result_json,
                (provider or "groq").strip(),
                (model or "").strip(),
                now,
                now,
            ),
        )


def _build_full_b2_messages(
    clean_sel: str,
    clean_topic: str,
    clean_opt: str,
    clean_doc: str,
    *,
    force_refresh: bool = False,
) -> List[Dict[str, str]]:
    topic_line = clean_topic or clean_doc or "Alltagsthema (Goethe B2)"
    opt_line = clean_opt or clean_sel[:90]
    refresh_note = (
        "\nProvide fresh, creative everyday angles and phrasings distinct from generic clichés."
        if force_refresh
        else ""
    )

    system_prompt = (
        "You are an expert Goethe-Zertifikat B2 Sprechen Teil 1 coach and bilingual German-Arabic instructor.\n"
        "You help learners expand ANY chosen possibility (Möglichkeit) into natural, ready-to-speak everyday B2 sentences "
        "anchored strictly to the parent exam topic and the specific chosen option.\n"
        "Respond ONLY with valid JSON. Never include markdown outside JSON."
    )

    user_prompt = (
        f'Parent Exam Topic (Thema): "{topic_line}"\n'
        f'Chosen Option Subheading: "{opt_line}"\n'
        f'Exact Selected Option Sentence: "{clean_sel}"\n'
        f"{refresh_note}\n"
        "CRITICAL QUALITY RULES (STRICTLY ENFORCED):\n"
        "1) 100% TOPIC & OPTION ANCHORING: Every explanation, everyday routine, example, advantage, disadvantage, evaluation, "
        "and examiner question MUST stay strictly anchored to BOTH the Parent Exam Topic AND this specific Chosen Option.\n"
        "2) ZERO SLASHES ('/'): NEVER use '/' or word-pair slashes (like 'gut / schön' or 'im Büro / an der Uni') anywhere in German text! "
        "Every sentence must be ONE single, clean, ready-to-speak German sentence.\n"
        "3) NATURAL EVERYDAY B2 GERMAN: Sound natural, practical, and authentic for Goethe B2 Sprechen Teil 1, naturally using B2 connectors "
        "(weil, damit, sodass, statt ... zu, obwohl, da, indem). Do NOT add markdown ** around words.\n"
        "4) NO CONTRADICTION OR REPETITION across sections.\n"
        "5) ARABIC MEANING: Every item MUST include a concise natural Arabic meaning/nuance (`ar`, or `question_ar`/`answer_ar`) in 5-16 words.\n\n"
        "GENERATE ALL 7 SECTIONS IN ONE UNIFIED JSON OBJECT:\n"
        "- `clarification` (Tab 1 - A) التوضيح): 3-4 sentences explaining what this option means in practice "
        "(smoothly fitting 'Damit meine ich, dass ...' / 'Konkret bedeutet das, dass ...').\n"
        "- `everyday` (Tab 1 - B) في اليوم العادي): 3-4 sentences showing how this works in a normal day "
        "(fitting 'Im Alltag funktioniert das ganz einfach: ...').\n"
        "- `example` (Tab 1 - C) مثال واقعي): 3-4 concrete everyday examples "
        "(fitting 'Ein gutes Beispiel aus dem Alltag ist ...').\n"
        "- `advantages` (Tab 2 - المميزات): 3 distinct advantage angles (`angle`: short Arabic title like 'ميزة 1: توفير الوقت والمال'), "
        "with 2-3 clean standalone sentences per angle fitting 'Ein großer Vorteil ist, dass ...' / 'Außerdem ...' / 'Ein weiterer Pluspunkt ist, dass ...'.\n"
        "- `disadvantages` (Tab 3 - العيوب): 3 distinct disadvantage angles (`angle`: short Arabic title like 'عيب 1: الجهد في البداية'), "
        "with 2-3 clean standalone sentences per angle fitting 'Ein Problem ist, dass ...' / 'Hinzu kommt, dass ...'.\n"
        "- `evaluation` (Tab 3 - التقييم Bewertung): 2-3 natural weighing sentences directly responding to those disadvantages "
        "(e.g. 'Trotzdem überwiegen die Vorteile, weil ...').\n"
        "- `questions` (Tab 4 - أسئلة بعد العرض Nachfragen): 2-3 realistic examiner/partner follow-up questions tailored to THIS option, "
        "each paired with a short practical B2 answer cue.\n\n"
        "Return ONLY valid JSON matching this exact schema:\n"
        "{\n"
        '  "sections": {\n'
        '    "clarification": [{"de": "...", "ar": "..."}],\n'
        '    "everyday": [{"de": "...", "ar": "..."}],\n'
        '    "example": [{"de": "...", "ar": "..."}],\n'
        '    "advantages": [\n'
        '      {"angle": "ميزة 1: ...", "sentences": [{"de": "...", "ar": "..."}, {"de": "...", "ar": "..."}]}\n'
        '    ],\n'
        '    "disadvantages": [\n'
        '      {"angle": "عيب 1: ...", "sentences": [{"de": "...", "ar": "..."}, {"de": "...", "ar": "..."}]}\n'
        '    ],\n'
        '    "evaluation": [{"de": "...", "ar": "..."}],\n'
        '    "questions": [\n'
        '      {"question_de": "...", "question_ar": "...", "answer_de": "...", "answer_ar": "..."}\n'
        '    ]\n'
        "  }\n"
        "}"
    )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _build_more_section_messages(
    section: str,
    clean_sel: str,
    clean_topic: str,
    clean_opt: str,
    clean_doc: str,
    exclude_sentences: Sequence[str],
) -> List[Dict[str, str]]:
    topic_line = clean_topic or clean_doc or "Alltagsthema (Goethe B2)"
    opt_line = clean_opt or clean_sel[:90]
    sec_info = SECTION_META[section]
    excl_clean = [sanitize_b2_german_sentence(x) for x in exclude_sentences if _collapse_ws(x)][:MAX_EXCLUDE_SENTENCES]
    excl_block = "\n".join(f"- {s}" for s in excl_clean) if excl_clean else "- (none yet)"

    system_prompt = (
        "You are an expert Goethe-Zertifikat B2 Sprechen Teil 1 coach.\n"
        "Generate ONLY brand-new, non-repeating everyday B2 German ideas for the requested section.\n"
        "Respond ONLY with valid JSON. Never include markdown outside JSON."
    )

    if section == "questions":
        schema_hint = (
            '{\n'
            '  "items": [\n'
            '    {"question_de": "...", "question_ar": "...", "answer_de": "...", "answer_ar": "..."}\n'
            '  ]\n'
            '}'
        )
    elif section in ("advantages", "disadvantages"):
        schema_hint = (
            '{\n'
            '  "items": [\n'
            '    {"angle": "فكرة إضافية", "de": "...", "ar": "..."}\n'
            '  ]\n'
            '}'
        )
    else:
        schema_hint = (
            '{\n'
            '  "items": [\n'
            '    {"de": "...", "ar": "..."}\n'
            '  ]\n'
            '}'
        )

    user_prompt = (
        f'Target Section: "{section}" ({sec_info["label_ar"]})\n'
        f'Section Purpose: {sec_info["prompt_desc"]}\n'
        f'Parent Exam Topic (Thema): "{topic_line}"\n'
        f'Chosen Option Subheading: "{opt_line}"\n'
        f'Selected Option Sentence: "{clean_sel}"\n\n'
        "ALREADY DISPLAYED SENTENCES (STRICTLY FORBIDDEN TO REPEAT OR PARAPHRASE CLOSELY):\n"
        f"{excl_block}\n\n"
        "INSTRUCTIONS:\n"
        "- Generate 3 to 4 BRAND-NEW, distinct ideas/angles tailored to THIS Topic + Option.\n"
        "- ZERO '/' word slashes! One clean, ready-to-speak B2 German sentence per item.\n"
        "- Use natural B2 connectors (weil, damit, sodass, statt ... zu, obwohl, da, indem).\n"
        "- Include a concise Arabic meaning (`ar` or `question_ar`/`answer_ar`) on every item.\n"
        "- Do NOT repeat any idea or sentence from ALREADY DISPLAYED SENTENCES.\n\n"
        f"Return ONLY valid JSON with this exact schema:\n{schema_hint}"
    )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _invoke_groq_b2_sync(
    messages: List[Dict[str, str]],
    *,
    temperature: float = 0.35,
    max_tokens: int = 3200,
) -> Dict[str, Any]:
    api_key = _resolve_groq_api_key()
    if not api_key:
        raise ReaderB2ExpanderError(
            "مفتاح GROQ_API_KEY غير مضبوط في .env.",
            status_code=503,
            limit_type="no_key",
        )
    try:
        return _GROQ_MOD.post_groq_chat_json(
            api_key,
            messages,
            models=GROQ_B2_EXPANDER_MODELS,
            temperature=temperature,
            timeout_sec=28.0,
            max_tokens=max_tokens,
            min_tokens_headroom=1400,
            max_inline_wait_sec=2.0,
        )
    except _GROQ_MOD.GroqCallError as gce:
        if int(gce.status_code) == 429:
            msg = (
                "تم الوصول للحد اليومي المؤقت لطلبات Groq (HTTP 429). حاول بعد قليل."
                if gce.limit_type == "daily"
                else "تم الوصول للحد المؤقت لطلبات Groq (HTTP 429). انتظر ثوانٍ وحاول مجدداً."
            )
            raise ReaderB2ExpanderError(
                msg,
                status_code=429,
                retry_after_sec=gce.retry_after_sec,
                limit_type=gce.limit_type,
            ) from gce
        raise ReaderB2ExpanderError(
            str(gce) or "تعذر الاتصال بخدمة Groq حالياً.",
            status_code=int(gce.status_code or 502),
            retry_after_sec=gce.retry_after_sec,
            limit_type=gce.limit_type,
        ) from gce
    except Exception as exc:
        raise ReaderB2ExpanderError(
            f"تعذر توليد أفكار B2 حالياً: {exc}",
            status_code=502,
            limit_type="error",
        ) from exc


async def generate_b2_expansion(
    selected_text: str,
    topic_title: str = "",
    option_title: str = "",
    doc_title: str = "",
    *,
    force_refresh: bool = False,
) -> Dict[str, Any]:
    """Generates or loads SQLite-cached 4-tab Goethe B2 expansion content (Groq-only, ZERO Gemini)."""
    clean_sel, clean_topic, clean_opt, clean_doc = _normalize_inputs(
        selected_text, topic_title, option_title, doc_title
    )
    cache_key = build_b2_expansion_cache_key(clean_sel, clean_topic, clean_opt)

    if not force_refresh:
        cached = await asyncio.to_thread(_get_cached_b2_expansion, cache_key)
        if cached:
            return cached

    messages = _build_full_b2_messages(
        clean_sel,
        clean_topic,
        clean_opt,
        clean_doc,
        force_refresh=bool(force_refresh),
    )
    temp = 0.55 if force_refresh else 0.32
    raw_parsed = await asyncio.to_thread(_invoke_groq_b2_sync, messages, temperature=temp, max_tokens=3200)
    if not isinstance(raw_parsed, dict):
        raise ReaderB2ExpanderError("رد Groq غير صالح لتفصيل B2.", status_code=502, limit_type="invalid_json")

    sections = _sanitize_b2_expansion_payload(raw_parsed)
    non_empty_sections = sum(1 for k in ALLOWED_B2_SECTIONS if sections.get(k))
    if non_empty_sections < 3:
        raise ReaderB2ExpanderError(
            "لم يرجع النموذج محتوى B2 كافياً لهذه الإمكانية. جرّب التوليد مجدداً.",
            status_code=502,
            limit_type="empty",
        )

    model_used = str(raw_parsed.get("_model") or "")
    await asyncio.to_thread(
        _save_cached_b2_expansion,
        cache_key,
        clean_topic,
        clean_opt,
        clean_sel,
        sections,
        "groq",
        model_used,
    )

    return {
        "cache_key": cache_key,
        "topic_title": clean_topic,
        "option_title": clean_opt,
        "selected_text": clean_sel,
        "sections": sections,
        "provider": "groq",
        "model": model_used,
        "cached": False,
    }


def _collect_existing_norms_for_section(
    cached_sections: Optional[Dict[str, Any]],
    section: str,
    exclude_sentences: Sequence[str],
) -> set[str]:
    norms: set[str] = set()
    for s in exclude_sentences:
        nk = _norm_compare_key(s)
        if nk:
            norms.add(nk)
    if cached_sections and isinstance(cached_sections.get(section), list):
        for item in cached_sections[section]:
            if not isinstance(item, dict):
                continue
            for field in ("de", "question_de", "answer_de"):
                nk = _norm_compare_key(str(item.get(field) or ""))
                if nk:
                    norms.add(nk)
    return norms


def _append_items_to_cache(
    cache_key: str,
    clean_topic: str,
    clean_opt: str,
    clean_sel: str,
    section: str,
    new_items: List[Dict[str, str]],
    model_used: str,
) -> Tuple[int, bool]:
    existing = _get_cached_b2_expansion(cache_key)
    if existing and isinstance(existing.get("sections"), dict):
        sections = existing["sections"]
    else:
        sections = {k: [] for k in ALLOWED_B2_SECTIONS}

    cur_list = list(sections.get(section) or [])
    cur_list.extend(new_items)
    sections[section] = cur_list
    _save_cached_b2_expansion(
        cache_key,
        clean_topic,
        clean_opt,
        clean_sel,
        sections,
        "groq",
        model_used or (existing.get("model") if existing else "") or "",
    )
    return len(cur_list), True


async def generate_more_b2_section_ideas(
    section: str,
    selected_text: str,
    topic_title: str = "",
    option_title: str = "",
    doc_title: str = "",
    exclude_sentences: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Generates 3-4 brand-new non-repeating ideas for ONE specific section and appends to SQLite cache."""
    sec_key = (section or "").strip().lower()
    if sec_key not in ALLOWED_B2_SECTIONS:
        raise ValueError("القسم المطلوب غير صالح لتوليد أفكار إضافية.")

    clean_sel, clean_topic, clean_opt, clean_doc = _normalize_inputs(
        selected_text, topic_title, option_title, doc_title
    )
    cache_key = build_b2_expansion_cache_key(clean_sel, clean_topic, clean_opt)
    existing_entry = await asyncio.to_thread(_get_cached_b2_expansion, cache_key)
    existing_sections = existing_entry.get("sections") if existing_entry else None

    excl_list = list(exclude_sentences or [])
    # Ensure cached sentences in this section are also excluded even if client missed any
    if existing_sections and isinstance(existing_sections.get(sec_key), list):
        for ex in existing_sections[sec_key]:
            if isinstance(ex, dict):
                txt = ex.get("question_de") if sec_key == "questions" else ex.get("de")
                if txt:
                    excl_list.append(str(txt))

    messages = _build_more_section_messages(
        sec_key, clean_sel, clean_topic, clean_opt, clean_doc, excl_list
    )
    raw_parsed = await asyncio.to_thread(_invoke_groq_b2_sync, messages, temperature=0.55, max_tokens=1500)
    if not isinstance(raw_parsed, dict):
        raise ReaderB2ExpanderError("رد Groq غير صالح لتوليد أفكار إضافية.", status_code=502, limit_type="invalid_json")

    raw_items = raw_parsed.get("items")
    if not isinstance(raw_items, list):
        raw_sec = raw_parsed.get("sections") if isinstance(raw_parsed.get("sections"), dict) else raw_parsed
        raw_items = raw_sec.get(sec_key) if isinstance(raw_sec, dict) else []

    seen_norms = _collect_existing_norms_for_section(existing_sections, sec_key, excl_list)
    if sec_key == "questions":
        new_items = _sanitize_question_items(raw_items, seen_norms=seen_norms, max_items=4)
    else:
        default_ang = "أفكار إضافية" if sec_key in ("advantages", "disadvantages") else ""
        new_items = _sanitize_sentence_items(
            raw_items,
            sec_key,
            seen_norms=seen_norms,
            max_items=4,
            default_angle=default_ang,
        )

    if not new_items:
        raise ReaderB2ExpanderError(
            "لم يرجع النموذج أفكاراً جديدة غير مكررة. جرّب الضغط مرة أخرى.",
            status_code=502,
            limit_type="empty",
        )

    model_used = str(raw_parsed.get("_model") or "")
    total_in_section, cache_updated = await asyncio.to_thread(
        _append_items_to_cache,
        cache_key,
        clean_topic,
        clean_opt,
        clean_sel,
        sec_key,
        new_items,
        model_used,
    )

    return {
        "cache_key": cache_key,
        "section": sec_key,
        "new_items": new_items,
        "total_in_section": total_in_section,
        "provider": "groq",
        "model": model_used,
        "cache_updated": cache_updated,
    }


def _update_cached_item_sync(
    cache_key: str,
    section: str,
    item_index: int,
    field: str,
    new_text: str,
) -> Dict[str, Any]:
    existing = _get_cached_b2_expansion(cache_key)
    if not existing or not isinstance(existing.get("sections"), dict):
        return {"updated": False}
    sections = existing["sections"]
    arr = sections.get(section)
    if not isinstance(arr, list) or item_index < 0 or item_index >= len(arr):
        return {"updated": False}
    item = arr[item_index]
    if not isinstance(item, dict):
        return {"updated": False}

    clean_new = _collapse_ws(new_text)
    if not clean_new:
        return {"updated": False}

    target_field = field if (section == "questions" and field in ("question_de", "answer_de")) else "de"
    item[target_field] = clean_new
    _save_cached_b2_expansion(
        cache_key,
        existing["topic_title"],
        existing["option_title"],
        existing["selected_text"],
        sections,
        existing.get("provider") or "groq",
        existing.get("model") or "",
    )
    return {"updated": True, "item": item}


async def update_cached_b2_expansion_item(
    selected_text: str,
    topic_title: str = "",
    option_title: str = "",
    *,
    section: str,
    item_index: int,
    field: str = "de",
    new_text: str,
) -> Dict[str, Any]:
    """Updates an in-card sentence in SQLite cache after live word/phrase substitution."""
    sec_key = (section or "").strip().lower()
    if sec_key not in ALLOWED_B2_SECTIONS:
        raise ValueError("القسم المطلوب غير صالح.")
    clean_sel, clean_topic, clean_opt, _ = _normalize_inputs(selected_text, topic_title, option_title, "")
    cache_key = build_b2_expansion_cache_key(clean_sel, clean_topic, clean_opt)
    return await asyncio.to_thread(_update_cached_item_sync, cache_key, sec_key, int(item_index), field, new_text)
