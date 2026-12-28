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

import httpx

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

STARTER_ALLOWED_SECTIONS = frozenset(set(ALLOWED_B2_SECTIONS) | {"options"})

SECTION_ALIASES: Dict[str, str] = {
    "options": "options",
    "option": "options",
    "clarification": "clarification",
    "explanations": "clarification",
    "explanation": "clarification",
    "everyday": "everyday",
    "daily_life": "everyday",
    "example": "example",
    "examples": "example",
    "advantages": "advantages",
    "vorteile": "advantages",
    "disadvantages": "disadvantages",
    "nachteile": "disadvantages",
    "evaluation": "evaluation",
    "bewertung": "evaluation",
    "questions": "questions",
    "nachfragen": "questions",
}

MAX_PINNED_STARTERS_PER_SECTION = 12
MAX_STARTER_CHARS = 300
MAX_IMPROVISE_INPUT_CHARS = 1800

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
    "options": {
        "label_ar": "تقديم الإمكانية",
        "tab": "genauer",
        "prompt_desc": (
            "تقديم الإمكانية (Möglichkeit vorstellen): natural B2 opening sentences introducing this option inside the presentation "
            "(fitting 'Eine weitere Möglichkeit besteht darin, ...' / 'Man könnte zum Beispiel ...')."
        ),
    },
}

_SUBORDINATE_END_RE = re.compile(
    r"(?:^|[\s,])(?:dass|weil|obwohl|da|wenn|damit|sodass|so dass|falls|ob|während|bevor|nachdem|indem)$",
    re.IGNORECASE,
)
_MODAL_OR_ZU_END_RE = re.compile(
    r"(?:^|\s)(?:kann man|muss man|sollte man|soll man|will man|darf man|möchte man|könnte man|lässt sich|lassen sich|man kann|man muss|man sollte|um\s+.*?\bzu|statt\s+.*?\bzu|anstatt\s+.*?\bzu|ohne\s+.*?\bzu|dabei\s+zu|darin,\s+.*?\bzu)$",
    re.IGNORECASE,
)
_NOUN_INTRO_END_RE = re.compile(
    r"(?:^|\s)(?:ein(?:e|en|es)?\s+(?:gutes?\s+|klares?\s+|weiteres?\s+|wichtiges?\s+|großer?\s+)?(?:beispiel|vorteil|nachteil|problem|pluspunkt|aspekt)(?:\s+dafür|\s+davon|\s+dabei)?\s+(?:ist|wäre|sind)|wichtige\s+(?:gründe|vorteile|nachteile|beispiele)\s+sind|(?:wie\s+)?zum\s+beispiel|z\.\s*b\.|es\s+gibt|dazu\s+gehört|dazu\s+gehören|gibt\s+es\s+(?:unter\s+anderem)?)$",
    re.IGNORECASE,
)
_ADVERB_VORFELD_END_RE = re.compile(
    r"^(?:außerdem|deshalb|deswegen|daher|darum|trotzdem|dennoch|allerdings|einerseits|andererseits|hingegen|zusätzlich|hinzu kommt|im alltag|in der praxis|konkret|genauer gesagt|darüber hinaus|schließlich|abschließend)$",
    re.IGNORECASE,
)
_LOWERCASE_MID_CLAUSE_STARTERS = frozenset(
    {
        "man",
        "es",
        "sie",
        "wir",
        "ich",
        "du",
        "ihr",
        "der",
        "die",
        "das",
        "den",
        "dem",
        "des",
        "ein",
        "eine",
        "einen",
        "einem",
        "einer",
        "eines",
        "kein",
        "keine",
        "keinen",
        "viele",
        "mehr",
        "weniger",
        "oft",
        "meistens",
        "hier",
        "dort",
        "dabei",
        "dadurch",
        "damit",
        "so",
        "auch",
        "immer",
        "nicht",
        "sich",
    }
)


def normalize_b2_section(raw_section: str, *, allow_options: bool = True) -> str:
    """Normalizes section keys and aliases (options/explanations/daily_life/examples/bewertung)."""
    key = (raw_section or "").strip().lower()
    mapped = SECTION_ALIASES.get(key, key)
    valid = STARTER_ALLOWED_SECTIONS if allow_options else ALLOWED_B2_SECTIONS
    if mapped not in valid:
        raise ValueError(f"القسم المطلوب غير صالح: {raw_section!r}")
    return mapped


def clean_starter_prefix(starter_text: str) -> str:
    """Strips trailing ellipsis placeholders from a pinned starter while preserving punctuation."""
    txt = sanitize_b2_german_sentence(starter_text)
    if not txt:
        return ""
    txt = re.sub(r"(?:\.{2,}|…)\s*$", "", txt).strip()
    return txt


def classify_starter_syntax(starter_text: str) -> Dict[str, str]:
    """Deterministically classifies how a German continuation must attach after a pinned starter."""
    prefix = clean_starter_prefix(starter_text)
    if not prefix:
        return {"prefix": "", "rule_code": "none", "rule_desc": ""}

    if prefix.endswith((":", ".", "!", "?")):
        return {
            "prefix": prefix,
            "rule_code": "hauptsatz_verb_pos2",
            "rule_desc": (
                f'Starter "{prefix}" ends with "{prefix[-1]}" -> continuation MUST be a complete German Hauptsatz '
                "with Subject + conjugated verb in Position 2."
            ),
        }

    tail_check = prefix.rstrip(" ,;").strip()
    if _SUBORDINATE_END_RE.search(tail_check):
        return {
            "prefix": prefix,
            "rule_code": "nebensatz_verb_end",
            "rule_desc": (
                f'Starter "{prefix}" ends with a subordinating conjunction -> continuation MUST be a valid German Nebensatz '
                "with the conjugated finite verb at the VERY END of the clause."
            ),
        }

    if _MODAL_OR_ZU_END_RE.search(tail_check):
        return {
            "prefix": prefix,
            "rule_code": "modal_infinitive",
            "rule_desc": (
                f'Starter "{prefix}" opens a modal or zu-infinitive frame -> continuation MUST place the verb in the INFINITIVE '
                "at the end of the clause."
            ),
        }

    if _NOUN_INTRO_END_RE.search(tail_check):
        return {
            "prefix": prefix,
            "rule_code": "noun_phrase",
            "rule_desc": (
                f'Starter "{prefix}" is a noun/example intro -> continuation MUST be a grammatically matching Nominativ noun phrase '
                "(optionally followed by a clean relative clause ', der/die/das ...')."
            ),
        }

    if _ADVERB_VORFELD_END_RE.match(tail_check):
        return {
            "prefix": prefix,
            "rule_code": "inversion_verb_first",
            "rule_desc": (
                f'Starter "{prefix}" occupies Position 1 (Vorfeld) -> continuation MUST start immediately with the conjugated finite verb '
                "followed by the subject (V-S inversion, e.g. '... spart man ...')."
            ),
        }

    return {
        "prefix": prefix,
        "rule_code": "hauptsatz_verb_pos2",
        "rule_desc": (
            f'Starter "{prefix}" MUST continue seamlessly in valid B2 German word order (no missing verbs, no broken fragments).'
        ),
    }


def ensure_starter_attachment(sentence_de: str, active_starter: str) -> str:
    """Ensures a German sentence begins cleanly with active_starter without double prefixes or slash clutter."""
    sent = sanitize_b2_german_sentence(sentence_de)
    prefix = clean_starter_prefix(active_starter)
    if not prefix or not sent:
        return sent

    # Strip duplicated prefix if model repeated it twice
    prefix_cf = prefix.casefold()
    sent_cf = sent.casefold()
    if sent_cf.startswith(prefix_cf):
        rest = sent[len(prefix) :].lstrip(" ,")
        if rest.casefold().startswith(prefix_cf):
            rest = rest[len(prefix) :].lstrip()
        if prefix.endswith((":", ".", "!", "?")) and rest and rest[0].islower():
            rest = rest[0].upper() + rest[1:]
        joined = f"{prefix} {rest}".strip() if rest else prefix
        return _RE_SPACE_BEFORE_PUNCT.sub(r"\1", joined)

    # Check matching prefix ignoring trailing comma/colon differences
    prefix_bare = prefix.rstrip(",:;.").strip()
    if prefix_bare and sent_cf.startswith(prefix_bare.casefold()):
        rest = sent[len(prefix_bare) :].lstrip(" ,:;.")
        if prefix.endswith((":", ".", "!", "?")) and rest and rest[0].islower():
            rest = rest[0].upper() + rest[1:]
        joined = f"{prefix} {rest}".strip() if rest else prefix
        return _RE_SPACE_BEFORE_PUNCT.sub(r"\1", joined)

    # Prepend starter cleanly while adapting capitalization when continuing mid-clause
    rest = sent
    if not prefix.endswith((":", ".", "!", "?")):
        first_word_m = re.match(r"^([A-Za-zÄÖÜäöüß]+)\b", rest)
        if first_word_m and first_word_m.group(1).lower() in _LOWERCASE_MID_CLAUSE_STARTERS:
            rest = rest[0].lower() + rest[1:]
    else:
        if rest and rest[0].islower():
            rest = rest[0].upper() + rest[1:]

    joined = f"{prefix} {rest}".strip()
    return _RE_SPACE_BEFORE_PUNCT.sub(r"\1", joined)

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
_RE_SPACE_BEFORE_PUNCT = re.compile(r"\s+(?!\.{2,})([.,;:!?])")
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


def _normalize_active_starters_map(
    active_starter: str = "",
    active_starters: Optional[Dict[str, str]] = None,
) -> Dict[str, str]:
    merged: Dict[str, str] = {}
    if isinstance(active_starters, dict):
        for raw_k, raw_v in active_starters.items():
            val = clean_starter_prefix(str(raw_v or ""))
            if not val:
                continue
            try:
                sec = normalize_b2_section(str(raw_k), allow_options=True)
            except ValueError:
                continue
            merged[sec] = val
    single = clean_starter_prefix(active_starter)
    if single:
        merged["_global"] = single
    return merged


def build_b2_expansion_cache_key(
    selected_text: str,
    topic_title: str = "",
    option_title: str = "",
    *,
    active_starter: str = "",
    active_starters: Optional[Dict[str, str]] = None,
) -> str:
    """Deterministic SQLite cache key anchored to normalized topic + option + selected text + optional pinned starters."""
    norm_topic = _collapse_ws(topic_title).casefold()
    norm_option = _collapse_ws(option_title).casefold()
    norm_sel = _collapse_ws(selected_text).casefold()
    base_raw = f"{norm_topic}||{norm_option}||{norm_sel}"
    starters_norm = _normalize_active_starters_map(active_starter, active_starters)
    if starters_norm:
        starter_sig = "|".join(f"{k}={v.casefold()}" for k, v in sorted(starters_norm.items()))
        base_raw = f"{base_raw}||starters::{starter_sig}"
    digest = hashlib.sha256(base_raw.encode("utf-8")).hexdigest()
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


def _resolve_starter_for_section(
    starters_map: Dict[str, str],
    section: str,
) -> str:
    return starters_map.get(section) or starters_map.get("_global") or ""


def _build_starters_prompt_block(starters_map: Dict[str, str], target_sections: Sequence[str]) -> str:
    if not starters_map:
        return ""
    lines: List[str] = []
    for sec in target_sections:
        st = _resolve_starter_for_section(starters_map, sec)
        if not st:
            continue
        info = classify_starter_syntax(st)
        lines.append(f'- Section "{sec}": MUST start with "{info["prefix"]}" | {info["rule_desc"]}')
    if not lines:
        return ""
    return (
        "\nPINNED SENTENCE STARTERS (STRICTLY REQUIRED FOR THOSE SECTIONS):\n"
        + "\n".join(lines)
        + "\nEvery generated sentence in a pinned section MUST begin with that exact starter and satisfy its German grammar rule.\n"
    )


def _apply_starters_to_sections(
    sections: Dict[str, List[Dict[str, str]]],
    starters_map: Dict[str, str],
) -> None:
    if not starters_map:
        return
    for sec_key, items in sections.items():
        if not isinstance(items, list):
            continue
        st = _resolve_starter_for_section(starters_map, sec_key)
        if not st:
            continue
        prefix = clean_starter_prefix(st)
        for item in items:
            if not isinstance(item, dict):
                continue
            if sec_key == "questions":
                ans = str(item.get("answer_de") or "").strip()
                if ans:
                    item["answer_de"] = ensure_starter_attachment(ans, prefix)
            else:
                de_txt = str(item.get("de") or "").strip()
                if de_txt:
                    fixed = ensure_starter_attachment(de_txt, prefix)
                    item["de"] = fixed
                    item["id"] = _make_item_id(sec_key, fixed)
                    item["starter_prefix"] = prefix


def _build_full_b2_messages(
    clean_sel: str,
    clean_topic: str,
    clean_opt: str,
    clean_doc: str,
    *,
    force_refresh: bool = False,
    starters_map: Optional[Dict[str, str]] = None,
) -> List[Dict[str, str]]:
    topic_line = clean_topic or clean_doc or "Alltagsthema (Goethe B2)"
    opt_line = clean_opt or clean_sel[:90]
    refresh_note = (
        "\nProvide fresh, creative everyday angles and phrasings distinct from generic clichés."
        if force_refresh
        else ""
    )
    starters_block = _build_starters_prompt_block(starters_map or {}, ALLOWED_B2_SECTIONS)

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
        f"{starters_block}"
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
    *,
    active_starter: str = "",
) -> List[Dict[str, str]]:
    topic_line = clean_topic or clean_doc or "Alltagsthema (Goethe B2)"
    opt_line = clean_opt or clean_sel[:90]
    sec_info = SECTION_META[section]
    excl_clean = [sanitize_b2_german_sentence(x) for x in exclude_sentences if _collapse_ws(x)][:MAX_EXCLUDE_SENTENCES]
    excl_block = "\n".join(f"- {s}" for s in excl_clean) if excl_clean else "- (none yet)"
    starter_info = classify_starter_syntax(active_starter)
    starter_block = (
        f"\nACTIVE PINNED STARTER (STRICT SYNTAX BINDING):\n- {starter_info['rule_desc']}\n"
        if starter_info["prefix"]
        else ""
    )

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
        f'Selected Option Sentence: "{clean_sel}"\n'
        f"{starter_block}\n"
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
    active_starter: str = "",
    active_starters: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Generates or loads SQLite-cached 4-tab Goethe B2 expansion content (Groq-only, ZERO Gemini)."""
    clean_sel, clean_topic, clean_opt, clean_doc = _normalize_inputs(
        selected_text, topic_title, option_title, doc_title
    )
    starters_map = _normalize_active_starters_map(active_starter, active_starters)
    cache_key = build_b2_expansion_cache_key(
        clean_sel,
        clean_topic,
        clean_opt,
        active_starter=active_starter,
        active_starters=active_starters,
    )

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
        starters_map=starters_map,
    )
    temp = 0.55 if force_refresh else 0.32
    raw_parsed = await asyncio.to_thread(_invoke_groq_b2_sync, messages, temperature=temp, max_tokens=3200)
    if not isinstance(raw_parsed, dict):
        raise ReaderB2ExpanderError("رد Groq غير صالح لتفصيل B2.", status_code=502, limit_type="invalid_json")

    sections = _sanitize_b2_expansion_payload(raw_parsed)
    _apply_starters_to_sections(sections, starters_map)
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
        "active_starters": starters_map,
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
    *,
    active_starter: str = "",
    cache_key_override: str = "",
) -> Dict[str, Any]:
    """Generates 3-4 brand-new non-repeating ideas for ONE specific section and appends to SQLite cache."""
    sec_key = normalize_b2_section(section, allow_options=False)

    clean_sel, clean_topic, clean_opt, clean_doc = _normalize_inputs(
        selected_text, topic_title, option_title, doc_title
    )
    clean_starter = clean_starter_prefix(active_starter)
    cache_key = (cache_key_override or "").strip() or build_b2_expansion_cache_key(
        clean_sel,
        clean_topic,
        clean_opt,
        active_starter=clean_starter,
    )
    existing_entry = await asyncio.to_thread(_get_cached_b2_expansion, cache_key)
    if not existing_entry and not cache_key_override and clean_starter:
        # Also look up fallback base cache if client started without starter
        base_ck = build_b2_expansion_cache_key(clean_sel, clean_topic, clean_opt)
        base_entry = await asyncio.to_thread(_get_cached_b2_expansion, base_ck)
        if base_entry:
            existing_entry = base_entry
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
        sec_key,
        clean_sel,
        clean_topic,
        clean_opt,
        clean_doc,
        excl_list,
        active_starter=clean_starter,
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
        if clean_starter:
            for qit in new_items:
                if qit.get("answer_de"):
                    qit["answer_de"] = ensure_starter_attachment(qit["answer_de"], clean_starter)
    else:
        default_ang = "أفكار إضافية" if sec_key in ("advantages", "disadvantages") else ""
        new_items = _sanitize_sentence_items(
            raw_items,
            sec_key,
            seen_norms=seen_norms,
            max_items=4,
            default_angle=default_ang,
        )
        if clean_starter:
            for it in new_items:
                fixed = ensure_starter_attachment(it.get("de") or "", clean_starter)
                it["de"] = fixed
                it["id"] = _make_item_id(sec_key, fixed)
                it["starter_prefix"] = clean_starter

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
        "active_starter": clean_starter,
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
    cache_key_override: str = "",
) -> Dict[str, Any]:
    """Updates an in-card sentence in SQLite cache after live word/phrase substitution."""
    sec_key = normalize_b2_section(section, allow_options=False)
    clean_sel, clean_topic, clean_opt, _ = _normalize_inputs(selected_text, topic_title, option_title, "")
    cache_key = (cache_key_override or "").strip() or build_b2_expansion_cache_key(clean_sel, clean_topic, clean_opt)
    return await asyncio.to_thread(_update_cached_item_sync, cache_key, sec_key, int(item_index), field, new_text)


# ============================================================================
# Pinned Sentence Starters (`📌 مقدماتي المثبتة`) — CRUD & 1-Time Grammar Check
# ============================================================================


def _row_to_starter_dict(row: Any) -> Dict[str, Any]:
    return {
        "id": int(row["id"]),
        "section": str(row["section"]),
        "starter_text": str(row["starter_text"]),
        "is_active": bool(int(row["is_active"] or 0)),
        "syntax_rule": classify_starter_syntax(str(row["starter_text"])).get("rule_code", "none"),
        "created_at": str(row["created_at"]),
        "updated_at": str(row["updated_at"] or row["created_at"]),
    }


def list_b2_pinned_starters(section: Optional[str] = None) -> Dict[str, Any]:
    """Lists pinned B2 starters cleanly, optionally filtered by section."""
    sec_filter: Optional[str] = None
    if section is not None and str(section).strip():
        sec_filter = normalize_b2_section(str(section), allow_options=True)

    with get_db() as conn:
        _ensure_reader_tables(conn)
        if sec_filter:
            rows = conn.execute(
                """
                SELECT id, section, starter_text, is_active, created_at, updated_at
                FROM reader_b2_pinned_starters
                WHERE section = ?
                ORDER BY id ASC
                """,
                (sec_filter,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, section, starter_text, is_active, created_at, updated_at
                FROM reader_b2_pinned_starters
                ORDER BY section ASC, id ASC
                """
            ).fetchall()

        items = [_row_to_starter_dict(r) for r in rows]
        active_by_section: Dict[str, str] = {}
        for it in items:
            if it["is_active"] and it["section"] not in active_by_section:
                active_by_section[it["section"]] = it["starter_text"]
        return {
            "items": items,
            "active_by_section": active_by_section,
            "total": len(items),
        }


def get_active_b2_starters_map() -> Dict[str, str]:
    """Returns a {section: active_starter_text} dictionary from SQLite."""
    return list_b2_pinned_starters().get("active_by_section", {})


def create_b2_pinned_starter(
    section: str,
    starter_text: str,
    *,
    is_active: bool = True,
) -> Dict[str, Any]:
    """Creates (or activates if duplicate) a pinned starter for a presentation section."""
    sec_key = normalize_b2_section(section, allow_options=True)
    clean_text = sanitize_b2_german_sentence(starter_text)[:MAX_STARTER_CHARS].strip()
    if not clean_text:
        raise ValueError("نص المقدمة المثبتة فارغ.")

    now = _utc_now_iso()
    with get_db() as conn:
        _ensure_reader_tables(conn)
        existing_rows = conn.execute(
            """
            SELECT id, section, starter_text, is_active, created_at, updated_at
            FROM reader_b2_pinned_starters
            WHERE section = ?
            ORDER BY id ASC
            """,
            (sec_key,),
        ).fetchall()

        norm_target = clean_starter_prefix(clean_text).casefold()
        for r in existing_rows:
            if clean_starter_prefix(str(r["starter_text"])).casefold() == norm_target:
                rid = int(r["id"])
                if is_active:
                    conn.execute(
                        "UPDATE reader_b2_pinned_starters SET is_active = 0, updated_at = ? WHERE section = ?",
                        (now, sec_key),
                    )
                    conn.execute(
                        "UPDATE reader_b2_pinned_starters SET is_active = 1, starter_text = ?, updated_at = ? WHERE id = ?",
                        (clean_text, now, rid),
                    )
                else:
                    conn.execute(
                        "UPDATE reader_b2_pinned_starters SET starter_text = ?, updated_at = ? WHERE id = ?",
                        (clean_text, now, rid),
                    )
                refetched = conn.execute(
                    "SELECT id, section, starter_text, is_active, created_at, updated_at FROM reader_b2_pinned_starters WHERE id = ?",
                    (rid,),
                ).fetchone()
                return _row_to_starter_dict(refetched)

        if len(existing_rows) >= MAX_PINNED_STARTERS_PER_SECTION:
            raise ValueError(f"الحد الأقصى للمقدمات المثبتة في هذا القسم هو {MAX_PINNED_STARTERS_PER_SECTION}.")

        if is_active:
            conn.execute(
                "UPDATE reader_b2_pinned_starters SET is_active = 0, updated_at = ? WHERE section = ?",
                (now, sec_key),
            )
        cur = conn.execute(
            """
            INSERT INTO reader_b2_pinned_starters (section, starter_text, is_active, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (sec_key, clean_text, 1 if is_active else 0, now, now),
        )
        new_id = int(cur.lastrowid)
        row = conn.execute(
            "SELECT id, section, starter_text, is_active, created_at, updated_at FROM reader_b2_pinned_starters WHERE id = ?",
            (new_id,),
        ).fetchone()
        return _row_to_starter_dict(row)


def update_b2_pinned_starter(
    starter_id: int,
    *,
    starter_text: Optional[str] = None,
    is_active: Optional[bool] = None,
) -> Optional[Dict[str, Any]]:
    """Updates starter text or toggles active status (ensuring at most one active starter per section)."""
    now = _utc_now_iso()
    with get_db() as conn:
        _ensure_reader_tables(conn)
        existing = conn.execute(
            "SELECT id, section, starter_text, is_active, created_at, updated_at FROM reader_b2_pinned_starters WHERE id = ?",
            (int(starter_id),),
        ).fetchone()
        if not existing:
            return None

        sec_key = str(existing["section"])
        next_text = str(existing["starter_text"])
        if starter_text is not None:
            cleaned = sanitize_b2_german_sentence(starter_text)[:MAX_STARTER_CHARS].strip()
            if not cleaned:
                raise ValueError("نص المقدمة المثبتة لا يمكن أن يكون فارغاً.")
            next_text = cleaned

        next_active = bool(int(existing["is_active"] or 0))
        if is_active is not None:
            next_active = bool(is_active)
            if next_active:
                conn.execute(
                    "UPDATE reader_b2_pinned_starters SET is_active = 0, updated_at = ? WHERE section = ?",
                    (now, sec_key),
                )

        conn.execute(
            """
            UPDATE reader_b2_pinned_starters
            SET starter_text = ?, is_active = ?, updated_at = ?
            WHERE id = ?
            """,
            (next_text, 1 if next_active else 0, now, int(starter_id)),
        )
        row = conn.execute(
            "SELECT id, section, starter_text, is_active, created_at, updated_at FROM reader_b2_pinned_starters WHERE id = ?",
            (int(starter_id),),
        ).fetchone()
        return _row_to_starter_dict(row)


def clear_active_b2_starter(section: str) -> Dict[str, Any]:
    """Sets all pinned starters in a section to inactive ('تلقائي / بدون قيد')."""
    sec_key = normalize_b2_section(section, allow_options=True)
    now = _utc_now_iso()
    with get_db() as conn:
        _ensure_reader_tables(conn)
        conn.execute(
            "UPDATE reader_b2_pinned_starters SET is_active = 0, updated_at = ? WHERE section = ?",
            (now, sec_key),
        )
    return {"section": sec_key, "active_starter": ""}


def delete_b2_pinned_starter(starter_id: int) -> bool:
    """Deletes a pinned starter by ID."""
    with get_db() as conn:
        _ensure_reader_tables(conn)
        cur = conn.execute("DELETE FROM reader_b2_pinned_starters WHERE id = ?", (int(starter_id),))
        return int(cur.rowcount or 0) > 0


async def check_b2_starter_grammar(section: str, starter_text: str) -> Dict[str, Any]:
    """Runs a 1-time Groq grammar & naturalness check on a candidate German B2 sentence starter."""
    sec_key = normalize_b2_section(section, allow_options=True)
    clean_text = sanitize_b2_german_sentence(starter_text)[:MAX_STARTER_CHARS].strip()
    if not clean_text:
        raise ValueError("يرجى كتابة بداية الجملة بالألمانية أولاً.")

    sec_label = SECTION_META.get(sec_key, {}).get("label_ar", sec_key)
    syntax_info = classify_starter_syntax(clean_text)

    system_prompt = (
        "You are an expert Goethe-Zertifikat B2 German grammar & Redemittel coach for Arabic-speaking learners.\n"
        "You validate open-ended German sentence starters (Satzanfänge / Redemittel) before pinning.\n"
        "IMPORTANT: Starters are INTENTIONALLY incomplete sentence openings like 'Ein großer Vorteil ist, dass ...' or 'Im Alltag:'. "
        "Do NOT mark a valid open starter as wrong just because it waits for a continuation!\n"
        "ONLY flag real German grammar mistakes (e.g. plural/singular mismatch like 'Die Vorteile ist', wrong article/case/preposition, "
        "broken conjunctions like 'und...', spelling errors) OR awkward literal Arabic->German phrasing (e.g. 'viele Formen').\n"
        "Respond ONLY with valid JSON."
    )
    user_prompt = (
        f'Presentation Section: "{sec_key}" ({sec_label})\n'
        f'Candidate Starter: "{clean_text}"\n\n'
        "Return ONLY valid JSON with this exact schema:\n"
        "{\n"
        '  "is_valid": true,\n'
        '  "issue_ar": "1 short Arabic line explaining the mistake if is_valid is false, otherwise empty string",\n'
        '  "suggestions": ["1-2 corrected natural Goethe B2 starter templates ending cleanly if is_valid is false, otherwise []"]\n'
        "}"
    )

    raw = await asyncio.to_thread(
        _invoke_groq_b2_sync,
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
        temperature=0.15,
        max_tokens=550,
    )
    if not isinstance(raw, dict):
        raise ReaderB2ExpanderError("رد Groq غير صالح لفحص المقدمة.", status_code=502, limit_type="invalid_json")

    is_valid = bool(raw.get("is_valid"))
    issue_ar = _collapse_ws(str(raw.get("issue_ar") or ""))[:240]
    raw_sugs = raw.get("suggestions") if isinstance(raw.get("suggestions"), list) else []
    suggestions: List[str] = []
    seen_s: set[str] = set()
    for s in raw_sugs:
        cs = sanitize_b2_german_sentence(str(s or ""))[:MAX_STARTER_CHARS].strip()
        if cs and cs.casefold() not in seen_s:
            seen_s.add(cs.casefold())
            suggestions.append(cs)
            if len(suggestions) >= 2:
                break

    if not is_valid and not suggestions:
        is_valid = True
        issue_ar = ""

    return {
        "section": sec_key,
        "starter_text": clean_text,
        "is_valid": is_valid,
        "verdict": "ok" if is_valid else "needs_fix",
        "issue_ar": "" if is_valid else (issue_ar or "تحتاج الصياغة لتصحيح نحوي أو أسلوب B2 طبيعي."),
        "suggestions": [] if is_valid else suggestions,
        "syntax_rule": syntax_info["rule_code"],
        "provider": "groq",
        "model": str(raw.get("_model") or ""),
    }


# ============================================================================
# 3-Layer Improvisation Refiner (`🎙️ ارتجل جملتك`) + Groq Whisper Fallback
# ============================================================================


def _build_option_key(selected_text: str, topic_title: str, option_title: str) -> str:
    norm_t = _collapse_ws(topic_title).casefold()
    norm_o = _collapse_ws(option_title).casefold()
    norm_s = _collapse_ws(selected_text).casefold()
    return hashlib.sha256(f"{norm_t}||{norm_o}||{norm_s}".encode("utf-8")).hexdigest()[:24]


def _save_improvisation_sync(
    option_key: str,
    section: str,
    user_input: str,
    input_lang: str,
    active_starter: str,
    payload: Dict[str, Any],
    model_used: str,
) -> int:
    now = _utc_now_iso()
    res_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    with get_db() as conn:
        _ensure_reader_tables(conn)
        cur = conn.execute(
            """
            INSERT INTO reader_b2_improvisations (
                option_key, section, user_input, input_lang, active_starter,
                result_json, provider, model, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                option_key,
                section,
                user_input,
                input_lang,
                active_starter,
                res_json,
                "groq",
                model_used,
                now,
            ),
        )
        return int(cur.lastrowid)


def list_b2_improvisations(
    selected_text: str = "",
    topic_title: str = "",
    option_title: str = "",
    limit: int = 12,
) -> List[Dict[str, Any]]:
    """Lists recent saved B2 improvisation outputs for the current option from SQLite."""
    opt_key = _build_option_key(selected_text, topic_title, option_title)
    safe_lim = max(1, min(30, int(limit or 12)))
    with get_db() as conn:
        _ensure_reader_tables(conn)
        rows = conn.execute(
            """
            SELECT id, option_key, section, user_input, input_lang, active_starter,
                   result_json, provider, model, created_at
            FROM reader_b2_improvisations
            WHERE option_key = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (opt_key, safe_lim),
        ).fetchall()
    out: List[Dict[str, Any]] = []
    for r in rows:
        try:
            parsed = json.loads(str(r["result_json"] or "{}"))
            if isinstance(parsed, dict):
                parsed["id"] = int(r["id"])
                parsed["created_at"] = str(r["created_at"])
                out.append(parsed)
        except Exception:
            continue
    return out


async def improvise_b2_sentence(
    user_input: str,
    *,
    input_lang: str = "de",
    topic_title: str = "",
    option_title: str = "",
    selected_text: str = "",
    section: str = "clarification",
    active_starter: str = "",
) -> Dict[str, Any]:
    """Refines learner's own German or Arabic improvisation into 3 crisp B2 layers (Groq-only, ZERO Gemini)."""
    clean_input = _collapse_ws(user_input)[:MAX_IMPROVISE_INPUT_CHARS].strip()
    if not clean_input:
        raise ValueError("يرجى كتابة فكرتك أو التحدث بالمايك أولاً.")

    sec_key = normalize_b2_section(section, allow_options=True)
    lang_norm = "ar" if (input_lang or "").strip().lower().startswith("ar") else "de"
    clean_topic = _collapse_ws(topic_title)[:MAX_TITLE_CHARS] or "Goethe B2 Sprechen Teil 1"
    clean_opt = _collapse_ws(option_title)[:MAX_TITLE_CHARS] or _collapse_ws(selected_text)[:90] or "Option"
    clean_sel = _collapse_ws(selected_text)[:MAX_SELECTED_CHARS]
    clean_starter = clean_starter_prefix(active_starter)
    syntax_info = classify_starter_syntax(clean_starter)
    sec_label = SECTION_META.get(sec_key, {}).get("label_ar", sec_key)

    starter_instruction = (
        f"ACTIVE PINNED STARTER (MANDATORY FOR b2_standard.de AND b2_stronger.de):\n"
        f'- {syntax_info["rule_desc"]}\n'
        f'- Both `b2_standard.de` and `b2_stronger.de` MUST start with "{syntax_info["prefix"]}" cleanly integrated with ZERO grammatical errors.\n'
        if clean_starter
        else "- No pinned starter selected: choose a natural, smooth Goethe B2 opening fitting this section.\n"
    )

    if lang_norm == "de":
        lang_task = (
            "INPUT LANGUAGE: GERMAN (Learner improvised in German).\n"
            "- Layer 1 (`evaluation`): Evaluate the learner's EXACT German sentence honestly.\n"
            '  * `verdict`: "good" (if already accurate & B2-ready), "minor_fixes" (understandable with small mistakes), or "needs_work" (clear grammar errors).\n'
            '  * `verdict_label_ar`: "✅ صح وقريبة من B2" OR "🟡 مفهومة وتحتاج تصحيح بسيط" OR "🔴 فيها أخطاء نحوية".\n'
            "  * `corrected_user_de`: Fix ONLY real grammar mistakes in the learner's own sentence while keeping their exact words/structure.\n"
            "  * `mistakes_ar`: 0-3 ultra-brief Arabic bullets pointing ONLY to actual mistakes made (gender/article, verb conjugation, verb position, preposition). Empty list [] if verdict is 'good'.\n"
        )
    else:
        lang_task = (
            "INPUT LANGUAGE: EGYPTIAN / ARABIC (Learner expressed their idea in Arabic because they needed German phrasing).\n"
            "- Layer 1 (`evaluation`): Set `verdict`: \"from_arabic\", `verdict_label_ar`: \"💡 بناء الجملة من فكرتك بالعربي\", "
            "`corrected_user_de`: \"\", `mistakes_ar`: [].\n"
        )

    system_prompt = (
        "You are an empathetic, expert Goethe-Zertifikat B2 Sprechen Teil 1 coach for Arabic-speaking learners.\n"
        "GOLDEN RULE: Keep the learner's OWN idea, voice, and familiar core words alive! Do NOT replace their idea with stiff textbook C1.\n"
        "ZERO SLASHES ('/'): NEVER use '/' word alternatives anywhere in German text. Every German field must be ONE clean speakable sentence.\n"
        "Respond ONLY with valid JSON."
    )

    user_prompt = (
        f'Parent Topic (Thema): "{clean_topic}"\n'
        f'Chosen Option: "{clean_opt}"\n'
        f'Option Context Text: "{clean_sel}"\n'
        f'Target Section: "{sec_key}" ({sec_label})\n'
        f'Learner Input ({lang_norm}): "{clean_input}"\n\n'
        f"{starter_instruction}\n"
        f"{lang_task}\n"
        "- Layer 2 (`b2_standard` — الأساسي للحفظ): Keep the learner's exact idea and simple familiar core vocabulary, "
        "attach smoothly to the active pinned starter (if any), and upgrade sentence flow by adding ONE natural B2 connector "
        "(weil, damit, sodass, obwohl, da, statt ... zu, indem). Explain in 1 short Arabic line (`connector_why_ar`) why that connector fits here "
        "(e.g. '💡 أضفنا sodass للنتيجة عشان نربط السبب بالنتيجة'), plus a short natural Arabic meaning (`ar`).\n"
        "- Layer 3 (`b2_stronger` — نسخة B2 أقوى اختيارية): Same exact idea from the learner attached to the active pinned starter (if any), "
        "with 1-2 stronger natural B2 verbs/expressions for higher exam marks (still 100% speakable), plus `upgrade_note_ar` and `ar`.\n\n"
        "Return ONLY valid JSON matching this exact schema:\n"
        "{\n"
        '  "evaluation": {\n'
        '    "verdict": "minor_fixes",\n'
        '    "verdict_label_ar": "🟡 مفهومة وتحتاج تصحيح بسيط",\n'
        '    "corrected_user_de": "...",\n'
        '    "mistakes_ar": ["..."]\n'
        "  },\n"
        '  "b2_standard": {\n'
        '    "de": "...",\n'
        '    "ar": "...",\n'
        '    "connector_used": "sodass",\n'
        '    "connector_why_ar": "💡 أضفنا ..."\n'
        "  },\n"
        '  "b2_stronger": {\n'
        '    "de": "...",\n'
        '    "ar": "...",\n'
        '    "upgrade_note_ar": "✨ ..."\n'
        "  }\n"
        "}"
    )

    raw = await asyncio.to_thread(
        _invoke_groq_b2_sync,
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
        temperature=0.28,
        max_tokens=1600,
    )
    if not isinstance(raw, dict):
        raise ReaderB2ExpanderError("رد Groq غير صالح لتحسين الجملة.", status_code=502, limit_type="invalid_json")

    raw_eval = raw.get("evaluation") if isinstance(raw.get("evaluation"), dict) else {}
    raw_std = raw.get("b2_standard") if isinstance(raw.get("b2_standard"), dict) else {}
    raw_str = raw.get("b2_stronger") if isinstance(raw.get("b2_stronger"), dict) else {}

    std_de = sanitize_b2_german_sentence(str(raw_std.get("de") or ""))
    str_de = sanitize_b2_german_sentence(str(raw_str.get("de") or ""))
    if clean_starter:
        if std_de:
            std_de = ensure_starter_attachment(std_de, clean_starter)
        if str_de:
            str_de = ensure_starter_attachment(str_de, clean_starter)

    if not std_de:
        raise ReaderB2ExpanderError("لم يرجع النموذج جملة B2 صالحة. جرّب مرة أخرى.", status_code=502, limit_type="empty")
    if not str_de:
        str_de = std_de

    verdict_raw = str(raw_eval.get("verdict") or ("from_arabic" if lang_norm == "ar" else "minor_fixes")).strip().lower()
    if lang_norm == "ar":
        verdict = "from_arabic"
        verdict_label = "✅ تم بناء جملة B2 من فكرتك بالعربي"
        corrected_user_de = ""
        mistakes_ar: List[str] = []
    else:
        if verdict_raw not in ("good", "minor_fixes", "needs_work"):
            verdict_raw = "minor_fixes"
        verdict = verdict_raw
        default_labels = {
            "good": "✅ صح وقريبة من B2",
            "minor_fixes": "🟡 مفهومة وتحتاج تصحيح بسيط",
            "needs_work": "🔴 فيها أخطاء نحوية",
        }
        verdict_label = _collapse_ws(str(raw_eval.get("verdict_label_ar") or "")) or default_labels[verdict]
        corrected_user_de = sanitize_b2_german_sentence(str(raw_eval.get("corrected_user_de") or ""))
        raw_mistakes = raw_eval.get("mistakes_ar") if isinstance(raw_eval.get("mistakes_ar"), list) else []
        mistakes_ar = [_collapse_ws(str(m))[:220] for m in raw_mistakes if _collapse_ws(str(m))][:3]

    std_id = f"imp_std_{hashlib.sha1(f'{sec_key}::{std_de}'.encode('utf-8')).hexdigest()[:10]}"
    str_id = f"imp_str_{hashlib.sha1(f'{sec_key}::{str_de}'.encode('utf-8')).hexdigest()[:10]}"

    result_payload: Dict[str, Any] = {
        "section": sec_key,
        "input_lang": lang_norm,
        "user_input": clean_input,
        "active_starter": clean_starter,
        "starter_prefix": clean_starter,
        "evaluation": {
            "verdict": verdict,
            "verdict_label_ar": verdict_label,
            "corrected_user_de": corrected_user_de,
            "mistakes_ar": mistakes_ar,
        },
        "b2_standard": {
            "id": std_id,
            "de": std_de,
            "ar": _collapse_ws(str(raw_std.get("ar") or "")),
            "connector_used": _collapse_ws(str(raw_std.get("connector_used") or ""))[:40],
            "connector_why_ar": _collapse_ws(str(raw_std.get("connector_why_ar") or ""))[:240],
            "starter_prefix": clean_starter,
        },
        "b2_stronger": {
            "id": str_id,
            "de": str_de,
            "ar": _collapse_ws(str(raw_str.get("ar") or "")),
            "upgrade_note_ar": _collapse_ws(str(raw_str.get("upgrade_note_ar") or ""))[:240],
            "starter_prefix": clean_starter,
        },
        "provider": "groq",
        "model": str(raw.get("_model") or ""),
    }

    option_key = _build_option_key(clean_sel, clean_topic, clean_opt)
    row_id = await asyncio.to_thread(
        _save_improvisation_sync,
        option_key,
        sec_key,
        clean_input,
        lang_norm,
        clean_starter,
        result_payload,
        result_payload["model"],
    )
    result_payload["id"] = row_id
    result_payload["option_key"] = option_key
    return result_payload


async def transcribe_reader_mic_audio(
    audio_bytes: bytes,
    *,
    filename: str = "speech.webm",
    content_type: str = "audio/webm",
    language: str = "de",
) -> Dict[str, Any]:
    """Optional Groq Whisper STT fallback for B2 improvisation mic (ZERO Gemini)."""
    api_key = _resolve_groq_api_key()
    if not api_key:
        raise ReaderB2ExpanderError(
            "مفتاح GROQ_API_KEY غير مضبوط في .env.",
            status_code=503,
            limit_type="no_key",
        )
    if not audio_bytes or len(audio_bytes) < 200:
        return {"text": "", "engine": "groq-whisper", "model": "", "empty": True}

    lang_norm = "ar" if (language or "de").strip().lower().startswith("ar") else "de"
    candidates = ("whisper-large-v3-turbo", "whisper-large-v3")
    last_err = ""
    async with httpx.AsyncClient(timeout=httpx.Timeout(18.0, connect=4.0)) as client:
        for model_name in candidates:
            try:
                resp = await client.post(
                    "https://api.groq.com/openai/v1/audio/transcriptions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    data={
                        "model": model_name,
                        "language": lang_norm,
                        "response_format": "json",
                        "temperature": "0",
                    },
                    files={"file": (filename or "speech.webm", audio_bytes, content_type or "audio/webm")},
                )
                if resp.status_code == 200:
                    data = resp.json() or {}
                    txt = _collapse_ws(str(data.get("text") or ""))
                    return {
                        "text": txt,
                        "engine": "groq-whisper",
                        "model": model_name,
                        "empty": not bool(txt),
                    }
                if resp.status_code == 429:
                    retry_after = float(resp.headers.get("retry-after") or 0.0)
                    raise ReaderB2ExpanderError(
                        "تم الوصول للحد المؤقت لخدمة تفريغ الصوت Groq Whisper (HTTP 429).",
                        status_code=429,
                        retry_after_sec=retry_after,
                        limit_type="tpm",
                    )
                last_err = f"HTTP {resp.status_code}"
                if resp.status_code not in (500, 502, 503, 504):
                    break
            except ReaderB2ExpanderError:
                raise
            except Exception as exc:
                last_err = type(exc).__name__
    raise ReaderB2ExpanderError(
        f"تعذر تفريغ الصوت عبر Groq Whisper ({last_err or 'error'}).",
        status_code=502,
        limit_type="stt_error",
    )
