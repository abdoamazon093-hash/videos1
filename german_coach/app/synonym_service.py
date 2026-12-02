import json
import logging
import re
from typing import Any, Dict, List, Optional
from app.config import GEMINI_API_KEY
from app.gemini_keys import parse_configured_keys
from app.gemini_service import (
    _ENGLISH_LEAK_RE,
    _call_gemini_json,
    _get_client,
    _localize_arabic_terms,
    has_arabic_chars,
    has_foreign_script,
)

logger = logging.getLogger("synonym_service")

VALID_REGISTERS = {"street", "work", "both"}
REGISTER_LABEL_AR: Dict[str, str] = {
    "street": "شارع",
    "work": "عمل",
    "both": "شارع وعمل",
}
_REGISTER_ALIASES: Dict[str, str] = {
    "street": "street",
    "casual": "street",
    "daily": "street",
    "colloquial": "street",
    "alltag": "street",
    "umgangssprachlich": "street",
    "work": "work",
    "formal": "work",
    "business": "work",
    "official": "work",
    "technical": "work",
    "literary": "work",
    "beruf": "work",
    "formell": "work",
    "fachsprachlich": "work",
    "both": "both",
    "both_fine": "both",
    "street_and_work": "both",
    "all": "both",
    "neutral": "both",
}


def _clean_expected_synonyms(expected_synonyms: List[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for s in expected_synonyms or []:
        c = str(s or "").strip()
        if not c:
            continue
        low = c.lower()
        if low in seen:
            continue
        seen.add(low)
        out.append(c)
    return out


def _normalize_register(raw_reg: Any) -> Optional[str]:
    key = str(raw_reg or "").strip().lower()
    if key in VALID_REGISTERS:
        return key
    return _REGISTER_ALIASES.get(key)


def _normalize_diff_ar(raw_diff: Any) -> Optional[str]:
    if raw_diff is None:
        return None
    s = _localize_arabic_terms(raw_diff)
    if not s or s.lower() in {"null", "none", "n/a", "-"}:
        return None
    if has_foreign_script(s) or _ENGLISH_LEAK_RE.search(s) or not has_arabic_chars(s):
        return None
    words = s.split()
    if len(words) > 16:
        s = " ".join(words[:16])
    return s


def normalize_synonym_meta_list(
    raw_list: Any,
    expected_synonyms: List[str],
) -> Optional[List[Dict[str, Any]]]:
    """
    Validates and normalizes AI-returned synonym metadata list against expected_synonyms.
    NEVER injects dummy 100% fallbacks on API failure.
    """
    expected = _clean_expected_synonyms(expected_synonyms)
    if not expected or not isinstance(raw_list, list) or not raw_list:
        return None

    by_lower: Dict[str, Dict[str, Any]] = {}
    for entry in raw_list:
        if not isinstance(entry, dict):
            continue
        w = str(entry.get("word") or entry.get("synonym") or "").strip()
        if w:
            by_lower[w.lower()] = entry

    normalized: List[Dict[str, Any]] = []
    for syn in expected:
        entry = by_lower.get(syn.lower())
        if not entry:
            return None

        pct_raw = entry.get("match_pct")
        try:
            pct = int(round(float(pct_raw))) if pct_raw is not None else None
        except Exception:
            pct = None
        if pct is None or pct < 10 or pct > 100:
            return None

        reg = _normalize_register(entry.get("register"))
        if not reg:
            return None

        diff_ar = _normalize_diff_ar(entry.get("diff_ar"))
        if pct < 95 and (not diff_ar or len(diff_ar.split()) < 2):
            return None

        normalized.append({
            "word": syn,
            "match_pct": pct,
            "register": reg,
            "register_label_ar": REGISTER_LABEL_AR[reg],
            "diff_ar": diff_ar,
        })

    return normalized


def is_synonym_meta_valid(meta_list: Any, expected_synonyms: List[str]) -> bool:
    """Strict DB & cache validation for persisted clip synonym_meta_json."""
    expected = _clean_expected_synonyms(expected_synonyms)
    if not expected:
        return False
    if not isinstance(meta_list, list) or len(meta_list) != len(expected):
        return False

    expected_set = {s.lower() for s in expected}
    seen = set()
    for item in meta_list:
        if not isinstance(item, dict):
            return False
        w = str(item.get("word") or "").strip()
        if not w or w.lower() not in expected_set or w.lower() in seen:
            return False
        if has_arabic_chars(w) or has_foreign_script(w):
            return False
        seen.add(w.lower())

        pct = item.get("match_pct")
        if not isinstance(pct, int) or pct < 10 or pct > 100:
            return False

        reg = item.get("register")
        if reg not in VALID_REGISTERS:
            return False
        if item.get("register_label_ar") != REGISTER_LABEL_AR[reg]:
            return False

        diff_ar = item.get("diff_ar")
        if diff_ar is not None:
            d_s = str(diff_ar).strip()
            if not d_s or not has_arabic_chars(d_s) or has_foreign_script(d_s) or _ENGLISH_LEAK_RE.search(d_s):
                return False
        if pct < 95 and (not diff_ar or len(str(diff_ar).strip().split()) < 2):
            return False

    return len(seen) == len(expected_set)


def analyze_synonyms_batch(items: List[Dict[str, Any]]) -> Dict[int, List[Dict[str, Any]]]:
    """
    Batch-evaluates synonyms for clips (match %, street/work/both register, concise diff_ar).
    NEVER returns or persists dummy fallbacks on API failure.
    """
    if not items or not parse_configured_keys(GEMINI_API_KEY):
        return {}

    compact_input = []
    expected_by_id: Dict[int, List[str]] = {}
    for it in items:
        syns = _clean_expected_synonyms(it.get("synonyms") or [])
        if not syns:
            continue
        cid = int(it["id"])
        expected_by_id[cid] = syns
        compact_input.append({
            "id": cid,
            "word": str(it.get("text", "")).strip(),
            "arabic": str(it.get("arabic_meaning", "")).strip(),
            "synonyms": syns,
        })

    if not compact_input:
        return {}

    system_prompt = """Du bist ein hochpräziser DACH-Deutsch-Linguist.
Bewerte für jedes Wort/Ausdruck ALLE vorgegebenen Synonyme aus "synonyms" nach ehrlicher Bedeutungsübereinstimmung (%) und Register ("street" | "work" | "both"):
- "match_pct": ehrlich 10..100 (NIEMALS pauschal 100%! Nur 95-100 bei fast 1:1 Austauschbarkeit, 75-94 leichte Nuance, 50-74 Teilüberlappung, <50 anderer Kontext).
- "register": "street" (🗣️ شارع), "work" (💼 عمل), oder "both" (⚖️ شارع وعمل).
- "diff_ar": PFLICHT wenn match_pct < 95! Max 8-10 arabische Wörter über den konkreten Unterschied (NULL englische Grammatikwörter!). Wenn >= 95: null.
Antworte ausschließlich als JSON: {"items": [{"id": 1, "synonyms": [{"word": "...", "match_pct": 80, "register": "both", "diff_ar": "..."}]}]}"""

    try:
        raw_response = _call_gemini_json(
            client=None,
            prompt=json.dumps(compact_input, ensure_ascii=False),
            system_instruction=system_prompt,
            temperature=0.05,
            timeout_ms=18000,
            raise_on_rate_limit=False,
        )
        parsed = json.loads(raw_response or "{}")
        arr = parsed.get("items") if isinstance(parsed, dict) else parsed
        result: Dict[int, List[Dict[str, Any]]] = {}
        if isinstance(arr, list):
            for entry in arr:
                if not isinstance(entry, dict) or "id" not in entry:
                    continue
                cid = int(entry["id"])
                expected = expected_by_id.get(cid)
                if not expected:
                    continue
                normed = normalize_synonym_meta_list(entry.get("synonyms"), expected)
                if normed and is_synonym_meta_valid(normed, expected):
                    result[cid] = normed
        return result
    except Exception as e:
        logger.warning(f"analyze_synonyms_batch failed cleanly without saving dummy fallback: {e}")
        return {}
