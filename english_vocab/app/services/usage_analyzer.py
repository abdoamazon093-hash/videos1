import json
import logging
import re
import time
from typing import Any, Dict, List, Optional
from google import genai
from google.genai import types
from app.config import GEMINI_API_KEY

logger = logging.getLogger("english_usage_analyzer")

USAGE_SCHEMA_VERSION = 6
VALID_FREQUENCIES = {"daily", "medium", "rare"}
VALID_CONTEXTS = {"street", "work", "news_politics", "literary", "technical"}
VALID_POS = {"noun", "verb", "adjective", "adverb", "phrasal", "idiom", "phrase"}
VALID_STREET_MODES = {"original_is_natural", "both_fine", "street_preferred"}
CANDIDATE_MODELS = ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite"]

_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
_FOREIGN_SCRIPT_RE = re.compile(r"[^\u0000-\u024F\u0600-\u06FF\u2000-\u206F\s]")

POS_AR: Dict[str, str] = {
    "noun": "اسم",
    "verb": "فعل",
    "adjective": "صفة",
    "adverb": "ظرف",
    "phrasal": "فعل مركب",
    "idiom": "تعبير اصطلاحي",
    "phrase": "تعبير",
}

GRAMMAR_AR_MAP: Dict[str, str] = {
    "noun": "اسم",
    "verb": "فعل",
    "adjective": "صفة",
    "adverb": "ظرف",
    "phrasal": "فعل مركب",
    "idiom": "تعبير اصطلاحي",
    "phrase": "تعبير",
    "transitive": "متعدٍ (يأخذ مفعولاً مباشرة)",
    "intransitive": "لازم (بدون مفعول به)",
    "gerund": "فعل + ing",
}

WORK_LABEL_DEFAULT = "💼 العمل:"
STREET_LABEL_DEFAULT = "🗣️ الشارع:"

_ENGLISH_LEAK_RE = re.compile(
    r"\b(noun|verb|adjective|adverb|phrasal|idiom|phrase|transitive|intransitive)\b",
    re.IGNORECASE,
)
_WARNING_PREFIX_RE = re.compile(
    r"^(?:⚠️\s*)?(?:تنبيه\s*المعنى|فرق\s*المعنى|تنبيه\s*هام|تنبيه|ملاحظة|تحذير)\s*[:：\-–—]\s*",
    re.IGNORECASE,
)

_BANNED_GENERIC_NOTES = {
    "مفردة شائعة في الحياة اليومية.",
    "مفردة شائعة في الحياة اليومية",
    "كلمة مستخدمة في اللغة الإنجليزية.",
    "كلمة مستخدمة في اللغة الإنجليزية",
    "تُستخدم بكثرة في العمل والمواقف الرسمية.",
    "تُستخدم بكثرة في العمل والمواقف الرسمية",
    "كلمة متداولة في الحياة اليومية والعمل.",
    "كلمة متداولة في الحياة اليومية والعمل",
}

_BANNED_PREPOSITIONS = {"none", "null", "بدون", "n/a", "-", "no preposition"}


def has_arabic_chars(text: Any) -> bool:
    return bool(_ARABIC_RE.search(str(text or "")))


def has_foreign_script(text: Any) -> bool:
    return bool(_FOREIGN_SCRIPT_RE.search(str(text or "")))


def _localize_arabic_terms(text: Any) -> str:
    s = str(text or "").strip()
    if not s:
        return ""
    s = _ENGLISH_LEAK_RE.sub(lambda m: GRAMMAR_AR_MAP.get(m.group(1).lower(), m.group(1)), s)
    return re.sub(r"\s+", " ", s).strip()


def _strip_warning_prefix(text: Any) -> Optional[str]:
    s = _localize_arabic_terms(text)
    if not s or s.lower() in ("null", "none", "-", "n/a"):
        return None
    while _WARNING_PREFIX_RE.match(s):
        s = _WARNING_PREFIX_RE.sub("", s).strip()
    if len(s) < 6 or not has_arabic_chars(s) or has_foreign_script(s):
        return None
    return s


def _has_embedded_english_sentence(text: Any) -> bool:
    s = str(text or "").strip()
    if not s:
        return False
    runs = re.findall(r"[A-Za-z]+(?:\s+[A-Za-z']+){3,}", s)
    for run in runs:
        words = run.strip().split()
        if len(words) >= 4:
            return True
    return False


def _core_stem(s: str) -> str:
    t = (s or "").lower().strip()
    t = re.sub(r"\([^)]*\)", "", t)
    t = re.sub(r"^(to|a|an|the)\s+", "", t).strip()
    t = re.sub(r"\s+", " ", t)
    return t


def _clamp_pct(val: Any) -> Optional[int]:
    if val is None or isinstance(val, bool):
        return None
    try:
        n = int(round(float(val)))
        return max(5, min(95, n))
    except (ValueError, TypeError):
        return None


def _clean_text_field(val: Any, require_arabic: bool = False) -> Optional[str]:
    if not val:
        return None
    s = str(val).strip()
    if s.lower() in ("null", "none", "-", "n/a"):
        return None
    if has_foreign_script(s):
        return None
    if require_arabic and not has_arabic_chars(s):
        return None
    return s


def sanitize_street_alternative(
    alt: Any,
    word: str = "",
    headword_pos: Optional[str] = None,
    alt_pos: Optional[str] = None,
) -> Optional[str]:
    if not alt:
        return None
    s = str(alt).strip()
    if s.lower() in ("null", "none", "-", "n/a", ""):
        return None
    if has_foreign_script(s) or has_arabic_chars(s):
        return None
    if "..." in s or "…" in s:
        return None
    s = s.replace(" / ", ", ").replace("/", ", ")
    s = re.sub(r"\s+", " ", s).strip()
    if len(s) < 2 or len(s) > 48:
        return None
    if word and _core_stem(s) == _core_stem(word):
        return None
    if len(s.split()) > 6:
        return None
    return s


def _validate_work_vs_street(wvs: Any) -> Optional[Dict[str, str]]:
    if not isinstance(wvs, dict):
        return None
    work_use = _clean_text_field(wvs.get("work_use_ar"), require_arabic=True)
    street_use = _clean_text_field(wvs.get("street_use_ar"), require_arabic=True)
    if not work_use or not street_use:
        return None
    work_use = _localize_arabic_terms(work_use)
    street_use = _localize_arabic_terms(street_use)
    if len(work_use) < 8 or len(street_use) < 8:
        return None
    if _has_embedded_english_sentence(work_use) or _has_embedded_english_sentence(street_use):
        return None
    return {
        "work_label": WORK_LABEL_DEFAULT,
        "work_use_ar": work_use,
        "street_label": STREET_LABEL_DEFAULT,
        "street_use_ar": street_use,
    }


def _strip_alt_dict() -> Dict[str, Any]:
    return {
        "street_mode": "original_is_natural",
        "street_alternative": None,
        "street_alt_pos": None,
        "street_alt_meaning_ar": None,
        "street_alt_grammar": None,
        "street_alt_preposition": None,
        "street_usage_pct": None,
        "work_vs_street": None,
        "meaning_scope_warning_ar": None,
        "pos_shift_note_ar": None,
        "street_example": None,
        "street_example_ar": None,
    }


def _is_valid_quick_example(ex_de: Any, ex_ar: Any) -> bool:
    s_en = _clean_text_field(ex_de, require_arabic=False)
    s_ar = _clean_text_field(ex_ar, require_arabic=True)
    if not s_en or not s_ar:
        return False
    if has_arabic_chars(s_en) or len(s_en.split()) < 3 or len(s_en) > 150:
        return False
    if len(s_ar) < 4:
        return False
    return True


def normalize_usage_meta(
    raw: Any,
    word: str = "",
    arabic: str = "",
) -> Optional[Dict[str, Any]]:
    if not isinstance(raw, dict):
        return None
    freq = str(raw.get("frequency", "medium")).lower().strip()
    if freq not in VALID_FREQUENCIES:
        freq = "medium"
    ctx = str(raw.get("context", "work")).lower().strip()
    if ctx not in VALID_CONTEXTS:
        ctx = "work"

    note = _clean_text_field(raw.get("spoken_note"), require_arabic=True)
    if not note or note.strip() in _BANNED_GENERIC_NOTES or len(note) < 8:
        return None
    note = _localize_arabic_terms(note)

    quick_ex = _clean_text_field(raw.get("quick_example"), require_arabic=False)
    quick_ex_ar = _clean_text_field(raw.get("quick_example_ar"), require_arabic=True)
    if not _is_valid_quick_example(quick_ex, quick_ex_ar):
        return None

    hpos = str(raw.get("headword_pos") or "").lower().strip()
    if hpos not in VALID_POS:
        hpos = None

    mode = str(raw.get("street_mode") or "").lower().strip()
    if mode not in VALID_STREET_MODES:
        mode = "street_preferred" if raw.get("street_alternative") else "original_is_natural"

    alt = sanitize_street_alternative(raw.get("street_alternative"), word=word, headword_pos=hpos)
    apos = str(raw.get("street_alt_pos") or "").lower().strip()
    if apos not in VALID_POS:
        apos = None

    alt_meaning_ar = _clean_text_field(raw.get("street_alt_meaning_ar"), require_arabic=True)
    if alt_meaning_ar:
        alt_meaning_ar = _localize_arabic_terms(alt_meaning_ar)
    alt_grammar = _clean_text_field(raw.get("street_alt_grammar"), require_arabic=True)
    if alt_grammar:
        alt_grammar = _localize_arabic_terms(alt_grammar)

    alt_prep = _clean_text_field(raw.get("street_alt_preposition"), require_arabic=False)
    if alt_prep and alt_prep.lower() in _BANNED_PREPOSITIONS:
        alt_prep = None

    pct = _clamp_pct(raw.get("street_usage_pct"))
    wvs = _validate_work_vs_street(raw.get("work_vs_street"))
    scope_warn = _strip_warning_prefix(raw.get("meaning_scope_warning_ar"))

    shift_note = None
    if hpos and apos and hpos != apos:
        shift_note = f"{POS_AR[hpos]} ← {POS_AR[apos]}"
    else:
        raw_shift = _clean_text_field(raw.get("pos_shift_note_ar"), require_arabic=True)
        if raw_shift:
            shift_note = _localize_arabic_terms(raw_shift)

    ex_en = _clean_text_field(raw.get("street_example"), require_arabic=False)
    ex_ar = _clean_text_field(raw.get("street_example_ar"), require_arabic=True)

    base = {
        "usage_schema_version": USAGE_SCHEMA_VERSION,
        "frequency": freq,
        "context": ctx,
        "spoken_note": note,
        "quick_example": quick_ex,
        "quick_example_ar": quick_ex_ar,
        "headword_pos": hpos,
    }

    if mode == "original_is_natural" or not alt or not wvs or not ex_en or not ex_ar:
        base.update(_strip_alt_dict())
        return base

    if has_arabic_chars(ex_en) or len(ex_en.split()) < 3:
        base.update(_strip_alt_dict())
        return base

    if pct is not None and pct < 70 and mode == "street_preferred":
        mode = "both_fine"

    base.update({
        "street_mode": mode,
        "street_alternative": alt,
        "street_alt_pos": apos,
        "street_alt_meaning_ar": alt_meaning_ar,
        "street_alt_grammar": alt_grammar or "مباشر بدون حرف جر",
        "street_alt_preposition": alt_prep,
        "street_usage_pct": pct if pct is not None else (80 if mode == "street_preferred" else 55),
        "work_vs_street": wvs,
        "meaning_scope_warning_ar": scope_warn,
        "pos_shift_note_ar": shift_note,
        "street_example": ex_en,
        "street_example_ar": ex_ar,
    })
    return base


def is_usage_meta_valid_v6(meta: Any, word: str = "") -> bool:
    if not isinstance(meta, dict):
        return False
    if meta.get("usage_schema_version") != USAGE_SCHEMA_VERSION:
        return False
    note = str(meta.get("spoken_note") or "").strip()
    if not note or note in _BANNED_GENERIC_NOTES or has_foreign_script(note) or len(note) < 8:
        return False
    if not _is_valid_quick_example(meta.get("quick_example"), meta.get("quick_example_ar")):
        return False
    mode = meta.get("street_mode")
    if mode not in VALID_STREET_MODES:
        return False
    if mode != "original_is_natural":
        alt = meta.get("street_alternative")
        if not sanitize_street_alternative(alt, word=word):
            return False
        if not _validate_work_vs_street(meta.get("work_vs_street")):
            return False
        if not meta.get("street_example") or not meta.get("street_example_ar"):
            return False
    return True


def enrich_usage_batch_ai(items: List[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
    if not items or not GEMINI_API_KEY:
        return {}

    compact_input = [
        {"id": int(it["id"]), "word": str(it.get("word", "")).strip(), "arabic": str(it.get("arabic", "")).strip()}
        for it in items
    ]

    prompt = f"""You are a native US/UK English linguist helping Arabic learners (Schema v6).
Analyze each English word or expression — COMPACT, ACCURATE, ZERO FLUFF!

RULES:
1. "quick_example" + "quick_example_ar" (REQUIRED FOR EVERY ITEM):
   - One short natural conjugated English sentence (6–12 words) using the **original headword itself** + concise Arabic translation.
2. COMPARE WORK/FORMAL vs EVERYDAY STREET ENGLISH:
   - Examples: "postpone" -> "put off", "commence" -> "start", "inquire" -> "ask", "sufficient" -> "enough", "feasible" -> "doable".
   - Use "original_is_natural" ONLY if the headword itself is already the #1 everyday word with no more casual spoken equivalent.
3. "spoken_note": max 6-8 Arabic words explaining this specific word (never generic placeholders).
4. "work_vs_street":
   - "work_use_ar": max 8-10 Arabic words (no embedded English sentences).
   - "street_use_ar": max 8-10 Arabic words (strictly NO English example sentences inside).
5. "meaning_scope_warning_ar": max 10 Arabic words WITHOUT leading "تنبيه:" or "ملاحظة:", or null.
6. NEVER put raw English grammar/POS words ("noun", "verb", "adjective", "adverb", "phrasal", "idiom") inside Arabic fields — use Arabic only (اسم/فعل/صفة/ظرف/فعل مركب/تعبير).

JSON fields per item:
"id", "frequency" ("daily"|"medium"|"rare"), "context" ("street"|"work"|"news_politics"|"literary"|"technical"), "spoken_note", "quick_example", "quick_example_ar", "headword_pos" ("noun"|"verb"|"adjective"|"adverb"|"phrasal"|"idiom"|"phrase"), "street_mode" ("original_is_natural"|"both_fine"|"street_preferred"), "street_alternative", "street_alt_pos", "street_alt_meaning_ar", "street_alt_grammar", "street_alt_preposition", "street_usage_pct", "work_vs_street" ({{"work_use_ar": "...", "street_use_ar": "..."}}), "meaning_scope_warning_ar", "street_example", "street_example_ar".

Input:
{json.dumps(compact_input, ensure_ascii=False)}

Return ONLY valid JSON: {{"items": [...]}}"""

    client = genai.Client(api_key=GEMINI_API_KEY, http_options=types.HttpOptions(timeout=30000))
    config = types.GenerateContentConfig(response_mime_type="application/json", temperature=0.05)

    result: Dict[int, Dict[str, Any]] = {}
    src_by_id = {int(it["id"]): it for it in items}
    for attempt_idx, model_name in enumerate(CANDIDATE_MODELS):
        if attempt_idx > 0:
            time.sleep(2.0)
        try:
            resp = client.models.generate_content(model=model_name, contents=prompt, config=config)
            if resp and resp.text:
                cleaned = re.sub(r"^```(?:json)?\s*", "", resp.text.strip(), flags=re.IGNORECASE)
                cleaned = re.sub(r"\s*```$", "", cleaned).strip()
                parsed = json.loads(cleaned)
                arr = parsed.get("items") if isinstance(parsed, dict) else parsed
                if isinstance(arr, list):
                    for entry in arr:
                        if not isinstance(entry, dict) or "id" not in entry:
                            continue
                        wid = int(entry["id"])
                        src = src_by_id.get(wid, {})
                        normed = normalize_usage_meta(entry, src.get("word", ""), src.get("arabic", ""))
                        if normed and is_usage_meta_valid_v6(normed, src.get("word", "")):
                            result[wid] = normed
                    if result:
                        break
        except Exception as err:
            logger.warning(f"English usage analyzer '{model_name}' failed: {err}")
            continue

    return result
