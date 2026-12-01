import json
import logging
import re
from typing import Any, Dict, List, Optional
from google import genai
from google.genai import types
from app.config import GEMINI_API_KEY

logger = logging.getLogger("english_preposition_service")

CANDIDATE_MODELS = ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite"]
SCHEMA_VERSION = 3
DEEP_EXPLAIN_SCHEMA_VERSION = 2
VALID_POS = {"verb", "adjective", "noun", "phrasal", "idiom", "phrase"}
VALID_MODES = {"direct_only", "direct_plus_common_prep", "required_prep"}
FORBIDDEN_PSEUDO_PREPS = {"", "none", "null", "n/a", "-", "no preposition", "بدون", "لا يوجد"}


def _clean_tip(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    s = re.sub(r"\s+", " ", str(raw)).strip()
    return s or None


def normalize_preposition_meta(raw: Any, word: str = "") -> Optional[Dict[str, Any]]:
    if not isinstance(raw, dict):
        return None

    pos = str(raw.get("pos") or "phrase").lower().strip()
    if pos not in VALID_POS:
        pos = "phrase"

    usage_mode = str(raw.get("usage_mode") or "").lower().strip()
    raw_items = raw.get("items") or []
    items: List[Dict[str, str]] = []

    if isinstance(raw_items, list):
        seen_keys = set()
        for entry in raw_items:
            if not isinstance(entry, dict):
                continue
            prep = str(entry.get("preposition") or "").strip().lower()
            if prep in FORBIDDEN_PSEUDO_PREPS:
                continue
            case_label = str(entry.get("case") or "+ Noun / V-ing").strip()
            case_short = str(entry.get("case_short") or "+N/ing").strip()
            if any(bad in case_label.lower() for bad in ("akkusativ", "dativ", "genitiv")):
                case_label = "+ Noun / V-ing"
            if case_short in ("+A", "+D", "+G", "+A/+D"):
                case_short = "+N/ing"

            when_ar = str(entry.get("when_ar") or "").strip()
            mini_example = str(entry.get("mini_example") or "").strip()
            mini_example_ar = str(entry.get("mini_example_ar") or "").strip()
            if not when_ar or not mini_example:
                continue

            strength = "common" if str(entry.get("strength")).lower().strip() == "common" else "required"
            formula = str(entry.get("formula") or f"{prep} ({case_short})").strip()
            pk = f"{prep}_{case_short}"
            if pk in seen_keys:
                continue
            seen_keys.add(pk)
            items.append({
                "preposition": prep,
                "case": case_label,
                "case_short": case_short,
                "strength": strength,
                "formula": formula,
                "when_ar": when_ar,
                "mini_example": mini_example,
                "mini_example_ar": mini_example_ar,
                "pattern_key": pk,
            })

    if not items:
        usage_mode = "direct_only"
    elif usage_mode not in ("direct_plus_common_prep", "required_prep"):
        has_req = any(it["strength"] == "required" for it in items)
        usage_mode = "required_prep" if has_req else "direct_plus_common_prep"

    return {
        "schema_version": SCHEMA_VERSION,
        "pos": pos,
        "is_reflexive": bool(raw.get("is_reflexive", False)),
        "usage_mode": usage_mode,
        "direct_pattern": str(raw.get("direct_pattern") or "").strip() or None,
        "direct_note_ar": str(raw.get("direct_note_ar") or "").strip() or None,
        "direct_example": str(raw.get("direct_example") or "").strip() or None,
        "direct_example_ar": str(raw.get("direct_example_ar") or "").strip() or None,
        "has_preposition": len(items) > 0,
        "items": items,
        "pattern_tip_ar": _clean_tip(raw.get("pattern_tip_ar")) if items else None,
    }


def is_preposition_meta_valid_v3(meta: Any) -> bool:
    if not isinstance(meta, dict):
        return False
    if meta.get("schema_version") != SCHEMA_VERSION:
        return False
    mode = meta.get("usage_mode")
    if mode not in VALID_MODES:
        return False
    items = meta.get("items")
    if not isinstance(items, list):
        return False
    if mode == "direct_only":
        return len(items) == 0
    if len(items) == 0:
        return False
    for it in items:
        if not isinstance(it, dict):
            return False
        if str(it.get("preposition") or "").strip().lower() in FORBIDDEN_PSEUDO_PREPS:
            return False
        if not it.get("mini_example") or not it.get("when_ar"):
            return False
    return True


def lookup_known_preposition(text: str) -> Optional[Dict[str, Any]]:
    return None


def analyze_prepositions_batch(texts: List[str]) -> Dict[str, Dict[str, Any]]:
    clean_texts = [t.strip() for t in texts if t and t.strip()]
    if not clean_texts or not GEMINI_API_KEY:
        return {}

    prompt = f"""You are a native English linguist for Arabic learners.
Analyze fixed prepositions & common collocations ONLY for English expressions that genuinely take a preposition (e.g. rely on, depend on, look forward to + V-ing, interested in, responsible for, apologize for).
If the item works directly without a fixed preposition, return "usage_mode": "direct_only" and "items": [].

JSON format: {{"items": [{{"text": "...", "pos": "verb"|"adjective"|"noun"|"phrasal"|"phrase", "usage_mode": "direct_only"|"direct_plus_common_prep"|"required_prep", "items": [{{"preposition": "...", "case": "+ Noun / V-ing", "case_short": "+N/ing", "strength": "required"|"common", "formula": "...", "when_ar": "...", "mini_example": "...", "mini_example_ar": "..."}}], "pattern_tip_ar": "..."}}]}}

Input: {json.dumps(clean_texts, ensure_ascii=False)}"""

    client = genai.Client(api_key=GEMINI_API_KEY, http_options=types.HttpOptions(timeout=30000))
    config = types.GenerateContentConfig(response_mime_type="application/json", temperature=0.05)

    for model_name in CANDIDATE_MODELS:
        try:
            resp = client.models.generate_content(model=model_name, contents=prompt, config=config)
            if resp and resp.text:
                cleaned = re.sub(r"^```(?:json)?\s*", "", resp.text.strip(), flags=re.IGNORECASE)
                cleaned = re.sub(r"\s*```$", "", cleaned).strip()
                parsed = json.loads(cleaned)
                arr = parsed.get("items") if isinstance(parsed, dict) else parsed
                res: Dict[str, Dict[str, Any]] = {}
                if isinstance(arr, list):
                    orig_map = {t.lower(): t for t in clean_texts}
                    for idx, entry in enumerate(arr):
                        if not isinstance(entry, dict):
                            continue
                        k = str(entry.get("text") or "").strip() or (clean_texts[idx] if idx < len(clean_texts) else "")
                        if not k:
                            continue
                        orig_k = orig_map.get(k.lower(), k)
                        normed = normalize_preposition_meta(entry, orig_k)
                        if normed and is_preposition_meta_valid_v3(normed):
                            res[orig_k] = normed
                    if res:
                        return res
        except Exception as e:
            logger.warning(f"English clip prep analyzer '{model_name}' failed: {e}")
    return {}


def generate_deep_explain(word: str, arabic: str = "", prep_meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if GEMINI_API_KEY:
        prompt = f"""Explain the English expression "{word}" (Arabic: "{arabic}") clearly in Arabic.
Preposition context: {json.dumps(prep_meta or {}, ensure_ascii=False)}
Return ONLY valid JSON:
{{
  "summary_ar": "شرح واضح ومباشر لاستخدام الكلمة وحروف الجر المرتبطة بها إن وجدت",
  "usage_formula": "صيغة الاستخدام (مثال: look forward to + V-ing)",
  "examples": [{{"de": "Natural English example sentence.", "ar": "الترجمة العربية"}}],
  "common_mistake_ar": "خطأ شائع وكيفية تجنبه"
}}"""
        client = genai.Client(api_key=GEMINI_API_KEY, http_options=types.HttpOptions(timeout=20000))
        config = types.GenerateContentConfig(response_mime_type="application/json", temperature=0.1)
        for model_name in CANDIDATE_MODELS:
            try:
                resp = client.models.generate_content(model=model_name, contents=prompt, config=config)
                if resp and resp.text:
                    cleaned = re.sub(r"^```(?:json)?\s*", "", resp.text.strip(), flags=re.IGNORECASE)
                    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
                    parsed = json.loads(cleaned)
                    if parsed.get("summary_ar"):
                        parsed["schema_version"] = DEEP_EXPLAIN_SCHEMA_VERSION
                        return parsed
            except Exception as e:
                logger.warning(f"English clip deep explain failed on {model_name}: {e}")

    return {
        "schema_version": DEEP_EXPLAIN_SCHEMA_VERSION,
        "summary_ar": f"تُستخدم العبارة الإنجليزية «{word}» ({arabic or 'بمعناها الأساسي'}) في المحادثة والكتابة مع الانتباه لحرف الجر الملازم لها.",
        "usage_formula": word,
        "examples": [],
        "common_mistake_ar": "انتبه لوضع صيغة -ing بعد حروف الجر بدلاً من المصدر المجرد.",
    }
