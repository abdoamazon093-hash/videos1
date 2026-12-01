import json
import logging
import re
from typing import Any, Dict, List, Optional
from google import genai
from google.genai import types
from app.config import GEMINI_API_KEY

logger = logging.getLogger("english_preposition_analyzer")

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
    """Normalizes Schema v3 English collocation/preposition metadata strictly without German leakage."""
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
            # Guard against German case terms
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


def enrich_preposition_batch_ai(items: List[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
    if not items or not GEMINI_API_KEY:
        return {}

    compact = [{"id": int(it["id"]), "word": str(it.get("word", "")).strip(), "arabic": str(it.get("arabic", "")).strip()} for it in items]
    prompt = f"""You are a native English linguist for Arabic learners.
Analyze fixed prepositions & common collocations ONLY for words that genuinely take a preposition in English (e.g. rely on, depend on, look forward to + V-ing, interested in, responsible for, apologize for, prevent from).
If an English word is normally used directly WITHOUT a fixed preposition (e.g. postpone, undertake, alleviate, ubiquitous, meticulous), return "usage_mode": "direct_only" and "items": [].

Rules:
- NEVER invent fake prepositions or write "none" in items[].preposition.
- In "case", write English complement pattern like "+ Noun / Gerund (-ing)" or "+ Someone/Something".
- Provide full natural English sentences in "mini_example" + Arabic in "mini_example_ar".

JSON per item:
"id", "pos" ("verb"|"adjective"|"noun"|"phrasal"|"phrase"), "usage_mode" ("direct_only"|"direct_plus_common_prep"|"required_prep"), "items" ([{{"preposition": "...", "case": "+ Noun / V-ing", "case_short": "+N/ing", "strength": "required"|"common", "formula": "...", "when_ar": "...", "mini_example": "...", "mini_example_ar": "..."}}]), "pattern_tip_ar".

Input: {json.dumps(compact, ensure_ascii=False)}
Return ONLY valid JSON: {{"items": [...]}}"""

    client = genai.Client(api_key=GEMINI_API_KEY, http_options=types.HttpOptions(timeout=30000))
    config = types.GenerateContentConfig(response_mime_type="application/json", temperature=0.05)

    result: Dict[int, Dict[str, Any]] = {}
    src_by_id = {int(it["id"]): it for it in items}
    for model_name in CANDIDATE_MODELS:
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
                        normed = normalize_preposition_meta(entry, src_by_id.get(wid, {}).get("word", ""))
                        if normed and is_preposition_meta_valid_v3(normed):
                            result[wid] = normed
                    if result:
                        break
        except Exception as e:
            logger.warning(f"English prep analyzer model '{model_name}' failed: {e}")
    return result


def generate_deep_explain(word: str, arabic: str = "", prep_meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if GEMINI_API_KEY:
        prompt = f"""Explain the English expression "{word}" (Arabic: "{arabic}") clearly in Arabic for an English learner.
Preposition context: {json.dumps(prep_meta or {}, ensure_ascii=False)}
Return ONLY valid JSON:
{{
  "summary_ar": "شرح واضح ومباشر لكيفية استخدام الكلمة وحروف الجر المرتبطة بها إن وجدت",
  "usage_formula": "صيغة الاستخدام (مثال: rely on + sb/sth)",
  "examples": [{{"de": "Natural English example sentence.", "ar": "الترجمة العربية"}}],
  "common_mistake_ar": "خطأ شائع يقع فيه المتعلمون وكيفية تجنبه"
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
                logger.warning(f"English deep explain failed on {model_name}: {e}")

    return {
        "schema_version": DEEP_EXPLAIN_SCHEMA_VERSION,
        "summary_ar": f"تُستخدم العبارة الإنجليزية «{word}» ({arabic or 'بمعناها الأساسي'}) في الجمل الفعلية والسياقية مع مراعاة حرف الجر الصحيح إذا ارتبطت به.",
        "usage_formula": word,
        "examples": [],
        "common_mistake_ar": "انتبه لترتيب الضمير بعد الفعل المركب وحرف الجر الملازم له.",
    }
