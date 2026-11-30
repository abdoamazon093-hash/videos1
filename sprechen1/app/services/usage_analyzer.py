import json
import logging
import re
from typing import Any, Dict, List, Optional
from google import genai
from google.genai import types
from app.config import GEMINI_API_KEY

logger = logging.getLogger("usage_analyzer")

VALID_FREQUENCIES = {"daily", "medium", "rare"}
VALID_CONTEXTS = {"street", "work", "news_politics", "literary", "technical"}
CANDIDATE_MODELS = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]


def fallback_usage_meta(word: str = "", arabic: str = "") -> Dict[str, Any]:
    """Deterministic fallback metadata so vocabulary cards never break offline."""
    clean = (word or "").strip()
    lower = clean.lower()
    if any(suf in lower for suf in ("ung", "schaft", "tät", "tion", "ieren", "antrag", "vertrag", "bericht")):
        return {
            "frequency": "medium",
            "context": "work",
            "spoken_note": "تُستخدم بكثرة في العمل والمواقف الرسمية.",
            "street_alternative": None,
        }
    return {
        "frequency": "daily",
        "context": "street",
        "spoken_note": "مفردة شائعة في الحياة اليومية.",
        "street_alternative": None,
    }


def normalize_usage_meta(raw: Any, word: str = "", arabic: str = "") -> Dict[str, Any]:
    """Validates and normalizes AI-returned usage_meta into the 4-field schema."""
    if not isinstance(raw, dict):
        return fallback_usage_meta(word, arabic)

    freq = str(raw.get("frequency", "medium")).strip().lower()
    if freq not in VALID_FREQUENCIES:
        freq = "medium"

    ctx = str(raw.get("context", "work")).strip().lower()
    if ctx not in VALID_CONTEXTS:
        ctx = "work"

    note = str(raw.get("spoken_note") or "").strip()
    if not note:
        note = fallback_usage_meta(word, arabic)["spoken_note"]
    note_words = note.split()
    if len(note_words) > 12:
        note = " ".join(note_words[:12])

    alt = raw.get("street_alternative")
    if alt is not None:
        alt_str = str(alt).strip()
        if not alt_str or alt_str.lower() in ("null", "none", "-", "n/a", (word or "").strip().lower()):
            alt = None
        else:
            alt = alt_str

    return {
        "frequency": freq,
        "context": ctx,
        "spoken_note": note,
        "street_alternative": alt,
    }


def _strip_json_fences(raw_text: str) -> str:
    cleaned = re.sub(r"^```(?:json)?\s*", "", (raw_text or "").strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def enrich_usage_batch_ai(items: List[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
    """
    Analyzes Real-Life Native Usage & Context for a batch of vocabulary items:
    [{"id": 1, "word": "...", "arabic": "..."}].
    Returns {word_id: normalized usage_meta}. Falls back cleanly if AI fails.
    """
    if not items:
        return {}

    if not GEMINI_API_KEY:
        return {int(it["id"]): fallback_usage_meta(it.get("word", ""), it.get("arabic", "")) for it in items}

    compact_input = [
        {"id": int(it["id"]), "word": str(it.get("word", "")).strip(), "arabic": str(it.get("arabic", "")).strip()}
        for it in items
    ]

    prompt = f"""Du bist ein deutscher Muttersprachler und Linguist für modernes DACH-Alltagsdeutsch.
Analysiere für jedes Wort aus dieser Liste die echte Alltagsnutzung:
- "id": exakt dieselbe ID wie im Input
- "frequency": genau "daily" (Alltag täglich), "medium" (häufig/normal) oder "rare" (selten/gehoben)
- "context": genau "street" (Umgangssprache/Alltag), "work" (Beruf/Büro), "news_politics" (Nachrichten/Politik), "literary" (gehoben/literarisch) oder "technical" (Fachsprache)
- "spoken_note": Sehr kurze arabische Notiz zur echten Nutzung im Alltag (max 8-10 Wörter)
- "street_alternative": Kurze natürliche Alltagsalternative auf Deutsch NUR wenn das Wort rare/literary/sehr formell ist, sonst null.

Input:
{json.dumps(compact_input, ensure_ascii=False)}

Antworte ausschließlich als JSON-Objekt: {{"items": [...]}}"""

    client = genai.Client(
        api_key=GEMINI_API_KEY,
        http_options=types.HttpOptions(timeout=15000),
    )
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        temperature=0.1,
    )

    result: Dict[int, Dict[str, Any]] = {}
    for model_name in CANDIDATE_MODELS:
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=config,
            )
            if resp and resp.text:
                parsed = json.loads(_strip_json_fences(resp.text))
                arr = parsed.get("items") if isinstance(parsed, dict) else parsed
                if isinstance(arr, list):
                    src_by_id = {int(it["id"]): it for it in items}
                    for entry in arr:
                        if not isinstance(entry, dict) or "id" not in entry:
                            continue
                        wid = int(entry["id"])
                        src = src_by_id.get(wid, {})
                        result[wid] = normalize_usage_meta(entry, src.get("word", ""), src.get("arabic", ""))
                    if result:
                        break
        except Exception as err:
            logger.warning(f"Usage analyzer model '{model_name}' failed: {err}. Trying fallback...")
            continue

    for it in items:
        wid = int(it["id"])
        if wid not in result:
            result[wid] = fallback_usage_meta(it.get("word", ""), it.get("arabic", ""))
    return result
