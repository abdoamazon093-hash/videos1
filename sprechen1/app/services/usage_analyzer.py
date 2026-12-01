import json
import logging
import re
from typing import Any, Dict, List, Optional
from google import genai
from google.genai import types
from app.config import GEMINI_API_KEY

logger = logging.getLogger("usage_analyzer")

USAGE_SCHEMA_VERSION = 2
VALID_FREQUENCIES = {"daily", "medium", "rare"}
VALID_CONTEXTS = {"street", "work", "news_politics", "literary", "technical"}
CANDIDATE_MODELS = ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite"]

_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")


def has_arabic_chars(text: Any) -> bool:
    """Returns True if text contains any Arabic Unicode characters."""
    return bool(_ARABIC_RE.search(str(text or "")))


def _norm_headword_token(raw: Any) -> str:
    """Normalizes a German headword or candidate alternative for self-repetition comparison."""
    s = str(raw or "").strip()
    if not s:
        return ""
    s = re.sub(r"\([^)]*\)", " ", s)
    s = re.sub(r"\+\s*(?:AKK|DAT|GEN|A|D|G)\b", " ", s, flags=re.IGNORECASE)
    s = s.replace("/", "")
    s = re.sub(r"[,;!?.\"'«»]", " ", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    s = re.sub(r"^(?:der|die|das|ein|eine|sich|etwas|jemanden|jemandem|jemand)\s+", "", s)
    return s.strip()


def sanitize_street_alternative(raw_alt: Any, headword: str = "") -> Optional[str]:
    """
    Strictly validates `street_alternative`:
    - Pure German ONLY (rejects any Arabic leakage like 'abجات erledigen').
    - Never repeats the normalized headword (rejects 'ab/dichten' -> 'abdichten', 'das Summen' -> 'Summen').
    - Caps to 1-2 natural alternatives separated by ' / '.
    """
    if raw_alt is None:
        return None
    alt_str = str(raw_alt).strip()
    if not alt_str or alt_str.lower() in ("null", "none", "-", "n/a", "لا يوجد"):
        return None
    if has_arabic_chars(alt_str):
        return None

    head_norm = _norm_headword_token(headword)
    head_base_first = head_norm.split()[0] if head_norm else ""

    parts = [p.strip() for p in re.split(r"\s*/\s*", alt_str) if p.strip()]
    kept: List[str] = []
    seen_norms = set()

    for p in parts:
        if has_arabic_chars(p):
            continue
        p_norm = _norm_headword_token(p)
        if not p_norm:
            continue
        if head_norm and (p_norm == head_norm or (len(parts) == 1 and p_norm == head_base_first)):
            continue
        if p_norm in seen_norms:
            continue
        seen_norms.add(p_norm)
        kept.append(p)
        if len(kept) >= 2:
            break

    if not kept:
        return None
    return " / ".join(kept)


def is_usage_meta_valid_v2(meta: Any, word: str = "") -> bool:
    """Checks whether stored usage_meta meets usage_schema_version == 2 and passes sanitizer guards."""
    if not isinstance(meta, dict):
        return False
    if meta.get("usage_schema_version") != USAGE_SCHEMA_VERSION:
        return False
    note = str(meta.get("spoken_note") or "").strip()
    if not note or not has_arabic_chars(note):
        return False
    raw_alt = meta.get("street_alternative")
    if raw_alt is not None and str(raw_alt).strip():
        if has_arabic_chars(raw_alt):
            return False
        if word:
            sanitized = sanitize_street_alternative(raw_alt, word)
            if not sanitized:
                return False
    return True


def fallback_usage_meta(word: str = "", arabic: str = "") -> Dict[str, Any]:
    """Deterministic lightweight fallback (usage_schema_version=1 so real AI can upgrade later)."""
    clean = (word or "").strip()
    lower = clean.lower()
    if any(suf in lower for suf in ("ung", "schaft", "tät", "tion", "ieren", "antrag", "vertrag", "bericht")):
        return {
            "usage_schema_version": 1,
            "frequency": "medium",
            "context": "work",
            "spoken_note": "تُستخدم بكثرة في العمل والمواقف الرسمية.",
            "street_alternative": None,
            "street_alt_note_ar": None,
        }
    return {
        "usage_schema_version": 1,
        "frequency": "daily",
        "context": "street",
        "spoken_note": "مفردة شائعة في الحياة اليومية.",
        "street_alternative": None,
        "street_alt_note_ar": None,
    }


def normalize_usage_meta(raw: Any, word: str = "", arabic: str = "") -> Dict[str, Any]:
    """Validates and normalizes AI-returned usage_meta into usage_schema_version == 2."""
    if not isinstance(raw, dict):
        return fallback_usage_meta(word, arabic)

    freq = str(raw.get("frequency", "medium")).strip().lower()
    if freq not in VALID_FREQUENCIES:
        freq = "medium"

    ctx = str(raw.get("context", "work")).strip().lower()
    if ctx not in VALID_CONTEXTS:
        ctx = "work"

    note = str(raw.get("spoken_note") or "").strip()
    if not note or not has_arabic_chars(note):
        note = fallback_usage_meta(word, arabic)["spoken_note"]
    note_words = note.split()
    if len(note_words) > 12:
        note = " ".join(note_words[:12])

    alt = sanitize_street_alternative(raw.get("street_alternative"), word)

    alt_note_raw = raw.get("street_alt_note_ar")
    alt_note: Optional[str] = None
    if alt and alt_note_raw is not None:
        s = str(alt_note_raw).strip()
        if s and s.lower() not in ("null", "none", "-", "n/a"):
            alt_note = " ".join(s.split()[:8])

    return {
        "usage_schema_version": USAGE_SCHEMA_VERSION,
        "frequency": freq,
        "context": ctx,
        "spoken_note": note,
        "street_alternative": alt,
        "street_alt_note_ar": alt_note,
    }


def _strip_json_fences(raw_text: str) -> str:
    cleaned = re.sub(r"^```(?:json)?\s*", "", (raw_text or "").strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def enrich_usage_batch_ai(items: List[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
    """
    Analyzes Real-Life Native Usage & Context (Schema v2) for a batch of vocabulary items:
    [{"id": 1, "word": "...", "arabic": "..."}].
    Generates everyday spoken street_alternative across rare, medium, formal/work/news/technical/literary,
    AND polished B2/C1 daily words whenever native speakers prefer simpler casual phrasing.
    """
    if not items:
        return {}

    if not GEMINI_API_KEY:
        return {int(it["id"]): fallback_usage_meta(it.get("word", ""), it.get("arabic", "")) for it in items}

    compact_input = [
        {"id": int(it["id"]), "word": str(it.get("word", "")).strip(), "arabic": str(it.get("arabic", "")).strip()}
        for it in items
    ]

    prompt = f"""Du bist ein deutscher Muttersprachler und Linguist für modernes DACH-Alltagsdeutsch (gesprochene Umgangssprache vs. Schriftsprache/B2-C1).
Analysiere für jedes Wort aus dieser Liste die echte Alltagsnutzung:
- "id": exakt dieselbe ID wie im Input
- "frequency": genau "daily" (Alltag täglich), "medium" (häufig/normal) oder "rare" (selten/gehoben)
- "context": genau "street" (Umgangssprache/Alltag), "work" (Beruf/Büro), "news_politics" (Nachrichten/Politik), "literary" (gehoben/literarisch) oder "technical" (Fachsprache)
- "spoken_note": MUSS AUF ARABISCH sein (NIEMALS auf Deutsch, NIEMALS "Identisch mit ID...") — sehr kurze arabische Notiz zur realen Nutzung im Alltag (max 8-10 arabische Wörter, z.B. "تُستخدم في العمل والعقود الرسمية بكثرة.")
- "street_alternative": Echte, lockere deutsche Alltagssprache ("wie man es auf der Straße wirklich sagt"), IMMER angeben wenn es eine einfachere/lockerere gesprochene Alternative gibt — INSBESONDERE bei:
  1) ALLEN "medium", "work", "news_politics", "technical" und "literary" Begriffen (z.B. "Anspruch haben auf + AKK" -> "mir steht ... zu / ich kriege ..."; "abarbeiten" -> "fertig machen / wegarbeiten"; "an/setzen bei + DAT" -> "anfangen bei"; "ab/dichten" -> "dicht machen / zukleben").
  2) AUCH bei gehobenen/polierten "daily"-Wörtern im B2/C1-Stil (z.B. "ansprechend" -> "sieht gut aus / schick"; "erledigen" -> "fertig machen"; "beenden" -> "aufhören / Schluss machen"; "erhalten" -> "kriegen / bekommen").
  - Setze "street_alternative" NUR auf null, wenn das Wort selbst bereits das allerhäufigste, lockerste Grundwort der Straße ist (z.B. "machen", "gehen", "essen", "schlafen", "gut").
  - STRENGES VERBOT:
    * NIEMALS das gleiche Wort oder denselben Wortstamm wiederholen (z.B. "ab/dichten" -> NIEMALS "abdichten", sondern "dicht machen" oder null).
    * NUR reines Deutsch in "street_alternative" — NIEMALS arabische Buchstaben/Wörter hineinmischen!
    * Maximal 1-2 kurze Alternativen getrennt durch " / ".
- "street_alt_note_ar": Optional eine ultra-kurze arabische Erklärung (max 6 Wörter) falls hilfreich, sonst null.

Input:
{json.dumps(compact_input, ensure_ascii=False)}

Antworte ausschließlich als JSON-Objekt: {{"items": [...]}}"""

    client = genai.Client(
        api_key=GEMINI_API_KEY,
        http_options=types.HttpOptions(timeout=20000),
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
