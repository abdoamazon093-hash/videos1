import json
import logging
import time
from typing import Any, Dict, List, Optional
from google import genai
from google.genai import types
from app.config import GEMINI_API_KEY
from app.services.usage_analyzer import (
    CANDIDATE_MODELS,
    _ENGLISH_LEAK_RE,
    _localize_arabic_terms,
    _strip_json_fences,
    has_arabic_chars,
    has_foreign_script,
)

logger = logging.getLogger("synonym_analyzer")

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
    Returns None if any synonym is missing or fails strict accuracy/register/diff rules.
    NEVER injects dummy 100% fallbacks.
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
    """Strict DB & cache validation for persisted synonym_meta_json."""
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


def build_synonym_batch_prompt(compact_input: List[Dict[str, Any]]) -> str:
    return f"""Du bist ein hochpräziser DACH-Deutsch-Linguist und Lexikograph für arabischsprachige Lernende.
Bewerte für jedes Hauptwort alle vorgegebenen Synonyme aus `"synonyms"` nach **ehrlicher Bedeutungsübereinstimmung (%)**, **Register (`street` / `work` / `both`)** und **kompaktem Bedeutungsunterschied auf Arabisch (`diff_ar`)**.

STRENGE REGELN:
1. EXAKT ALLE vorgegebenen Synonyme aus `"synonyms"` pro Wort bewerten (exakt gleiche Schreibweise in `"word"`!). Keine neuen Wörter erfinden, keines weglassen.
2. EHRLICHE `match_pct` (NIEMALS pauschal 100% vergeben!):
   - `95-100`: Fast überall 1:1 austauschbar (selten! z.B. `beendet` für `abgeschlossen` ~92-95%, `verfügbar` für `abrufbar` ~85-90%).
   - `75-94`: Gleiche Kernbedeutung, aber anderer Fokus/Nuance (z.B. `erledigt` für `abgeschlossen` ~85%, `einladend` für `ansprechend` ~80%).
   - `50-74`: Teilüberlappung / nur in manchen Kontexten passend (z.B. `aromatisch` für `ätherisch` ~65%, `flüchtig duftend` ~80%).
   - `10-49`: Nur für eine Nebenbedeutung / anderer Kontext (z.B. `verschlossen` für `abgeschlossen` = Tür abgeschlossen ~35%, NICHT Projekt abgeschlossen!).
3. REGISTER (`"register"`):
   - `"street"`: Muttersprachler sagen das vor allem locker im Alltag / auf der Straße (🗣️ شارع).
   - `"work"`: Vor allem Beruf, E-Mails, Dokumente, formell/fachsprachlich (💼 عمل).
   - `"both"`: Sowohl im Alltag als auch im Beruf natürlich gebräuchlich (⚖️ شارع وعمل).
4. `diff_ar` (auf Arabisch, MAX 8-10 Wörter, NULL englische Grammatikwörter):
   - PFLICHT wenn `match_pct < 95`! Erkläre konkret den Unterschied zum Hauptwort (z.B. `"تُستخدم للباب المغلق لا لإنجاز مشروع"` oder `"تُستخدم أكثر للطعام والقهوة لا للزيوت الطيّارة"`).
   - Wenn `match_pct >= 95`: `null` (oder ultra-kurze Bestätigung falls hilfreich).

Input:
{json.dumps(compact_input, ensure_ascii=False)}

Antworte ausschließlich als JSON-Objekt:
{{"items": [{{"id": 1, "synonyms": [{{"word": "...", "match_pct": 80, "register": "both", "diff_ar": "..."}}]}}]}}"""


def enrich_synonym_batch_ai(items: List[Dict[str, Any]]) -> Dict[int, List[Dict[str, Any]]]:
    """
    Batch-evaluates synonyms (match %, street/work/both register, concise diff_ar) for up to ~20 words.
    NEVER returns or persists dummy fallbacks on API failure.
    """
    if not items:
        return {}

    if not GEMINI_API_KEY:
        logger.warning("GEMINI_API_KEY missing; skipping synonym_meta batch without overwriting DB.")
        return {}

    compact_input = []
    expected_by_id: Dict[int, List[str]] = {}
    for it in items:
        syns = _clean_expected_synonyms(it.get("synonyms") or [])
        if not syns:
            continue
        wid = int(it["id"])
        expected_by_id[wid] = syns
        compact_input.append({
            "id": wid,
            "word": str(it.get("word", "")).strip(),
            "arabic": str(it.get("arabic", "")).strip(),
            "synonyms": syns,
        })

    if not compact_input:
        return {}

    prompt = build_synonym_batch_prompt(compact_input)
    client = genai.Client(
        api_key=GEMINI_API_KEY,
        http_options=types.HttpOptions(timeout=35000),
    )
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        temperature=0.05,
    )

    result: Dict[int, List[Dict[str, Any]]] = {}
    for attempt_idx, model_name in enumerate(CANDIDATE_MODELS):
        if attempt_idx > 0:
            time.sleep(2.0)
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
                    for entry in arr:
                        if not isinstance(entry, dict) or "id" not in entry:
                            continue
                        wid = int(entry["id"])
                        expected = expected_by_id.get(wid)
                        if not expected:
                            continue
                        normed = normalize_synonym_meta_list(entry.get("synonyms"), expected)
                        if normed and is_synonym_meta_valid(normed, expected):
                            result[wid] = normed
                    if result:
                        break
        except Exception as err:
            logger.warning(f"Synonym analyzer model '{model_name}' failed: {err}. Trying fallback model...")
            continue

    return result
