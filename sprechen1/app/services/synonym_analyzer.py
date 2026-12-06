import json
import logging
import re
from typing import Any, Dict, List, Optional
from google import genai
from google.genai import types
from app.config import GEMINI_API_KEY
from app.services.gemini_keys import (
    generate_with_key_rotation,
    parse_configured_keys,
)
from app.services.usage_analyzer import (
    CANDIDATE_MODELS,
    VALID_POS,
    _ENGLISH_LEAK_RE,
    _localize_arabic_terms,
    _looks_like_conjugated_sentence,
    _strip_json_fences,
    has_arabic_chars,
    has_foreign_script,
    infer_headword_pos,
    is_clean_same_sentence_swap,
)

logger = logging.getLogger("synonym_analyzer")

SYNONYM_SCHEMA_VERSION = 3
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


def _normalize_pos(raw_pos: Any, fallback_word: str = "") -> str:
    p = str(raw_pos or "").strip().lower()
    if p == "adverb":
        p = "adjective"
    if p in VALID_POS:
        return p
    return infer_headword_pos(fallback_word) if fallback_word else "phrase"


def _normalize_arabic_short(raw_val: Any, max_words: int = 16) -> Optional[str]:
    if raw_val is None:
        return None
    s = _localize_arabic_terms(raw_val)
    if not s or s.lower() in {"null", "none", "n/a", "-"}:
        return None
    if has_foreign_script(s) or _ENGLISH_LEAK_RE.search(s) or not has_arabic_chars(s):
        return None
    words = s.split()
    if len(words) > max_words:
        s = " ".join(words[:max_words])
    return s


_SYN_FILLER_PREFIX_RE = re.compile(r"^(?:ملاحظة|توضيح|متى|يستخدم|تستخدم|الاستخدام)\s*[:\-–]\s*", re.IGNORECASE)


def _norm_syn_key(s: str) -> str:
    cleaned = re.sub(r"[\u0600-\u06FF]+", " ", str(s or ""))
    cleaned = re.sub(r"\([^)]*\)", " ", cleaned)
    cleaned = re.sub(r"\+\s*(?:AKK|DAT|GEN|A|D|G)\b", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"[,;:.!?،]+$", "", cleaned.strip())
    return re.sub(r"\s+", " ", cleaned).strip().lower()


def _normalize_when_short_ar(raw_val: Any) -> Optional[str]:
    val = _normalize_arabic_short(raw_val, max_words=9)
    if not val:
        return None
    val = _SYN_FILLER_PREFIX_RE.sub("", val).strip()
    words = val.split()
    if len(words) < 2 or not has_arabic_chars(val):
        return None
    return " ".join(words[:7]) if len(words) > 7 else val


def normalize_synonym_meta_list(
    raw_list: Any,
    expected_synonyms: List[str],
    *,
    headword: str = "",
    headword_pos: str = "",
    quick_example: str = "",
) -> Optional[List[Dict[str, Any]]]:
    """
    Validates and normalizes AI-returned Schema v2 synonym metadata list against expected_synonyms:
    - Mandatory concise `meaning_ar` for EVERY synonym.
    - Strict 1-to-1 POS check (`same_pos`).
    - Same-sentence drop-in swap validation (`fits_main_sentence` + `swapped_example` + `swapped_example_ar`).
    - NEVER injects dummy 100% fallbacks or forces incompatible synonyms into `quick_example`.
    """
    expected = _clean_expected_synonyms(expected_synonyms)
    if not expected or not isinstance(raw_list, list) or not raw_list:
        return None

    hpos = _normalize_pos(headword_pos, headword) if headword_pos else ""
    q_ex = str(quick_example or "").strip()

    by_lower: Dict[str, Dict[str, Any]] = {}
    by_norm: Dict[str, Dict[str, Any]] = {}
    for entry in raw_list:
        if not isinstance(entry, dict):
            continue
        w = str(entry.get("word") or entry.get("synonym") or "").strip()
        if w:
            by_lower[w.lower()] = entry
            nk = _norm_syn_key(w)
            if nk and nk not in by_norm:
                by_norm[nk] = entry

    normalized: List[Dict[str, Any]] = []
    for syn in expected:
        entry = by_lower.get(syn.lower()) or by_norm.get(_norm_syn_key(syn))
        if not entry:
            return None

        meaning_ar = _normalize_arabic_short(entry.get("meaning_ar"), max_words=8)
        if not meaning_ar:
            return None

        syn_pos = _normalize_pos(entry.get("pos"), syn)
        if hpos:
            same_pos = syn_pos == hpos
        else:
            raw_sp = entry.get("same_pos")
            same_pos = bool(raw_sp) if isinstance(raw_sp, bool) else True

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

        raw_fits = entry.get("fits_main_sentence")
        fits = bool(raw_fits) if isinstance(raw_fits, bool) else False
        if not same_pos or not q_ex:
            fits = False

        swapped_de: Optional[str] = None
        swapped_ar: Optional[str] = None
        own_de: Optional[str] = None
        own_ar: Optional[str] = None

        raw_own_de = str(entry.get("own_example") or "").strip()
        raw_own_ar = _normalize_arabic_short(entry.get("own_example_ar"), max_words=28)
        if (
            raw_own_de
            and raw_own_ar
            and (not q_ex or raw_own_de.lower() != q_ex.lower())
            and not has_foreign_script(raw_own_de)
            and _looks_like_conjugated_sentence(raw_own_de)
        ):
            own_de = raw_own_de
            own_ar = raw_own_ar

        if fits:
            cand_de = str(entry.get("swapped_example") or "").strip()
            cand_ar = _normalize_arabic_short(entry.get("swapped_example_ar"), max_words=28)
            if (
                cand_de
                and cand_ar
                and not has_foreign_script(cand_de)
                and _looks_like_conjugated_sentence(cand_de)
                and is_clean_same_sentence_swap(q_ex, cand_de, headword, syn)
            ):
                swapped_de = cand_de
                swapped_ar = cand_ar
            else:
                fits = False

        if raw_fits is False and (not own_de or not own_ar):
            return None

        when_short_ar = _normalize_when_short_ar(entry.get("when_short_ar"))
        diff_ar = _normalize_arabic_short(entry.get("diff_ar"), max_words=18)
        if not fits and not diff_ar:
            diff_ar = f"{meaning_ar} (مناسب لسياق مختلف عن الجملة الرئيسية)"
        elif pct < 95 and (not diff_ar or len(diff_ar.split()) < 2):
            if fits and when_short_ar and len(when_short_ar.split()) >= 2 and not diff_ar:
                diff_ar = when_short_ar
            else:
                return None

        normalized.append({
            "schema_version": SYNONYM_SCHEMA_VERSION,
            "word": syn,
            "meaning_ar": meaning_ar,
            "when_short_ar": when_short_ar,
            "pos": syn_pos,
            "same_pos": same_pos,
            "match_pct": pct,
            "register": reg,
            "register_label_ar": REGISTER_LABEL_AR[reg],
            "fits_main_sentence": fits,
            "swapped_example": swapped_de if fits else None,
            "swapped_example_ar": swapped_ar if fits else None,
            "own_example": own_de if not fits else None,
            "own_example_ar": own_ar if not fits else None,
            "diff_ar": diff_ar,
        })

    return normalized


def is_synonym_meta_valid(
    meta_list: Any,
    expected_synonyms: List[str],
    *,
    headword: str = "",
    headword_pos: str = "",
    quick_example: str = "",
) -> bool:
    """Strict Schema v2 DB & cache validation for persisted synonym_meta_json."""
    expected = _clean_expected_synonyms(expected_synonyms)
    if not expected:
        return False
    if not isinstance(meta_list, list) or len(meta_list) != len(expected):
        return False

    hpos = _normalize_pos(headword_pos, headword) if headword_pos else ""
    q_ex = str(quick_example or "").strip()

    expected_set = {s.lower() for s in expected}
    expected_norm_set = {_norm_syn_key(s) for s in expected if _norm_syn_key(s)}
    seen = set()
    for item in meta_list:
        if not isinstance(item, dict):
            return False
        if item.get("schema_version") not in (2, SYNONYM_SCHEMA_VERSION):
            return False
        w = str(item.get("word") or "").strip()
        wl = w.lower()
        wn = _norm_syn_key(w)
        matched_key = wl if wl in expected_set else (wn if wn in expected_norm_set else "")
        if not w or not matched_key or matched_key in seen:
            return False
        w_de = re.sub(r"[\u0600-\u06FF]+", "", w).strip()
        if not w_de or has_foreign_script(w_de):
            return False
        seen.add(matched_key)

        meaning_ar = str(item.get("meaning_ar") or "").strip()
        if not meaning_ar or not has_arabic_chars(meaning_ar) or has_foreign_script(meaning_ar) or _ENGLISH_LEAK_RE.search(meaning_ar):
            return False

        pos = str(item.get("pos") or "").strip()
        if pos not in VALID_POS:
            return False
        same_pos = item.get("same_pos")
        if not isinstance(same_pos, bool):
            return False
        if hpos and same_pos != (pos == hpos):
            return False

        pct = item.get("match_pct")
        if not isinstance(pct, int) or pct < 10 or pct > 100:
            return False

        reg = item.get("register")
        if reg not in VALID_REGISTERS:
            return False
        if item.get("register_label_ar") != REGISTER_LABEL_AR[reg]:
            return False

        fits = item.get("fits_main_sentence")
        if not isinstance(fits, bool):
            return False
        if fits:
            if not same_pos:
                return False
            sw_de = str(item.get("swapped_example") or "").strip()
            sw_ar = str(item.get("swapped_example_ar") or "").strip()
            if not _looks_like_conjugated_sentence(sw_de) or has_foreign_script(sw_de):
                return False
            if not sw_ar or not has_arabic_chars(sw_ar) or has_foreign_script(sw_ar) or _ENGLISH_LEAK_RE.search(sw_ar):
                return False
            if q_ex and not is_clean_same_sentence_swap(q_ex, sw_de, headword, w):
                return False
        else:
            if item.get("swapped_example") is not None:
                return False
            own_de = item.get("own_example")
            own_ar = item.get("own_example_ar")
            if own_de is not None:
                o_s = str(own_de).strip()
                if not _looks_like_conjugated_sentence(o_s) or has_foreign_script(o_s):
                    return False
                o_ar = str(own_ar or "").strip()
                if not o_ar or not has_arabic_chars(o_ar) or has_foreign_script(o_ar) or _ENGLISH_LEAK_RE.search(o_ar):
                    return False

        when_short_ar = item.get("when_short_ar")
        if when_short_ar is not None:
            w_s = str(when_short_ar).strip()
            if not w_s or not has_arabic_chars(w_s) or has_foreign_script(w_s) or _ENGLISH_LEAK_RE.search(w_s):
                return False

        diff_ar = item.get("diff_ar")
        if diff_ar is not None:
            d_s = str(diff_ar).strip()
            if not d_s or not has_arabic_chars(d_s) or has_foreign_script(d_s) or _ENGLISH_LEAK_RE.search(d_s):
                return False
        if (pct < 95 or not fits) and (not diff_ar or len(str(diff_ar).strip().split()) < 2):
            return False

    return len(seen) == len(expected_set) or len(seen) == len(expected_norm_set)


def build_synonym_batch_prompt(compact_input: List[Dict[str, Any]]) -> str:
    return f"""Du bist ein hochpräziser DACH-Deutsch-Linguist und Lexikograph für arabischsprachige Lernende.
Bewerte für jedes Hauptwort ALLE vorgegebenen Synonyme aus `"synonyms"` im **Schema v3**:

STRENGE REGELN (NIEMALS SCHUMMELN, KEINE FALSCHEN SATZ-TAUSCHE, TRENNBARE VERBEN IMMER TRENNEN!):
1. EXAKT ALLE vorgegebenen `"synonyms"` bewerten (exakt gleiche Schreibweise in `"word"`!). Keine neuen erfinden, keines weglassen.
2. `"meaning_ar"` (PFLICHT FÜR JEDES SYNONYM!) + `"when_short_ar"` (PFLICHT: 3-7 arabische Wörter, wann man genau dieses Wort benutzt!):
   - `"meaning_ar"`: Kurze, präzise arabische Übersetzung (1-4 Wörter, z.B. `"يفترض"`).
   - `"when_short_ar"`: Konkreter Auslöser in 3-7 arabischen Wörtern OHNE Füllwörter wie `"ملاحظة:"`/`"توضيح:"` (z.B. `"توقع منطقي مبني على دليل"`, `"امتصاص السوائل كالإسفنجة"`, `"قرار إداري أو تقني رسمي"`).
3. `"pos"` (`"noun"|"verb"|"adjective"|"phrase"`) + `"same_pos"` (boolean):
   - Vergleiche strikt mit `"headword_pos"`. Adjektiv/Adverb = `"adjective"`, Nomen = `"noun"`, Verb = `"verb"`, Phrase = `"phrase"`.
4. STRENGER DREIFACH-TEST FÜR `"fits_main_sentence"` (KEIN BLINDES ABSTEMPELN!):
   Setze `"fits_main_sentence": true` **NUR**, wenn ALLE 3 Bedingungen gleichzeitig erfüllt sind:
   - (a) `same_pos == true`.
   - (b) **ECHTE KOLLOKATION & KERNBEDEUTUNG:** Ein deutscher Muttersprachler würde dieses Synonym mit **EXAKT demselben Subjekt & Objekt** aus `"quick_example"` verwenden, ohne den Sinn zu verfälschen:
     * Beispiel `"Die dunklen Wände absorbieren viel Licht."`:
       - `aufnehmen`: akzeptabel -> `"fits_main_sentence": true`, `"swapped_example": "Die dunklen Wände nehmen viel Licht auf."` (sauber getrennt!).
       - `aufsaugen` (für Flüssigkeiten/Schwämme, NICHT für Licht!): **MUSS `"fits_main_sentence": false`** sein!
       - `dämpfen` (verändert den Kernsinn zu „abmildern/leiser machen“): **MUSS `"fits_main_sentence": false`** sein!
     * Beispiel `"Wir haben das Thema ausgiebig diskutiert."`:
       - `ausführlich` / `gründlich` -> `true`; `reichlich` (für Essen/Zeit, NICHT Diskussion!) -> `false`.
   - (c) **GRAMMATIKALISCH SAUBER KONJUGIERT & GETRENNT (`trennbares Verb`!):**
     * Bei trennbaren Verben (z.B. `aufnehmen`, `aufsaugen`, `absinken`, `abfallen`, `nachlassen`, `voraussehen`) im Hauptsatz **IMMER** das Verb konjugieren und das Präfix ans Satzende stellen (`"nehmen ... auf"`, `"sinken ... ab"`, `"fallen ... ab"`, `"lassen ... nach"`, `"saugt ... auf"`).
     * **NIEMALS** einen ungetrennten Infinitiv direkt hinter das Subjekt setzen (NIEMALS `"Die dunklen Wände aufnehmen viel Licht."` oder `"Die Preise absinken heute stark."`!)!
   - **Wenn `"fits_main_sentence": true`:** Gib `"swapped_example"` (exakt derselbe Satz wie `"quick_example"`, sauber konjugiert & getrennt!) + `"swapped_example_ar"`, und `"own_example": null, "own_example_ar": null`.
   - **Wenn `"fits_main_sentence": false`:** Setze `"swapped_example": null, "swapped_example_ar": null` **UND GIB PFLICHTGEMAESS** `"own_example"` + `"own_example_ar"` (einen kurzen, natürlichen, korrekt konjugierten & getrennten Satz im **echten typischen Kontext** dieses Synonyms!):
     * z.B. `aufsaugen` -> `"own_example": "Der Schwamm saugt das Wasser schnell auf."`, `"own_example_ar": "الإسفنجة تمتص الماء بسرعة."`
     * z.B. `dämpfen` -> `"own_example": "Dicke Vorhänge dämpfen den Lärm von der Straße."`, `"own_example_ar": "الستائر السميكة تخفف ضجيج الشارع."`
5. EHRLICHE `"match_pct"` (`10-100`, NIE pauschal 100%) + STRENGES `"register"` (`"street"|"work"|"both"`):
   - `"work"` (💼 عمل): Für formelle, journalistische, juristische, medizinische, wissenschaftliche oder gehobene Wörter (z.B. `besorgniserregend`, `Erhöhung`, `Heraufsetzung`, `Steigerung`, `kultivieren`, `Umstellungsphase`) — NIEMALS Nachrichten- oder Behördensprache fälschlich als `"street"` markieren!
   - `"street"` (🗣️ شارع): NUR für echte umgangssprachliche Alltagsausdrücke.
   - `"both"` (⚖️ شارع وعمل): Wenn das Wort sowohl im Büro als auch im normalen Alltag völlig natürlich klingt.
6. `"diff_ar"` (Arabisch, max 10 Wörter, NULL englische Wörter!): Pflicht bei `match_pct < 95` oder `fits_main_sentence == false`.

Input:
{json.dumps(compact_input, ensure_ascii=False)}

Antworte ausschließlich als JSON-Objekt:
{{"items": [{{"id": 1, "synonyms": [{{"word": "...", "meaning_ar": "...", "when_short_ar": "...", "pos": "verb", "same_pos": true, "match_pct": 80, "register": "both", "fits_main_sentence": false, "swapped_example": null, "swapped_example_ar": null, "own_example": "...", "own_example_ar": "...", "diff_ar": "..."}}]}}]}}"""


def enrich_synonym_batch_ai(items: List[Dict[str, Any]]) -> Dict[int, List[Dict[str, Any]]]:
    """
    Batch-evaluates synonyms (Schema v2: meaning_ar, POS lock, match %, register, same-sentence swap test).
    NEVER returns or persists dummy fallbacks on API failure.
    """
    if not items:
        return {}

    if not parse_configured_keys(GEMINI_API_KEY):
        logger.warning("GEMINI_API_KEY missing; skipping synonym_meta batch without overwriting DB.")
        return {}

    compact_input = []
    meta_by_id: Dict[int, Dict[str, Any]] = {}
    for it in items:
        syns = _clean_expected_synonyms(it.get("synonyms") or [])
        if not syns:
            continue
        wid = int(it["id"])
        w_str = str(it.get("word", "")).strip()
        hpos = _normalize_pos(it.get("headword_pos"), w_str)
        q_ex = str(it.get("quick_example") or "").strip()
        meta_by_id[wid] = {
            "word": w_str,
            "headword_pos": hpos,
            "quick_example": q_ex,
            "synonyms": syns,
        }
        compact_input.append({
            "id": wid,
            "word": w_str,
            "arabic": str(it.get("arabic", "")).strip(),
            "headword_pos": hpos,
            "quick_example": q_ex,
            "synonyms": syns,
        })

    if not compact_input:
        return {}

    prompt = build_synonym_batch_prompt(compact_input)
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        temperature=0.05,
    )

    result: Dict[int, List[Dict[str, Any]]] = {}
    raw_text, _err = generate_with_key_rotation(
        GEMINI_API_KEY,
        CANDIDATE_MODELS,
        lambda api_key: genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=20000)),
        contents=prompt,
        config=config,
        logger_obj=logger,
    )
    if raw_text:
        try:
            parsed = json.loads(_strip_json_fences(raw_text))
            arr = parsed.get("items") if isinstance(parsed, dict) else parsed
            if isinstance(arr, list):
                for entry in arr:
                    if not isinstance(entry, dict) or "id" not in entry:
                        continue
                    wid = int(entry["id"])
                    info = meta_by_id.get(wid)
                    if not info:
                        continue
                    normed = normalize_synonym_meta_list(
                        entry.get("synonyms"),
                        info["synonyms"],
                        headword=info["word"],
                        headword_pos=info["headword_pos"],
                        quick_example=info["quick_example"],
                    )
                    if normed and is_synonym_meta_valid(
                        normed,
                        info["synonyms"],
                        headword=info["word"],
                        headword_pos=info["headword_pos"],
                        quick_example=info["quick_example"],
                    ):
                        result[wid] = normed
        except Exception as parse_err:
            logger.warning(f"Synonym analyzer JSON parse failed: {parse_err}")

    return result
