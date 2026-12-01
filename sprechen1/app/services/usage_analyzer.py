import json
import logging
import re
from typing import Any, Dict, List, Optional
from google import genai
from google.genai import types
from app.config import GEMINI_API_KEY

logger = logging.getLogger("usage_analyzer")

USAGE_SCHEMA_VERSION = 3
VALID_FREQUENCIES = {"daily", "medium", "rare"}
VALID_CONTEXTS = {"street", "work", "news_politics", "literary", "technical"}
VALID_POS = {"noun", "verb", "adjective", "phrase"}
VALID_STREET_MODES = {"original_is_natural", "both_fine", "street_preferred"}
CANDIDATE_MODELS = ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite"]

_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
_FOREIGN_SCRIPT_RE = re.compile(r"[^\u0000-\u024F\u0600-\u06FF\u2000-\u206F\s]")
NOUN_TO_VERB_NOTE_AR = "بدل الاسم الرسمي، في الكلام اليومي بيستخدموا الفعل"


def has_arabic_chars(text: Any) -> bool:
    """Returns True if text contains any Arabic Unicode characters."""
    return bool(_ARABIC_RE.search(str(text or "")))


def has_foreign_script(text: Any) -> bool:
    """Returns True if text contains unexpected non-German/non-Arabic scripts (e.g. CJK, Thai, Georgian)."""
    return bool(_FOREIGN_SCRIPT_RE.search(str(text or "")))


def infer_headword_pos(word: Any) -> str:
    """Infers coarse POS (noun|verb|adjective|phrase) from a German headword."""
    clean = re.sub(r"\+\s*(?:AKK|DAT|GEN|A|D|G)\b", "", str(word or ""), flags=re.IGNORECASE).strip()
    clean = re.split(r"[,;(]", clean)[0].strip()
    if not clean:
        return "phrase"
    low = clean.lower()
    if low.startswith(("der ", "die ", "das ", "ein ", "eine ")):
        return "noun"
    tokens = [t for t in clean.replace("/", "").split() if t]
    if not tokens:
        return "phrase"
    if len(tokens) == 1:
        tok = tokens[0]
        if re.match(r"^[A-ZÄÖÜ]", tok):
            return "noun"
        if tok.lower().endswith(("en", "ern", "eln")):
            return "verb"
        return "adjective"
    if len(tokens) == 2 and tokens[0].lower() == "sich" and tokens[1].lower().endswith(("en", "ern", "eln")):
        return "verb"
    return "phrase"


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


def _token_looks_like_noun(tok: str) -> bool:
    clean = tok.strip()
    if not clean:
        return False
    low = clean.lower()
    if low.startswith(("der ", "die ", "das ", "ein ", "eine ")):
        return True
    words = clean.split()
    if len(words) == 1 and re.match(r"^[A-ZÄÖÜ][a-zäöüß]+$", words[0]) and words[0].lower() not in ("k.o.",):
        return True
    return False


def _token_looks_like_verb_or_clause(tok: str) -> bool:
    clean = tok.strip()
    if not clean:
        return False
    low = clean.lower()
    if low.startswith("sich ") or " ... " in low:
        return True
    words = low.split()
    if len(words) == 1 and words[0].endswith(("en", "ern", "eln")) and re.match(r"^[a-zäöüß]", clean):
        return True
    if len(words) >= 2 and re.match(r"^[a-zäöüß]", clean):
        if any(w.endswith(("en", "ern", "eln", "t", "st")) for w in words):
            return True
    return False


def _looks_like_conjugated_sentence(sentence: Any) -> bool:
    s = str(sentence or "").strip()
    if not s or len(s) < 8 or has_arabic_chars(s):
        return False
    words = [w for w in s.split() if w]
    return len(words) >= 3 and s[-1] in ".!?"


def sanitize_street_alternative(
    raw_alt: Any,
    headword: str = "",
    headword_pos: Optional[str] = None,
    alt_pos: Optional[str] = None,
) -> Optional[str]:
    """
    Strictly validates `street_alternative` for v3:
    - Pure German ONLY (no Arabic leakage).
    - Never repeats normalized headword.
    - NEVER mixes nouns with verbs/clauses across '/' slashes (e.g. 'losfahren / Abflug').
    - Caps to 1-2 coherent alternatives of the same POS separated by ' / '.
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
        if has_arabic_chars(p) or has_foreign_script(p) or "not allowed" in p.lower():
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

    # Reject mixed POS across '/' (e.g., verb + capitalized noun 'losfahren / Abflug')
    if len(kept) == 2:
        k0_noun = _token_looks_like_noun(kept[0])
        k1_noun = _token_looks_like_noun(kept[1])
        k0_verb = _token_looks_like_verb_or_clause(kept[0])
        k1_verb = _token_looks_like_verb_or_clause(kept[1])
        if (k0_noun and k1_verb) or (k1_noun and k0_verb):
            target_pos = (alt_pos or headword_pos or "").lower()
            if target_pos == "noun":
                kept = [kept[0]] if k0_noun else [kept[1]]
            elif target_pos == "verb":
                kept = [kept[0]] if k0_verb else [kept[1]]
            else:
                kept = [kept[0]]

    return " / ".join(kept)


def _original_natural_meta(
    frequency: str,
    context: str,
    spoken_note: str,
    headword_pos: str,
    schema_version: int = USAGE_SCHEMA_VERSION,
) -> Dict[str, Any]:
    return {
        "usage_schema_version": schema_version,
        "frequency": frequency,
        "context": context,
        "spoken_note": spoken_note,
        "headword_pos": headword_pos,
        "street_mode": "original_is_natural",
        "street_alternative": None,
        "street_alt_pos": None,
        "pos_shift_note_ar": None,
        "street_usage_pct": None,
        "street_example": None,
        "street_example_ar": None,
        "street_alt_note_ar": None,
    }


def is_usage_meta_valid_v3(meta: Any, word: str = "") -> bool:
    """Strict v3 DB & cache guard: checks schema=3, POS rules, example+translation, and % thresholds."""
    if not isinstance(meta, dict):
        return False
    if meta.get("usage_schema_version") != USAGE_SCHEMA_VERSION:
        return False
    note = str(meta.get("spoken_note") or "").strip()
    if not note or not has_arabic_chars(note) or has_foreign_script(note):
        return False

    mode = str(meta.get("street_mode") or "").strip()
    if mode not in VALID_STREET_MODES:
        return False

    hpos = str(meta.get("headword_pos") or "").strip()
    if hpos not in VALID_POS:
        return False

    alt = meta.get("street_alternative")
    if mode == "original_is_natural":
        return not (alt is not None and str(alt).strip())

    # both_fine or street_preferred require valid alternative + example + Arabic translation + pct
    if not alt or not str(alt).strip():
        return False
    if has_arabic_chars(alt):
        return False
    if word and not sanitize_street_alternative(alt, word, hpos, meta.get("street_alt_pos")):
        return False

    # Reject unsplit noun/verb mix inside alt
    parts = [p.strip() for p in re.split(r"\s*/\s*", str(alt)) if p.strip()]
    if len(parts) >= 2:
        if (_token_looks_like_noun(parts[0]) and _token_looks_like_verb_or_clause(parts[1])) or (
            _token_looks_like_noun(parts[1]) and _token_looks_like_verb_or_clause(parts[0])
        ):
            return False

    pct = meta.get("street_usage_pct")
    if not isinstance(pct, int) or pct < 1 or pct > 100:
        return False
    if mode == "street_preferred" and pct < 70:
        return False

    if not _looks_like_conjugated_sentence(meta.get("street_example")):
        return False
    ex_ar = str(meta.get("street_example_ar") or "").strip()
    if not ex_ar or not has_arabic_chars(ex_ar) or has_foreign_script(ex_ar):
        return False

    apos = str(meta.get("street_alt_pos") or "").strip()
    if apos not in VALID_POS:
        return False
    if hpos == "noun" and apos == "verb" and not str(meta.get("pos_shift_note_ar") or "").strip():
        return False

    return True


def fallback_usage_meta(word: str = "", arabic: str = "") -> Dict[str, Any]:
    """Deterministic lightweight fallback (usage_schema_version=1 so AI upgrades it cleanly)."""
    clean = (word or "").strip()
    lower = clean.lower()
    hpos = infer_headword_pos(clean)
    if any(suf in lower for suf in ("ung", "schaft", "tät", "tion", "ieren", "antrag", "vertrag", "bericht")):
        return _original_natural_meta("medium", "work", "تُستخدم بكثرة في العمل والمواقف الرسمية.", hpos, schema_version=1)
    return _original_natural_meta("daily", "street", "مفردة شائعة في الحياة اليومية.", hpos, schema_version=1)


def normalize_usage_meta(raw: Any, word: str = "", arabic: str = "") -> Dict[str, Any]:
    """Validates and normalizes AI-returned usage_meta into strict usage_schema_version == 3."""
    if not isinstance(raw, dict):
        return fallback_usage_meta(word, arabic)

    freq = str(raw.get("frequency", "medium")).strip().lower()
    if freq not in VALID_FREQUENCIES:
        freq = "medium"

    ctx = str(raw.get("context", "work")).strip().lower()
    if ctx not in VALID_CONTEXTS:
        ctx = "work"

    note = str(raw.get("spoken_note") or "").strip()
    if not note or not has_arabic_chars(note) or has_foreign_script(note):
        note = fallback_usage_meta(word, arabic)["spoken_note"]
    note_words = note.split()
    if len(note_words) > 12:
        note = " ".join(note_words[:12])

    raw_hpos = str(raw.get("headword_pos") or "").strip().lower()
    hpos = raw_hpos if raw_hpos in VALID_POS else infer_headword_pos(word)

    raw_apos = str(raw.get("street_alt_pos") or "").strip().lower()
    alt = sanitize_street_alternative(raw.get("street_alternative"), word, hpos, raw_apos)

    raw_mode = str(raw.get("street_mode") or "").strip().lower()
    if raw_mode not in VALID_STREET_MODES:
        raw_mode = "street_preferred" if alt else "original_is_natural"

    if raw_mode == "original_is_natural" or not alt:
        return _original_natural_meta(freq, ctx, note, hpos)

    # Infer/normalize street_alt_pos consistently with sanitized alt
    if raw_apos in VALID_POS:
        apos = raw_apos
    elif _token_looks_like_noun(alt):
        apos = "noun"
    elif _token_looks_like_verb_or_clause(alt):
        apos = "verb" if len(alt.split()) <= 3 else "phrase"
    else:
        apos = hpos

    # Validate percentage & calibrate street_mode
    pct_val = raw.get("street_usage_pct")
    try:
        pct = int(round(float(pct_val))) if pct_val is not None else None
    except Exception:
        pct = None

    if raw_mode == "street_preferred":
        if pct is None or pct < 70:
            raw_mode = "both_fine"
            pct = 55 if pct is None else max(35, min(69, pct))
        else:
            pct = max(70, min(98, pct))
    else:  # both_fine
        pct = 50 if pct is None else max(35, min(69, pct))

    ex_de = str(raw.get("street_example") or "").strip()
    ex_ar = str(raw.get("street_example_ar") or "").strip()
    if not _looks_like_conjugated_sentence(ex_de) or not ex_ar or not has_arabic_chars(ex_ar) or has_foreign_script(ex_de) or has_foreign_script(ex_ar):
        # Strictly reject incomplete alternatives lacking a real conjugated translated example
        return _original_natural_meta(freq, ctx, note, hpos)

    shift_note: Optional[str] = None
    if apos != hpos:
        raw_shift = str(raw.get("pos_shift_note_ar") or "").strip()
        if raw_shift and raw_shift.lower() not in ("null", "none", "-") and has_arabic_chars(raw_shift):
            shift_note = raw_shift
        elif hpos == "noun" and apos == "verb":
            shift_note = NOUN_TO_VERB_NOTE_AR
        else:
            shift_note = f"تحوّل نحوي في العامية من {hpos} إلى {apos}"

    alt_note_raw = raw.get("street_alt_note_ar")
    alt_note: Optional[str] = None
    if alt_note_raw is not None:
        s = str(alt_note_raw).strip()
        if s and s.lower() not in ("null", "none", "-", "n/a"):
            alt_note = " ".join(s.split()[:8])

    return {
        "usage_schema_version": USAGE_SCHEMA_VERSION,
        "frequency": freq,
        "context": ctx,
        "spoken_note": note,
        "headword_pos": hpos,
        "street_mode": raw_mode,
        "street_alternative": alt,
        "street_alt_pos": apos,
        "pos_shift_note_ar": shift_note,
        "street_usage_pct": pct,
        "street_example": ex_de,
        "street_example_ar": ex_ar,
        "street_alt_note_ar": alt_note,
    }


def _strip_json_fences(raw_text: str) -> str:
    cleaned = re.sub(r"^```(?:json)?\s*", "", (raw_text or "").strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def enrich_usage_batch_ai(items: List[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
    """
    Analyzes Real-Life Native Usage & Context (Schema v3) for a batch of vocabulary items:
    [{"id": 1, "word": "...", "arabic": "..."}].
    Enforces strict honesty (original_is_natural vs both_fine vs street_preferred), POS lock,
    meaning lock, estimated usage %, and full conjugated German example + Arabic translation.
    """
    if not items:
        return {}

    if not GEMINI_API_KEY:
        return {int(it["id"]): fallback_usage_meta(it.get("word", ""), it.get("arabic", "")) for it in items}

    compact_input = [
        {"id": int(it["id"]), "word": str(it.get("word", "")).strip(), "arabic": str(it.get("arabic", "")).strip()}
        for it in items
    ]

    prompt = f"""Du bist ein hochpräziser DACH-Deutsch-Muttersprachler und Linguist.
Analysiere jedes Wort aus der Liste im **Schema v3** — EHRLICH, OHNE Lückenfüller-Halluzinationen!

STRENGE ANTI-FÜLLER & GENAUIGKEITS-REGELN:
1. "street_mode" (EHRLICH wählen!):
   - "original_is_natural": Wenn das Originalwort selbst bereits völlig normal, natürlich und Standard im Alltag ist OHNE überlegene Straßen-Alternative (z.B. "Abreise" bei Reisen/Hotel, "machen", "schlafen", "ab/buchen"). Dann MUSS "street_alternative": null, "street_usage_pct": null, "street_example": null sein! Erfinde NIEMALS künstliche Alternativen wie "losfahren / Abflug" für "Abreise"!
   - "both_fine": Wenn das Originalwort völlig okay ist UND eine andere natürliche Variante ungefähr gleich häufig ist (~40-65%).
   - "street_preferred": NUR wenn Deutsche im lockeren Alltag wirklich stark eine andere Form bevorzugen ("street_usage_pct" >= 70, z.B. 75-95%):
     * Beispiele: "die Abmeldung" -> Verb "sich abmelden" (NIEMALS "tschüss sagen"!); "ansprechend" -> "sieht gut aus / schick"; "erhalten" -> "kriegen / bekommen"; "abgeschlagen" -> "völlig kaputt / total platt"; "Anspruch haben auf + AKK" -> "mir steht ... zu / ich kriege ...".
2. BEDEUTUNGSTREUE: Die Alternative muss EXAKT die gleiche reale Situation und arabische Bedeutung treffen (keine losen Assoziationen!).
3. WORTART-DISZIPLIN (POS):
   - "headword_pos": "noun" | "verb" | "adjective" | "phrase"
   - "street_alt_pos": "noun" | "verb" | "adjective" | "phrase" (oder null bei original_is_natural)
   - NIEMALS unterschiedliche Wortarten mit "/" mischen (VERBOTEN: "losfahren / Abflug")! Entweder EINE präzise Alternative oder maximal 2 mit "/" der EXAKT GLEICHEN Wortart.
   - Ausnahme Nominalstil (Nomen -> Verb): Wenn ein formelles Nomen (wie "die Abmeldung") im Alltag meist als Verb ("sich abmelden") gesagt wird, setze "headword_pos": "noun", "street_alt_pos": "verb" und "pos_shift_note_ar": "بدل الاسم الرسمي، في الكلام اليومي بيستخدموا الفعل".
4. BEISPIEL + PROZENTSATZ (PFLICHT bei "both_fine" und "street_preferred"):
   - "street_usage_pct": Ganzzahl (70-95 bei street_preferred, 40-65 bei both_fine, null bei original_is_natural).
   - "street_example": Vollständiger konjugierter deutscher Aussagesatz mit der Alternative (z.B. "Ich muss mich noch vom Kurs abmelden.").
   - "street_example_ar": Natürliche arabische Übersetzung von "street_example".
5. SPRACH-TRENNUNG:
   - "spoken_note" MUSS AUF ARABISCH sein (max 8-12 Wörter).
   - "street_alternative" & "street_example" NUR reines Deutsch (NIEMALS arabische Zeichen, NIEMALS das Ausgangswort wiederholen!).

Felder pro Item:
- "id", "frequency" ("daily"|"medium"|"rare"), "context" ("street"|"work"|"news_politics"|"literary"|"technical"), "spoken_note", "headword_pos", "street_mode", "street_alternative", "street_alt_pos", "pos_shift_note_ar", "street_usage_pct", "street_example", "street_example_ar", "street_alt_note_ar".

Input:
{json.dumps(compact_input, ensure_ascii=False)}

Antworte ausschließlich als JSON-Objekt: {{"items": [...]}}"""

    client = genai.Client(
        api_key=GEMINI_API_KEY,
        http_options=types.HttpOptions(timeout=25000),
    )
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        temperature=0.05,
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
