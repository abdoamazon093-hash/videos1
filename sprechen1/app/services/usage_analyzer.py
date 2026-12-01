import json
import logging
import re
from typing import Any, Dict, List, Optional
from google import genai
from google.genai import types
from app.config import GEMINI_API_KEY

logger = logging.getLogger("usage_analyzer")

USAGE_SCHEMA_VERSION = 4
VALID_FREQUENCIES = {"daily", "medium", "rare"}
VALID_CONTEXTS = {"street", "work", "news_politics", "literary", "technical"}
VALID_POS = {"noun", "verb", "adjective", "phrase"}
VALID_STREET_MODES = {"original_is_natural", "both_fine", "street_preferred"}
CANDIDATE_MODELS = ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite"]

_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
_FOREIGN_SCRIPT_RE = re.compile(r"[^\u0000-\u024F\u0600-\u06FF\u2000-\u206F\s]")

POS_AR: Dict[str, str] = {
    "noun": "اسم",
    "verb": "فعل",
    "adjective": "صفة",
    "phrase": "تعبير",
}

NOUN_TO_VERB_NOTE_AR = "بدل التعبير الاسمي الرسمي، في الكلام اليومي يستخدمون هذا الفعل"

_CONJUGATED_PRONOUN_OR_VERB_RE = re.compile(
    r"(?:^|[\s/])(ich|du|er|sie|es|wir|ihr|mir|dir|ihm|uns|euch|sieht|steht|kriegt|kriege|meldet|macht|gehe|geht|habe|bist|ist|kann|muss|will|soll|mag)(?:$|[\s/.,!?])",
    re.IGNORECASE,
)
_ENGLISH_POS_LEAK_RE = re.compile(r"\b(noun|verb|adjective|phrase)\b", re.IGNORECASE)
_BANNED_VAGUE_PHRASES = (
    "أكثر طبيعية في الكلام العادي",
    "شائع في الكلام العادي",
    "تعبير شائع في الشارع",
    "مستخدم في الكلام اليومي",
    "تعبير شائع",
    "كلمة شائعة",
)
_BANNED_PREPOSITIONS = {"ohne", "none", "null", "بدون", "n/a", "-", "kein", "keine"}


def has_arabic_chars(text: Any) -> bool:
    """Returns True if text contains any Arabic Unicode characters."""
    return bool(_ARABIC_RE.search(str(text or "")))


def has_foreign_script(text: Any) -> bool:
    """Returns True if text contains unexpected non-German/non-Arabic scripts (e.g. CJK, Thai, Georgian)."""
    return bool(_FOREIGN_SCRIPT_RE.search(str(text or "")))


def _localize_pos_ar(text: Any) -> str:
    """Removes any accidental raw English POS words (noun/verb/adjective/phrase) from Arabic text."""
    s = str(text or "").strip()
    if not s:
        return ""
    s = _ENGLISH_POS_LEAK_RE.sub(lambda m: POS_AR.get(m.group(1).lower(), m.group(1)), s)
    return re.sub(r"\s+", " ", s).strip()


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
        if tok.lower().endswith(("en", "ern", "eln", "sein", "tun")):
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


def _token_looks_like_verb_infinitive(tok: str) -> bool:
    clean = re.sub(r"\([^)]*\)", "", tok or "").strip()
    if not clean or "..." in clean or "…" in clean:
        return False
    words = [w for w in clean.lower().split() if w]
    if not words or _CONJUGATED_PRONOUN_OR_VERB_RE.search(clean):
        return False
    last = words[-1]
    return last.endswith(("en", "ern", "eln")) or last in ("sein", "tun")


def _token_looks_like_verb_or_clause(tok: str) -> bool:
    clean = tok.strip()
    if not clean:
        return False
    low = clean.lower()
    if low.startswith("sich ") or "..." in low or "…" in low:
        return True
    words = low.split()
    if len(words) == 1 and words[0].endswith(("en", "ern", "eln", "sein", "tun")) and re.match(r"^[a-zäöüß]", clean):
        return True
    if len(words) >= 2 and re.match(r"^[a-zäöüß]", clean):
        if any(w.endswith(("en", "ern", "eln", "t", "st")) for w in words):
            return True
    return False


def _looks_like_conjugated_sentence(sentence: Any) -> bool:
    s = str(sentence or "").strip()
    if not s or len(s) < 8 or has_arabic_chars(s) or "..." in s or "…" in s:
        return False
    words = [w for w in s.split() if w]
    return len(words) >= 3 and s[-1] in ".!?"


def _is_vague_why(why: Any) -> bool:
    s = str(why or "").strip()
    if not s or not has_arabic_chars(s) or has_foreign_script(s):
        return True
    if len(s.split()) < 5:
        return True
    stripped = s.rstrip(".!؟، ").strip()
    return stripped in _BANNED_VAGUE_PHRASES


def sanitize_street_alternative(
    raw_alt: Any,
    headword: str = "",
    headword_pos: Optional[str] = None,
    alt_pos: Optional[str] = None,
) -> Optional[str]:
    """
    Strictly validates `street_alternative` for v4:
    - Pure German base dictionary / infinitive form ONLY (NEVER '...' ellipsis splits or conjugated pronouns/verbs).
    - No Arabic leakage, no foreign script, no self-repetition.
    - NEVER mixes nouns with verbs/clauses across '/' slashes.
    - Caps to 1-2 coherent alternatives of the same POS separated by ' / '.
    """
    if raw_alt is None:
        return None
    alt_str = str(raw_alt).strip()
    if not alt_str or alt_str.lower() in ("null", "none", "-", "n/a", "لا يوجد"):
        return None
    if has_arabic_chars(alt_str) or has_foreign_script(alt_str):
        return None
    if "..." in alt_str or "…" in alt_str:
        return None

    head_norm = _norm_headword_token(headword)
    head_base_first = head_norm.split()[0] if head_norm else ""

    parts = [p.strip() for p in re.split(r"\s*/\s*", alt_str) if p.strip()]
    kept: List[str] = []
    seen_norms = set()

    for p in parts:
        if has_arabic_chars(p) or has_foreign_script(p) or "not allowed" in p.lower():
            continue
        if "..." in p or "…" in p:
            continue
        if _CONJUGATED_PRONOUN_OR_VERB_RE.search(p):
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

    # If target POS is explicitly verb, require at least the primary part to be a true infinitive
    if (alt_pos or "").lower() == "verb" and not all(_token_looks_like_verb_infinitive(k) for k in kept):
        inf_kept = [k for k in kept if _token_looks_like_verb_infinitive(k)]
        if not inf_kept:
            return None
        kept = inf_kept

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
        "spoken_note": _localize_pos_ar(spoken_note),
        "headword_pos": headword_pos,
        "street_mode": "original_is_natural",
        "street_alternative": None,
        "street_alt_pos": None,
        "street_alt_meaning_ar": None,
        "street_alt_grammar": None,
        "street_alt_preposition": None,
        "street_usage_pct": None,
        "same_context": False,
        "why_street_ar": None,
        "original_situation_ar": None,
        "street_situation_ar": None,
        "same_context_note_ar": None,
        "pos_shift_note_ar": None,
        "street_example": None,
        "street_example_ar": None,
    }


def _clean_alt_preposition(raw_prep: Any) -> Optional[str]:
    if raw_prep is None:
        return None
    s = str(raw_prep).strip()
    if not s or s.lower() in _BANNED_PREPOSITIONS:
        return None
    if has_arabic_chars(s) or has_foreign_script(s):
        return None
    first_tok = re.split(r"[\s(+/]", s.lower())[0].strip()
    if first_tok in _BANNED_PREPOSITIONS:
        return None
    return s


def is_usage_meta_valid_v4(meta: Any, word: str = "") -> bool:
    """Strict v4 DB & cache guard: infinitive-only, meaning+grammar, why+situation, pure Arabic labels, % thresholds."""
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

    if not alt or not str(alt).strip():
        return False
    alt_s = str(alt).strip()
    if "..." in alt_s or "…" in alt_s or _CONJUGATED_PRONOUN_OR_VERB_RE.search(alt_s):
        return False
    if has_arabic_chars(alt_s) or has_foreign_script(alt_s):
        return False

    apos = str(meta.get("street_alt_pos") or "").strip()
    if apos not in VALID_POS:
        return False
    if apos == "verb" and not all(_token_looks_like_verb_infinitive(p) for p in re.split(r"\s*/\s*", alt_s) if p.strip()):
        return False

    if word and not sanitize_street_alternative(alt_s, word, hpos, apos):
        return False

    parts = [p.strip() for p in re.split(r"\s*/\s*", alt_s) if p.strip()]
    if len(parts) >= 2:
        if (_token_looks_like_noun(parts[0]) and _token_looks_like_verb_or_clause(parts[1])) or (
            _token_looks_like_noun(parts[1]) and _token_looks_like_verb_or_clause(parts[0])
        ):
            return False

    meaning_ar = str(meta.get("street_alt_meaning_ar") or "").strip()
    grammar_ar = str(meta.get("street_alt_grammar") or "").strip()
    if not meaning_ar or not has_arabic_chars(meaning_ar) or has_foreign_script(meaning_ar):
        return False
    if not grammar_ar or not has_arabic_chars(grammar_ar) or has_foreign_script(grammar_ar):
        return False

    prep_val = meta.get("street_alt_preposition")
    if prep_val is not None and _clean_alt_preposition(prep_val) is None:
        return False

    pct = meta.get("street_usage_pct")
    if not isinstance(pct, int) or pct < 1 or pct > 100:
        return False
    if mode == "street_preferred" and pct < 70:
        return False

    why = str(meta.get("why_street_ar") or "").strip()
    if _is_vague_why(why) or _ENGLISH_POS_LEAK_RE.search(why):
        return False

    same_ctx = meta.get("same_context")
    if not isinstance(same_ctx, bool):
        return False
    if same_ctx:
        sc_note = str(meta.get("same_context_note_ar") or "").strip()
        if not sc_note or not has_arabic_chars(sc_note) or has_foreign_script(sc_note) or len(sc_note.split()) < 4 or _ENGLISH_POS_LEAK_RE.search(sc_note):
            return False
    else:
        orig_sit = str(meta.get("original_situation_ar") or "").strip()
        st_sit = str(meta.get("street_situation_ar") or "").strip()
        if not orig_sit or not has_arabic_chars(orig_sit) or has_foreign_script(orig_sit) or len(orig_sit.split()) < 4:
            return False
        if not st_sit or not has_arabic_chars(st_sit) or has_foreign_script(st_sit) or len(st_sit.split()) < 4:
            return False

    if not _looks_like_conjugated_sentence(meta.get("street_example")) or has_foreign_script(meta.get("street_example")):
        return False
    ex_ar = str(meta.get("street_example_ar") or "").strip()
    if not ex_ar or not has_arabic_chars(ex_ar) or has_foreign_script(ex_ar):
        return False

    shift_note = str(meta.get("pos_shift_note_ar") or "").strip()
    if _ENGLISH_POS_LEAK_RE.search(shift_note):
        return False
    if hpos == "noun" and apos == "verb" and not shift_note:
        return False

    return True


def is_usage_meta_valid_v3(meta: Any, word: str = "") -> bool:
    """Compatibility alias routing older callers to strict v4 check."""
    return is_usage_meta_valid_v4(meta, word)


def fallback_usage_meta(word: str = "", arabic: str = "") -> Dict[str, Any]:
    """Deterministic lightweight fallback (usage_schema_version=1 so AI upgrades it cleanly)."""
    clean = (word or "").strip()
    lower = clean.lower()
    hpos = infer_headword_pos(clean)
    if any(suf in lower for suf in ("ung", "schaft", "tät", "tion", "ieren", "antrag", "vertrag", "bericht")):
        return _original_natural_meta("medium", "work", "تُستخدم بكثرة في العمل والمواقف الرسمية.", hpos, schema_version=1)
    return _original_natural_meta("daily", "street", "مفردة شائعة في الحياة اليومية.", hpos, schema_version=1)


def normalize_usage_meta(raw: Any, word: str = "", arabic: str = "") -> Dict[str, Any]:
    """Validates and normalizes AI-returned usage_meta into strict usage_schema_version == 4."""
    if not isinstance(raw, dict):
        return fallback_usage_meta(word, arabic)

    freq = str(raw.get("frequency", "medium")).strip().lower()
    if freq not in VALID_FREQUENCIES:
        freq = "medium"

    ctx = str(raw.get("context", "work")).strip().lower()
    if ctx not in VALID_CONTEXTS:
        ctx = "work"

    note = _localize_pos_ar(raw.get("spoken_note"))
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

    if raw_apos in VALID_POS:
        apos = raw_apos
    elif _token_looks_like_noun(alt):
        apos = "noun"
    elif _token_looks_like_verb_infinitive(alt):
        apos = "verb" if len(alt.split()) <= 3 else "phrase"
    else:
        apos = hpos

    # Final POS-infinitive guard when apos is verb
    if apos == "verb" and not all(_token_looks_like_verb_infinitive(p) for p in re.split(r"\s*/\s*", alt) if p.strip()):
        return _original_natural_meta(freq, ctx, note, hpos)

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
    else:
        pct = 50 if pct is None else max(35, min(69, pct))

    meaning_ar = _localize_pos_ar(raw.get("street_alt_meaning_ar"))
    grammar_ar = _localize_pos_ar(raw.get("street_alt_grammar"))
    if not meaning_ar or not has_arabic_chars(meaning_ar) or has_foreign_script(meaning_ar):
        return _original_natural_meta(freq, ctx, note, hpos)
    if not grammar_ar or not has_arabic_chars(grammar_ar) or has_foreign_script(grammar_ar):
        grammar_ar = "بدون حرف جر — يُستخدم مباشرة في الجملة"

    alt_prep = _clean_alt_preposition(raw.get("street_alt_preposition"))

    why_ar = _localize_pos_ar(raw.get("why_street_ar"))
    if _is_vague_why(why_ar):
        return _original_natural_meta(freq, ctx, note, hpos)

    same_ctx_raw = raw.get("same_context")
    same_ctx = bool(same_ctx_raw) if isinstance(same_ctx_raw, bool) else str(same_ctx_raw).strip().lower() == "true"

    orig_sit: Optional[str] = None
    st_sit: Optional[str] = None
    same_note: Optional[str] = None
    if same_ctx:
        sc = _localize_pos_ar(raw.get("same_context_note_ar"))
        if not sc or not has_arabic_chars(sc) or has_foreign_script(sc) or len(sc.split()) < 4:
            return _original_natural_meta(freq, ctx, note, hpos)
        same_note = sc
    else:
        o_s = _localize_pos_ar(raw.get("original_situation_ar"))
        s_s = _localize_pos_ar(raw.get("street_situation_ar"))
        if not o_s or not has_arabic_chars(o_s) or has_foreign_script(o_s) or len(o_s.split()) < 4:
            return _original_natural_meta(freq, ctx, note, hpos)
        if not s_s or not has_arabic_chars(s_s) or has_foreign_script(s_s) or len(s_s.split()) < 4:
            return _original_natural_meta(freq, ctx, note, hpos)
        orig_sit = o_s
        st_sit = s_s

    ex_de = str(raw.get("street_example") or "").strip()
    ex_ar = _localize_pos_ar(raw.get("street_example_ar"))
    if not _looks_like_conjugated_sentence(ex_de) or not ex_ar or not has_arabic_chars(ex_ar) or has_foreign_script(ex_de) or has_foreign_script(ex_ar):
        return _original_natural_meta(freq, ctx, note, hpos)

    shift_note: Optional[str] = None
    if apos != hpos:
        raw_shift = _localize_pos_ar(raw.get("pos_shift_note_ar"))
        if raw_shift and raw_shift.lower() not in ("null", "none", "-") and has_arabic_chars(raw_shift) and not has_foreign_script(raw_shift):
            shift_note = raw_shift
        elif hpos == "noun" and apos == "verb":
            shift_note = NOUN_TO_VERB_NOTE_AR
        else:
            shift_note = f"تحوّل في الاستخدام اليومي من {POS_AR.get(hpos, 'كلمة')} إلى {POS_AR.get(apos, 'تعبير')}"

    return {
        "usage_schema_version": USAGE_SCHEMA_VERSION,
        "frequency": freq,
        "context": ctx,
        "spoken_note": note,
        "headword_pos": hpos,
        "street_mode": raw_mode,
        "street_alternative": alt,
        "street_alt_pos": apos,
        "street_alt_meaning_ar": meaning_ar,
        "street_alt_grammar": grammar_ar,
        "street_alt_preposition": alt_prep,
        "street_usage_pct": pct,
        "same_context": same_ctx,
        "why_street_ar": why_ar,
        "original_situation_ar": orig_sit,
        "street_situation_ar": st_sit,
        "same_context_note_ar": same_note,
        "pos_shift_note_ar": shift_note,
        "street_example": ex_de,
        "street_example_ar": ex_ar,
    }


def _strip_json_fences(raw_text: str) -> str:
    cleaned = re.sub(r"^```(?:json)?\s*", "", (raw_text or "").strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def enrich_usage_batch_ai(items: List[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
    """
    Analyzes Real-Life Native Usage & Context (Schema v4) for a batch of vocabulary items:
    [{"id": 1, "word": "...", "arabic": "..."}].
    """
    if not items:
        return {}

    if not GEMINI_API_KEY:
        return {int(it["id"]): fallback_usage_meta(it.get("word", ""), it.get("arabic", "")) for it in items}

    compact_input = [
        {"id": int(it["id"]), "word": str(it.get("word", "")).strip(), "arabic": str(it.get("arabic", "")).strip()}
        for it in items
    ]

    prompt = f"""Du bist ein hochpräziser DACH-Deutsch-Muttersprachler und didaktischer Linguist für arabischsprachige Lernende.
Analysiere jedes Wort aus der Liste im **Schema v4** — EHRLICH, PRAXISNAH, OHNE FÜLLER!

STRENGE REGELN (GELTEN GLOBAL FÜR ALLE WÖRTER):
1. "street_mode" (EHRLICH wählen!):
   - "original_is_natural": Wenn das Originalwort selbst bereits völlig normal im Alltag ist OHNE klar bessere Straßen-Alternative (z.B. "Abreise", "machen", "schlafen", "killen"). Dann MÜSSEN alle Street-Felder null sein (`"street_alternative": null`, `"street_usage_pct": null`, `"why_street_ar": null`, etc., `"same_context": false`)! Erfinde NIE künstliche Alternativen!
   - "both_fine": Wenn Original und Alternative im selben oder ähnlichen Bereich beide normal sind (~40-65%).
   - "street_preferred": NUR wenn Deutsche im lockeren Alltag wirklich stark die Alternative bevorzugen (`street_usage_pct` 70-98).
2. IMMER GRUND- / INFINITIVFORM IN "street_alternative":
   - Verben/Verbalphrasen IMMER im sauberen ungetrennten **Infinitiv**: z.B. `"zustehen"` (NIEMALS `"mir steht ... zu"`), `"gut aussehen"` (NIEMALS `"sieht gut aus"`), `"sich abmelden"` (NIEMALS `"ich melde mich ab"`), `"fertig machen"` (NIEMALS `"macht ... fertig"`).
   - VERBOTEN: `"..."` Auslassungspunkte oder konjugierte Formen (`ich`, `du`, `er`, `sie`, `es`, `mir`, `dir`, `sieht`, `steht`) in `"street_alternative"`. Die konjugierte Nutzung gehört NUR in `"street_example"`!
3. BEDEUTUNG & GRAMMATIK DER ALTERNATIVE (PFLICHT bei alternative != null):
   - `"street_alt_meaning_ar"`: Präzise arabische Bedeutung der Alternative (z.B. `"يستحق / يكون من حقه"`).
   - `"street_alt_grammar"`: Klare arabische Regel ob mit oder ohne Präposition + genauer Kasus! Z.B. `"بدون حرف جر — الشخص يأتي Dativ (+D)"` oder `"يحتاج حرف الجر auf + Akkusativ (+A)"` oder `"صفة تأتي مع فعل sein"`.
   - `"street_alt_preposition"`: Nur die Präposition + Kasus falls nötig (z.B. `"auf +A"`), sonst `null` (NIEMALS `"ohne"`).
4. KONKRETER GRUND & REALE SITUATIONEN (KEINE VAGEN PHRASEN!):
   - `"why_street_ar"`: Konkreter Grund WARUM Muttersprachler die Alternative wählen (z.B. kürzer, direkter, weniger bürokratisch/gehoben, statt `-ung`-Nominalstil). VERBOTEN sind leere Floskeln wie `"أكثر طبيعية في الكلام العادي"` oder `"تعبير شائع"` ohne echten Grund!
   - `"same_context"`:
     * `false`, wenn Originalwort und Alternative in unterschiedlichen Situationen genutzt werden -> dann PFLICHT: `"original_situation_ar"` (konkretes reales Beispielszenario für das Original) UND `"street_situation_ar"` (konkretes Alltagsszenario für die Alternative), `"same_context_note_ar": null`.
     * `true`, wenn beide genau dieselbe Alltagssituation abdecken -> `"original_situation_ar": null`, `"street_situation_ar": null`, und PFLICHT `"same_context_note_ar"` (z.B. `"نفس الموقف بالظبط (عند ...)، لكن في الشارع يفضلون البديل / أو كلاهما مقبول بحرية"`).
5. FOKUSSIERTES BEISPIEL:
   - `"street_example"`: Kurzer, natürlicher, vollständiger konjugierter deutscher Satz, fokussiert auf das Zielwort — KEINE ablenkenden Extra-Präpositionen zwischen getrennten Verbteilen (z.B. `"Mir steht mehr Urlaub zu."` statt `"Mir steht nach dem Gesetz ... zu."`).
   - `"street_example_ar"`: Natürliche arabische Übersetzung.
6. SPRACHE, REGISTER & REINE ARABISCHE POS-LABELS:
   - `"frequency"`: genau `"daily"` (Alltag täglich), `"medium"` (häufig/normal/Beruf) oder `"rare"` (selten/gehoben).
   - `"context"`: genau `"street"` | `"work"` | `"news_politics"` | `"literary"` | `"technical"`.
   - `"spoken_note"`: PFLICHT AUF ARABISCH (max 10 Wörter, NIEMALS auf Deutsch — erkläre konkret die Nutzung des Originalworts, z.B. `"تعبير رسمي للمطالبة بالحقوق في العقود والعمل."`).
   - Alle arabischen Felder (`spoken_note`, `why_street_ar`, `pos_shift_note_ar`, etc.) dürfen KEINE englischen POS-Wörter (`noun`, `verb`, `adjective`, `phrase`) und KEINE fremden Schriften (CJK/Thai/Georgisch) enthalten! Nutze nur: اسم / فعل / صفة / تعبير.
   - Wenn `street_alt_pos != headword_pos`, setze `pos_shift_note_ar` auf reines Arabisch (z.B. `"بدل التعبير الاسمي الرسمي، في الكلام اليومي يستخدمون هذا الفعل"`).
   - `"street_example"` MUSS die `"street_alternative"` verwenden (NICHT das Originalwort wiederholen)!

JSON-Felder pro Item:
`"id"`, `"frequency"` (`"daily"|"medium"|"rare"`), `"context"` (`"street"|"work"|"news_politics"|"literary"|"technical"`), `"spoken_note"`, `"headword_pos"`, `"street_mode"`, `"street_alternative"`, `"street_alt_pos"`, `"street_alt_meaning_ar"`, `"street_alt_grammar"`, `"street_alt_preposition"`, `"street_usage_pct"`, `"same_context"`, `"why_street_ar"`, `"original_situation_ar"`, `"street_situation_ar"`, `"same_context_note_ar"`, `"pos_shift_note_ar"`, `"street_example"`, `"street_example_ar"`.

Input:
{json.dumps(compact_input, ensure_ascii=False)}

Antworte ausschließlich als JSON-Objekt: {{"items": [...]}}"""

    client = genai.Client(
        api_key=GEMINI_API_KEY,
        http_options=types.HttpOptions(timeout=30000),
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
