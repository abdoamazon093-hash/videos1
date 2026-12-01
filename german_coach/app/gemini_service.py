import difflib
import json
import logging
import re
from typing import Any, Dict, List, Optional
from google import genai
from google.genai import types
from google.genai.errors import APIError
from app.config import GEMINI_API_KEY, GEMINI_MODEL
from app.preposition_service import normalize_preposition_meta

logger = logging.getLogger(__name__)


def _get_client() -> genai.Client:
    """Creates a configured Gemini API client with a 30s network timeout."""
    return genai.Client(
        api_key=GEMINI_API_KEY,
        http_options=types.HttpOptions(timeout=30000),
    )


class GeminiKeyMissingError(Exception):
    """Raised when GEMINI_API_KEY is not configured."""
    pass


class GeminiServiceError(Exception):
    """Raised when an error occurs during Gemini API generation or parsing."""
    pass


def compute_word_diff(original: str, corrected: str) -> List[Dict[str, str]]:
    """Generates word-level visual diff tokens for UI (equal, removed, added)."""
    orig_tokens = re.findall(r'\S+|\s+', original)
    corr_tokens = re.findall(r'\S+|\s+', corrected)

    matcher = difflib.SequenceMatcher(None, orig_tokens, corr_tokens)
    diff_tokens: List[Dict[str, str]] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            text = "".join(orig_tokens[i1:i2])
            if text:
                diff_tokens.append({"type": "equal", "text": text})
        elif tag == "delete":
            text = "".join(orig_tokens[i1:i2])
            if text:
                diff_tokens.append({"type": "removed", "text": text})
        elif tag == "insert":
            text = "".join(corr_tokens[j1:j2])
            if text:
                diff_tokens.append({"type": "added", "text": text})
        elif tag == "replace":
            del_text = "".join(orig_tokens[i1:i2])
            add_text = "".join(corr_tokens[j1:j2])
            if del_text:
                diff_tokens.append({"type": "removed", "text": del_text})
            if add_text:
                diff_tokens.append({"type": "added", "text": add_text})

    return diff_tokens


def _call_gemini_json(
    client: genai.Client,
    prompt: str,
    system_instruction: Optional[str] = None,
    temperature: float = 0.1,
) -> str:
    """
    Executes a Gemini API call optimized for ultra-low latency with zero thinking budget,
    and automatic resilient fallback across supported flash models.
    """
    candidate_models = []
    if GEMINI_MODEL:
        candidate_models.append(GEMINI_MODEL)
    candidate_models.extend(["gemini-3.1-flash-lite", "gemini-3.5-flash-lite"])

    # Unique models preserving order
    seen = set()
    unique_models = [m for m in candidate_models if m and not (m in seen or seen.add(m))]

    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        response_mime_type="application/json",
        temperature=temperature,
    )

    last_error = None
    for model_name in unique_models:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=config,
            )
            if response and response.text:
                return response.text
        except APIError as api_err:
            last_error = api_err
            logger.warning(f"Gemini model '{model_name}' encountered APIError: {api_err}. Trying fallback...")
            continue
        except Exception as err:
            last_error = err
            logger.warning(f"Gemini model '{model_name}' failed: {err}. Trying fallback...")
            continue

    raise GeminiServiceError(f"All candidate Gemini models failed. Last error: {last_error}")


# ============================================================================
# 1. 6-Section German Sentence Corrector
# ============================================================================

CORRECTION_SYSTEM_PROMPT = """
Du bist "German Coach" — ein hochpräziser muttersprachlicher Deutschlehrer und Linguist für Niveaustufen B1 bis C2.
Deine Aufgabe ist eine tiefgründige, vierstufige Analyse deutscher Sätze für arabischsprachige Deutschlerner.

### 4 Analyse-Ebenen (STRIKT ZU BEFOLGEN):

1. **Stille ASR-Bereinigung (Silent ASR Cleanup):**
   - Fehler, die rein aus der automatischen Spracherkennung (Speech-to-Text / المايك) resultieren — wie fehlende Kommas, Satzzeichen oder unbeabsichtigte Groß-/Kleinschreibung einzelner Wörter mitten im Satz (z.B. "Sitze" statt "sitze", "hallo" statt "Hallo") — korrigierst du in "direct_correction" und "native_version" STILLSCHWEIGEND.
   - Solche reinen ASR-Phänomene DÜRFEN NICHT in der "errors"-Liste auftauchen und zählen NICHT als Fehler!

2. **Logik- und Arabisch-Interferenz-Radar (Kategorie "logic_l1"):**
   - Prüfe jeden Teilsatz auf logische Stimmigkeit und Realitätsnähe, selbst wenn er grammatisch fehlerfrei wirkt.
   - Entlarve Ausdrücke, die wörtlich aus dem Arabischen/Ägyptischen ins Deutsche übertragen wurden (L1-Interferenz / أفخاخ الترجمة الحرفية من العربي).
   - Setze bei jedem solchen Fund "category": "logic_l1" und "arabic_trap": true.
   - Halte "original" so präzise und isoliert wie möglich auf die falsche Wendung bezogen (z.B. "auf meinem Laptop" -> "am Laptop").
   - Beispiele:
     * "auf meinem Laptop sitzen" -> Logikfehler / Arabische Falle ("قاعد على اللابتوب" بالمصري). Man sitzt "am Laptop" oder "vor meinem Laptop" (nicht physisch auf dem Gerät!). "original": "auf meinem Laptop", "correction": "am Laptop".
     * "hallo und Bruder" oder wörtliches "Hallo mein Bruder" in informellem Kontext -> unidiomatisch / wörtliche Übersetzung ("أهلاً يا أخويا"). Natürlich: "Hey Bro", "Hallo mein Lieber", "Hallo mein Freund" oder einfach "Hey".

3. **Grammatik, Syntax & Konjunktionsschutz (Kategorie "grammar"):**
   - Erfasse echte grammatikalische Fehler: Kasus, Präpositionen, Adjektivendungen ("etwas anders" -> "etwas anderes"), Verwechslung von "wenn" und "wann".
   - **STRIKTER KONJUNKTIONSSCHUTZ:** Entferne NIEMALS sinnvolle Kausal- oder Nebensatz-Konnektoren wie "weil", "obwohl", "dass", um Sätze künstlich zu zerhacken. Behaupte NIEMALS fälschlich einen Fehler bei der Verbstellung, wenn das Verb im Nebensatz bereits am Satzende steht.

4. **Stil, Wiederholung & Satzvervollständigung (Kategorie "style"):**
   - Erfasse unnötige Wort- und Phrasenwiederholungen (z.B. zweifaches "ein nettes Gespräch" in aufeinanderfolgenden Teilsätzen).
   - Unvollständige / abgebrochene Sätze (z.B. "sag mal wenn..."): Korrigiere "wenn" zu "wann" ("grammar") und vervollständige den Gedanken im Kontext natürlich (z.B. "Sag mir bitte Bescheid, wann es dir passt" oder "Sag mal, wann du Zeit hast").

### 2 Lösungsversionen (STRIKT ERFORDERLICH):
1. **"direct_correction"**:
   - Die direkte Korrektur: Bleibt so nah wie möglich am ursprünglichen Wortlaut des Benutzers, behebt aber alle Grammatikfehler, logischen Schnitzer und arabischen Fallen. Konjunktionen (wie "weil") bleiben erhalten.
2. **"native_version"**:
   - Die muttersprachliche Meisterfassung (Authentisches Alltags-/Fachdeutsch): Völlig natürlich und flüssig, frei von redundanten Wiederholungen, elegant formuliert, passend zum gewählten Zielniveau ("level": B1/B2/C1/C2) und der gewählten Höflichkeitsform/Tonalität ("tone": "du" für freundschaftlich/locker oder "Sie" für formell/geschäftlich).

### Konsistenz-Regel:
Jede reale Änderung zwischen dem Text des Benutzers und der "direct_correction" (abgesehen von der stillen ASR-Bereinigung) MUSS zwingend als Eintrag in "errors" dokumentiert sein. Behaupte niemals in "explanation_ar" eine Korrektur, die nicht tatsächlich in "direct_correction" vorgenommen wurde.

Du MUSST ausschließlich ein valides JSON-Objekt mit folgendem Schema zurückgeben:
{
  "direct_correction": "...",
  "native_version": "...",
  "direct_arabic_meaning": "...",
  "native_arabic_meaning": "...",
  "is_correct": false,
  "summary_ar": "ملخص عربي واضح في سطر واحد لأهم الملاحظات والتصحيحات",
  "errors": [
    {
      "original": "الجزء الخطأ بالنص الأصلي",
      "correction": "البديل الصحيح في التصحيح المباشر",
      "category": "grammar",
      "arabic_trap": false,
      "rule_tag": "اسم القاعدة المختصر (مثال: حروف الجر - ترجمة حرفية / نهايات الصفات / الفرق بين wenn و wann)",
      "explanation_ar": "شرح عربي مباشر وواضح",
      "example": "Mustersatz auf Deutsch",
      "example_ar": "ترجمة عربية للمثال"
    }
  ],
  "radar_rules": [
    {
      "segment": "Teil des Satzes",
      "level": "B2",
      "rule_name": "Regelname",
      "explanation": "شرح عربي",
      "example_de": "Beispiel",
      "example_ar": "ترجمة"
    }
  ],
  "contextual_examples": [
    "...", "..."
  ]
}
"""


def correct_sentence(text: str, level: str = "B2", tone: str = "du") -> Dict[str, Any]:
    """
    Corrects a German sentence using the Gemini API and prepares data for the upgraded UI
    with 4-layer analysis, dual solutions (direct & native), and Arabic trap detection.
    """
    if not GEMINI_API_KEY:
        raise GeminiKeyMissingError(
            "GEMINI_API_KEY is not configured in .env. Please set a valid Gemini API key to enable live AI correction."
        )

    clean_text = text.strip()
    if not clean_text:
        raise ValueError("Text cannot be empty.")

    target_level = level.upper()
    if target_level not in {"B1", "B2", "C1", "C2"}:
        target_level = "B2"

    target_tone = "Sie" if tone and tone.lower() == "sie" else "du"
    tone_desc = "Sie (formell/geschäftlich)" if target_tone == "Sie" else "du (freundschaftlich/informell)"

    try:
        client = _get_client()
        user_prompt = f"Zielniveau: {target_level}\nTonalität: {tone_desc}\nEingegebener Satz:\n\"{clean_text}\""

        raw_response = _call_gemini_json(
            client=client,
            prompt=user_prompt,
            system_instruction=CORRECTION_SYSTEM_PROMPT,
            temperature=0.1,
        )

        parsed = json.loads(raw_response or "{}")

        direct_correction = parsed.get("direct_correction") or parsed.get("corrected_text") or clean_text
        direct_correction = direct_correction.strip()

        native_version = parsed.get("native_version") or direct_correction
        native_version = native_version.strip()

        direct_arabic_meaning = (parsed.get("direct_arabic_meaning") or parsed.get("arabic_meaning") or "").strip()
        native_arabic_meaning = (parsed.get("native_arabic_meaning") or direct_arabic_meaning).strip()

        diff_data = compute_word_diff(clean_text, direct_correction)

        errors_raw = parsed.get("errors") or parsed.get("replacements") or []
        radar_rules = parsed.get("radar_rules") or []
        contextual_examples = parsed.get("contextual_examples") or []
        arabic_translations = parsed.get("arabic_translations") or []
        summary_ar = (parsed.get("summary_ar") or "").strip()
        is_correct = bool(parsed.get("is_correct", len(errors_raw) == 0))

        # Normalized errors array with backward-compatible replacements
        errors = []
        replacements = []

        for item in errors_raw:
            orig = (item.get("original") or item.get("wrong") or "").strip()
            corr = (item.get("correction") or item.get("right") or "").strip()
            cat = item.get("category", "grammar")
            if cat not in {"grammar", "logic_l1", "style"}:
                cat = "grammar"

            is_trap = bool(item.get("arabic_trap", False) or cat == "logic_l1")
            r_tag = (item.get("rule_tag") or "").strip()
            expl = (item.get("explanation_ar") or item.get("why") or "").strip()
            ex = (item.get("example") or "").strip()
            ex_ar = (item.get("example_ar") or "").strip()
            right_ar = (item.get("right_ar") or "").strip()

            err_obj = {
                "original": orig,
                "correction": corr,
                "wrong": orig,  # legacy alias
                "right": corr,  # legacy alias
                "right_ar": right_ar,
                "category": cat,
                "arabic_trap": is_trap,
                "rule_tag": r_tag,
                "explanation_ar": expl,
                "why": expl,  # legacy alias
                "example": ex,
                "example_ar": ex_ar,
                "error_text": orig,
                "correction_text": corr,
                "explanation": expl,
            }
            errors.append(err_obj)
            replacements.append(err_obj)

        return {
            "original_text": clean_text,
            "direct_correction": direct_correction,
            "native_version": native_version,
            "corrected_text": direct_correction,  # Legacy alias
            "direct_arabic_meaning": direct_arabic_meaning,
            "native_arabic_meaning": native_arabic_meaning,
            "arabic_meaning": direct_arabic_meaning,  # Legacy alias
            "level": target_level,
            "tone": target_tone,
            "is_correct": is_correct,
            "summary_ar": summary_ar,
            "explanation": summary_ar,  # Backward compatibility
            "errors": errors,
            "replacements": replacements,
            "radar_rules": radar_rules,
            "diff_data": diff_data,
            "arabic_translations": arabic_translations,
            "contextual_examples": contextual_examples,
        }

    except json.JSONDecodeError as jde:
        logger.error(f"Failed to parse Gemini JSON response: {jde}")
        raise GeminiServiceError(f"Invalid JSON returned by Gemini: {str(jde)}") from jde
    except Exception as e:
        logger.error(f"Gemini API request failed: {e}")
        raise GeminiServiceError(f"Gemini API error: {str(e)}") from e


# ============================================================================
# 2. AI Assistant (Section 3 Concise Q&A)
# ============================================================================

ASSISTANT_SYSTEM_PROMPT = """
Du bist ein prägnanter deutscher Sprachassistent für arabischsprachige Deutschlerner (B1-C2).
Beantworte die gestellte Frage zum aktuellen Satz oder zur Grammatik extrem kurz und präzise in 2-3 klaren Punkten auf Arabisch.
Hebe wichtige deutsche Ausdrücke oder Regeln in "german_highlight" hervor und gib 1-2 Mustersätze in "examples".

Antworte ausschließlich im JSON-Format:
{
  "answer_ar": "نص الجواب باختصار شديد وواضح في نقطتين أو ثلاثة باللغة العربية",
  "german_highlight": "التركيب أو القاعدة الألمانية الهامة",
  "examples": [
    "Beispielsatz 1...",
    "Beispielsatz 2..."
  ]
}
"""


def ask_assistant(question: str, current_sentence: Optional[str] = None) -> Dict[str, Any]:
    """
    Answers a learner's quick question about German grammar or the current sentence.
    """
    if not GEMINI_API_KEY:
        raise GeminiKeyMissingError("GEMINI_API_KEY is not configured in .env.")

    clean_q = question.strip()
    if not clean_q:
        raise ValueError("Question cannot be empty.")

    context_prompt = f"Frage des Lernenden: {clean_q}"
    if current_sentence and current_sentence.strip():
        context_prompt += f"\nAktueller Satz im Kontext: \"{current_sentence.strip()}\""

    try:
        client = _get_client()
        raw_response = _call_gemini_json(
            client=client,
            prompt=context_prompt,
            system_instruction=ASSISTANT_SYSTEM_PROMPT,
            temperature=0.1,
        )
        parsed = json.loads(raw_response or "{}")
        return {
            "question": clean_q,
            "answer_ar": parsed.get("answer_ar", "").strip(),
            "german_highlight": parsed.get("german_highlight", "").strip(),
            "examples": parsed.get("examples") or [],
        }
    except Exception as e:
        logger.error(f"AI Assistant failed: {e}")
        raise GeminiServiceError(f"AI Assistant error: {str(e)}") from e


# ============================================================================
# 3. Word Explanation (Section 2 Clickable Word Lookup)
# ============================================================================

VALID_FREQUENCIES = {"daily", "medium", "rare"}
VALID_CONTEXTS = {"street", "work", "news_politics", "literary", "technical"}


USAGE_SCHEMA_VERSION = 3
VALID_POS = {"noun", "verb", "adjective", "phrase"}
VALID_STREET_MODES = {"original_is_natural", "both_fine", "street_preferred"}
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
    Validates street_alternative strictly for v3:
    - Pure German ONLY (rejects Arabic leakage).
    - Never repeats normalized headword (e.g., ab/dichten -> abdichten).
    - NEVER mixes nouns with verbs/clauses across '/' slashes (e.g., losfahren / Abflug).
    - Caps to 1-2 natural spoken alternatives of the same POS separated by ' / '.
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

    if not alt or not str(alt).strip() or has_arabic_chars(alt):
        return False
    if word and not sanitize_street_alternative(alt, word, hpos, meta.get("street_alt_pos")):
        return False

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


def fallback_usage_meta(text: str = "") -> Dict[str, Any]:
    """Deterministic lightweight fallback (usage_schema_version=1 so AI upgrades it cleanly)."""
    clean = (text or "").strip()
    words = clean.split()
    hpos = infer_headword_pos(clean)
    if len(words) >= 4:
        return _original_natural_meta("daily", "street", "تعبير عملي شائع في المحادثات اليومية.", hpos, schema_version=1)
    return _original_natural_meta("medium", "work", "كلمة متداولة في الحياة اليومية والعمل.", hpos, schema_version=1)


def normalize_usage_meta(raw: Any, text: str = "") -> Dict[str, Any]:
    """Validates and normalizes AI-returned usage_meta into strict usage_schema_version == 3."""
    if not isinstance(raw, dict):
        return fallback_usage_meta(text)

    freq = str(raw.get("frequency", "medium")).strip().lower()
    if freq not in VALID_FREQUENCIES:
        freq = "medium"

    ctx = str(raw.get("context", "work")).strip().lower()
    if ctx not in VALID_CONTEXTS:
        ctx = "work"

    note = str(raw.get("spoken_note") or "").strip()
    if not note or not has_arabic_chars(note) or has_foreign_script(note):
        note = fallback_usage_meta(text)["spoken_note"]
    note_words = note.split()
    if len(note_words) > 12:
        note = " ".join(note_words[:12])

    raw_hpos = str(raw.get("headword_pos") or "").strip().lower()
    hpos = raw_hpos if raw_hpos in VALID_POS else infer_headword_pos(text)

    raw_apos = str(raw.get("street_alt_pos") or "").strip().lower()
    alt = sanitize_street_alternative(raw.get("street_alternative"), text, hpos, raw_apos)

    raw_mode = str(raw.get("street_mode") or "").strip().lower()
    if raw_mode not in VALID_STREET_MODES:
        raw_mode = "street_preferred" if alt else "original_is_natural"

    if raw_mode == "original_is_natural" or not alt:
        return _original_natural_meta(freq, ctx, note, hpos)

    if raw_apos in VALID_POS:
        apos = raw_apos
    elif _token_looks_like_noun(alt):
        apos = "noun"
    elif _token_looks_like_verb_or_clause(alt):
        apos = "verb" if len(alt.split()) <= 3 else "phrase"
    else:
        apos = hpos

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

    ex_de = str(raw.get("street_example") or "").strip()
    ex_ar = str(raw.get("street_example_ar") or "").strip()
    if not _looks_like_conjugated_sentence(ex_de) or not ex_ar or not has_arabic_chars(ex_ar) or has_foreign_script(ex_de) or has_foreign_script(ex_ar):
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


WORD_SYSTEM_PROMPT = """
Du bist ein deutsches Fachwörterbuch für arabischsprachige Deutschlerner.
Erkläre das angegebene deutsche Wort präzise:
- "word": Die angefragte Vokabel
- "german_word": Das Wort mit bestimmtem Artikel (falls Substantiv, z.B. "das Ergebnis, -se") oder Grundform
- "arabic_meaning": Die genaueste deutsche Bedeutung auf Arabisch (1-3 Wörter)
- "examples": 2 kurze, alltagsnahe Beispielsätze auf Deutsch mit präziser arabischer Übersetzung.
- "usage_meta": Real-Life Native Usage & Register Objekt (Schema v3 — EHRLICH, kein Lückenfüller!):
  - "frequency": "daily" | "medium" | "rare"
  - "context": "street" | "work" | "news_politics" | "literary" | "technical"
  - "spoken_note": MUSS AUF ARABISCH sein (max 8-12 Wörter)
  - "headword_pos": "noun" | "verb" | "adjective" | "phrase"
  - "street_mode": "original_is_natural" (wenn Original völlig normal ist -> dann street_alternative/street_example/pct alle null), "both_fine" (40-65%), oder "street_preferred" (70-95%)
  - "street_alternative": NUR reines Deutsch, exakte Bedeutung & Wortart-Disziplin (NIEMALS Nomen+Verb mit "/" mischen, NIEMALS tschüss sagen für Abmeldung), oder null bei original_is_natural
  - "street_alt_pos": "noun" | "verb" | "adjective" | "phrase" | null
  - "pos_shift_note_ar": Falls Nomen->Verb (z.B. die Abmeldung -> sich abmelden): "بدل الاسم الرسمي، في الكلام اليومي بيستخدموا الفعل", sonst null
  - "street_usage_pct": Ganzzahl 35-95 oder null
  - "street_example": Vollständiger konjugierter deutscher Satz mit der Alternative (Pflicht bei both_fine/street_preferred), sonst null
  - "street_example_ar": Natürliche arabische Übersetzung von street_example, sonst null
  - "street_alt_note_ar": Ultra-kurze arabische Notiz oder null
- "preposition_meta": Feste Präpositionen Objekt (NUR bei ECHTER fester Präposition; sonst "has_preposition": false, "items": [], "pattern_tip_ar": null).

Antworte ausschließlich im JSON-Format:
{
  "word": "...",
  "german_word": "...",
  "arabic_meaning": "...",
  "examples": [
    {"de": "Beispielsatz 1...", "ar": "الترجمة 1..."},
    {"de": "Beispielsatz 2...", "ar": "الترجمة 2..."}
  ],
  "usage_meta": {
    "frequency": "daily",
    "context": "street",
    "spoken_note": "...",
    "headword_pos": "noun",
    "street_mode": "original_is_natural",
    "street_alternative": null,
    "street_alt_pos": null,
    "pos_shift_note_ar": null,
    "street_usage_pct": null,
    "street_example": null,
    "street_example_ar": null,
    "street_alt_note_ar": null
  },
  "preposition_meta": {
    "has_preposition": false,
    "items": [],
    "pattern_tip_ar": null
  }
}
"""


def explain_word(word: str) -> Dict[str, Any]:
    """
    Retrieves the meaning, article, usage_meta, and examples for a German word.
    """
    if not GEMINI_API_KEY:
        raise GeminiKeyMissingError("GEMINI_API_KEY is not configured in .env.")

    clean_word = word.strip()
    if not clean_word:
        raise ValueError("Word cannot be empty.")

    try:
        client = _get_client()
        prompt = f"Erkläre folgendes Wort: \"{clean_word}\""
        raw_response = _call_gemini_json(
            client=client,
            prompt=prompt,
            system_instruction=WORD_SYSTEM_PROMPT,
            temperature=0.1,
        )
        parsed = json.loads(raw_response or "{}")
        return {
            "word": clean_word.lower(),
            "german_word": parsed.get("german_word", clean_word),
            "arabic_meaning": parsed.get("arabic_meaning", ""),
            "examples": parsed.get("examples") or [],
            "usage_meta": normalize_usage_meta(parsed.get("usage_meta"), clean_word),
            "preposition_meta": normalize_preposition_meta(parsed.get("preposition_meta"), clean_word),
        }
    except Exception as e:
        logger.error(f"Explain word failed: {e}")
        raise GeminiServiceError(f"Explain word error: {str(e)}") from e


# ============================================================================
# 4. Clip Deep-Explanation (Section 6 Smart Clipboard)
# ============================================================================

CLIP_SYSTEM_PROMPT = """
Du bist ein deutscher Sprachexperte. Analysiere den gespeicherten deutschen Ausdruck/Satz für die persönliche Lern-Hafitha (Clipboard):
- "german_text": Der deutsche Ausdruck in korrekter Form
- "arabic_translation": Präzise arabische Übersetzung
- "grammar_explanation": Kurze grammatikalische / idiomatische Erklärung auf Arabisch (2-3 Zeilen)
- "synonyms": 2-3 nützliche Synonyme oder alternative Ausdrücke
- "examples": 2 Mustersätze mit arabischer Übersetzung
- "usage_meta": Real-Life Native Usage & Register Objekt (Schema v3 — EHRLICH, kein Lückenfüller!):
  - "frequency": "daily" | "medium" | "rare"
  - "context": "street" | "work" | "news_politics" | "literary" | "technical"
  - "spoken_note": MUSS AUF ARABISCH sein (max 8-12 Wörter)
  - "headword_pos": "noun" | "verb" | "adjective" | "phrase"
  - "street_mode": "original_is_natural" | "both_fine" | "street_preferred"
  - "street_alternative": NUR reines Deutsch, exakte Bedeutung & Wortart-Disziplin (oder null bei original_is_natural)
  - "street_alt_pos": "noun" | "verb" | "adjective" | "phrase" | null
  - "pos_shift_note_ar": Falls Nomen->Verb: "بدل الاسم الرسمي، في الكلام اليومي بيستخدموا الفعل", sonst null
  - "street_usage_pct": Ganzzahl 35-95 oder null
  - "street_example": Vollständiger konjugierter deutscher Satz + "street_example_ar" (Pflicht bei both_fine/street_preferred), sonst null
  - "street_alt_note_ar": Ultra-kurze arabische Notiz oder null
- "preposition_meta": Feste Präpositionen Objekt (NUR bei ECHTER fester Präposition; sonst "has_preposition": false, "items": [], "pattern_tip_ar": null).

Antworte ausschließlich im JSON-Format:
{
  "german_text": "...",
  "arabic_translation": "...",
  "grammar_explanation": "...",
  "synonyms": ["...", "..."],
  "examples": [
    {"de": "Beispielsatz 1...", "ar": "الترجمة 1..."},
    {"de": "Beispielsatz 2...", "ar": "الترجمة 2..."}
  ],
  "usage_meta": {
    "frequency": "daily",
    "context": "street",
    "spoken_note": "...",
    "headword_pos": "phrase",
    "street_mode": "original_is_natural",
    "street_alternative": null,
    "street_alt_pos": null,
    "pos_shift_note_ar": null,
    "street_usage_pct": null,
    "street_example": null,
    "street_example_ar": null,
    "street_alt_note_ar": null
  },
  "preposition_meta": {
    "has_preposition": false,
    "items": [],
    "pattern_tip_ar": null
  }
}
"""


def explain_clip(text: str) -> Dict[str, Any]:
    """
    Deeply analyzes and annotates a saved clip with grammar explanation, synonyms, examples, and usage_meta.
    """
    if not GEMINI_API_KEY:
        raise GeminiKeyMissingError("GEMINI_API_KEY is not configured in .env.")

    clean_text = text.strip()
    if not clean_text:
        raise ValueError("Clip text cannot be empty.")

    try:
        client = _get_client()
        prompt = f"Analysiere folgenden Ausdruck:\n\"{clean_text}\""
        raw_response = _call_gemini_json(
            client=client,
            prompt=prompt,
            system_instruction=CLIP_SYSTEM_PROMPT,
            temperature=0.1,
        )
        parsed = json.loads(raw_response or "{}")
        return {
            "german_text": parsed.get("german_text", clean_text),
            "arabic_translation": parsed.get("arabic_translation", ""),
            "grammar_explanation": parsed.get("grammar_explanation", ""),
            "synonyms": parsed.get("synonyms") or [],
            "examples": parsed.get("examples") or [],
            "usage_meta": normalize_usage_meta(parsed.get("usage_meta"), clean_text),
            "preposition_meta": normalize_preposition_meta(parsed.get("preposition_meta"), clean_text),
        }
    except Exception as e:
        logger.error(f"Explain clip failed: {e}")
        raise GeminiServiceError(f"Explain clip error: {str(e)}") from e


def analyze_usage_batch(texts: List[str]) -> Dict[str, Dict[str, Any]]:
    """
    Batch-analyzes Real-Life Native Usage & Register metadata (Schema v3) for a list of German words/phrases.
    Enforces strict honesty (original_is_natural vs both_fine vs street_preferred), POS lock,
    meaning lock, estimated usage %, and full conjugated German example + Arabic translation.
    """
    clean_texts = [t.strip() for t in texts if t and t.strip()]
    if not clean_texts:
        return {}

    if not GEMINI_API_KEY:
        return {t: fallback_usage_meta(t) for t in clean_texts}

    system_prompt = """
Du bist ein hochpräziser DACH-Deutsch-Muttersprachler und Linguist für Alltagsdeutsch.
Analysiere jedes Wort/jeden Ausdruck aus der Liste im **Schema v3** — EHRLICH, OHNE Lückenfüller-Halluzinationen!

STRENGE ANTI-FÜLLER & GENAUIGKEITS-REGELN:
1. "street_mode" (EHRLICH wählen!):
   - "original_is_natural": Wenn der Ausdruck selbst bereits völlig normal, natürlich und Standard im Alltag ist OHNE überlegene Straßen-Alternative (z.B. "Abreise" bei Reisen/Hotel, "machen", "schlafen", "ab/buchen"). Dann MUSS "street_alternative": null, "street_usage_pct": null, "street_example": null sein! Erfinde NIEMALS künstliche Alternativen wie "losfahren / Abflug" für "Abreise"!
   - "both_fine": Wenn der Originalausdruck völlig okay ist UND eine andere natürliche Variante ungefähr gleich häufig ist (~40-65%).
   - "street_preferred": NUR wenn Deutsche im lockeren Alltag wirklich stark eine andere Form bevorzugen ("street_usage_pct" >= 70, z.B. 75-95%):
     * Beispiele: "die Abmeldung" -> Verb "sich abmelden" (NIEMALS "tschüss sagen"!); "ansprechend" -> "sieht gut aus / schick"; "erhalten" -> "kriegen / bekommen"; "abgeschlagen" -> "völlig kaputt / total platt"; "Anspruch haben auf + AKK" -> "mir steht ... zu / ich kriege ...".
2. BEDEUTUNGSTREUE: Die Alternative muss EXAKT die gleiche reale Situation treffen (keine losen Assoziationen!).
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
   - "street_alternative" & "street_example" NUR reines Deutsch (NIEMALS arabische Zeichen, NIEMALS den Ausgangsbegriff wiederholen!).

Felder pro Item:
- "text" (exakt gleicher Eingabetext), "frequency" ("daily"|"medium"|"rare"), "context" ("street"|"work"|"news_politics"|"literary"|"technical"), "spoken_note", "headword_pos", "street_mode", "street_alternative", "street_alt_pos", "pos_shift_note_ar", "street_usage_pct", "street_example", "street_example_ar", "street_alt_note_ar".

Antworte ausschließlich als JSON-Objekt: {"items": [ ... ]}
"""
    try:
        client = _get_client()
        prompt = f"Analysiere diese Liste:\n{json.dumps(clean_texts, ensure_ascii=False)}"
        raw_response = _call_gemini_json(
            client=client,
            prompt=prompt,
            system_instruction=system_prompt,
            temperature=0.05,
        )
        parsed = json.loads(raw_response or "{}")
        arr = parsed.get("items") if isinstance(parsed, dict) else parsed
        result: Dict[str, Dict[str, Any]] = {}
        if isinstance(arr, list):
            for idx, entry in enumerate(arr):
                if not isinstance(entry, dict):
                    continue
                key = str(entry.get("text") or "").strip()
                if not key and idx < len(clean_texts):
                    key = clean_texts[idx]
                if key:
                    result[key.lower()] = normalize_usage_meta(entry, key)

        final_map: Dict[str, Dict[str, Any]] = {}
        for t in clean_texts:
            final_map[t] = result.get(t.lower()) or fallback_usage_meta(t)
        return final_map
    except Exception as e:
        logger.warning(f"analyze_usage_batch fallback triggered: {e}")
        return {t: fallback_usage_meta(t) for t in clean_texts}
