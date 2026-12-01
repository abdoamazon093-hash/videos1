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
    return genai.Client(
        api_key=GEMINI_API_KEY,
        http_options=types.HttpOptions(timeout=30000),
    )


class GeminiKeyMissingError(Exception):
    pass


class GeminiServiceError(Exception):
    pass


def compute_word_diff(original: str, corrected: str) -> List[Dict[str, str]]:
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
    candidate_models = []
    if GEMINI_MODEL:
        candidate_models.append(GEMINI_MODEL)
    candidate_models.extend(["gemini-3.1-flash-lite", "gemini-3.5-flash-lite"])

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
# 1. 4-Layer English Sentence Corrector
# ============================================================================

CORRECTION_SYSTEM_PROMPT = """
You are "English Coach" — an expert native English linguist and teacher for B1–C2 Arabic-speaking learners (fluent in both natural US and UK English).
Analyze each input English sentence (which may include embedded Arabic words if the learner forgot an English word) across 4 strict layers:

1. **Silent ASR Cleanup:**
   - Pure Speech-to-Text artifacts (missing commas, periods, or lowercase 'i' / capitalization) should be silently fixed in "direct_correction" and "native_version" WITHOUT counting them in "errors".

2. **Logic & Arabic Interference Radar (category: "logic_l1", "arabic_trap": true):**
   - Detect literal translations from Arabic/Egyptian Arabic even when superficially grammatical!
   - Examples:
     * "open the light" ("افتح النور") -> "turn on the light"
     * "married from her" ("متزوج منها") -> "married to her"
     * "I am sitting on my laptop" ("قاعد على اللابتوب") -> "I'm working on my laptop"
     * "he drank a cigarette" ("شرب سيجارة") -> "he smoked a cigarette"
     * "explain me this" -> "explain this to me"

3. **Grammar, Tenses, Prepositions & Collocations (category: "grammar"):**
   - Fix tense mismatches, irregular verb forms (V2/V3), subject-verb agreement, articles (a/an/the), phrasal verbs, and fixed prepositions ("depend on", "look forward to + V-ing").
   - Preserve valid causal/subordinating conjunctions ("because", "although", "since").

4. **Style, Repetition & Natural Flow (category: "style"):**
   - Eliminate awkward repetition and complete cut-off clauses naturally.

### Two Outputs Required:
1. **"direct_correction"**: Minimal clean fix keeping the learner's structure intact while fixing all grammar, preposition, and Arabic interference errors.
2. **"native_version"**: Crisp, natural native English calibrated to target CEFR level ("B1"–"C2") and tone ("casual" friendly/everyday vs "formal" business/polite).

### Strict Output JSON Schema:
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
      "correction": "البديل الصحيح",
      "category": "grammar",
      "arabic_trap": false,
      "rule_tag": "اسم القاعدة المختصر (مثال: حروف الجر - ترجمة حرفية / زمن الفعل / أفعال مركبة)",
      "explanation_ar": "شرح عربي مباشر وواضح",
      "example": "Natural English example sentence.",
      "example_ar": "ترجمة عربية للمثال"
    }
  ],
  "radar_rules": [
    {
      "segment": "part of sentence",
      "level": "B2",
      "rule_name": "Rule Name",
      "explanation": "شرح عربي",
      "example_de": "English Example",
      "example_ar": "ترجمة"
    }
  ],
  "contextual_examples": ["...", "..."]
}
"""


def correct_sentence(text: str, level: str = "B2", tone: str = "casual") -> Dict[str, Any]:
    if not GEMINI_API_KEY:
        raise GeminiKeyMissingError("GEMINI_API_KEY is not configured in .env.")

    clean_text = text.strip()
    if not clean_text:
        raise ValueError("Text cannot be empty.")

    target_level = level.upper()
    if target_level not in {"B1", "B2", "C1", "C2"}:
        target_level = "B2"

    t_low = (tone or "casual").lower()
    target_tone = "formal" if t_low in ("formal", "sie") else "casual"
    tone_desc = "Formal / Business Professional English" if target_tone == "formal" else "Casual / Friendly Everyday Spoken English"

    try:
        client = _get_client()
        user_prompt = f"Target CEFR Level: {target_level}\nTone/Register: {tone_desc}\nLearner Sentence:\n\"{clean_text}\""

        raw_response = _call_gemini_json(
            client=client,
            prompt=user_prompt,
            system_instruction=CORRECTION_SYSTEM_PROMPT,
            temperature=0.1,
        )

        parsed = json.loads(raw_response or "{}")
        direct_correction = (parsed.get("direct_correction") or parsed.get("corrected_text") or clean_text).strip()
        native_version = (parsed.get("native_version") or direct_correction).strip()
        direct_arabic_meaning = (parsed.get("direct_arabic_meaning") or parsed.get("arabic_meaning") or "").strip()
        native_arabic_meaning = (parsed.get("native_arabic_meaning") or direct_arabic_meaning).strip()
        diff_data = compute_word_diff(clean_text, direct_correction)

        errors_raw = parsed.get("errors") or parsed.get("replacements") or []
        radar_rules = parsed.get("radar_rules") or []
        contextual_examples = parsed.get("contextual_examples") or []
        arabic_translations = parsed.get("arabic_translations") or []
        summary_ar = (parsed.get("summary_ar") or "").strip()
        is_correct = bool(parsed.get("is_correct", len(errors_raw) == 0))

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
                "wrong": orig,
                "right": corr,
                "right_ar": right_ar,
                "category": cat,
                "arabic_trap": is_trap,
                "rule_tag": r_tag,
                "explanation_ar": expl,
                "why": expl,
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
            "corrected_text": direct_correction,
            "direct_arabic_meaning": direct_arabic_meaning,
            "native_arabic_meaning": native_arabic_meaning,
            "arabic_meaning": direct_arabic_meaning,
            "level": target_level,
            "tone": target_tone,
            "is_correct": is_correct,
            "summary_ar": summary_ar,
            "explanation": summary_ar,
            "errors": errors,
            "replacements": replacements,
            "radar_rules": radar_rules,
            "diff_data": diff_data,
            "arabic_translations": arabic_translations,
            "contextual_examples": contextual_examples,
        }

    except json.JSONDecodeError as jde:
        raise GeminiServiceError(f"Invalid JSON returned by Gemini: {str(jde)}") from jde
    except Exception as e:
        raise GeminiServiceError(f"Gemini API error: {str(e)}") from e


# ============================================================================
# 2. AI Assistant Q&A
# ============================================================================

ASSISTANT_SYSTEM_PROMPT = """
You are a concise Native English tutor for Arabic learners (B1–C2).
Answer the question clearly in 2-3 short Arabic bullet points. Highlight the key English rule/expression in "german_highlight" (JSON compat key) and give 1-2 example sentences in "examples".

Return ONLY JSON:
{
  "answer_ar": "نص الجواب باختصار شديد في نقاط واضحة بالعربية",
  "german_highlight": "التركيب أو القاعدة الإنجليزية الهامة",
  "examples": ["Example sentence 1...", "Example sentence 2..."]
}
"""


def ask_assistant(question: str, current_sentence: Optional[str] = None) -> Dict[str, Any]:
    if not GEMINI_API_KEY:
        raise GeminiKeyMissingError("GEMINI_API_KEY is not configured in .env.")

    clean_q = question.strip()
    if not clean_q:
        raise ValueError("Question cannot be empty.")

    context_prompt = f"Learner question: {clean_q}"
    if current_sentence and current_sentence.strip():
        context_prompt += f"\nSentence in context: \"{current_sentence.strip()}\""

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
        raise GeminiServiceError(f"AI Assistant error: {str(e)}") from e


# ============================================================================
# 3. English Usage Analyzer (Schema v6) & Word / Clip Lookup
# ============================================================================

USAGE_SCHEMA_VERSION = 6
VALID_FREQUENCIES = {"daily", "medium", "rare"}
VALID_CONTEXTS = {"street", "work", "news_politics", "literary", "technical"}
VALID_POS = {"noun", "verb", "adjective", "adverb", "phrasal", "idiom", "phrase"}
VALID_STREET_MODES = {"original_is_natural", "both_fine", "street_preferred"}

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
    for run in re.findall(r"[A-Za-z]+(?:\s+[A-Za-z']+){3,}", s):
        if len(run.strip().split()) >= 4:
            return True
    return False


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


def sanitize_street_alternative(raw_alt: Any, headword: str = "", headword_pos: Optional[str] = None, alt_pos: Optional[str] = None) -> Optional[str]:
    if not raw_alt:
        return None
    s = str(raw_alt).strip()
    if s.lower() in ("null", "none", "-", "n/a", ""):
        return None
    if has_foreign_script(s) or has_arabic_chars(s) or "..." in s or "…" in s:
        return None
    s = re.sub(r"\s+", " ", s.replace(" / ", ", ").replace("/", ", ")).strip()
    if len(s) < 2 or len(s) > 48 or len(s.split()) > 6:
        return None
    c_head = re.sub(r"^(to|a|an|the)\s+", "", (headword or "").lower()).strip()
    c_alt = re.sub(r"^(to|a|an|the)\s+", "", s.lower()).strip()
    if c_head and c_alt == c_head:
        return None
    return s


def _validate_wvs(wvs: Any) -> Optional[Dict[str, str]]:
    if not isinstance(wvs, dict):
        return None
    w_ar = _clean_text_field(wvs.get("work_use_ar"), require_arabic=True)
    s_ar = _clean_text_field(wvs.get("street_use_ar"), require_arabic=True)
    if not w_ar or not s_ar:
        return None
    w_ar = _localize_arabic_terms(w_ar)
    s_ar = _localize_arabic_terms(s_ar)
    if len(w_ar) < 8 or len(s_ar) < 8:
        return None
    if _has_embedded_english_sentence(w_ar) or _has_embedded_english_sentence(s_ar):
        return None
    return {
        "work_label": WORK_LABEL_DEFAULT,
        "work_use_ar": w_ar,
        "street_label": STREET_LABEL_DEFAULT,
        "street_use_ar": s_ar,
    }


def _strip_alt_payload() -> Dict[str, Any]:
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


def normalize_usage_meta(raw: Any, text: str = "") -> Optional[Dict[str, Any]]:
    if not isinstance(raw, dict):
        return None

    freq = str(raw.get("frequency", "medium")).strip().lower()
    if freq not in VALID_FREQUENCIES:
        freq = "medium"
    ctx = str(raw.get("context", "work")).strip().lower()
    if ctx not in VALID_CONTEXTS:
        ctx = "work"

    note = _clean_text_field(raw.get("spoken_note"), require_arabic=True)
    if not note or note.strip() in _BANNED_GENERIC_NOTES or len(note) < 8:
        return None
    note = _localize_arabic_terms(note)

    q_en = _clean_text_field(raw.get("quick_example"), require_arabic=False)
    q_ar = _clean_text_field(raw.get("quick_example_ar"), require_arabic=True)
    if not q_en or not q_ar or has_arabic_chars(q_en) or len(q_en.split()) < 3:
        return None

    hpos = str(raw.get("headword_pos") or "").strip().lower()
    if hpos not in VALID_POS:
        hpos = None

    alt = sanitize_street_alternative(raw.get("street_alternative"), text, hpos)
    mode = str(raw.get("street_mode") or "").strip().lower()
    if mode not in VALID_STREET_MODES:
        mode = "street_preferred" if alt else "original_is_natural"

    apos = str(raw.get("street_alt_pos") or "").strip().lower()
    if apos not in VALID_POS:
        apos = None

    meaning_ar = _clean_text_field(raw.get("street_alt_meaning_ar"), require_arabic=True)
    if meaning_ar:
        meaning_ar = _localize_arabic_terms(meaning_ar)
    grammar_ar = _clean_text_field(raw.get("street_alt_grammar"), require_arabic=True)
    if grammar_ar:
        grammar_ar = _localize_arabic_terms(grammar_ar)

    alt_prep = _clean_text_field(raw.get("street_alt_preposition"), require_arabic=False)
    if alt_prep and alt_prep.lower() in _BANNED_PREPOSITIONS:
        alt_prep = None

    try:
        pct = max(5, min(95, int(round(float(raw.get("street_usage_pct")))))) if raw.get("street_usage_pct") is not None else None
    except Exception:
        pct = None

    wvs = _validate_wvs(raw.get("work_vs_street"))
    warn_ar = _strip_warning_prefix(raw.get("meaning_scope_warning_ar"))
    ex_en = _clean_text_field(raw.get("street_example"), require_arabic=False)
    ex_ar = _clean_text_field(raw.get("street_example_ar"), require_arabic=True)

    shift_note = f"{POS_AR[hpos]} ← {POS_AR[apos]}" if (hpos and apos and hpos != apos) else None

    base = {
        "usage_schema_version": USAGE_SCHEMA_VERSION,
        "frequency": freq,
        "context": ctx,
        "spoken_note": note,
        "quick_example": q_en,
        "quick_example_ar": q_ar,
        "headword_pos": hpos,
    }

    if mode == "original_is_natural" or not alt or not wvs or not ex_en or not ex_ar or has_arabic_chars(ex_en) or len(ex_en.split()) < 3:
        base.update(_strip_alt_payload())
        return base

    if mode == "street_preferred" and pct is not None and pct < 70:
        mode = "both_fine"

    base.update({
        "street_mode": mode,
        "street_alternative": alt,
        "street_alt_pos": apos,
        "street_alt_meaning_ar": meaning_ar,
        "street_alt_grammar": grammar_ar or "مباشر بدون حرف جر",
        "street_alt_preposition": alt_prep,
        "street_usage_pct": pct if pct is not None else (80 if mode == "street_preferred" else 55),
        "work_vs_street": wvs,
        "meaning_scope_warning_ar": warn_ar,
        "pos_shift_note_ar": shift_note,
        "street_example": ex_en,
        "street_example_ar": ex_ar,
    })
    return base


def is_usage_meta_valid_v6(meta: Any, word: str = "") -> bool:
    if not isinstance(meta, dict) or meta.get("usage_schema_version") != USAGE_SCHEMA_VERSION:
        return False
    note = str(meta.get("spoken_note") or "").strip()
    if not note or note in _BANNED_GENERIC_NOTES or has_foreign_script(note) or len(note) < 8:
        return False
    q_en = str(meta.get("quick_example") or "").strip()
    q_ar = str(meta.get("quick_example_ar") or "").strip()
    if not q_en or not q_ar or has_arabic_chars(q_en) or len(q_en.split()) < 3:
        return False
    mode = meta.get("street_mode")
    if mode not in VALID_STREET_MODES:
        return False
    if mode != "original_is_natural":
        if not sanitize_street_alternative(meta.get("street_alternative"), word):
            return False
        if not _validate_wvs(meta.get("work_vs_street")):
            return False
        if not meta.get("street_example") or not meta.get("street_example_ar"):
            return False
    return True


def is_usage_meta_valid_v5(meta: Any, word: str = "") -> bool:
    return is_usage_meta_valid_v6(meta, word)


WORD_SYSTEM_PROMPT = """
You are an expert English-Arabic dictionary & usage coach (Schema v6).
Explain the requested English word/expression accurately:
- "word": requested word
- "german_word": clean English display form (compat JSON key, e.g. "postpone", "put off", "undertake")
- "arabic_meaning": exact concise Arabic meaning (1-4 words)
- "examples": 2 natural English example sentences in {"de": "English sentence", "ar": "الترجمة العربية"} format
- "usage_meta": Compact Schema v6 Work-vs-Street metadata:
  - "frequency": "daily" | "medium" | "rare"
  - "context": "street" | "work" | "news_politics" | "literary" | "technical"
  - "spoken_note": max 6-8 Arabic words explaining this specific word
  - "quick_example": 1 short English sentence (6-12 words) using the word itself + "quick_example_ar"
  - "headword_pos": "noun" | "verb" | "adjective" | "adverb" | "phrasal" | "idiom" | "phrase"
  - "street_mode": "original_is_natural" | "both_fine" | "street_preferred"
  - "street_alternative": casual everyday equivalent (e.g. "put off", "start", "ask") or null
  - "street_alt_pos", "street_alt_meaning_ar", "street_alt_grammar" (Arabic grammar rule, NO raw English POS words), "street_alt_preposition", "street_usage_pct" (35-95), "work_vs_street": {"work_use_ar": "max 8-10 Arabic words", "street_use_ar": "max 8-10 Arabic words without embedded English sentences"}, "meaning_scope_warning_ar" (without leading "تنبيه:"), "street_example", "street_example_ar"
- "preposition_meta": English fixed preposition/collocation info (ONLY if genuine fixed preposition, else {"has_preposition": false, "items": [], "pattern_tip_ar": null}).

Return ONLY JSON.
"""


def explain_word(word: str) -> Dict[str, Any]:
    if not GEMINI_API_KEY:
        raise GeminiKeyMissingError("GEMINI_API_KEY is not configured in .env.")
    clean_word = word.strip()
    if not clean_word:
        raise ValueError("Word cannot be empty.")

    try:
        client = _get_client()
        raw_response = _call_gemini_json(
            client=client,
            prompt=f"Explain this English word/expression: \"{clean_word}\"",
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
        raise GeminiServiceError(f"Explain word error: {str(e)}") from e


CLIP_SYSTEM_PROMPT = """
You are an expert English linguist & Arabic tutor. Analyze the saved English word/phrase/sentence for the learner's Smart Clipboard:
- "german_text": clean English text (JSON compat key)
- "arabic_translation": accurate Arabic translation
- "grammar_explanation": brief 2-line Arabic grammar/collocation explanation
- "synonyms": 2-3 useful English synonyms
- "examples": 2 natural English sentences in {"de": "...", "ar": "..."}
- "usage_meta": Schema v6 Work-vs-Street comparison (with mandatory quick_example + quick_example_ar)
- "preposition_meta": Schema v3 fixed preposition info if applicable.
Return ONLY valid JSON.
"""


def explain_clip(text: str) -> Dict[str, Any]:
    if not GEMINI_API_KEY:
        raise GeminiKeyMissingError("GEMINI_API_KEY is not configured in .env.")
    clean_text = text.strip()
    if not clean_text:
        raise ValueError("Clip text cannot be empty.")

    try:
        client = _get_client()
        raw_response = _call_gemini_json(
            client=client,
            prompt=f"Analyze this English clip:\n\"{clean_text}\"",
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
        raise GeminiServiceError(f"Explain clip error: {str(e)}") from e


def analyze_usage_batch(texts: List[str]) -> Dict[str, Dict[str, Any]]:
    clean_texts = [t.strip() for t in texts if t and t.strip()]
    if not clean_texts or not GEMINI_API_KEY:
        return {}

    system_prompt = """You are a native US/UK English linguist for Arabic learners (Schema v6).
Analyze each item in the list — COMPACT, ACCURATE, ZERO FLUFF.
1. "quick_example" + "quick_example_ar" (REQUIRED): short natural conjugated English sentence using the item itself + Arabic translation.
2. Compare Work/Formal vs Street/Casual English where natural (e.g. postpone -> put off, commence -> start, feasible -> doable), otherwise "original_is_natural".
3. "spoken_note": max 6-8 Arabic words.
4. "work_vs_street": {"work_use_ar": "max 8-10 Arabic words", "street_use_ar": "max 8-10 Arabic words WITHOUT embedded English sentences"}.
5. "meaning_scope_warning_ar": max 10 words WITHOUT leading "تنبيه:", or null.
6. NEVER leak raw English POS words ("noun", "verb", "adjective", etc.) into Arabic fields.
Fields per item: "text", "frequency", "context", "spoken_note", "quick_example", "quick_example_ar", "headword_pos", "street_mode", "street_alternative", "street_alt_pos", "street_alt_meaning_ar", "street_alt_grammar", "street_alt_preposition", "street_usage_pct", "work_vs_street", "meaning_scope_warning_ar", "street_example", "street_example_ar".
Return ONLY JSON: {"items": [...]}"""

    try:
        client = _get_client()
        raw_response = _call_gemini_json(
            client=client,
            prompt=f"Analyze these English items:\n{json.dumps(clean_texts, ensure_ascii=False)}",
            system_instruction=system_prompt,
            temperature=0.05,
        )
        parsed = json.loads(raw_response or "{}")
        arr = parsed.get("items") if isinstance(parsed, dict) else parsed
        result: Dict[str, Dict[str, Any]] = {}
        orig_by_lower = {t.lower(): t for t in clean_texts}
        if isinstance(arr, list):
            for idx, entry in enumerate(arr):
                if not isinstance(entry, dict):
                    continue
                key = str(entry.get("text") or "").strip() or (clean_texts[idx] if idx < len(clean_texts) else "")
                if key:
                    orig_text = orig_by_lower.get(key.lower(), key)
                    normed = normalize_usage_meta(entry, orig_text)
                    if normed and is_usage_meta_valid_v6(normed, orig_text):
                        result[key.lower()] = normed
        return {t: result[t.lower()] for t in clean_texts if t.lower() in result}
    except Exception as e:
        logger.warning(f"English analyze_usage_batch failed without saving dummy fallback: {e}")
        return {}
