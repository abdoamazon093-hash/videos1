import difflib
import json
import logging
import re
import time
from typing import Any, Dict, Iterator, List, Optional
import httpx
from google import genai
from google.genai import types
from google.genai.errors import APIError
from app.config import (
    FAST_LLM_API_KEY,
    FAST_LLM_BASE_URL,
    FAST_LLM_MODEL,
    GEMINI_API_KEY,
    GEMINI_MODEL,
)
from app.gemini_keys import (
    GeminiRateLimitError,
    _LOCK as _KEY_LOCK,
    _MODEL_COOLDOWN_UNTIL,
    generate_with_key_rotation,
    get_available_key_model_pairs,
    get_last_used_model,
    is_model_unavailable_error,
    is_rate_limit_error,
    live_request_guard,
    mark_model_unavailable,
    mark_rate_limited,
    parse_configured_keys,
    set_last_used_model,
)
from app.preposition_service import normalize_preposition_meta

logger = logging.getLogger(__name__)


def _get_client(api_key: Optional[str] = None, timeout_ms: int = 15000) -> genai.Client:
    """Creates a configured Gemini API client with bounded network timeout."""
    chosen = (api_key or GEMINI_API_KEY or "").strip()
    return genai.Client(
        api_key=chosen,
        http_options=types.HttpOptions(timeout=timeout_ms),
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


DEFAULT_CANDIDATE_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.6-flash",
]


def _call_gemini_json(
    client: Optional[genai.Client],
    prompt: str,
    system_instruction: Optional[str] = None,
    temperature: float = 0.1,
    timeout_ms: int = 10000,
    max_output_tokens: Optional[int] = None,
    raise_on_rate_limit: bool = True,
) -> str:
    """
    Executes a Gemini API call with fast key+model rotation across live-verified
    Flash-Lite and standard Flash models (with thinking_budget=0 for non-Lite Flash),
    cooldown tracking on 429 & 503/504, and bounded per-attempt timeouts.
    """
    candidate_models = list(DEFAULT_CANDIDATE_MODELS)
    if GEMINI_MODEL and GEMINI_MODEL not in candidate_models:
        candidate_models.insert(0, GEMINI_MODEL)
    elif GEMINI_MODEL in candidate_models:
        candidate_models.remove(GEMINI_MODEL)
        candidate_models.insert(0, GEMINI_MODEL)

    seen = set()
    unique_models = [m for m in candidate_models if m and not (m in seen or seen.add(m))]

    def _build_config(model_name: str) -> types.GenerateContentConfig:
        cfg_kwargs: Dict[str, Any] = {
            "system_instruction": system_instruction,
            "response_mime_type": "application/json",
            "temperature": temperature,
        }
        if max_output_tokens is not None:
            cfg_kwargs["max_output_tokens"] = int(max_output_tokens)
        # Standard non-Lite Flash models spend thinking tokens unless explicitly zeroed
        if "-lite" not in (model_name or "").lower():
            cfg_kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        return types.GenerateContentConfig(**cfg_kwargs)

    config = _build_config(unique_models[0])

    keys = parse_configured_keys(GEMINI_API_KEY)
    if keys:
        set_last_used_model("")
        text, err = generate_with_key_rotation(
            GEMINI_API_KEY,
            unique_models,
            lambda k: _get_client(api_key=k, timeout_ms=timeout_ms),
            contents=prompt,
            config=config,
            config_builder=_build_config,
            logger_obj=logger,
            raise_on_rate_limit=raise_on_rate_limit,
        )
        if text:
            return text
        if isinstance(err, GeminiRateLimitError):
            raise err
        raise GeminiServiceError(f"All candidate Gemini models failed. Last error: {err}")

    last_error = None
    if client is not None:
        for model_name in unique_models:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=_build_config(model_name),
                )
                if response and response.text:
                    return response.text
            except Exception as err:
                last_error = err
                if is_rate_limit_error(err) and raise_on_rate_limit:
                    continue
                logger.warning(f"Gemini model '{model_name}' failed: {err}. Trying fallback...")
                continue

    if last_error and is_rate_limit_error(last_error) and raise_on_rate_limit:
        raise GeminiRateLimitError()
    raise GeminiServiceError(f"All candidate Gemini models failed. Last error: {last_error}")


# ============================================================================
# 1. 2-Stage Fast German Sentence Corrector (Stage 1 Core + Stage 2 Async Details)
# ============================================================================

CORRECTION_SYSTEM_PROMPT = """Du bist "German Coach" (B1-C2) für arabischsprachige Lernende. Prüfe 4 Ebenen strikt und antworte extrem kompakt:
1. Stille ASR-Bereinigung: Reine STT-Artefakte wie fehlende Satzzeichen/Kommas oder zufällige Groß-/Kleinschreibung mitten im Satz (z.B. "Sitze" statt "sitze") still in direct_correction/native_version beheben, NIEMALS in "errors" aufnehmen.
2. Logik & Arabisch-Interferenz (ZWINGEND type:"logic_l1", arabic_trap:true — NIEMALS "grammar"): Wörtliche arabische Übersetzungen/Unlogisches entlarven (z.B. "auf meinem Laptop" -> "am Laptop", "hallo und Bruder" -> "Hey"). "wrong" präzise isolieren.
3. Grammatik & Konjunktionsschutz (type:"grammar", arabic_trap:false): Kasus, Präpositionen, Endungen ("etwas anders" -> "etwas anderes"), "wenn"/"wann" (z.B. "sag mal wenn" -> "sag mal, wann du Zeit hast" — immer type:"grammar") prüfen. Konnektoren wie "weil", "obwohl", "dass" NIEMALS löschen; korrekte Verbendstellung im Nebensatz schützen.
4. Stil/Wiederholung (type:"style"): Doppelte Phrasen (z.B. zweifaches "ein nettes Gespräch") in "native_version" glätten; abgebrochene Teilsätze ("sag mal wenn") natürlich vervollständigen.

Versionen: "direct_correction" bleibt eng am Original (Konnektoren erhalten); "native_version" ist authentisches Deutsch passend zu Zielniveau & Tonalität (du/Sie). Jede echte Änderung muss in "errors" stehen.
Antworte NUR als valides kompaktes JSON:
{
  "is_correct": false,
  "direct_correction": "...",
  "native_version": "...",
  "direct_arabic_meaning": "ترجمة عربية موجزة",
  "native_arabic_meaning": "ترجمة عربية للنسخة الطبيعية",
  "summary_ar": "سطر عربي واحد قصير",
  "errors": [
    {"wrong": "الجزء الخطأ", "correct": "الصواب المباشر", "type": "grammar", "arabic_trap": false, "rule_tag": "اسم القاعدة المختصر", "reason_ar": "شرح عربي في سطر واحد"}
  ]
}"""

CORRECTION_DETAILS_SYSTEM_PROMPT = """Du bist "German Coach" (B1-C2) für arabischsprachige Deutschlerner.
Analysiere den korrigierten Satz kurz für das Grammatik-Radar und gib genau 1-3 relevante Regeln sowie 2 kurze Alltagsbeispiele zurück.
Antworte NUR als valides kompaktes JSON:
{
  "radar_rules": [
    {"segment": "Teil", "level": "B2", "rule_name": "Regelname", "explanation": "شرح عربي موجز", "example_de": "Kurzes Beispiel", "example_ar": "ترجمة عربية"}
  ],
  "contextual_examples": ["Beispiel 1 auf Deutsch", "Beispiel 2 auf Deutsch"]
}"""


def correct_sentence(text: str, level: str = "B2", tone: str = "du") -> Dict[str, Any]:
    """
    Stage 1 Fast Core Correction: returns corrected German, native version, meanings,
    compact summary, and classified errors quickly (<= 450 output tokens) without
    blocking on radar_rules or contextual_examples.
    """
    if not parse_configured_keys(GEMINI_API_KEY):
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
    tone_desc = "Sie (formell)" if target_tone == "Sie" else "du (freundschaftlich)"

    try:
        with live_request_guard():
            user_prompt = f'Zielniveau: {target_level}\nTonalität: {tone_desc}\nSatz:\n"{clean_text}"'
            dynamic_cap = max(700, min(1200, 500 + len(clean_text) * 2))

            raw_response = _call_gemini_json(
                client=None,
                prompt=user_prompt,
                system_instruction=CORRECTION_SYSTEM_PROMPT,
                temperature=0.1,
                timeout_ms=10000,
                max_output_tokens=dynamic_cap,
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

        # Normalized errors array preserving compact Stage 1 fields and legacy aliases
        errors = []
        replacements = []

        for item in errors_raw:
            orig = (item.get("wrong") or item.get("original") or "").strip()
            corr = (item.get("correct") or item.get("correction") or item.get("right") or "").strip()
            # Enforce Silent ASR Cleanup deterministically: skip pure casing/punctuation diffs
            orig_norm = re.sub(r"[.,!?;:\s]+", " ", orig).strip().lower()
            corr_norm = re.sub(r"[.,!?;:\s]+", " ", corr).strip().lower()
            if orig_norm and orig_norm == corr_norm:
                continue
            cat = item.get("type") or item.get("category") or "grammar"
            if cat not in {"grammar", "logic_l1", "style"}:
                cat = "grammar"

            is_trap = bool(item.get("arabic_trap", False) or cat == "logic_l1")
            r_tag = (item.get("rule_tag") or "").strip()
            expl = (item.get("reason_ar") or item.get("explanation_ar") or item.get("why") or "").strip()
            ex = (item.get("example") or "").strip()
            ex_ar = (item.get("example_ar") or "").strip()
            right_ar = (item.get("right_ar") or "").strip()

            err_obj = {
                "wrong": orig,
                "correct": corr,
                "type": cat,
                "reason_ar": expl,
                "original": orig,
                "correction": corr,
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

        used_model = get_last_used_model() or GEMINI_MODEL or DEFAULT_CANDIDATE_MODELS[0]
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
            "details_pending": not is_correct,
            "details_loaded": bool(is_correct),
            "model": used_model,
            "_model": used_model,
        }

    except json.JSONDecodeError as jde:
        logger.error(f"Failed to parse Gemini JSON response: {jde}")
        raise GeminiServiceError(f"Invalid JSON returned by Gemini: {str(jde)}") from jde
    except Exception as e:
        logger.error(f"Gemini API request failed: {e}")
        raise GeminiServiceError(f"Gemini API error: {str(e)}") from e


def generate_correction_details(
    original_text: str,
    direct_correction: str = "",
    level: str = "B2",
    tone: str = "du",
) -> Dict[str, Any]:
    """
    Stage 2 Non-Blocking Details: fetches radar_rules & contextual_examples asynchronously
    after Stage 1 has already rendered to the user.
    """
    if not parse_configured_keys(GEMINI_API_KEY):
        raise GeminiKeyMissingError(
            "GEMINI_API_KEY is not configured in .env."
        )

    clean_orig = (original_text or "").strip()
    clean_corr = (direct_correction or clean_orig).strip()
    if not clean_orig:
        return {"radar_rules": [], "contextual_examples": []}

    target_level = (level or "B2").upper()
    if target_level not in {"B1", "B2", "C1", "C2"}:
        target_level = "B2"
    target_tone = "Sie" if tone and tone.lower() == "sie" else "du"

    user_prompt = (
        f'Niveau: {target_level}, Tonalität: {target_tone}\n'
        f'Original: "{clean_orig}"\n'
        f'Korrigiert: "{clean_corr}"'
    )
    raw = _call_gemini_json(
        client=None,
        prompt=user_prompt,
        system_instruction=CORRECTION_DETAILS_SYSTEM_PROMPT,
        temperature=0.1,
        timeout_ms=10000,
        max_output_tokens=500,
        raise_on_rate_limit=False,
    )
    parsed = json.loads(raw or "{}")
    radar_rules = parsed.get("radar_rules") or []
    contextual_examples = parsed.get("contextual_examples") or []
    return {
        "radar_rules": radar_rules if isinstance(radar_rules, list) else [],
        "contextual_examples": contextual_examples if isinstance(contextual_examples, list) else [],
    }


# ============================================================================
# 1B. Ultra-Fast Streaming Correction ("⚡ تصحيح سريع")
# ============================================================================

FAST_CORRECTION_SYSTEM_PROMPT = """Du bist "German Coach" (B1-C2) für arabischsprachige Lernende.
Korrigiere den Satz/die Frage ultra-knapp als reinen Text in GENAU diesen 3 Blöcken (kein JSON, kein Markdown):
CORRECT: <bester natürlicher deutscher Satz passend zu Niveau & Tonalität (du/Sie); bei einer Wort-/Bedeutungsfrage direkt die klare deutsche Antwort>
AR: <knappe arabische Übersetzung>
WORDS: <2-5 wichtige Wörter/Verben aus Eingabe oder Korrektur als: Wort = المعنى بالعربي | ...>"""


def parse_fast_stream_text(raw_text: str) -> Dict[str, Any]:
    """Parses progressive or completed CORRECT: / AR: / WORDS: plain-text output."""
    text = re.sub(r"<think>[\s\S]*?</think>", "", str(raw_text or ""), flags=re.IGNORECASE).replace("\r\n", "\n")
    correct_val = ""
    ar_val = ""
    words_raw = ""
    active_key = None

    for line in text.split("\n"):
        stripped = line.strip()
        upper = stripped.upper()
        if upper.startswith("CORRECT:"):
            active_key = "correct"
            correct_val = stripped[len("CORRECT:"):].strip()
        elif upper.startswith("AR:"):
            active_key = "ar"
            ar_val = stripped[len("AR:"):].strip()
        elif upper.startswith("WORDS:"):
            active_key = "words"
            words_raw = stripped[len("WORDS:"):].strip()
        elif stripped and active_key == "correct":
            correct_val = (correct_val + " " + stripped).strip()
        elif stripped and active_key == "ar":
            ar_val = (ar_val + " " + stripped).strip()
        elif stripped and active_key == "words":
            words_raw = (words_raw + " " + stripped).strip()

    words_list: List[Dict[str, str]] = []
    if words_raw:
        for seg in re.split(r"\s*[|؛;]\s*|\s*,\s*(?=[^=]+=)", words_raw):
            seg = seg.strip(" -•*")
            if "=" in seg:
                w_part, m_part = seg.split("=", 1)
                w_clean = w_part.strip()
                m_clean = m_part.strip()
                if w_clean and m_clean:
                    words_list.append({"word": w_clean, "ar": m_clean})

    return {
        "correct": correct_val,
        "ar": ar_val,
        "words": words_list,
    }


def _iter_openai_compat_fast_stream(user_prompt: str) -> Iterator[Dict[str, Any]]:
    """Ultra-fast OpenAI-compatible SSE stream (Groq qwen/qwen3.8-27b) when FAST_LLM_API_KEY/GROQ_API_KEY is set."""
    if not FAST_LLM_API_KEY:
        return
    url = f"{FAST_LLM_BASE_URL.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {FAST_LLM_API_KEY}",
        "Content-Type": "application/json",
    }
    payload: Dict[str, Any] = {
        "model": FAST_LLM_MODEL,
        "messages": [
            {"role": "system", "content": FAST_CORRECTION_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.1,
        "max_tokens": 240,
        "stream": True,
    }
    if "gpt-oss" in (FAST_LLM_MODEL or "").lower():
        payload["reasoning_effort"] = "low"
    with httpx.Client(timeout=httpx.Timeout(6.0, connect=2.5)) as client:
        with client.stream("POST", url, headers=headers, json=payload) as resp:
            if resp.status_code != 200:
                raise RuntimeError(f"FAST_LLM upstream HTTP {resp.status_code}")
            for line in resp.iter_lines():
                if not line:
                    continue
                s = line.strip()
                if not s.startswith("data:"):
                    continue
                data_str = s[5:].strip()
                if data_str == "[DONE]":
                    break
                obj = json.loads(data_str)
                choices = obj.get("choices") or []
                if choices:
                    delta = (choices[0].get("delta") or {}).get("content") or ""
                    if delta:
                        yield {"delta": delta, "model": FAST_LLM_MODEL, "provider": "fast_llm"}


def iter_fast_correction_chunks(
    text: str,
    level: str = "B2",
    tone: str = "du",
) -> Iterator[Dict[str, Any]]:
    """
    Streams ultra-compact plain-text correction chunks (CORRECT / AR / WORDS).
    Uses optional FAST_LLM_API_KEY provider first (falling back seamlessly to Gemini),
    or streams directly from the fastest healthy non-thinking Gemini Flash/Lite model.
    """
    clean_text = (text or "").strip()
    if not clean_text:
        raise ValueError("Text cannot be empty.")

    target_level = (level or "B2").upper()
    if target_level not in {"B1", "B2", "C1", "C2"}:
        target_level = "B2"
    target_tone = "Sie" if tone and tone.lower() == "sie" else "du"
    user_prompt = f'Niveau: {target_level}, Tonalität: {target_tone}\nText: "{clean_text}"'

    # 1. Optional Turbo OpenAI-compatible provider (if key configured)
    if FAST_LLM_API_KEY:
        emitted_fast = 0
        try:
            for item in _iter_openai_compat_fast_stream(user_prompt):
                emitted_fast += 1
                yield item
            if emitted_fast > 0:
                return
        except Exception as fast_err:
            logger.warning(f"FAST_LLM fast-stream failed; falling back to Gemini: {fast_err}")

    # 2. Gemini non-thinking streaming across verified fallback chain
    keys = parse_configured_keys(GEMINI_API_KEY)
    if not keys:
        raise GeminiKeyMissingError(
            "GEMINI_API_KEY is not configured in .env. Please set a valid Gemini API key."
        )

    candidate_models = list(DEFAULT_CANDIDATE_MODELS)
    if GEMINI_MODEL and GEMINI_MODEL not in candidate_models:
        candidate_models.insert(0, GEMINI_MODEL)
    elif GEMINI_MODEL in candidate_models:
        candidate_models.remove(GEMINI_MODEL)
        candidate_models.insert(0, GEMINI_MODEL)
    seen = set()
    unique_models = [m for m in candidate_models if m and not (m in seen or seen.add(m))]

    pairs = get_available_key_model_pairs(keys, unique_models)
    allow_cooled = False
    if not pairs:
        now = time.monotonic()
        with _KEY_LOCK:
            earliest_model = min(unique_models, key=lambda m: _MODEL_COOLDOWN_UNTIL.get(m, 0.0))
            _MODEL_COOLDOWN_UNTIL.pop(earliest_model, None)
        pairs = [(keys[0], earliest_model)]
        allow_cooled = True

    def _build_fast_cfg(model_name: str, strip_thinking: bool = False) -> types.GenerateContentConfig:
        kw: Dict[str, Any] = {
            "system_instruction": FAST_CORRECTION_SYSTEM_PROMPT,
            "temperature": 0.1,
            "max_output_tokens": 240,
        }
        if not strip_thinking and "-lite" not in (model_name or "").lower():
            kw["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        return types.GenerateContentConfig(**kw)

    last_err: Optional[Exception] = None
    saw_rate_limit = False

    with live_request_guard():
        for api_key, model_name in pairs:
            now = time.monotonic()
            with _KEY_LOCK:
                if not allow_cooled and now < _MODEL_COOLDOWN_UNTIL.get(model_name, 0.0):
                    continue
            emitted = 0
            try:
                client = _get_client(api_key=api_key, timeout_ms=10000)
                try:
                    stream = client.models.generate_content_stream(
                        model=model_name,
                        contents=user_prompt,
                        config=_build_fast_cfg(model_name),
                    )
                    for ch in stream:
                        delta = getattr(ch, "text", None) or ""
                        if delta:
                            emitted += 1
                            yield {"delta": delta, "model": model_name, "provider": "gemini"}
                except Exception as inner_err:
                    err_up = str(inner_err or "").upper()
                    if emitted == 0 and ("400" in err_up or "INVALID_ARGUMENT" in err_up) and "THINKING" in err_up:
                        stream = client.models.generate_content_stream(
                            model=model_name,
                            contents=user_prompt,
                            config=_build_fast_cfg(model_name, strip_thinking=True),
                        )
                        for ch in stream:
                            delta = getattr(ch, "text", None) or ""
                            if delta:
                                emitted += 1
                                yield {"delta": delta, "model": model_name, "provider": "gemini"}
                    else:
                        raise
                if emitted > 0:
                    return
            except Exception as err:
                last_err = err
                if emitted > 0:
                    return
                if is_rate_limit_error(err):
                    saw_rate_limit = True
                    mark_rate_limited(api_key, model_name, err)
                elif is_model_unavailable_error(err):
                    mark_model_unavailable(model_name)
                    logger.warning(f"Fast-stream model {model_name} unavailable ({type(err).__name__}); cooling 50s.")
                else:
                    logger.warning(f"Fast-stream failed on {model_name}: {err}")
                continue

    if saw_rate_limit:
        raise GeminiRateLimitError()
    raise GeminiServiceError(f"All fast-stream models failed. Last error: {last_err}")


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
    if not parse_configured_keys(GEMINI_API_KEY):
        raise GeminiKeyMissingError("GEMINI_API_KEY is not configured in .env.")

    clean_q = question.strip()
    if not clean_q:
        raise ValueError("Question cannot be empty.")

    context_prompt = f"Frage des Lernenden: {clean_q}"
    if current_sentence and current_sentence.strip():
        context_prompt += f"\nAktueller Satz im Kontext: \"{current_sentence.strip()}\""

    try:
        with live_request_guard():
            raw_response = _call_gemini_json(
                client=None,
                prompt=context_prompt,
                system_instruction=ASSISTANT_SYSTEM_PROMPT,
                temperature=0.1,
                timeout_ms=15000,
            )
        parsed = json.loads(raw_response or "{}")
        return {
            "question": clean_q,
            "answer_ar": parsed.get("answer_ar", "").strip(),
            "german_highlight": parsed.get("german_highlight", "").strip(),
            "examples": parsed.get("examples") or [],
        }
    except GeminiRateLimitError:
        raise
    except Exception as e:
        if is_rate_limit_error(e):
            raise GeminiRateLimitError() from e
        logger.error(f"AI Assistant failed: {e}")
        raise GeminiServiceError(f"AI Assistant error: {str(e)}") from e


# ============================================================================
# 3. Word Explanation (Section 2 Clickable Word Lookup)
# ============================================================================

VALID_FREQUENCIES = {"daily", "medium", "rare"}
VALID_CONTEXTS = {"street", "work", "news_politics", "literary", "technical"}


USAGE_SCHEMA_VERSION = 7
VALID_POS = {"noun", "verb", "adjective", "phrase"}
VALID_STREET_MODES = {"original_is_natural", "both_fine", "street_preferred"}
_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
_FOREIGN_SCRIPT_RE = re.compile(r"[^\u0000-\u024F\u0600-\u06FF\u2000-\u206F\s]")

POS_AR: Dict[str, str] = {
    "noun": "اسم",
    "verb": "فعل",
    "adjective": "صفة",
    "phrase": "تعبير",
}

GRAMMAR_AR_MAP: Dict[str, str] = {
    "accusative": "مفعول به (+A)",
    "dative": "داتيف (+D)",
    "genitive": "مضاف إليه (+G)",
    "nominative": "مرفوع (+N)",
    "noun": "اسم",
    "verb": "فعل",
    "adjective": "صفة",
    "phrase": "تعبير",
}

WORK_LABEL_DEFAULT = "💼 العمل:"
STREET_LABEL_DEFAULT = "🗣️ الشارع:"

_CONJUGATED_PRONOUN_OR_VERB_RE = re.compile(
    r"(?:^|[\s/])(ich|du|er|sie|wir|ihr|mir|dir|ihm|uns|euch|sieht|steht|kriegt|kriege|meldet|macht|gehe|geht|habe|bist|ist|kann|muss|will|soll|mag)(?:$|[\s/.,!?])",
    re.IGNORECASE,
)
_ENGLISH_LEAK_RE = re.compile(
    r"\b(noun|verb|adjective|phrase|accusative|dative|genitive|nominative)\b",
    re.IGNORECASE,
)
_WARNING_PREFIX_RE = re.compile(
    r"^(?:⚠️\s*)?(?:تنبيه\s*المعنى|فرق\s*المعنى|تنبيه\s*هام|تنبيه|ملاحظة|تحذير)\s*[:：\-–—]\s*",
    re.IGNORECASE,
)
_BANNED_GENERIC_NOTES = {
    "مفردة شائعة في الحياة اليومية.",
    "مفردة شائعة في الحياة اليومية",
    "كلمة مستخدمة في اللغة الألمانية.",
    "كلمة مستخدمة في اللغة الألمانية",
    "تُستخدم بكثرة في العمل والمواقف الرسمية.",
    "تُستخدم بكثرة في العمل والمواقف الرسمية",
    "كلمة متداولة في الحياة اليومية والعمل.",
    "كلمة متداولة في الحياة اليومية والعمل",
    "تعبير عملي شائع في المحادثات اليومية.",
    "تعبير عملي شائع في المحادثات اليومية",
}
_BANNED_PREPOSITIONS = {"ohne", "none", "null", "بدون", "n/a", "-", "kein", "keine"}
_META_EXAMPLE_SIGNATURES = (
    "In aktuellen Diskussionen spielt der Ausdruck",
    "Im Berufsalltag und im Studium begegnet man",
    "Für die B2-Prüfung sollte man",
)


def has_arabic_chars(text: Any) -> bool:
    """Returns True if text contains any Arabic Unicode characters."""
    return bool(_ARABIC_RE.search(str(text or "")))


def has_foreign_script(text: Any) -> bool:
    """Returns True if text contains unexpected non-German/non-Arabic scripts (e.g. CJK, Thai, Georgian)."""
    return bool(_FOREIGN_SCRIPT_RE.search(str(text or "")))


def _localize_arabic_terms(text: Any) -> str:
    """Replaces accidental raw English POS/case words with clean Arabic/German-notation equivalents."""
    s = str(text or "").strip()
    if not s:
        return ""
    s = _ENGLISH_LEAK_RE.sub(lambda m: GRAMMAR_AR_MAP.get(m.group(1).lower(), m.group(1)), s)
    return re.sub(r"\s+", " ", s).strip()


def _strip_warning_prefix(text: Any) -> Optional[str]:
    """Strips repeated leading warning prefixes like 'تنبيه:' or 'تنبيه المعنى:'."""
    s = _localize_arabic_terms(text)
    if not s or s.lower() in ("null", "none", "-", "n/a"):
        return None
    while True:
        cleaned = _WARNING_PREFIX_RE.sub("", s).strip()
        if cleaned == s:
            break
        s = cleaned
    if not s or not has_arabic_chars(s) or has_foreign_script(s):
        return None
    words = s.split()
    if len(words) > 16:
        s = " ".join(words[:16])
    return s


def _has_embedded_german_sentence(text: Any) -> bool:
    """Detects full multi-word German sentences stuffed inside Arabic usage explanations."""
    s = str(text or "").strip()
    if not s:
        return False
    if re.search(r"(?:^|[:：]\s*)[A-ZÄÖÜ][a-zäöüß]+(?:\s+[A-Za-zÄÖÜäöüß]+){3,}[.!?]?", s):
        return True
    if re.search(r"[A-Za-zÄÖÜäöüß]+(?:\s+[A-Za-zÄÖÜäöüß]+){4,}", s):
        return True
    return False


def _is_banned_generic_note(note: Any) -> bool:
    s = str(note or "").strip()
    if not s or not has_arabic_chars(s) or has_foreign_script(s):
        return True
    normalized = s.rstrip(".!؟، ").strip()
    return s in _BANNED_GENERIC_NOTES or normalized in {x.rstrip(".!؟، ").strip() for x in _BANNED_GENERIC_NOTES}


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


def _token_looks_like_verb_infinitive(tok: str) -> bool:
    clean = re.sub(r"\([^)]*\)", "", tok or "").strip()
    if not clean or "..." in clean or "…" in clean:
        return False
    words = [w for w in clean.lower().split() if w]
    if not words or _CONJUGATED_PRONOUN_OR_VERB_RE.search(clean):
        return False
    if len(words) >= 3 and words[0] == words[-1]:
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


_SWAP_GRAMMAR_IGNORE = {
    "der", "die", "das", "den", "dem", "des",
    "ein", "eine", "einen", "einem", "einer", "eines",
    "kein", "keine", "keinen", "keinem", "keiner",
    "ist", "sind", "war", "hat", "haben", "wird", "werden",
    "zu", "zum", "zur", "im", "am", "ans", "ins", "vom", "beim", "für", "auf", "mit", "von",
}


def is_clean_same_sentence_swap(
    quick_ex: Any,
    swapped_ex: Any,
    headword: str = "",
    alt_word: str = "",
) -> bool:
    """
    Verifies that `swapped_ex` keeps the exact same German sentence structure & non-target
    content words as `quick_ex`, swapping ONLY the target word into `alt_word`.
    """
    q_s = str(quick_ex or "").strip()
    s_s = str(swapped_ex or "").strip()
    if not _looks_like_conjugated_sentence(q_s) or not _looks_like_conjugated_sentence(s_s):
        return False
    if q_s.lower() == s_s.lower():
        return False

    q_tokens = re.findall(r"[A-Za-zÄÖÜäöüß]+", q_s.lower())
    s_tokens = re.findall(r"[A-Za-zÄÖÜäöüß]+", s_s.lower())
    if not q_tokens or not s_tokens:
        return False

    if abs(len(s_tokens) - len(q_tokens)) > 5:
        return False

    head_clean = re.sub(r"\([^)]*\)", " ", str(headword or ""))
    head_clean = re.sub(r"\+\s*(?:AKK|DAT|GEN|A|D|G)\b", " ", head_clean, flags=re.IGNORECASE)
    head_parts = [
        p.lower() for p in re.findall(r"[A-Za-zÄÖÜäöüß]+", head_clean.replace("/", " "))
        if p.lower() not in _SWAP_GRAMMAR_IGNORE and len(p) >= 3
    ]
    head_stems = set()
    for hp in head_parts:
        head_stems.add(hp)
        if len(hp) >= 5:
            head_stems.add(hp[:4])
        for prefix in ("aus", "ab", "an", "auf", "ein", "mit", "nach", "vor", "zu", "be", "ver", "er", "ent"):
            if hp.startswith(prefix) and len(hp) - len(prefix) >= 3:
                head_stems.add(hp[len(prefix):][:4])

    context_words = [
        tok for tok in q_tokens
        if len(tok) >= 4
        and tok not in _SWAP_GRAMMAR_IGNORE
        and not any(tok == hs or (len(hs) >= 4 and hs in tok) or tok.startswith(hs) for hs in head_stems)
    ]

    if context_words:
        missing = 0
        s_set = set(s_tokens)
        for cw in context_words:
            cw_stem = cw[:4]
            found = (cw in s_set) or any(
                st.startswith(cw_stem) or cw.startswith(st[:4])
                for st in s_tokens if len(st) >= 4
            )
            if not found:
                missing += 1
        max_allowed_missing = 0 if len(context_words) <= 5 else 1
        if missing > max_allowed_missing:
            return False

    if _has_broken_v2_swap(q_tokens, s_tokens, alt_word):
        return False

    return True


_VORFELD_PREP_OR_ADV = {
    "im", "am", "an", "auf", "in", "bei", "nach", "vor", "seit", "mit", "für", "um", "zu", "zum", "zur",
    "heute", "gestern", "morgen", "hier", "dort", "jetzt", "dann", "deshalb", "trotzdem", "leider", "manchmal",
    "oft", "eigentlich", "zwar", "vielleicht",
}
_FINITE_V2_VERBS = {
    "ist", "sind", "war", "waren", "hat", "haben", "hatte", "wird", "werden", "wurde",
    "kann", "muss", "soll", "will", "darf", "mag", "bleibt", "kommt", "liegt", "geht",
    "steht", "gibt", "besteht", "gilt", "lässt", "scheint", "heißt", "zeigt", "braucht",
}
_NON_VERB_SUBJ_STARTERS = {
    "jede", "jeder", "jedes", "jedem", "jeden", "alle", "alles", "keine", "kein", "keinen",
    "ein", "eine", "einen", "viel", "viele", "manche", "einige", "dieser", "diese", "dieses",
}
_CLAUSE_SPLIT_CONJ_RE = re.compile(
    r"[,;:]|\b(?:und|oder|aber|denn|sondern|dass|weil|obwohl|wenn|als|während|ob|damit|falls)\b",
    re.IGNORECASE,
)
_DUPLICATE_CONSECUTIVE_WORD_RE = re.compile(r"\b([A-Za-zÄÖÜäöüß]{2,})\s+\1\b", re.IGNORECASE)
_FINITE_AUX_COPULA_WORDS = (
    "ist", "sind", "war", "waren", "bin", "bist", "seid",
    "hat", "haben", "hatte", "hatten", "wird", "werden", "wurde", "wurden",
)


def _has_broken_v2_swap(q_tokens: List[str], s_tokens: List[str], alt_word: str = "") -> bool:
    """Rejects ungrammatical German V2 drops where an adverbial Vorfeld is followed by Subject+Verb (e.g. 'Im heutigen Spiel jede Chance besteht')."""
    if not q_tokens or not s_tokens or q_tokens[0] not in _VORFELD_PREP_OR_ADV:
        return False
    alt_tokens = re.findall(r"[A-Za-zÄÖÜäöüß]+", str(alt_word or "").lower())
    if len(alt_tokens) < 2:
        return False
    prefix_len = 0
    while prefix_len < len(q_tokens) and prefix_len < len(s_tokens) and q_tokens[prefix_len] == s_tokens[prefix_len]:
        prefix_len += 1
    if prefix_len == 0 or prefix_len >= len(q_tokens) or prefix_len >= len(s_tokens):
        return False
    if (
        q_tokens[prefix_len] in _FINITE_V2_VERBS
        and s_tokens[prefix_len] == alt_tokens[0]
        and alt_tokens[0] in _NON_VERB_SUBJ_STARTERS
        and any(tok in _FINITE_V2_VERBS for tok in alt_tokens[1:])
    ):
        return True
    return False


_SEP_PREFIXES = (
    "zusammen", "zurück", "weiter", "hinein", "herein", "heraus", "hinaus",
    "vorbei", "voran", "fest", "nach", "auf", "aus", "bei", "ein", "her",
    "hin", "los", "mit", "vor", "weg", "ab", "an", "zu",
)
_MODAL_AUX_TRIGGERS = {
    "kann", "kannst", "können", "könnt", "konnte", "konnten", "könnte", "könntest", "könnten", "könntet",
    "muss", "musst", "müssen", "müsst", "musste", "mussten", "müsste", "müsstest", "müssten", "müsstet",
    "will", "willst", "wollen", "wollt", "wollte", "wollten",
    "soll", "sollst", "sollen", "sollt", "sollte", "solltest", "sollten", "solltet",
    "darf", "darfst", "dürfen", "dürft", "durfte", "durften", "dürfte", "dürftest", "dürften", "dürftet",
    "mag", "magst", "mögen", "mögt", "möchte", "möchtest", "möchten", "möchtet",
    "wird", "werde", "wirst", "werden", "werdet", "würde", "würdest", "würden", "würdet",
    "lasst", "lässt", "lasse", "lassen", "ließ", "ließen",
    "bleibt", "bleiben", "geht", "gehen", "hilft", "helfen", "braucht", "brauchen", "scheint", "scheinen",
}
_PERFECT_TRIGGERS = {
    "habe", "hast", "hat", "haben", "habt", "hatte", "hatten", "hätte", "hätten",
    "bin", "bist", "ist", "sind", "seid", "war", "waren", "wäre", "wären",
    "wird", "werden", "wurde", "wurden", "worden", "sein",
}
_NON_VERB_SEP_FALSE_POSITIVES = {
    "zufrieden", "zusammen", "zuweilen", "zusehends", "einzeln", "einigen", "einzigen", "eigenen",
    "beiden", "mitten", "vorhanden", "abhanden", "vorigen", "weiteren", "weiterhin", "außen",
    "angeln", "ankern", "ahnen", "arbeiten", "antworten", "atmen", "altern", "vorbehalten",
}
_SUBORD_CONJUNCTIONS = {
    "dass", "weil", "obwohl", "ob", "wenn", "als", "während", "bevor",
    "nachdem", "sobald", "damit", "falls", "wo", "wie", "weshalb", "warum",
}


def has_unsplit_separable_verb_error(sentence: Any) -> bool:
    """
    Deterministic validator: rejects German main-clause sentences containing an unsplit
    separable verb infinitive at position 2 without a modal/future/causative/zu trigger.
    """
    s = str(sentence or "").strip()
    if not s:
        return False
    clauses = re.split(r"[,;]+|\b(?:und|oder|aber|denn|sondern)\b", s)
    for cl in clauses:
        raw_words = [w for w in cl.strip().split() if w]
        if not raw_words:
            continue
        toks = [re.sub(r"^[^A-Za-zÄÖÜäöüß]+|[^A-Za-zÄÖÜäöüß]+$", "", w) for w in raw_words]
        toks = [t for t in toks if t]
        if len(toks) < 3:
            continue
        lows = [t.lower() for t in toks]
        is_sub = lows[0] in _SUBORD_CONJUNCTIONS
        has_modal = any(l in _MODAL_AUX_TRIGGERS for l in lows)
        has_perf = any(l in _PERFECT_TRIGGERS for l in lows)
        for idx, raw_t in enumerate(toks):
            if not raw_t[0].islower():
                continue
            lt = raw_t.lower()
            if (
                lt in _NON_VERB_SEP_FALSE_POSITIVES
                or lt.endswith("ieren")
                or re.search(r"(?:igen|ischen|lichen|baren|haften|losen|samen|vollen|mäßigen|wertigen|enden)$", lt)
            ):
                continue
            if idx > 0 and lows[idx - 1] == "zu":
                continue
            for p in _SEP_PREFIXES:
                if lt.startswith(p) and len(lt) - len(p) >= 5:
                    rest = lt[len(p):]
                    if re.match(r"^[a-zäöüß]+(?:en|ern|eln)$", rest) and not rest.startswith("zu"):
                        if rest.startswith("ge") and (has_perf or rest not in {"gehen", "gehören", "gelten", "geschehen"}):
                            break
                        is_last = idx == len(toks) - 1
                        if is_last and (is_sub or has_modal):
                            break
                        return True
                    break
    return False


def _looks_like_conjugated_sentence(sentence: Any) -> bool:
    s = str(sentence or "").strip()
    if not s or len(s) < 8 or has_arabic_chars(s) or "..." in s or "…" in s:
        return False
    # Ban dictionary separable-verb slashes (e.g. "ab/weichen", "ab/ weichen") inside example sentences
    if re.search(r"[A-Za-zÄÖÜäöüß]+\s*/\s*[A-Za-zÄÖÜäöüß]*", s):
        return False
    # Reject accidental duplicated consecutive words (e.g. "ist ist")
    if _DUPLICATE_CONSECUTIVE_WORD_RE.search(s):
        return False
    # Reject unsplit separable verb infinitives dropped into main-clause position 2
    if has_unsplit_separable_verb_error(s):
        return False
    words = [w for w in s.split() if w]
    if len(words) < 3 or s[-1] not in ".!?":
        return False
    # Reject duplicated finite copula/auxiliary inside a simple single clause
    if not _CLAUSE_SPLIT_CONJ_RE.search(s):
        bare_toks = [re.sub(r"^[^A-Za-zÄÖÜäöüß]+|[^A-Za-zÄÖÜäöüß]+$", "", w).lower() for w in words]
        for aux in _FINITE_AUX_COPULA_WORDS:
            if bare_toks.count(aux) >= 2:
                return False
    return True


_FORMAL_NON_STREET_ALTS = {
    "differieren",
    "divergieren",
    "artikulieren",
    "partizipieren",
}


def _is_vague_why(why: Any) -> bool:
    s = str(why or "").strip()
    if not s or not has_arabic_chars(s) or has_foreign_script(s):
        return True
    if len(s.split()) < 5:
        return True
    stripped = s.rstrip(".!؟، ").strip()
    return stripped in _BANNED_VAGUE_PHRASES or stripped in _BANNED_GENERIC_NOTES


def sanitize_street_alternative(
    raw_alt: Any,
    headword: str = "",
    headword_pos: Optional[str] = None,
    alt_pos: Optional[str] = None,
) -> Optional[str]:
    """
    Validates street_alternative strictly for v5:
    - Pure German base dictionary / infinitive form ONLY (NEVER '...' ellipsis splits or conjugated pronouns/verbs).
    - Allows infinitive idioms like 'es kurz machen'.
    - Rejects Arabic leakage, foreign scripts, and headword repetition.
    - NEVER mixes nouns with verbs/clauses across '/' slashes.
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
        if "..." in p or "…" in p or _CONJUGATED_PRONOUN_OR_VERB_RE.search(p):
            continue
        toks_low = [w.lower() for w in p.split() if w]
        if toks_low and toks_low[0] == "es" and not (toks_low[-1].endswith(("en", "ern", "eln")) or toks_low[-1] in ("sein", "tun")):
            continue
        if len(toks_low) >= 3 and toks_low[0] == toks_low[-1] and toks_low[0].endswith(("en", "ern", "eln")):
            continue
        p_norm = _norm_headword_token(p)
        if not p_norm or p_norm in _FORMAL_NON_STREET_ALTS:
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

    if (alt_pos or "").lower() == "verb" and not all(_token_looks_like_verb_infinitive(k) for k in kept):
        inf_kept = [k for k in kept if _token_looks_like_verb_infinitive(k)]
        if not inf_kept:
            return None
        kept = inf_kept

    return " / ".join(kept)


def _normalize_headword_usage_pct(raw_val: Any) -> Optional[int]:
    if raw_val is None or isinstance(raw_val, bool):
        return None
    try:
        val = int(round(float(raw_val)))
    except Exception:
        return None
    return max(5, min(98, val))


def _original_natural_meta(
    frequency: str,
    context: str,
    spoken_note: str,
    headword_pos: str,
    quick_example: str,
    quick_example_ar: str,
    schema_version: int = USAGE_SCHEMA_VERSION,
    headword_usage_pct: Optional[int] = None,
) -> Dict[str, Any]:
    return {
        "usage_schema_version": schema_version,
        "frequency": frequency,
        "context": context,
        "headword_usage_pct": headword_usage_pct,
        "spoken_note": _localize_arabic_terms(spoken_note),
        "quick_example": quick_example,
        "quick_example_ar": _localize_arabic_terms(quick_example_ar),
        "headword_pos": headword_pos,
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


def is_usage_meta_valid_v6(meta: Any, word: str = "") -> bool:
    """Strict v6 DB & cache guard: compact Work-vs-Street, mandatory quick_example, zero English grammar leaks or duplicated warnings."""
    if not isinstance(meta, dict):
        return False
    if meta.get("usage_schema_version") != USAGE_SCHEMA_VERSION:
        return False
    note = str(meta.get("spoken_note") or "").strip()
    if _is_banned_generic_note(note) or _ENGLISH_LEAK_RE.search(note):
        return False

    q_de = str(meta.get("quick_example") or "").strip()
    q_ar = str(meta.get("quick_example_ar") or "").strip()
    if not _looks_like_conjugated_sentence(q_de) or has_foreign_script(q_de):
        return False
    if not q_ar or not has_arabic_chars(q_ar) or has_foreign_script(q_ar) or _ENGLISH_LEAK_RE.search(q_ar):
        return False

    mode = str(meta.get("street_mode") or "").strip()
    if mode not in VALID_STREET_MODES:
        return False

    hpos = str(meta.get("headword_pos") or "").strip()
    if hpos not in VALID_POS:
        return False

    hpct = meta.get("headword_usage_pct")
    if hpct is not None and (not isinstance(hpct, int) or isinstance(hpct, bool) or hpct < 5 or hpct > 98):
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
    if apos not in VALID_POS or apos != hpos:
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
    if not grammar_ar or not has_arabic_chars(grammar_ar) or has_foreign_script(grammar_ar) or _ENGLISH_LEAK_RE.search(grammar_ar):
        return False

    prep_val = meta.get("street_alt_preposition")
    if prep_val is not None and _clean_alt_preposition(prep_val) is None:
        return False

    pct = meta.get("street_usage_pct")
    if not isinstance(pct, int) or pct < 1 or pct > 100:
        return False
    if mode == "street_preferred" and pct < 70:
        return False

    wvs = meta.get("work_vs_street")
    if not isinstance(wvs, dict):
        return False
    work_use = str(wvs.get("work_use_ar") or "").strip()
    street_use = str(wvs.get("street_use_ar") or "").strip()
    if (
        not work_use or not has_arabic_chars(work_use) or has_foreign_script(work_use)
        or len(work_use.split()) < 3 or _ENGLISH_LEAK_RE.search(work_use)
        or _has_embedded_german_sentence(work_use)
    ):
        return False
    if (
        not street_use or not has_arabic_chars(street_use) or has_foreign_script(street_use)
        or len(street_use.split()) < 3 or _ENGLISH_LEAK_RE.search(street_use)
        or _has_embedded_german_sentence(street_use)
    ):
        return False

    warn_ar = meta.get("meaning_scope_warning_ar")
    if warn_ar is not None:
        w_s = str(warn_ar).strip()
        if w_s:
            if not has_arabic_chars(w_s) or has_foreign_script(w_s) or _ENGLISH_LEAK_RE.search(w_s) or _WARNING_PREFIX_RE.match(w_s):
                return False

    ex_de = str(meta.get("street_example") or "").strip()
    if not _looks_like_conjugated_sentence(ex_de) or has_foreign_script(ex_de):
        return False
    if not is_clean_same_sentence_swap(q_de, ex_de, word, alt_s):
        return False
    ex_ar = str(meta.get("street_example_ar") or "").strip()
    if not ex_ar or not has_arabic_chars(ex_ar) or has_foreign_script(ex_ar) or _ENGLISH_LEAK_RE.search(ex_ar):
        return False

    shift_note = str(meta.get("pos_shift_note_ar") or "").strip()
    if _ENGLISH_LEAK_RE.search(shift_note):
        return False

    return True


def is_usage_meta_valid_v7(meta: Any, word: str = "") -> bool:
    """Strict v7 DB & cache guard: enforces 1-to-1 POS lock and exact same-sentence drop-in swap."""
    return is_usage_meta_valid_v6(meta, word)


def is_usage_meta_valid_v5(meta: Any, word: str = "") -> bool:
    """Compatibility alias routing older callers to strict v7 check."""
    return is_usage_meta_valid_v6(meta, word)


def is_usage_meta_valid_v4(meta: Any, word: str = "") -> bool:
    """Compatibility alias routing older callers to strict v6 check."""
    return is_usage_meta_valid_v6(meta, word)


def is_usage_meta_valid_v3(meta: Any, word: str = "") -> bool:
    """Compatibility alias routing older callers to strict v6 check."""
    return is_usage_meta_valid_v6(meta, word)


def normalize_usage_meta(raw: Any, text: str = "") -> Optional[Dict[str, Any]]:
    """
    Validates and normalizes AI-returned usage_meta into strict usage_schema_version == 6.
    NEVER injects dummy fallback notes — returns None if spoken_note or quick_example is missing/invalid.
    """
    if not isinstance(raw, dict):
        return None

    freq = str(raw.get("frequency", "medium")).strip().lower()
    if freq not in VALID_FREQUENCIES:
        freq = "medium"

    ctx = str(raw.get("context", "work")).strip().lower()
    if ctx not in VALID_CONTEXTS:
        ctx = "work"

    note = _localize_arabic_terms(raw.get("spoken_note"))
    if _is_banned_generic_note(note):
        return None
    note_words = note.split()
    if len(note_words) > 10:
        note = " ".join(note_words[:10])

    q_de = str(raw.get("quick_example") or "").strip()
    q_ar = _localize_arabic_terms(raw.get("quick_example_ar"))
    if not _looks_like_conjugated_sentence(q_de) or has_foreign_script(q_de):
        return None
    if not q_ar or not has_arabic_chars(q_ar) or has_foreign_script(q_ar):
        return None

    raw_hpos = str(raw.get("headword_pos") or "").strip().lower()
    if raw_hpos == "adverb":
        raw_hpos = "adjective"
    hpos = raw_hpos if raw_hpos in VALID_POS else infer_headword_pos(text)

    raw_apos = str(raw.get("street_alt_pos") or "").strip().lower()
    if raw_apos == "adverb":
        raw_apos = "adjective"
    raw_alt_preview = str(raw.get("street_alternative") or "").strip()
    if raw_apos == "verb" and raw_alt_preview:
        prev_parts = [p.strip() for p in re.split(r"\s*/\s*", raw_alt_preview) if p.strip()]
        if prev_parts and all(
            (len(p.split()) == 1 and re.match(r"^[a-zäöüß-]+$", p) and not p.endswith(("en", "ern", "eln", "t", "st")))
            or p.lower() in ("erledigt", "fertig", "kaputt", "abgemacht", "bekannt", "bewusst", "vertraut")
            for p in prev_parts
        ):
            raw_apos = "adjective"

    alt = sanitize_street_alternative(raw.get("street_alternative"), text, hpos, raw_apos)
    head_pct = _normalize_headword_usage_pct(raw.get("headword_usage_pct"))

    def _maybe_original() -> Optional[Dict[str, Any]]:
        return _original_natural_meta(freq, ctx, note, hpos, q_de, q_ar, headword_usage_pct=head_pct)

    raw_mode = str(raw.get("street_mode") or "").strip().lower()
    if raw_mode not in VALID_STREET_MODES:
        raw_mode = "street_preferred" if alt else "original_is_natural"

    if raw_mode == "original_is_natural" or not alt:
        return _maybe_original()

    if raw_apos in VALID_POS:
        apos = raw_apos
        if apos == "noun":
            first_alt = alt.split("/")[0].strip()
            if not _token_looks_like_noun(first_alt) and re.match(r"^[a-zäöüß]", first_alt):
                apos = "phrase"
    elif _token_looks_like_noun(alt):
        apos = "noun"
    elif _token_looks_like_verb_infinitive(alt):
        apos = "verb" if len(alt.split()) <= 3 else "phrase"
    else:
        apos = hpos

    if apos != hpos:
        return _maybe_original()

    if apos == "verb" and not all(_token_looks_like_verb_infinitive(p) for p in re.split(r"\s*/\s*", alt) if p.strip()):
        return _maybe_original()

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

    meaning_ar = _localize_arabic_terms(raw.get("street_alt_meaning_ar"))
    grammar_ar = _localize_arabic_terms(raw.get("street_alt_grammar"))
    if not meaning_ar or not has_arabic_chars(meaning_ar) or has_foreign_script(meaning_ar):
        return _maybe_original()
    if not grammar_ar or not has_arabic_chars(grammar_ar) or has_foreign_script(grammar_ar):
        grammar_ar = "بدون حرف جر — مباشر"

    alt_prep = _clean_alt_preposition(raw.get("street_alt_preposition"))

    raw_wvs = raw.get("work_vs_street")
    if not isinstance(raw_wvs, dict):
        return _maybe_original()
    work_use = _localize_arabic_terms(raw_wvs.get("work_use_ar"))
    street_use = _localize_arabic_terms(raw_wvs.get("street_use_ar"))
    if (
        not work_use or not has_arabic_chars(work_use) or has_foreign_script(work_use)
        or len(work_use.split()) < 3 or _has_embedded_german_sentence(work_use)
        or not street_use or not has_arabic_chars(street_use) or has_foreign_script(street_use)
        or len(street_use.split()) < 3 or _has_embedded_german_sentence(street_use)
    ):
        return _maybe_original()

    if len(work_use.split()) > 15:
        work_use = " ".join(work_use.split()[:15])
    if len(street_use.split()) > 15:
        street_use = " ".join(street_use.split()[:15])

    warn_ar = _strip_warning_prefix(raw.get("meaning_scope_warning_ar"))

    ex_de = str(raw.get("street_example") or "").strip()
    ex_ar = _localize_arabic_terms(raw.get("street_example_ar"))
    if (
        not _looks_like_conjugated_sentence(ex_de)
        or not is_clean_same_sentence_swap(q_de, ex_de, text, alt)
        or not ex_ar
        or not has_arabic_chars(ex_ar)
        or has_foreign_script(ex_de)
        or has_foreign_script(ex_ar)
    ):
        return _maybe_original()

    shift_note: Optional[str] = None

    return {
        "usage_schema_version": USAGE_SCHEMA_VERSION,
        "frequency": freq,
        "context": ctx,
        "headword_usage_pct": head_pct,
        "spoken_note": note,
        "quick_example": q_de,
        "quick_example_ar": q_ar,
        "headword_pos": hpos,
        "street_mode": raw_mode,
        "street_alternative": alt,
        "street_alt_pos": apos,
        "street_alt_meaning_ar": meaning_ar,
        "street_alt_grammar": grammar_ar,
        "street_alt_preposition": alt_prep,
        "street_usage_pct": pct,
        "work_vs_street": {
            "work_label": WORK_LABEL_DEFAULT,
            "work_use_ar": work_use,
            "street_label": STREET_LABEL_DEFAULT,
            "street_use_ar": street_use,
        },
        "meaning_scope_warning_ar": warn_ar,
        "pos_shift_note_ar": shift_note,
        "street_example": ex_de,
        "street_example_ar": ex_ar,
    }


WORD_SYSTEM_PROMPT = """
Du bist ein deutsches Fachwörterbuch für arabischsprachige Deutschlerner.
Erkläre das angegebene deutsche Wort präzise:
- "word": Die angefragte Vokabel
- "german_word": Das Wort mit bestimmtem Artikel (falls Substantiv, z.B. "das Ergebnis, -se") oder Grundform
- "arabic_meaning": Die genaueste deutsche Bedeutung auf Arabisch (1-3 Wörter)
- "examples": 2 kurze, alltagsnahe Beispielsätze auf Deutsch mit präziser arabischer Übersetzung.
- "usage_meta": Real-Life Native Usage & Kompakter Work-vs-Street Vergleich (Schema v7, 1-zu-1 Wortart & identischer Satz-Tausch):
  - "frequency": "daily" | "medium" | "rare"
  - "context": "street" | "work" | "news_politics" | "literary" | "technical"
  - "headword_usage_pct": Ganzzahl 5-98 (wie häufig Muttersprachler das Ausgangswort nutzen: daily 85-98, medium 50-80, rare 10-40)
  - "spoken_note": Max 6-8 arabische Wörter für dieses Wort (KEINE Platzhalter)
  - "quick_example": 1 kurzer konjugierter Starter-Satz (6-12 Wörter) mit dem Ausgangswort + "quick_example_ar"
  - "headword_pos": "noun" | "verb" | "adjective" | "phrase"
  - "street_mode": "original_is_natural" | "both_fine" | "street_preferred"
  - "street_alternative": STRIKT gleiche Wortart wie headword_pos (Nomen->Nomen, Verb->Verb, Adj/Adv->Adj/Adv, Phrase->Phrase!) + Grund-/Infinitivform ("lange", "helfen", "die Bewegung", "erledigt / fertig"), oder null bei original_is_natural (wenn keine Alternative exakt 1:1 in quick_example passt!)
  - "street_alt_pos": MUSS exakt == headword_pos sein (oder null bei original_is_natural)!
  - "street_alt_meaning_ar": Präzise arabische Bedeutung oder null
  - "street_alt_grammar": Klare arabische Regel ohne englische Wörter (+A/+D statt accusative/dative) oder null
  - "street_alt_preposition": z.B. "auf +A" oder null
  - "street_usage_pct": Ganzzahl 35-98 oder null
  - "work_vs_street": {"work_use_ar": "max 8-10 Wörter ohne deutsche Sätze", "street_use_ar": "max 8-10 Wörter ohne deutsche Sätze"} oder null
  - "meaning_scope_warning_ar": Max 10 Wörter OHNE führendes "تنبيه:", sonst null
  - "street_example": MUSS exakt derselbe Satz wie quick_example sein, NUR das Zielwort getauscht (KEINE Wörter weglassen/neu schreiben!) + "street_example_ar", sonst null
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
    "quick_example": "...",
    "quick_example_ar": "...",
    "headword_pos": "noun",
    "street_mode": "original_is_natural",
    "street_alternative": null,
    "street_alt_pos": null,
    "street_alt_meaning_ar": null,
    "street_alt_grammar": null,
    "street_alt_preposition": null,
    "street_usage_pct": null,
    "work_vs_street": null,
    "meaning_scope_warning_ar": null,
    "street_example": null,
    "street_example_ar": null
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
    if not parse_configured_keys(GEMINI_API_KEY):
        raise GeminiKeyMissingError("GEMINI_API_KEY is not configured in .env.")

    clean_word = word.strip()
    if not clean_word:
        raise ValueError("Word cannot be empty.")

    try:
        with live_request_guard():
            prompt = f"Erkläre folgendes Wort: \"{clean_word}\""
            raw_response = _call_gemini_json(
                client=None,
                prompt=prompt,
                system_instruction=WORD_SYSTEM_PROMPT,
                temperature=0.1,
                timeout_ms=10000,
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
    except GeminiRateLimitError:
        raise
    except Exception as e:
        if is_rate_limit_error(e):
            raise GeminiRateLimitError() from e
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
- "usage_meta": Real-Life Native Usage & Kompakter Work-vs-Street Vergleich (Schema v7, 1-zu-1 Wortart & identischer Satz-Tausch):
  - "frequency": "daily" | "medium" | "rare"
  - "context": "street" | "work" | "news_politics" | "literary" | "technical"
  - "spoken_note": Max 6-8 arabische Wörter (KEINE Platzhalter)
  - "quick_example": 1 kurzer konjugierter Starter-Satz (6-12 Wörter) mit dem Ausgangsausdruck + "quick_example_ar"
  - "headword_pos": "noun" | "verb" | "adjective" | "phrase"
  - "street_mode": "original_is_natural" | "both_fine" | "street_preferred"
  - "street_alternative": STRIKT gleiche Wortart wie headword_pos + Grund-/Infinitivform ("lange", "helfen", "die Bewegung", "erledigt / fertig"), oder null bei original_is_natural
  - "street_alt_pos": MUSS exakt == headword_pos sein (oder null)!
  - "street_alt_meaning_ar": Präzise arabische Bedeutung oder null
  - "street_alt_grammar": Klare arabische Regel ohne englische Wörter (+A/+D statt accusative/dative) oder null
  - "street_alt_preposition": z.B. "auf +A" oder null
  - "street_usage_pct": Ganzzahl 35-98 oder null
  - "work_vs_street": {"work_use_ar": "max 8-10 Wörter ohne deutsche Sätze", "street_use_ar": "max 8-10 Wörter ohne deutsche Sätze"} oder null
  - "meaning_scope_warning_ar": Max 10 Wörter OHNE führendes "تنبيه:", sonst null
  - "street_example": EXAKT derselbe Satz wie quick_example, NUR Zielwort getauscht + "street_example_ar", sonst null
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
    "quick_example": "...",
    "quick_example_ar": "...",
    "headword_pos": "phrase",
    "street_mode": "original_is_natural",
    "street_alternative": null,
    "street_alt_pos": null,
    "street_alt_meaning_ar": null,
    "street_alt_grammar": null,
    "street_alt_preposition": null,
    "street_usage_pct": null,
    "work_vs_street": null,
    "meaning_scope_warning_ar": null,
    "street_example": null,
    "street_example_ar": null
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
    if not parse_configured_keys(GEMINI_API_KEY):
        raise GeminiKeyMissingError("GEMINI_API_KEY is not configured in .env.")

    clean_text = text.strip()
    if not clean_text:
        raise ValueError("Clip text cannot be empty.")

    try:
        with live_request_guard():
            prompt = f"Analysiere folgenden Ausdruck:\n\"{clean_text}\""
            raw_response = _call_gemini_json(
                client=None,
                prompt=prompt,
                system_instruction=CLIP_SYSTEM_PROMPT,
                temperature=0.1,
                timeout_ms=15000,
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
    Batch-analyzes Real-Life Native Usage, Starter Example, & Compact Work-vs-Street comparison (Schema v6).
    NEVER returns or persists dummy fallbacks on API failure.
    """
    clean_texts = [t.strip() for t in texts if t and t.strip()]
    if not clean_texts:
        return {}

    if not parse_configured_keys(GEMINI_API_KEY):
        logger.warning("GEMINI_API_KEY missing; skipping analyze_usage_batch without dummy fallback.")
        return {}

    system_prompt = """
Du bist ein hochpräziser DACH-Deutsch-Muttersprachler und didaktischer Linguist für arabischsprachige Lernende.
Analysiere jedes Wort/jeden Ausdruck aus der Liste im **Schema v7** — KOMPAKT, PRÄZISE, 1-ZU-1 WORTART & IDENTISCHER SATZ-TAUSCH!

STRENGE REGELN (GLOBAL FÜR ALLE BEGRIFFE):
1. `quick_example` + `quick_example_ar` (PFLICHT FÜR JEDES ITEM!):
   - Gib für JEDEN Begriff einen kurzen, natürlichen konjugierten Starter-Satz (6-12 Wörter) mit dem Ausgangsbegriff + knappe arabische Übersetzung.
   - **TRENNBARE VERBEN (SEHR WICHTIG!):** Bei ALLEN trennbaren Verben (mit oder ohne `/`, z.B. `ab/weichen`, `ab/sacken`, `an/regen`, `aufnehmen`, `absinken`) NIEMALS `/` schreiben und NIEMALS den ungetrennten Infinitiv an Position 2 lassen! Immer im Präsens konjugieren und das Präfix ans Satzende setzen (`"Die Preise sacken stark ab."`, `"Die dunklen Wände nehmen viel Licht auf."`).
2. STRIKTE 1-ZU-1 WORTART-SPERRE (`street_alt_pos == headword_pos`!):
   - Nomen->Nomen (`der Auslauf`->`die Bewegung`), Verb->Verb (`aus/helfen`->`helfen`, `ab/weichen`->`anders sein` / `sich unterscheiden`), Adj/Adv->Adj/Adv (`ausgiebig`->`lange`, `abgeschlossen`->`erledigt / fertig`), Phrase->Phrase! NIEMALS formelle Verben wie `differieren` als Alltagssprache ausgeben!
   - NIEMALS die Wortart wechseln! Wenn kein echter Ersatz derselben Wortart natürlich in `quick_example` passt: `"street_mode": "original_is_natural"`, `"street_alternative": null`, `"work_vs_street": null`.
3. IDENTISCHER SATZ-TAUSCH-TEST (`quick_example` -> `street_example`, PFLICHT!):
   - `street_example` MUSS **EXAKT DERSELBE SATZ** wie `quick_example` sein, NUR Zielwort getauscht (KEINE Kontextwörter streichen!):
     * `"Wir haben das Thema ausgiebig diskutiert."` -> **`"Wir haben das Thema lange diskutiert."`**
     * `"Kannst du mir heute im Büro kurz aushelfen?"` -> **`"Kannst du mir heute im Büro kurz helfen?"`**
     * `"Der Hund braucht täglich viel Auslauf."` -> **`"Der Hund braucht täglich viel Bewegung."`**
4. IMMER SAUBERE GRUND- / INFINITIVFORM IN `"street_alternative"`:
   - Nur Grundform. VERBOTEN: `"..."` oder konjugierte Formen!
5. ULTRA-KOMPAKTE BESCHREIBUNG (KEIN BALLAST!):
   - `"spoken_note"`: Max 6-8 arabische Wörter (KEINE Platzhalter wie `"مفردة شائعة في الحياة اليومية."`).
   - `"work_vs_street"`: `{"work_use_ar": "max 8-10 Wörter ohne deutsche Sätze", "street_use_ar": "max 8-10 Wörter ohne deutsche Sätze"}` oder `null`.
   - `"meaning_scope_warning_ar"`: Max 10 Wörter **OHNE** führendes `"تنبيه:"` oder `"ملاحظة:"`, sonst `null`.
   - `"street_example_ar"`: Präzise arabische Übersetzung von `street_example`.
6. NULL ENGLISCHE GRAMMATIK- ODER POS-WÖRTER:
   - NIEMALS `accusative`, `dative`, `genitive`, `nominative`, `noun`, `verb`, `adjective`, `phrase` auf Englisch in arabischen Feldern! Nutze `+A` / `مفعول به (+A)`, `+D` / `داتيف (+D)`, اسم / فعل / صفة / تعبير.
7. REALISTISCHE NUTZUNGSHÄUFIGKEIT DES AUSGANGSWORTS (`"headword_usage_pct"`, Ganzzahl `5-98`):
   - Schätze ehrlich, wie häufig Muttersprachler das **Ausgangswort selbst** im Alltag verwenden (`daily`: `85-98`, `medium`: `50-80`, `rare`: `10-40`).

Felder pro Item:
`"text"` (exakt gleicher Eingabetext), `"frequency"`, `"context"`, `"headword_usage_pct"` (5-98), `"spoken_note"`, `"quick_example"`, `"quick_example_ar"`, `"headword_pos"`, `"street_mode"`, `"street_alternative"`, `"street_alt_pos"`, `"street_alt_meaning_ar"`, `"street_alt_grammar"`, `"street_alt_preposition"`, `"street_usage_pct"`, `"work_vs_street"`, `"meaning_scope_warning_ar"`, `"street_example"`, `"street_example_ar"`.

Antworte ausschließlich als JSON-Objekt: {"items": [ ... ]}
"""
    try:
        prompt = f"Analysiere diese Liste:\n{json.dumps(clean_texts, ensure_ascii=False)}"
        raw_response = _call_gemini_json(
            client=None,
            prompt=prompt,
            system_instruction=system_prompt,
            temperature=0.05,
            timeout_ms=18000,
            raise_on_rate_limit=False,
        )
        parsed = json.loads(raw_response or "{}")
        arr = parsed.get("items") if isinstance(parsed, dict) else parsed
        result: Dict[str, Dict[str, Any]] = {}
        orig_by_lower = {t.lower(): t for t in clean_texts}
        if isinstance(arr, list):
            for idx, entry in enumerate(arr):
                if not isinstance(entry, dict):
                    continue
                key = str(entry.get("text") or "").strip()
                if not key and idx < len(clean_texts):
                    key = clean_texts[idx]
                if key:
                    orig_text = orig_by_lower.get(key.lower(), key)
                    normed = normalize_usage_meta(entry, orig_text)
                    if normed and is_usage_meta_valid_v6(normed, orig_text):
                        result[key.lower()] = normed

        final_map: Dict[str, Dict[str, Any]] = {}
        for t in clean_texts:
            if t.lower() in result:
                final_map[t] = result[t.lower()]
        return final_map
    except Exception as e:
        logger.warning(f"analyze_usage_batch failed cleanly without saving dummy fallback: {e}")
        return {}
