import json
import logging
import re
from typing import Dict, List, Optional
from google import genai
from google.genai import types
from google.genai.errors import APIError
from app.config import GEMINI_API_KEY

logger = logging.getLogger("example_generator")

SUPPORTED_LEVELS = {"A1", "A2", "B1", "B2", "C1"}
CANDIDATE_MODELS = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]


def _clean_json_output(raw_text: str) -> str:
    """Strips Markdown fences or surrounding commentary from JSON responses."""
    cleaned = re.sub(r"^```(?:json)?\s*", "", raw_text.strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def generate_ai_example(
    word: str,
    meaning: Optional[str] = "",
    level: str = "B2",
    previous_examples: Optional[List[str]] = None,
) -> Dict[str, str]:
    """
    Generates a single authentic German contextual example sentence calibrated to CEFR level
    with accurate Arabic translation. Replaces static template phrases with dynamic AI.
    """
    clean_word = (word or "").strip()
    if not clean_word:
        raise ValueError("Word parameter is required.")

    norm_level = (level or "B2").strip().upper()
    if norm_level not in SUPPORTED_LEVELS:
        norm_level = "B2"

    prev_list = previous_examples or []
    clean_meaning = (meaning or "").strip()

    if not GEMINI_API_KEY:
        logger.error("GEMINI_API_KEY is not configured in environment.")
        raise RuntimeError("GEMINI_API_KEY is missing on server.")

    client = genai.Client(
        api_key=GEMINI_API_KEY,
        http_options=types.HttpOptions(timeout=15000),
    )

    prompt = f"""Du bist ein erfahrener Deutschlehrer und Linguist.
Erstelle genau EINEN authentischen, natürlichen Beispielsatz für das deutsche Wort oder den Ausdruck: "{clean_word}"
Kontext / Bedeutung auf Arabisch: "{clean_meaning}"
Gewünschtes CEFR-Niveau: {norm_level}

Regeln:
1. Der Satz muss authentisch aus dem Alltag oder Berufsleben stammen und genau dem CEFR-Niveau {norm_level} entsprechen.
2. STRIKT VERBOTEN sind metasprachliche oder beschreibende Sätze über das Wort selbst (wie 'der Ausdruck X spielt eine Rolle', 'das Wort X bedeutet...', oder das Wort in Anführungszeichen zu setzen, um darüber zu sprechen). Verwende das Wort selbst ganz natürlich und grammatikalisch korrekt flektiert im Satz.
3. Der Satz MUSS sich völlig von diesen bisherigen Beispielsätzen unterscheiden:
{json.dumps(prev_list, ensure_ascii=False)}
4. Gib das Ergebnis AUSSCHLIESSLICH als valides JSON zurück in diesem Format:
{{"german": "...", "arabic": "..."}}"""

    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        temperature=0.3,
    )

    last_error = None
    for model_name in CANDIDATE_MODELS:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=config,
            )
            if response and response.text:
                cleaned = _clean_json_output(response.text)
                parsed = json.loads(cleaned)
                german_text = parsed.get("german", "").strip()
                arabic_text = parsed.get("arabic", "").strip()

                if german_text:
                    return {
                        "status": "success",
                        "word": clean_word,
                        "level": norm_level,
                        "german": german_text,
                        "arabic": arabic_text,
                    }
        except APIError as api_err:
            last_error = api_err
            logger.warning(f"Model '{model_name}' encountered APIError: {api_err}. Trying fallback...")
            continue
        except Exception as err:
            last_error = err
            logger.warning(f"Model '{model_name}' failed: {err}. Trying fallback...")
            continue

    raise RuntimeError(f"All candidate Gemini models failed to generate example. Last error: {last_error}")
