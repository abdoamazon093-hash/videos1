import json
import logging
import re
from typing import Dict, List, Optional
from google import genai
from google.genai import types
from google.genai.errors import APIError
from app.config import GEMINI_API_KEY

logger = logging.getLogger("english_example_generator")

SUPPORTED_LEVELS = {"A1", "A2", "B1", "B2", "C1", "C2"}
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
    Generates a single authentic English contextual example sentence calibrated to CEFR level
    with accurate Arabic translation. Returns both 'english' and 'german' compat keys.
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

    prompt = f"""You are an experienced Native English teacher & linguist.
Create exactly ONE authentic, natural English example sentence for the word or expression: "{clean_word}"
Context / Arabic Meaning: "{clean_meaning}"
Target CEFR Level: {norm_level}

Rules:
1. The sentence must sound 100% natural in everyday life or work at CEFR level {norm_level}.
2. STRICTLY FORBIDDEN: meta-linguistic filler like "The expression X plays a role" or putting the word in quotes to define it. Use "{clean_word}" naturally and grammatically inflected in a real sentence.
3. Must be completely different from these previous examples:
{json.dumps(prev_list, ensure_ascii=False)}
4. Output ONLY valid JSON in this exact format:
{{"english": "...", "arabic": "..."}}"""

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
                english_text = (parsed.get("english") or parsed.get("german") or "").strip()
                arabic_text = (parsed.get("arabic") or "").strip()

                if english_text:
                    return {
                        "status": "success",
                        "word": clean_word,
                        "level": norm_level,
                        "english": english_text,
                        "german": english_text,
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
