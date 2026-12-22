import asyncio
import hashlib
import html
import importlib.util
import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, Any, List, Optional
import httpx

from dotenv import dotenv_values
from app import config as app_config
from app.config import BASE_DIR
from app.db import (
    get_cached_context_translation,
    get_cached_translation,
    save_cached_context_translation,
    save_cached_translation,
)
from app.services.german_clause_resolver import (
    PRONOMINAL_ADVERB_PREPS,
    parse_canonical_lemma_fields,
    resolve_contextual_german_target,
)

logger = logging.getLogger(__name__)


def _load_shared_app_module(filename: str, mod_name: str):
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    target = Path(__file__).resolve().parents[3] / "app" / filename
    spec = importlib.util.spec_from_file_location(mod_name, str(target))
    if spec and spec.loader:
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod
    raise ImportError(f"Shared monorepo module not found: {target}")


_IDIOMS_MOD = _load_shared_app_module("german_idioms.py", "_videos1_german_idioms")
_GROQ_MOD = _load_shared_app_module("groq_client.py", "_videos1_groq_client")
is_idiomatic_german_expression = _IDIOMS_MOD.is_idiomatic_german_expression
is_poisoned_literal_translation = _IDIOMS_MOD.is_poisoned_literal_translation
is_vor_sich_hin_expression = _IDIOMS_MOD.is_vor_sich_hin_expression
lookup_german_idiom = _IDIOMS_MOD.lookup_german_idiom

TTS_CACHE_DIR = BASE_DIR / "tts_cache"
TTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)

_media_http_client: Optional[httpx.AsyncClient] = None


def _get_http_client() -> httpx.AsyncClient:
    global _media_http_client
    try:
        loop = asyncio.get_running_loop()
        if (
            _media_http_client is None
            or _media_http_client.is_closed
            or getattr(_media_http_client, "_loop", None) is not loop
        ):
            _media_http_client = httpx.AsyncClient(
                timeout=httpx.Timeout(4.0, connect=2.0),
                limits=httpx.Limits(max_keepalive_connections=20, max_connections=50),
                headers={"User-Agent": "Mozilla/5.0"},
            )
            _media_http_client._loop = loop  # type: ignore[attr-defined]
    except Exception:
        if _media_http_client is None or _media_http_client.is_closed:
            _media_http_client = httpx.AsyncClient(
                timeout=httpx.Timeout(4.0, connect=2.0),
                limits=httpx.Limits(max_keepalive_connections=20, max_connections=50),
                headers={"User-Agent": "Mozilla/5.0"},
            )
    return _media_http_client


def _clean_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def clean_arabic_tts_text(text: str) -> str:
    """Normalizes Arabic meaning text so TTS reads 1-2 concise meanings naturally."""
    raw = _clean_text(text)
    if not raw:
        return ""
    # Remove parenthetical or bracketed explanatory notes first
    no_parens = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", raw)
    no_parens = _clean_text(no_parens)
    candidate = no_parens or raw
    # Split slash/pipe/semicolon-delimited glosses and keep first 1-2 concise meanings
    parts = [p.strip(" -–—:،؛/") for p in re.split(r"\s*[/|؛;]\s*", candidate) if p.strip(" -–—:،؛/")]
    if not parts:
        return candidate
    concise = "، ".join(parts[:2])
    return _clean_text(concise) or candidate


def normalize_tts_lang(lang: str) -> str:
    raw = (lang or "de").strip().lower()
    if raw.startswith("ar"):
        return "ar"
    if raw.startswith("de"):
        return "de"
    raise ValueError("Unsupported TTS language; expected 'de' or 'ar'")


def _chunk_tts_text(text: str, max_len: int = 180) -> List[str]:
    clean = _clean_text(text)
    if not clean:
        return []
    if len(clean) <= max_len:
        return [clean]
    chunks: List[str] = []
    # Split cleanly at sentence punctuation first, then words
    parts = re.split(r"(?<=[.!?;,])\s+", clean)
    buf = ""
    for part in parts:
        if not part:
            continue
        if len(part) > max_len:
            words = part.split(" ")
            for w in words:
                cand = f"{buf} {w}".strip() if buf else w
                if len(cand) <= max_len:
                    buf = cand
                else:
                    if buf:
                        chunks.append(buf)
                    buf = w[:max_len]
        else:
            cand = f"{buf} {part}".strip() if buf else part
            if len(cand) <= max_len:
                buf = cand
            else:
                if buf:
                    chunks.append(buf)
                buf = part
    if buf:
        chunks.append(buf)
    return chunks


def get_tts_cache_key(text: str, lang: str = "de", voice: str = "default", rate: str = "1.0") -> str:
    norm_text = _clean_text(text)
    raw = f"{(lang or 'de').strip().lower()}:{(voice or 'default').strip().lower()}:{(rate or '1.0').strip()}:{norm_text}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


MYMEMORY_SAFE_MAX_BYTES = 420
_MYMEMORY_BAD_MARKERS = (
    "MYMEMORY WARNING",
    "QUERY LENGTH LIMIT EXCEEDED",
    "YOU USED ALL AVAILABLE FREE TRANSLATIONS",
    "INVALID EMAIL PROVIDED",
    "PLEASE SELECT TWO DISTINCT LANGUAGES",
)


def split_text_utf8_chunks(text: str, max_bytes: int = MYMEMORY_SAFE_MAX_BYTES) -> List[str]:
    """Splits text safely into UTF-8 chunks <= max_bytes without breaking words or multi-byte chars."""
    clean = _clean_text(text)
    if not clean:
        return []
    if len(clean.encode("utf-8")) <= max_bytes:
        return [clean]

    def _slice_token(tok: str) -> List[str]:
        out: List[str] = []
        buf = ""
        for ch in tok:
            cand = buf + ch
            if len(cand.encode("utf-8")) <= max_bytes:
                buf = cand
            else:
                if buf:
                    out.append(buf)
                buf = ch
        if buf:
            out.append(buf)
        return out

    chunks: List[str] = []
    parts = re.split(r"(?<=[.!?؟،,;:\n])\s+", clean)
    buf = ""
    for part in parts:
        if not part:
            continue
        if len(part.encode("utf-8")) > max_bytes:
            for word in part.split(" "):
                if not word:
                    continue
                if len(word.encode("utf-8")) > max_bytes:
                    if buf:
                        chunks.append(buf)
                        buf = ""
                    chunks.extend(_slice_token(word))
                    continue
                cand = f"{buf} {word}".strip() if buf else word
                if len(cand.encode("utf-8")) <= max_bytes:
                    buf = cand
                else:
                    if buf:
                        chunks.append(buf)
                    buf = word
        else:
            cand = f"{buf} {part}".strip() if buf else part
            if len(cand.encode("utf-8")) <= max_bytes:
                buf = cand
            else:
                if buf:
                    chunks.append(buf)
                buf = part
    if buf:
        chunks.append(buf)
    return chunks


def _decode_and_validate_mymemory(data: Dict[str, Any]) -> str:
    status_code = str(data.get("responseStatus", "200")).strip()
    raw = str((data.get("responseData") or {}).get("translatedText") or "")
    decoded = _clean_text(html.unescape(raw))
    if not decoded or status_code != "200":
        return ""
    upper = decoded.upper()
    if any(marker in upper for marker in _MYMEMORY_BAD_MARKERS):
        logger.warning(f"Rejected MyMemory warning/quota text: {decoded[:120]}")
        return ""
    return decoded


async def _translate_chunk_mymemory(
    client: httpx.AsyncClient, chunk: str, sl: str, tl: str, email: str
) -> str:
    params: Dict[str, str] = {"q": chunk, "langpair": f"{sl}|{tl}"}
    if email:
        params["de"] = email
    resp = await client.get(
        "https://api.mymemory.translated.net/get",
        params=params,
        timeout=4.0,
    )
    if resp.status_code != 200:
        return ""
    return _decode_and_validate_mymemory(resp.json() or {})


async def _translate_via_mymemory(
    client: httpx.AsyncClient, clean: str, sl: str, tl: str, email: str
) -> str:
    chunks = split_text_utf8_chunks(clean, max_bytes=MYMEMORY_SAFE_MAX_BYTES)
    if not chunks:
        return ""
    if len(chunks) == 1:
        return await _translate_chunk_mymemory(client, chunks[0], sl, tl, email)
    results = await asyncio.gather(
        *[_translate_chunk_mymemory(client, ch, sl, tl, email) for ch in chunks],
        return_exceptions=True,
    )
    parts: List[str] = []
    for res in results:
        if isinstance(res, Exception) or not res:
            return ""
        parts.append(str(res))
    return _clean_text(" ".join(parts))


def _is_suspicious_short_translation(source_text: str, translated_text: str) -> bool:
    """Rejects bloated TM garbage when translating short 1-2 word inputs."""
    clean_src = _clean_text(source_text)
    clean_tr = _clean_text(translated_text)
    if not clean_src or not clean_tr:
        return True
    src_words = [w for w in clean_src.split(" ") if w]
    tr_words = [w for w in clean_tr.split(" ") if w]
    if 1 <= len(src_words) <= 2 and len(tr_words) >= 6:
        return True
    return False


GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_CONTEXT_MODELS = [
    m for m in dict.fromkeys([
        os.getenv("GROQ_CONTEXT_TRANSLATE_MODEL", "").strip(),
        "qwen/qwen3.8-27b",
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
    ])
    if m
]

_GERMAN_SUSPENDED_CONJ = frozenset({"und", "oder", "bzw", "sowie", "bis", "zu"})


def _dehyphenate_german_text(text: str) -> str:
    """Rejoins soft hyphens and German line-break hyphenated words like 'Gesundheits-\\nfragen'."""
    raw = str(text or "")
    if not raw:
        return ""
    cleaned = re.sub(r"\u00ad[ \t]*(?:\r?\n[ \t]*)?", "", raw)

    def _join_match(match: re.Match[str]) -> str:
        left = match.group(1)
        right = match.group(2)
        if right.lower() in _GERMAN_SUSPENDED_CONJ:
            return f"{left}- {right}"
        if len(left) >= 2 and right and right[0].islower():
            return f"{left}{right}"
        return f"{left}-{right}"

    return re.sub(r"([A-Za-zÄÖÜäöüß0-9]{1,})-[ \t]*\r?\n[ \t]*([A-Za-zÄÖÜäöüß]+)", _join_match, cleaned)


def _normalize_display_lemma(raw_lemma: str) -> str:
    val = _clean_text(raw_lemma)
    if not val:
        return ""
    val = re.sub(r"\s*\|\s*", "|", val)
    val = re.sub(r"\+\s*([ADG])\b", r"+ \1", val)
    return val


def _normalize_other_meanings(raw_other: Any, main_meaning: str) -> tuple[List[str], str]:
    items: List[str] = []
    if isinstance(raw_other, list):
        candidates = [str(x) for x in raw_other]
    else:
        raw_str = _clean_text(str(raw_other or ""))
        if not raw_str:
            return [], ""
        if "•" in raw_str:
            candidates = raw_str.split("•")
        else:
            candidates = re.split(r"\s*[|;؛]+\s*", raw_str)
            if len(candidates) == 1:
                candidates = re.split(r"\s*[,،/]+\s*", raw_str)
    for cand in candidates:
        c = _clean_text(cand)
        if c and c != main_meaning and c not in items:
            items.append(c)
        if len(items) >= 3:
            break
    return items, " • ".join(items)


def _resolve_groq_api_key() -> str:
    key = (getattr(app_config, "GROQ_API_KEY", "") or os.getenv("GROQ_API_KEY", "")).strip()
    if key:
        return key
    for env_path in (
        Path(BASE_DIR) / ".env",
        Path(BASE_DIR).parent / "german_coach" / ".env",
        Path(BASE_DIR).parent / ".env",
    ):
        if env_path.is_file():
            try:
                val = str(dotenv_values(env_path).get("GROQ_API_KEY") or "").strip()
                if val:
                    return val
            except Exception:
                continue
    return ""


def _trim_context_around_word(word: str, context_sentence: str, max_len: int = 800) -> str:
    norm = _clean_text(_dehyphenate_german_text(context_sentence))
    if not norm or len(norm) <= max_len:
        return norm
    idx = norm.lower().find(word.lower())
    if idx < 0:
        return norm[:max_len].strip()
    half = max_len // 2
    start = max(0, idx - half)
    end = min(len(norm), start + max_len)
    if start > 0:
        sp = norm.find(" ", start)
        if 0 <= sp < idx:
            start = sp + 1
    if end < len(norm):
        sp = norm.rfind(" ", idx, end)
        if sp > idx:
            end = sp
    return norm[start:end].strip()


def _strip_json_response(raw_text: str) -> str:
    txt = re.sub(r"<think>.*?</think>", "", str(raw_text or ""), flags=re.S | re.I).strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt, flags=re.I)
        txt = re.sub(r"\s*```$", "", txt)
    return txt.strip()


async def _call_groq_context_meaning(word: str, context_sentence: str = "") -> Optional[Dict[str, Any]]:
    """Fast Groq-only contextual & idiomatic German->Arabic word & verb-frame lookup (ZERO Gemini)."""
    api_key = _resolve_groq_api_key()
    if not api_key:
        return None

    clean_word = _clean_text(_dehyphenate_german_text(word))
    trimmed = _trim_context_around_word(clean_word, context_sentence, max_len=800) if context_sentence else ""
    word_count = len([w for w in clean_word.split(" ") if w])
    if not clean_word or (not trimmed and word_count < 2):
        return None

    local_target = resolve_contextual_german_target(clean_word, trimmed) if trimmed else {"matched": False}
    local_hint_line = ""
    if local_target.get("matched") and local_target.get("display_lemma"):
        local_hint_line = (
            f'\nDetected clause verb/frame hint: "{local_target["display_lemma"]}" '
            f'(canonical save_word: "{local_target["save_word"]}"). '
            f'Translate the meaning of "{local_target["save_word"]}" in this sentence context.\n'
        )

    system_prompt = (
        "You are an expert DACH German-Arabic lexicographer and German valency grammarian. "
        "Analyze the selected German word or idiom accurately (NEVER word-for-word literal for idioms). "
        "Respond ONLY with valid JSON. Never include extra commentary."
    )
    idiom_rule = (
        "0) Idioms, 'vor sich hin + Verb', Reflexive Idioms & Funktionsverbgefüge (HIGHEST PRIORITY): "
        "If the selection is an idiom or multi-word expression (e.g. 'vor sich hinarbeiten' / 'vor sich hin arbeiten', 'in Kauf nehmen', 'auf der Hand liegen', 'zur Verfügung stehen', 'eine Rolle spielen'), "
        "translate its TRUE idiomatic Arabic meaning (e.g. 'vor sich hinarbeiten' -> 'يعمل في صمت بمفرده', other_meanings: ['يعمل بشكل منفرد ورتيب'], NEVER 'العمل تجاه نفسك' or 'يعمل مقدمًا'!). "
        "Keep the idiom intact in display_lemma — NEVER split 'vor sich hin' as 'vor|hinarbeiten'!\n"
    )
    ctx_block = f'Full German sentence: "{trimmed}"' if trimmed else 'Context: standalone multi-word German expression/idiom.'
    user_prompt = (
        f'Selected German word/expression: "{clean_word}"\n'
        f'{ctx_block}'
        f'{local_hint_line}\n\n'
        "Analyze the selection and return ONLY valid JSON with these exact keys:\n"
        "{\n"
        '  "display_lemma": "base citation form following the rules below",\n'
        '  "meaning_in_context": "1-5 concise Arabic words specifically translating the detected word, idiom, or verb frame",\n'
        '  "other_meanings": ["1-3 other common everyday Arabic meanings of the base word/idiom, or [] if only one main meaning"]\n'
        "}\n\n"
        "STRICT RULES for display_lemma:\n"
        + idiom_rule
        + "1) Reflexive & Prepositional Verbs (SYMMETRIC): If the selected word is EITHER the governing verb OR its governed wo-/da- pronominal adverb (woran, daran, worüber, darüber, womit, damit, wofür, dafür, wovon, davon, worauf, darauf, wozu, dazu, wonach, danach, worum, darum, wobei, dabei, wovor, davor) OR its governed preposition in THIS clause, return the full verb + preposition frame with short case notation (+ A for Akkusativ, + D for Dativ, + G for Genitiv).\n"
        "   - Examples: clicking 'woran' OR 'leiden' in '... Diabetes, woran so viele ... leiden' -> display_lemma: 'leiden an + D', meaning_in_context: 'يعاني من'; 'richtet' in 'Das Interesse richtet sich auf Krankheiten' -> 'sich richten auf + A'; 'zweifeln' in 'zweifeln daran, dass...' -> 'zweifeln an + D'; 'erinnert' in 'Er erinnert sich.' -> 'sich erinnern'.\n"
        "2) Separable Verbs (trennbare Verben): Check the ENTIRE clause for a detached separable prefix (ab, an, auf, aus, bei, ein, fern, fest, fort, her, hin, los, mit, nach, teil, vor, weg, weiter, wieder, zu, zurück, zusammen, etc.) belonging to the clicked verb stem, OR if the clicked word IS the detached prefix find its verb stem in the sentence, OR if it is a ge-/zu- form (angeklickt, anzuklicken). Combine them using '|' between prefix and stem.\n"
        "   - Examples: clicking 'klicken' OR clicking 'an' in 'klicken Gesundheitsportale an' -> 'an|klicken'; if also prepositional (e.g. 'hängt davon ab') -> 'ab|hängen von + D'.\n"
        "3) GUARDRAIL (NO HALLUCINATIONS): ONLY attach a preposition, reflexive 'sich', or separable prefix if it ACTUALLY appears in this clause and is grammatically linked to the clicked word. If 'woran'/'womit' has NO governing prepositional verb in the clause, keep it as 'woran'/'womit'. Never attach prepositions from unrelated adjuncts (e.g. 'am Montag', 'auf dem Tisch', 'in Berlin' with a plain verb like 'lesen' or 'kaufen'), and never turn an ordinary preposition (e.g. 'an der Tür', 'zweifeln an') into a separable verb.\n"
        "4) Regular verbs, nouns, adjectives, adverbs without a special frame in this sentence: return the normal German dictionary base form (infinitive verb, singular noun, or base adjective)."
    )

    client = _get_http_client()
    parsed = await _GROQ_MOD.async_post_groq_chat_json(
        client,
        api_key,
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        models=GROQ_CONTEXT_MODELS,
        temperature=0.1,
        timeout_sec=6.5,
        min_tokens_headroom=800,
    )
    if not isinstance(parsed, dict):
        return None
    cm = _clean_text(str(parsed.get("meaning_in_context") or parsed.get("context_meaning_ar") or ""))
    if not cm:
        return None
    raw_other = parsed.get("other_meanings")
    if raw_other is None:
        raw_other = parsed.get("other_meanings_ar")
    om_list, om_joined = _normalize_other_meanings(raw_other, cm)
    dl = _normalize_display_lemma(str(parsed.get("display_lemma") or parsed.get("lemma") or ""))
    if is_vor_sich_hin_expression(clean_word) and (dl.lower().startswith("vor|") or "vor sich" not in dl.lower()):
        dl = clean_word.rstrip(".,!?;:")
    if is_poisoned_literal_translation(clean_word, cm, dl):
        return None
    return {
        "display_lemma": dl,
        "lemma": dl,
        "meaning_in_context": cm,
        "context_meaning_ar": cm,
        "other_meanings": om_list,
        "other_meanings_ar": om_joined,
    }


def _build_quick_translate_result(
    text: str,
    source_lang: str,
    target_lang: str,
    meaning_ar: str = "",
    other_meanings: Optional[List[str]] = None,
    other_meanings_ar: str = "",
    display_lemma: str = "",
    save_word: str = "",
    case_tag: str = "",
    pronominal_note: str = "",
    surface_form: str = "",
    is_contextual: bool = False,
    cached: bool = False,
    provider: str = "fallback",
    source: str = "unavailable",
    elapsed_ms: int = 0,
) -> Dict[str, Any]:
    om_list = list(other_meanings or [])
    om_joined = other_meanings_ar or " • ".join(om_list)
    parsed = parse_canonical_lemma_fields(display_lemma, text) if display_lemma else {
        "save_word": text,
        "case_tag": "",
        "pronominal_note": "",
        "surface_form": text,
        "display_lemma": "",
    }
    final_save_word = save_word or parsed["save_word"] or text
    final_case_tag = case_tag or parsed["case_tag"]
    final_pronom_note = pronominal_note or parsed["pronominal_note"]
    final_surface = surface_form or text
    return {
        "text": text,
        "source_lang": source_lang,
        "target_lang": target_lang,
        "translated_text": meaning_ar,
        "arabic_meaning": meaning_ar,
        "meaning_ar": meaning_ar,
        "meaning_in_context": meaning_ar,
        "context_meaning_ar": meaning_ar,
        "other_meanings": om_list,
        "other_meanings_ar": om_joined,
        "display_lemma": display_lemma,
        "lemma": display_lemma,
        "save_word": final_save_word,
        "case_tag": final_case_tag,
        "pronominal_note": final_pronom_note,
        "surface_form": final_surface,
        "is_contextual": is_contextual,
        "cached": cached,
        "provider": provider,
        "source": source,
        "elapsed_ms": elapsed_ms,
    }


def _merge_canonical_target(
    raw_display_lemma: str,
    clean_word: str,
    trimmed_ctx: str,
    local_target: Dict[str, Any],
) -> Dict[str, str]:
    """Merges Groq display_lemma with deterministic local clause resolution cleanly."""
    parsed = parse_canonical_lemma_fields(raw_display_lemma, clean_word, trimmed_ctx)
    if is_idiomatic_german_expression(clean_word):
        clean_disp = clean_word.rstrip(".,!?;:…").strip()
        if parsed["display_lemma"].lower().startswith("vor|") or (is_vor_sich_hin_expression(clean_word) and "vor sich" not in parsed["save_word"].lower()):
            parsed["display_lemma"] = clean_disp
            parsed["save_word"] = clean_disp
    if not local_target.get("matched"):
        return parsed

    local_dl = str(local_target.get("display_lemma") or "")
    local_save = str(local_target.get("save_word") or "")
    local_case = str(local_target.get("case_tag") or "")
    local_pnote = str(local_target.get("pronominal_note") or "")

    raw_low = parsed["save_word"].lower()
    clicked_low = clean_word.lower()
    # Upgrade when Groq missed the prepositional/separable frame (returned raw word, wo-/da- adverb, or bare verb without preposition)
    needs_upgrade = (
        not raw_display_lemma
        or raw_low == clicked_low
        or raw_low in PRONOMINAL_ADVERB_PREPS
        or (local_case and not parsed["case_tag"] and " " not in raw_low)
    )
    if needs_upgrade:
        return {
            "display_lemma": local_dl or raw_display_lemma,
            "save_word": local_save or parsed["save_word"],
            "case_tag": local_case or parsed["case_tag"],
            "pronominal_note": local_pnote or parsed["pronominal_note"],
            "surface_form": clean_word,
        }
    return {
        "display_lemma": parsed["display_lemma"],
        "save_word": parsed["save_word"],
        "case_tag": parsed["case_tag"] or local_case,
        "pronominal_note": parsed["pronominal_note"] or local_pnote,
        "surface_form": clean_word,
    }


async def quick_translate_de_to_ar(
    text: str,
    source_lang: str = "de",
    target_lang: str = "ar",
    context_sentence: str = "",
) -> Dict[str, Any]:
    """
    Zero-Gemini contextual + free-fallback fast translator:
    When `context_sentence` is provided (DE->AR short word/phrase):
      1) Deterministic local prepositional / wo-/da- / separable verb resolution (0ms)
      2) SQLite `context_word_translations` cache by (word + sha256(sentence)) (0ms)
      3) Groq-first (context-aware verb frame + meaning, ZERO Gemini)
      4) Fallback to free SQLite + Google Translate HTTP + MyMemory
    """
    t0 = time.perf_counter()
    clean = _clean_text(_dehyphenate_german_text(text))
    sl = (source_lang or "de").strip().lower()
    tl = (target_lang or "ar").strip().lower()
    if not clean:
        return _build_quick_translate_result("", sl, tl, source="empty")

    trimmed_ctx = _trim_context_around_word(clean, context_sentence, max_len=800)
    word_count = len([w for w in clean.split(" ") if w])
    local_target = (
        resolve_contextual_german_target(clean, trimmed_ctx)
        if (trimmed_ctx and sl == "de" and tl == "ar" and word_count == 1)
        else {"matched": False, "save_word": clean, "case_tag": "", "pronominal_note": "", "display_lemma": "", "surface_form": clean, "ar_hint": ""}
    )

    # Layer 0 (0ms): Curated German idioms, Funktionsverbgefüge & vor-sich-hin patterns
    idiom_hit = (
        lookup_german_idiom(clean)
        if (sl == "de" and tl == "ar" and word_count >= 2 and not local_target.get("matched"))
        else None
    )
    if idiom_hit and idiom_hit.get("arabic"):
        canon_disp = str(idiom_hit.get("display_form") or clean).strip()
        extra_ar = [str(x).strip() for x in (idiom_hit.get("extra_meanings_ar") or []) if str(x).strip()]
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return _build_quick_translate_result(
            clean,
            sl,
            tl,
            meaning_ar=str(idiom_hit["arabic"]),
            other_meanings=extra_ar,
            other_meanings_ar=" • ".join(extra_ar),
            display_lemma=canon_disp,
            save_word=canon_disp,
            surface_form=str(idiom_hit.get("surface_form") or clean),
            is_contextual=bool(trimmed_ctx),
            cached=False,
            provider="idiom_dict",
            source="idiom_dict",
            elapsed_ms=elapsed_ms,
        )

    if trimmed_ctx and sl == "de" and tl == "ar" and 1 <= word_count <= 5:
        ctx_hit = await asyncio.to_thread(get_cached_context_translation, clean, trimmed_ctx)
        # Skip stale cache only if a wo-/da- click previously failed to resolve to the local verb frame
        stale_pronom_cache = bool(
            ctx_hit
            and clean.lower() in PRONOMINAL_ADVERB_PREPS
            and local_target.get("matched")
            and str(ctx_hit.get("lemma") or "").strip().lower() in ("", clean.lower())
        )
        poisoned_ctx_cache = bool(
            ctx_hit
            and is_poisoned_literal_translation(
                clean,
                ctx_hit.get("context_meaning_ar", ""),
                ctx_hit.get("lemma", ""),
            )
        )
        if ctx_hit and not stale_pronom_cache and not poisoned_ctx_cache:
            cm = ctx_hit["context_meaning_ar"]
            om_list, om_joined = _normalize_other_meanings(ctx_hit.get("other_meanings_ar", ""), cm)
            dl_raw = _normalize_display_lemma(ctx_hit.get("lemma", ""))
            merged = _merge_canonical_target(dl_raw, clean, trimmed_ctx, local_target)
            return _build_quick_translate_result(
                clean,
                sl,
                tl,
                meaning_ar=cm,
                other_meanings=om_list,
                other_meanings_ar=om_joined,
                display_lemma=merged["display_lemma"],
                save_word=merged["save_word"],
                case_tag=merged["case_tag"],
                pronominal_note=merged["pronominal_note"],
                surface_form=clean,
                is_contextual=True,
                cached=True,
                provider=ctx_hit["provider"] or "groq",
                source="context_sqlite_cache",
                elapsed_ms=int((time.perf_counter() - t0) * 1000),
            )

        groq_res = await _call_groq_context_meaning(clean, trimmed_ctx)
        if groq_res:
            cm = _clean_text(str(groq_res.get("meaning_in_context") or groq_res.get("context_meaning_ar") or ""))
            if cm:
                raw_om = groq_res.get("other_meanings")
                if raw_om is None:
                    raw_om = groq_res.get("other_meanings_ar", "")
                om_list, om_joined = _normalize_other_meanings(raw_om, cm)
                dl_raw = _normalize_display_lemma(str(groq_res.get("display_lemma") or groq_res.get("lemma") or ""))
                merged = _merge_canonical_target(dl_raw, clean, trimmed_ctx, local_target)
                if not is_poisoned_literal_translation(clean, cm, merged["display_lemma"]):
                    await asyncio.to_thread(
                        save_cached_context_translation,
                        clean,
                        trimmed_ctx,
                        cm,
                        om_joined,
                        merged["display_lemma"],
                        "groq",
                    )
                return _build_quick_translate_result(
                    clean,
                    sl,
                    tl,
                    meaning_ar=cm,
                    other_meanings=om_list,
                    other_meanings_ar=om_joined,
                    display_lemma=merged["display_lemma"],
                    save_word=merged["save_word"],
                    case_tag=merged["case_tag"],
                    pronominal_note=merged["pronominal_note"],
                    surface_form=clean,
                    is_contextual=True,
                    cached=False,
                    provider="groq",
                    source="groq_context",
                    elapsed_ms=int((time.perf_counter() - t0) * 1000),
                )

    lookup_query = (
        str(local_target["save_word"])
        if local_target.get("matched") and local_target.get("save_word")
        else clean
    )

    # Layer 1: SQLite permanent cache
    cached_val = await asyncio.to_thread(get_cached_translation, lookup_query, sl, tl)
    if (
        cached_val
        and not _is_suspicious_short_translation(lookup_query, cached_val)
        and not is_poisoned_literal_translation(lookup_query, cached_val)
    ):
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return _build_quick_translate_result(
            clean,
            sl,
            tl,
            meaning_ar=cached_val,
            display_lemma=str(local_target.get("display_lemma") or ""),
            save_word=str(local_target.get("save_word") or clean),
            case_tag=str(local_target.get("case_tag") or ""),
            pronominal_note=str(local_target.get("pronominal_note") or ""),
            surface_form=clean,
            cached=True,
            provider="fallback",
            source="sqlite_cache",
            elapsed_ms=elapsed_ms,
        )

    translated = ""
    source_used = "unavailable"
    client = _get_http_client()

    # Layer 1b: For German multi-word phrases/idioms without external context, prefer Groq idiomatic lookup
    # before gtx so idioms like 'vor sich hinarbeiten' are never translated word-by-word.
    if (
        sl == "de"
        and tl == "ar"
        and not local_target.get("matched")
        and (is_idiomatic_german_expression(clean) or 2 <= word_count <= 6)
    ):
        groq_idiom = await _call_groq_context_meaning(clean, clean)
        if groq_idiom:
            cm_i = _clean_text(str(groq_idiom.get("meaning_in_context") or groq_idiom.get("context_meaning_ar") or ""))
            if cm_i and not is_poisoned_literal_translation(lookup_query, cm_i):
                raw_om_i = groq_idiom.get("other_meanings")
                if raw_om_i is None:
                    raw_om_i = groq_idiom.get("other_meanings_ar", "")
                om_list_i, om_joined_i = _normalize_other_meanings(raw_om_i, cm_i)
                dl_raw_i = _normalize_display_lemma(str(groq_idiom.get("display_lemma") or groq_idiom.get("lemma") or ""))
                merged_i = _merge_canonical_target(dl_raw_i, clean, clean, local_target)
                await asyncio.to_thread(save_cached_translation, lookup_query, cm_i, sl, tl)
                return _build_quick_translate_result(
                    clean,
                    sl,
                    tl,
                    meaning_ar=cm_i,
                    other_meanings=om_list_i,
                    other_meanings_ar=om_joined_i,
                    display_lemma=merged_i["display_lemma"] or clean,
                    save_word=merged_i["save_word"] or clean,
                    case_tag=merged_i["case_tag"],
                    pronominal_note=merged_i["pronominal_note"],
                    surface_form=clean,
                    is_contextual=False,
                    cached=False,
                    provider="groq",
                    source="groq_idiom",
                    elapsed_ms=int((time.perf_counter() - t0) * 1000),
                )

    # Layer 2 (PRIMARY): Google Translate gtx HTTP (free, zero Gemini, high single-word accuracy)
    try:
        resp = await client.get(
            "https://translate.googleapis.com/translate_a/single",
            params={"client": "gtx", "sl": sl, "tl": tl, "dt": "t", "q": lookup_query},
            timeout=3.5,
        )
        if resp.status_code == 200:
            data = resp.json()
            if isinstance(data, list) and data and isinstance(data[0], list):
                segments = [
                    seg[0]
                    for seg in data[0]
                    if isinstance(seg, list) and seg and isinstance(seg[0], str)
                ]
                cand = _clean_text(html.unescape("".join(segments)))
                if cand and not _is_suspicious_short_translation(lookup_query, cand):
                    translated = cand
                    source_used = "google_translate"
    except Exception as e:
        logger.debug(f"Quick translate gtx failed for {lookup_query[:40]!r}: {e}")

    # Layer 3 (Secondary): clients5 Google Translate HTTP
    if not translated:
        try:
            resp = await client.get(
                "https://clients5.google.com/translate_a/t",
                params={"client": "dict-chrome-ex", "sl": sl, "tl": tl, "q": lookup_query},
                timeout=3.0,
            )
            if resp.status_code == 200:
                data = resp.json()
                cand = ""
                if isinstance(data, list) and data and isinstance(data[0], str):
                    cand = _clean_text(html.unescape(data[0]))
                elif isinstance(data, dict) and isinstance(data.get("sentences"), list):
                    cand = _clean_text(
                        html.unescape(
                            "".join(str(s.get("trans") or "") for s in data["sentences"] if isinstance(s, dict))
                        )
                    )
                if cand and not _is_suspicious_short_translation(lookup_query, cand):
                    translated = cand
                    source_used = "google_clients5"
        except Exception as e:
            logger.debug(f"Quick translate clients5 failed for {lookup_query[:40]!r}: {e}")

    # Layer 4 (Fallback ONLY): MyMemory API guarded by short-word TM sanity validator
    if not translated:
        mymemory_email = (getattr(app_config, "MYMEMORY_EMAIL", "") or "").strip()
        try:
            cand = await _translate_via_mymemory(client, lookup_query, sl, tl, mymemory_email)
            if cand and _is_suspicious_short_translation(lookup_query, cand):
                logger.warning(f"Rejected bloated MyMemory translation for {lookup_query!r}: {cand[:80]!r}")
                cand = ""
            if cand:
                translated = cand
                source_used = "mymemory"
        except Exception as e:
            logger.debug(f"MyMemory translate failed for {lookup_query[:40]!r}: {e}")

    if not translated and local_target.get("matched") and local_target.get("ar_hint"):
        translated = str(local_target["ar_hint"])
        source_used = "local_valency"

    if translated:
        if not is_poisoned_literal_translation(lookup_query, translated):
            await asyncio.to_thread(save_cached_translation, lookup_query, translated, sl, tl)
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return _build_quick_translate_result(
            clean,
            sl,
            tl,
            meaning_ar=translated,
            display_lemma=str(local_target.get("display_lemma") or ""),
            save_word=str(local_target.get("save_word") or clean),
            case_tag=str(local_target.get("case_tag") or ""),
            pronominal_note=str(local_target.get("pronominal_note") or ""),
            surface_form=clean,
            cached=False,
            provider="fallback",
            source=source_used,
            elapsed_ms=elapsed_ms,
        )

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    return _build_quick_translate_result(
        clean,
        sl,
        tl,
        display_lemma=str(local_target.get("display_lemma") or ""),
        save_word=str(local_target.get("save_word") or clean),
        case_tag=str(local_target.get("case_tag") or ""),
        pronominal_note=str(local_target.get("pronominal_note") or ""),
        surface_form=clean,
        source="unavailable",
        elapsed_ms=elapsed_ms,
    )


async def translate_text_fast(
    text: str, source_lang: str = "de", target_lang: str = "ar"
) -> Dict[str, Any]:
    return await quick_translate_de_to_ar(text, source_lang=source_lang, target_lang=target_lang)


async def get_or_create_tts_audio(
    text: str, lang: str = "de", voice: str = "default", rate: str = "1.0"
) -> Dict[str, Any]:
    """
    Returns path to disk-cached audio/mpeg file for German ('de') or Arabic ('ar') text,
    fetching non-blocking MP3 bytes via free Google Translate TTS on first miss and
    caching permanently in tts_cache/ (ZERO Gemini API calls).
    """
    norm_lang = normalize_tts_lang(lang)
    clean = clean_arabic_tts_text(text) if norm_lang == "ar" else _clean_text(text)
    if not clean:
        clean = _clean_text(text)
    if not clean:
        raise ValueError("Text is required for TTS")

    TTS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    digest = get_tts_cache_key(clean, lang=norm_lang, voice=voice, rate=rate)
    target_path = TTS_CACHE_DIR / f"{digest}.mp3"

    if target_path.exists() and target_path.stat().st_size > 128:
        return {"path": target_path, "cached": True, "digest": digest, "lang": norm_lang}

    chunks = _chunk_tts_text(clean, max_len=180)
    client = _get_http_client()
    audio_parts: List[bytes] = []

    for chunk in chunks:
        resp = await client.get(
            "https://translate.google.com/translate_tts",
            params={
                "ie": "UTF-8",
                "client": "tw-ob",
                "tl": norm_lang,
                "q": chunk,
            },
            timeout=4.5,
        )
        if resp.status_code != 200 or not resp.content:
            raise RuntimeError(f"TTS upstream error: HTTP {resp.status_code}")
        audio_parts.append(resp.content)

    audio_bytes = b"".join(audio_parts)
    if len(audio_bytes) < 64:
        raise RuntimeError("TTS upstream returned empty audio")

    tmp_path = TTS_CACHE_DIR / f".{digest}.{os.getpid()}.tmp"
    tmp_path.write_bytes(audio_bytes)
    tmp_path.replace(target_path)
    return {"path": target_path, "cached": False, "digest": digest, "lang": norm_lang}
