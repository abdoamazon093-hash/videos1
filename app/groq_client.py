"""Shared Groq API client with rate-limit header tracking, RPD/TPM cooldowns, and active model rotation."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import threading
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import httpx

logger = logging.getLogger("groq_client")

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"

# Verified active chat models on Groq (excluding deprecated/unavailable llama-3.3-70b-versatile)
DEFAULT_GROQ_RICH_MODELS: Tuple[str, ...] = (
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-20b",
)

DEFAULT_GROQ_FAST_MODELS: Tuple[str, ...] = (
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
)

_STATE_LOCK = threading.Lock()
_MODEL_STATE: Dict[str, Dict[str, Any]] = {}

_RE_DURATION_PART = re.compile(r"(\d+(?:\.\d+)?)\s*(ms|h|m|s)", re.IGNORECASE)


class GroqCallError(RuntimeError):
    """Structured Groq failure carrying HTTP status, retry_after_sec, and limit_type."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 502,
        retry_after_sec: float = 0.0,
        limit_type: str = "error",
        model: str = "",
    ) -> None:
        super().__init__(message)
        self.status_code = int(status_code)
        self.retry_after_sec = max(0.0, float(retry_after_sec or 0.0))
        self.limit_type = str(limit_type or "error")
        self.model = str(model or "")


def reset_groq_cooldowns() -> None:
    """Clears in-memory model cooldown state (useful for unit tests)."""
    with _STATE_LOCK:
        _MODEL_STATE.clear()


def parse_groq_reset_duration(raw: Any) -> float:
    """Parses Groq duration strings ('134ms', '12.5s', '5m30s', '24h0m0s', '864') into seconds."""
    s = str(raw or "").strip()
    if not s:
        return 0.0
    if re.fullmatch(r"\d+(?:\.\d+)?", s):
        try:
            return max(0.0, float(s))
        except ValueError:
            return 0.0
    total = 0.0
    matched = False
    for num_s, unit in _RE_DURATION_PART.findall(s):
        matched = True
        val = float(num_s)
        u = unit.lower()
        if u == "ms":
            total += val / 1000.0
        elif u == "s":
            total += val
        elif u == "m":
            total += val * 60.0
        elif u == "h":
            total += val * 3600.0
    return max(0.0, total) if matched else 0.0


def strip_json_fences(raw_text: str) -> str:
    txt = re.sub(r"<think>.*?</think>", "", str(raw_text or ""), flags=re.S | re.I).strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt, flags=re.I)
        txt = re.sub(r"\s*```$", "", txt)
    return txt.strip()


def _dedupe_models(models: Sequence[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for m in models:
        c = str(m or "").strip()
        if c and c not in seen:
            seen.add(c)
            out.append(c)
    return out


def _get_header_ci(headers: Any, name: str) -> str:
    if not headers:
        return ""
    target = name.lower()
    for k, v in headers.items():
        if str(k).lower() == target:
            return str(v or "").strip()
    return ""


def _parse_int_opt(val: str) -> Optional[int]:
    if not val:
        return None
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return None


def _classify_429(headers: Any, body_text: str) -> Tuple[str, float]:
    """Classifies 429 into ('daily'|'tpm', cooldown_seconds)."""
    retry_after = parse_groq_reset_duration(_get_header_ci(headers, "retry-after"))
    reset_req = parse_groq_reset_duration(_get_header_ci(headers, "x-ratelimit-reset-requests"))
    reset_tok = parse_groq_reset_duration(_get_header_ci(headers, "x-ratelimit-reset-tokens"))
    rem_req = _parse_int_opt(_get_header_ci(headers, "x-ratelimit-remaining-requests"))
    low_body = (body_text or "").lower()

    is_daily = (
        "requests per day" in low_body
        or "tokens per day" in low_body
        or "(rpd)" in low_body
        or "(tpd)" in low_body
        or (rem_req == 0 and (retry_after > 90.0 or reset_req > 120.0))
    )
    if is_daily:
        # Cool down locally for up to 30m (or exact retry_after if smaller) so other models are used directly
        wait_s = max(60.0, min(1800.0, retry_after or reset_req or 900.0))
        return "daily", wait_s

    # Transient TPM / RPM rate limit
    wait_s = retry_after or reset_tok or 8.0
    wait_s = max(2.0, min(65.0, wait_s + 0.35))
    return "tpm", wait_s


def _record_success_headers(model: str, headers: Any, now: float) -> None:
    rem_req = _parse_int_opt(_get_header_ci(headers, "x-ratelimit-remaining-requests"))
    rem_tok = _parse_int_opt(_get_header_ci(headers, "x-ratelimit-remaining-tokens"))
    reset_req = parse_groq_reset_duration(_get_header_ci(headers, "x-ratelimit-reset-requests"))
    reset_tok = parse_groq_reset_duration(_get_header_ci(headers, "x-ratelimit-reset-tokens"))

    with _STATE_LOCK:
        st = _MODEL_STATE.setdefault(model, {})
        st["remaining_requests"] = rem_req
        st["remaining_tokens"] = rem_tok
        st["tokens_reset_at"] = now + reset_tok if reset_tok > 0 else now
        st["last_success_at"] = now
        if rem_req is not None and rem_req <= 0:
            # Exhausted RPD right on this call -> proactively cool down so next call skips immediately
            cool = max(60.0, min(1800.0, reset_req or 900.0))
            st["cooldown_until"] = now + cool
            st["limit_type"] = "daily"
        else:
            st["cooldown_until"] = 0.0
            st["limit_type"] = ""


def _record_failure_status(model: str, status_code: int, headers: Any, body_text: str, now: float) -> Tuple[str, float]:
    with _STATE_LOCK:
        st = _MODEL_STATE.setdefault(model, {})
        if status_code in (404, 410) or "model_not_found" in (body_text or "").lower():
            st["cooldown_until"] = now + 3600.0
            st["limit_type"] = "not_found"
            return "not_found", 3600.0
        if status_code == 429:
            ltype, wait_s = _classify_429(headers, body_text)
            st["cooldown_until"] = now + wait_s
            st["limit_type"] = ltype
            if ltype == "daily":
                st["remaining_requests"] = 0
            return ltype, wait_s
        if status_code >= 500:
            st["cooldown_until"] = now + 6.0
            st["limit_type"] = "server"
            return "server", 6.0
        return "error", 0.0


def _pick_ordered_candidates(
    models: Sequence[str],
    now: float,
    *,
    min_tokens_headroom: int = 1800,
) -> Tuple[List[str], float, str]:
    """
    Returns (immediate_models, earliest_tpm_wait_sec, blocking_limit_type).
    Models with ample TPM & RPD come first; low-TPM models come after; cooled models are skipped.
    """
    ready_primary: List[str] = []
    ready_low_tpm: List[str] = []
    earliest_tpm_wait = 0.0
    saw_daily_only = False

    with _STATE_LOCK:
        for m in models:
            st = _MODEL_STATE.get(m) or {}
            cd_until = float(st.get("cooldown_until") or 0.0)
            ltype = str(st.get("limit_type") or "")
            if cd_until > now:
                rem = cd_until - now
                if ltype in ("tpm", "server"):
                    if earliest_tpm_wait <= 0.0 or rem < earliest_tpm_wait:
                        earliest_tpm_wait = rem
                elif ltype == "daily":
                    saw_daily_only = True
                continue
            rem_tok = st.get("remaining_tokens")
            tok_reset_at = float(st.get("tokens_reset_at") or 0.0)
            if rem_tok is not None and rem_tok < min_tokens_headroom and tok_reset_at > now:
                ready_low_tpm.append(m)
            else:
                ready_primary.append(m)

    ordered = ready_primary + ready_low_tpm
    if ordered:
        return ordered, 0.0, ""
    if earliest_tpm_wait > 0.0:
        return [], earliest_tpm_wait, "tpm"
    return [], (900.0 if saw_daily_only else 10.0), ("daily" if saw_daily_only else "unavailable")


def get_groq_pool_status(models: Sequence[str] = DEFAULT_GROQ_RICH_MODELS) -> Dict[str, Any]:
    """Returns non-secret per-model health/cooldown summary."""
    now = time.monotonic()
    items = []
    with _STATE_LOCK:
        for m in _dedupe_models(models):
            st = _MODEL_STATE.get(m) or {}
            rem_cd = max(0.0, float(st.get("cooldown_until") or 0.0) - now)
            items.append({
                "model": m,
                "cooldown_sec": round(rem_cd, 1),
                "limit_type": st.get("limit_type") or "",
                "remaining_requests": st.get("remaining_requests"),
                "remaining_tokens": st.get("remaining_tokens"),
            })
    return {"models": items}


def _build_payload(
    model: str,
    messages: List[Dict[str, str]],
    *,
    temperature: float,
    max_tokens: Optional[int],
    include_reasoning_effort: bool = True,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "response_format": {"type": "json_object"},
    }
    if max_tokens is not None:
        payload["max_tokens"] = int(max_tokens)
    if include_reasoning_effort and "gpt-oss" in model.lower():
        payload["reasoning_effort"] = "low"
    return payload


def _parse_chat_json_body(resp: httpx.Response) -> Optional[Dict[str, Any]]:
    body = resp.json()
    raw_content = (
        (body.get("choices") or [{}])[0]
        .get("message", {})
        .get("content", "")
    )
    parsed = json.loads(strip_json_fences(raw_content))
    if isinstance(parsed, dict) and parsed:
        return parsed
    return None


def post_groq_chat_json(
    api_key: str,
    messages: List[Dict[str, str]],
    *,
    models: Sequence[str] = DEFAULT_GROQ_RICH_MODELS,
    temperature: float = 0.2,
    timeout_sec: float = 20.0,
    max_tokens: Optional[int] = None,
    min_tokens_headroom: int = 1800,
    max_inline_wait_sec: float = 18.0,
) -> Dict[str, Any]:
    """
    Synchronous Groq JSON chat call with smart multi-model rotation, header-driven
    TPM/RPD cooldowns, and bounded inline retry on short TPM pauses.
    """
    if not api_key:
        raise GroqCallError("مفتاح Groq غير مضبوط في ملف البيئة (.env).", status_code=503, limit_type="no_key")

    cand_models = _dedupe_models(models) or list(DEFAULT_GROQ_RICH_MODELS)
    deadline = time.monotonic() + max(timeout_sec, max_inline_wait_sec + timeout_sec)
    last_status = 502
    last_err = "Groq request failed"
    last_retry = 0.0
    last_limit_type = "error"

    with httpx.Client(timeout=httpx.Timeout(timeout_sec, connect=4.0)) as client:
        for _cycle in range(2):
            now = time.monotonic()
            candidates, wait_sec, block_type = _pick_ordered_candidates(
                cand_models, now, min_tokens_headroom=min_tokens_headroom
            )
            if not candidates:
                if block_type == "tpm" and 0.0 < wait_sec <= max_inline_wait_sec and (now + wait_sec) < deadline:
                    time.sleep(min(wait_sec + 0.2, max_inline_wait_sec))
                    candidates, wait_sec, block_type = _pick_ordered_candidates(
                        cand_models, time.monotonic(), min_tokens_headroom=min_tokens_headroom
                    )
                if not candidates:
                    msg = (
                        "تم بلوغ الحد اليومي المؤقت لطلبات Groq (RPD)."
                        if block_type == "daily"
                        else "تم بلوغ الحد المؤقت لطلبات Groq، جاري التهدئة تلقائياً."
                    )
                    raise GroqCallError(
                        msg,
                        status_code=429 if block_type in ("tpm", "daily") else 503,
                        retry_after_sec=wait_sec,
                        limit_type=block_type,
                    )

            for model in candidates:
                # Respect short token-window reset on low-TPM models when headroom is tight
                with _STATE_LOCK:
                    st = _MODEL_STATE.get(model) or {}
                    rem_tok = st.get("remaining_tokens")
                    tok_reset_at = float(st.get("tokens_reset_at") or 0.0)
                if rem_tok is not None and rem_tok < min_tokens_headroom:
                    tok_wait = tok_reset_at - time.monotonic()
                    if 0.0 < tok_wait <= min(8.0, max_inline_wait_sec):
                        time.sleep(tok_wait + 0.15)

                include_re = True
                for _re_try in range(2):
                    try:
                        resp = client.post(
                            GROQ_CHAT_URL,
                            headers={
                                "Authorization": f"Bearer {api_key}",
                                "Content-Type": "application/json",
                            },
                            json=_build_payload(
                                model,
                                messages,
                                temperature=temperature,
                                max_tokens=max_tokens,
                                include_reasoning_effort=include_re,
                            ),
                        )
                        now_after = time.monotonic()
                        if resp.status_code == 200:
                            parsed = _parse_chat_json_body(resp)
                            _record_success_headers(model, resp.headers, now_after)
                            if parsed is not None:
                                return parsed
                            last_err = "Empty JSON from Groq"
                            break

                        body_txt = resp.text[:400]
                        if resp.status_code == 400 and include_re and "reasoning_effort" in body_txt.lower():
                            include_re = False
                            continue

                        ltype, cool_s = _record_failure_status(model, resp.status_code, resp.headers, body_txt, now_after)
                        if resp.status_code == 429:
                            last_status = 429
                            last_retry = cool_s
                            last_limit_type = ltype
                            last_err = (
                                "تم بلوغ الحد اليومي المؤقت لطلبات Groq (RPD)."
                                if ltype == "daily"
                                else "تم بلوغ الحد المؤقت لطلبات Groq، جاري التهدئة تلقائياً."
                            )
                        else:
                            last_status = 502 if resp.status_code >= 500 else resp.status_code
                            last_err = f"Groq HTTP {resp.status_code}"
                        break
                    except Exception as exc:
                        last_err = f"{type(exc).__name__}: {exc}"
                        break

            # If we hit 429 on this pass, see if a short TPM wait allows a second pass
            if last_status == 429 and max_inline_wait_sec > 0:
                _, next_wait, next_block = _pick_ordered_candidates(
                    cand_models, time.monotonic(), min_tokens_headroom=min_tokens_headroom
                )
                if next_block == "tpm" and 0.0 < next_wait <= max_inline_wait_sec and (time.monotonic() + next_wait) < deadline:
                    time.sleep(next_wait + 0.2)
                    continue
            break

    if last_status == 429:
        raise GroqCallError(
            last_err,
            status_code=429,
            retry_after_sec=last_retry or 12.0,
            limit_type=last_limit_type or "tpm",
        )
    raise GroqCallError(last_err, status_code=last_status, limit_type=last_limit_type)


async def async_post_groq_chat_json(
    client: httpx.AsyncClient,
    api_key: str,
    messages: List[Dict[str, str]],
    *,
    models: Sequence[str] = DEFAULT_GROQ_FAST_MODELS,
    temperature: float = 0.1,
    timeout_sec: float = 6.5,
    max_tokens: Optional[int] = None,
    min_tokens_headroom: int = 900,
) -> Optional[Dict[str, Any]]:
    """
    Async non-throwing Groq JSON helper for interactive lookups & passage translation.
    Skips dead/exhausted models automatically via the shared cooldown registry.
    """
    if not api_key:
        return None
    cand_models = _dedupe_models(models) or list(DEFAULT_GROQ_FAST_MODELS)
    candidates, _, _ = _pick_ordered_candidates(
        cand_models, time.monotonic(), min_tokens_headroom=min_tokens_headroom
    )
    if not candidates:
        return None

    for model in candidates:
        include_re = True
        for _ in range(2):
            try:
                resp = await client.post(
                    GROQ_CHAT_URL,
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json=_build_payload(
                        model,
                        messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        include_reasoning_effort=include_re,
                    ),
                    timeout=httpx.Timeout(timeout_sec, connect=2.0),
                )
                now_after = time.monotonic()
                if resp.status_code == 200:
                    _record_success_headers(model, resp.headers, now_after)
                    parsed = _parse_chat_json_body(resp)
                    if parsed is not None:
                        return parsed
                    break
                body_txt = resp.text[:400]
                if resp.status_code == 400 and include_re and "reasoning_effort" in body_txt.lower():
                    include_re = False
                    continue
                _record_failure_status(model, resp.status_code, resp.headers, body_txt, now_after)
                logger.debug("Groq model %s returned HTTP %s", model, resp.status_code)
                break
            except Exception as exc:
                logger.debug("Groq model %s failed: %s", model, exc)
                break
    return None
