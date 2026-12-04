import os
import random
import threading
import time
from contextlib import contextmanager
from typing import Dict, Iterator, List, Optional, Tuple

DEFAULT_COOLDOWN_SECONDS = 55.0
PER_DAY_MODEL_COOLDOWN_SECONDS = 600.0
MODEL_UNAVAILABLE_COOLDOWN_SECONDS = 50.0
RATE_LIMIT_ARABIC_MSG = (
    "⏳ وصلنا للحد المجاني المؤقت للطلبات (15 طلب/دقيقة). "
    "انتظر بضع ثوانٍ ثم اضغط إعادة المحاولة."
)
SERVICE_UNAVAILABLE_ARABIC_MSG = (
    "⏳ يوجد ضغط مؤقت على خوادم الذكاء الاصطناعي حالياً. اضغط إعادة المحاولة."
)

_LOCK = threading.Lock()
_PAIR_COOLDOWN_UNTIL: Dict[Tuple[str, str], float] = {}
_KEY_COOLDOWN_UNTIL: Dict[str, float] = {}
_MODEL_COOLDOWN_UNTIL: Dict[str, float] = {}
_ACTIVE_LIVE_REQUESTS = 0
_LAST_LIVE_REQUEST_TS = 0.0
_LAST_USED_MODEL_TLS = threading.local()


def set_last_used_model(model_name: Optional[str]) -> None:
    _LAST_USED_MODEL_TLS.model = model_name or ""


def get_last_used_model() -> str:
    return getattr(_LAST_USED_MODEL_TLS, "model", "") or ""


class GeminiRateLimitError(Exception):
    """Raised when all configured Gemini keys/models are rate-limited (429)."""

    def __init__(self, message: str = RATE_LIMIT_ARABIC_MSG):
        super().__init__(message)


def parse_configured_keys(primary_override: Optional[str] = None) -> List[str]:
    """
    Resolves deduplicated Gemini API keys from GEMINI_API_KEYS (comma-separated)
    and GEMINI_API_KEY. If primary_override is explicitly '' (e.g. unit-test patch),
    returns [] so missing-key fallback tests work deterministically.
    """
    if primary_override is not None and str(primary_override).strip() == "":
        return []

    raw_candidates: List[str] = []
    if primary_override:
        raw_candidates.append(str(primary_override).strip())

    multi_env = os.getenv("GEMINI_API_KEYS", "")
    if multi_env:
        raw_candidates.extend(multi_env.split(","))

    single_env = os.getenv("GEMINI_API_KEY", "")
    if single_env:
        raw_candidates.append(single_env)

    keys: List[str] = []
    seen = set()
    for candidate in raw_candidates:
        cleaned = str(candidate or "").strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            keys.append(cleaned)
    return keys


def mask_key(api_key: str) -> str:
    s = str(api_key or "").strip()
    if len(s) <= 8:
        return "***"
    return f"{s[:4]}...{s[-4:]}"


def is_rate_limit_error(err_or_text: object) -> bool:
    s = str(err_or_text or "").upper()
    return "429" in s or "RESOURCE_EXHAUSTED" in s or "QUOTA" in s or "RATE LIMIT" in s


def is_model_unavailable_error(err_or_text: object) -> bool:
    s = str(err_or_text or "").upper()
    return any(
        tok in s
        for tok in (
            "503",
            "UNAVAILABLE",
            "HIGH DEMAND",
            "504",
            "DEADLINE_EXCEEDED",
            "TIMED OUT",
            "TIMEOUT",
            "READTIMEOUT",
            "CONNECTTIMEOUT",
            "CONNECTERROR",
            "404",
            "NOT_FOUND",
        )
    )


def mark_model_unavailable(
    model_name: Optional[str],
    cooldown_seconds: float = MODEL_UNAVAILABLE_COOLDOWN_SECONDS,
) -> None:
    """Places an unhealthy/overloaded model (503/504/timeout) into global cooldown across all keys."""
    if not model_name:
        return
    now = time.monotonic()
    with _LOCK:
        _MODEL_COOLDOWN_UNTIL[model_name] = max(
            _MODEL_COOLDOWN_UNTIL.get(model_name, 0.0),
            now + cooldown_seconds,
        )


def mark_rate_limited(
    api_key: str,
    model_name: Optional[str] = None,
    err_or_text: object = "",
    cooldown_seconds: float = DEFAULT_COOLDOWN_SECONDS,
) -> None:
    """Places a rate-limited key/model pair into an in-memory cooldown."""
    if not api_key:
        return
    now = time.monotonic()
    err_str = str(err_or_text or "")
    is_daily = "PerDay" in err_str or "GenerateRequestsPerDay" in err_str
    with _LOCK:
        if model_name:
            dur = PER_DAY_MODEL_COOLDOWN_SECONDS if is_daily else cooldown_seconds
            _PAIR_COOLDOWN_UNTIL[(api_key, model_name)] = max(
                _PAIR_COOLDOWN_UNTIL.get((api_key, model_name), 0.0),
                now + dur,
            )
        if not is_daily:
            _KEY_COOLDOWN_UNTIL[api_key] = max(
                _KEY_COOLDOWN_UNTIL.get(api_key, 0.0),
                now + cooldown_seconds,
            )


def get_available_key_model_pairs(
    keys: List[str],
    models: List[str],
) -> List[Tuple[str, str]]:
    """
    Returns healthy (key, model) pairs ordered so each healthy model rotates through
    healthy keys first without retrying keys/models currently in cooldown.
    """
    if not keys or not models:
        return []
    now = time.monotonic()
    pairs: List[Tuple[str, str]] = []
    with _LOCK:
        for model_name in models:
            if now < _MODEL_COOLDOWN_UNTIL.get(model_name, 0.0):
                continue
            for api_key in keys:
                pair_until = _PAIR_COOLDOWN_UNTIL.get((api_key, model_name), 0.0)
                key_until = _KEY_COOLDOWN_UNTIL.get(api_key, 0.0)
                if now >= pair_until and now >= key_until:
                    pairs.append((api_key, model_name))
    return pairs


def clear_cooldowns() -> None:
    """Resets all key/model cooldowns and live priority state (primarily for tests)."""
    global _ACTIVE_LIVE_REQUESTS, _LAST_LIVE_REQUEST_TS
    with _LOCK:
        _PAIR_COOLDOWN_UNTIL.clear()
        _KEY_COOLDOWN_UNTIL.clear()
        _MODEL_COOLDOWN_UNTIL.clear()
        _ACTIVE_LIVE_REQUESTS = 0
        _LAST_LIVE_REQUEST_TS = 0.0


@contextmanager
def live_request_guard() -> Iterator[None]:
    """Marks an active user-interactive request so background batching yields immediately."""
    global _ACTIVE_LIVE_REQUESTS, _LAST_LIVE_REQUEST_TS
    with _LOCK:
        _ACTIVE_LIVE_REQUESTS += 1
        _LAST_LIVE_REQUEST_TS = time.monotonic()
    try:
        yield
    finally:
        with _LOCK:
            _ACTIVE_LIVE_REQUESTS = max(0, _ACTIVE_LIVE_REQUESTS - 1)
            _LAST_LIVE_REQUEST_TS = time.monotonic()


def is_live_priority_active(grace_seconds: float = 6.0) -> bool:
    """Returns True while a live interactive AI request is running or just finished."""
    now = time.monotonic()
    with _LOCK:
        if _ACTIVE_LIVE_REQUESTS > 0:
            return True
        if _LAST_LIVE_REQUEST_TS > 0.0 and (now - _LAST_LIVE_REQUEST_TS) < grace_seconds:
            return True
        return False


def generate_with_key_rotation(
    primary_key: Optional[str],
    models: List[str],
    client_factory,
    *,
    contents: object,
    config: object,
    config_builder=None,
    logger_obj=None,
    raise_on_rate_limit: bool = False,
) -> Tuple[Optional[str], Optional[Exception]]:
    """
    Rotates across configured Gemini API keys and candidate models, skipping any
    key/model pair in cooldown and immediately cooling down + rotating on 429 & 503 errors.
    If all models are simultaneously in cooldown, performs 1 brief jittered retry on
    the least-recently-failed model so transient demand spikes never dead-end.
    """
    keys = parse_configured_keys(primary_key)
    if not keys:
        return None, None

    pairs = get_available_key_model_pairs(keys, models)
    allow_cooled_fallback = False
    if not pairs:
        now = time.monotonic()
        has_uncooled_key = any(now >= _KEY_COOLDOWN_UNTIL.get(k, 0.0) for k in keys)
        if has_uncooled_key and models:
            earliest_model = min(models, key=lambda m: _MODEL_COOLDOWN_UNTIL.get(m, 0.0))
            pairs = [
                (k, earliest_model)
                for k in keys
                if now >= _KEY_COOLDOWN_UNTIL.get(k, 0.0)
                and now >= _PAIR_COOLDOWN_UNTIL.get((k, earliest_model), 0.0)
            ]
            if pairs:
                allow_cooled_fallback = True
                time.sleep(0.8 + random.uniform(0.0, 0.4))
                with _LOCK:
                    _MODEL_COOLDOWN_UNTIL.pop(earliest_model, None)
        if not pairs:
            if raise_on_rate_limit:
                raise GeminiRateLimitError()
            return None, GeminiRateLimitError()

    last_err: Optional[Exception] = None
    saw_rate_limit = False

    def _try_pair(api_key: str, model_name: str) -> Optional[str]:
        client = client_factory(api_key)
        eff_config = config_builder(model_name) if callable(config_builder) else config
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=contents,
                config=eff_config,
            )
            return getattr(resp, "text", None) if resp else None
        except Exception as cfg_err:
            err_upper = str(cfg_err or "").upper()
            if (
                ("400" in err_upper or "INVALID_ARGUMENT" in err_upper)
                and "THINKING" in err_upper
                and eff_config is not None
                and getattr(eff_config, "thinking_config", None) is not None
            ):
                cloned = eff_config.model_copy(update={"thinking_config": None})
                resp = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                    config=cloned,
                )
                return getattr(resp, "text", None) if resp else None
            raise

    for api_key, model_name in pairs:
        now = time.monotonic()
        with _LOCK:
            if (
                now < _PAIR_COOLDOWN_UNTIL.get((api_key, model_name), 0.0)
                or now < _KEY_COOLDOWN_UNTIL.get(api_key, 0.0)
                or (not allow_cooled_fallback and now < _MODEL_COOLDOWN_UNTIL.get(model_name, 0.0))
            ):
                continue
        try:
            text = _try_pair(api_key, model_name)
            if text:
                set_last_used_model(model_name)
                return text, None
        except Exception as err:
            last_err = err
            if is_rate_limit_error(err):
                saw_rate_limit = True
                mark_rate_limited(api_key, model_name, err)
                if logger_obj:
                    logger_obj.warning(
                        f"Gemini 429 on key={mask_key(api_key)} model={model_name}; rotating immediately."
                    )
            elif is_model_unavailable_error(err):
                mark_model_unavailable(model_name)
                if logger_obj:
                    logger_obj.warning(
                        f"Gemini unavailable ({type(err).__name__}) on model={model_name}; cooling model for {MODEL_UNAVAILABLE_COOLDOWN_SECONDS:.0f}s."
                    )
            else:
                if logger_obj:
                    logger_obj.warning(
                        f"Gemini failed on key={mask_key(api_key)} model={model_name}: {err}"
                    )
            continue

    # Final brief jittered recovery retry on least-recently-failed model when all failed with 503/504
    if last_err and not saw_rate_limit and is_model_unavailable_error(last_err) and not allow_cooled_fallback:
        now = time.monotonic()
        retry_candidates = [m for m in models if any(now >= _KEY_COOLDOWN_UNTIL.get(k, 0.0) for k in keys)]
        if retry_candidates:
            best_model = min(retry_candidates, key=lambda m: _MODEL_COOLDOWN_UNTIL.get(m, 0.0))
            best_key = next((k for k in keys if now >= _KEY_COOLDOWN_UNTIL.get(k, 0.0)), keys[0])
            time.sleep(0.8 + random.uniform(0.0, 0.4))
            try:
                text = _try_pair(best_key, best_model)
                if text:
                    with _LOCK:
                        _MODEL_COOLDOWN_UNTIL.pop(best_model, None)
                    set_last_used_model(best_model)
                    return text, None
            except Exception as retry_err:
                last_err = retry_err

    if saw_rate_limit:
        rl_err = GeminiRateLimitError()
        if raise_on_rate_limit:
            raise rl_err
        return None, rl_err
    return None, last_err

