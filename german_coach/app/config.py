import os
from pathlib import Path
from dotenv import load_dotenv

# Base project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load environment variables from .env if present
ENV_PATH = BASE_DIR / ".env"
if ENV_PATH.exists():
    load_dotenv(dotenv_path=ENV_PATH)
else:
    load_dotenv()

# Gemini Configuration
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_API_KEYS: list = [
    k.strip() for k in os.getenv("GEMINI_API_KEYS", "").split(",") if k.strip()
]
if GEMINI_API_KEY and GEMINI_API_KEY not in GEMINI_API_KEYS:
    GEMINI_API_KEYS.insert(0, GEMINI_API_KEY)
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()

# MyMemory Translation API & Groq Whisper STT Configuration
MYMEMORY_EMAIL: str = os.getenv("MYMEMORY_EMAIL", "").strip()
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "").strip()
GROQ_WHISPER_MODEL: str = os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3-turbo").strip()

# OpenAI-compatible Ultra-Fast Inference Hook (auto-uses GROQ_API_KEY when URL points to Groq)
FAST_LLM_BASE_URL: str = os.getenv("FAST_LLM_BASE_URL", "https://api.groq.com/openai/v1").strip()
FAST_LLM_API_KEY: str = os.getenv("FAST_LLM_API_KEY", "").strip() or (
    GROQ_API_KEY if "groq.com" in FAST_LLM_BASE_URL.lower() else ""
)
FAST_LLM_MODEL: str = os.getenv("FAST_LLM_MODEL", "qwen/qwen3.8-27b").strip()

# Telegram Configuration
TELEGRAM_BOT_TOKEN: str = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID: str = os.getenv("TELEGRAM_CHAT_ID", "").strip()

# Database Configuration
_raw_db_path = os.getenv("DB_PATH", "data/german_coach.db").strip()
if os.path.isabs(_raw_db_path):
    DB_PATH = Path(_raw_db_path)
else:
    DB_PATH = BASE_DIR / _raw_db_path

# Backups Directory
BACKUPS_DIR = BASE_DIR / "backups"

# Dynamic Runtime Host/Port & Vocab Tutor Upstream
HOST: str = os.getenv("HOST", "127.0.0.1").strip()
PORT: int = int(os.getenv("PORT", "8085"))
VOCAB_URL: str = (os.getenv("VOCAB_URL") or os.getenv("VOCAB_TUTOR_URL") or "http://127.0.0.1:8096").strip()


def get_env_status() -> dict:
    """Returns the presence status of sensitive configurations without exposing values."""
    return {
        "gemini_api_key_configured": bool(GEMINI_API_KEY),
        "gemini_model": GEMINI_MODEL,
        "fast_llm_configured": bool(FAST_LLM_API_KEY),
        "fast_llm_model": FAST_LLM_MODEL,
        "mymemory_email_configured": bool(MYMEMORY_EMAIL),
        "groq_whisper_enabled": bool(GROQ_API_KEY),
        "whisper_model": GROQ_WHISPER_MODEL,
        "telegram_bot_token_configured": bool(TELEGRAM_BOT_TOKEN),
        "telegram_chat_id_configured": bool(TELEGRAM_CHAT_ID),
        "db_path": str(DB_PATH),
    }
