import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent

ENV_PATH = BASE_DIR / ".env"
if ENV_PATH.exists():
    load_dotenv(dotenv_path=ENV_PATH)
else:
    load_dotenv()

GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite").strip()

TELEGRAM_BOT_TOKEN: str = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID: str = os.getenv("TELEGRAM_CHAT_ID", "").strip()

_raw_db_path = os.getenv("DB_PATH", "data/english_coach.db").strip()
if os.path.isabs(_raw_db_path):
    DB_PATH = Path(_raw_db_path)
else:
    DB_PATH = BASE_DIR / _raw_db_path

BACKUPS_DIR = BASE_DIR / "backups"
VOCAB_URL = os.getenv("VOCAB_URL", "http://127.0.0.1:8086").strip()


def get_env_status() -> dict:
    return {
        "gemini_api_key_configured": bool(GEMINI_API_KEY),
        "gemini_model": GEMINI_MODEL,
        "telegram_bot_token_configured": bool(TELEGRAM_BOT_TOKEN),
        "telegram_chat_id_configured": bool(TELEGRAM_CHAT_ID),
        "db_path": str(DB_PATH),
    }
