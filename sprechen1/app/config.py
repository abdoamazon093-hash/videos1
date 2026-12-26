import os
from pathlib import Path
from dotenv import dotenv_values, load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"
if ENV_PATH.is_file():
    load_dotenv(dotenv_path=ENV_PATH)
else:
    load_dotenv()

DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

BACKUPS_DIR = BASE_DIR / "backups"
BACKUPS_DIR.mkdir(parents=True, exist_ok=True)

UPLOADS_DIR = BASE_DIR / "uploads"
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

_raw_db_path = os.getenv("DB_PATH", "").strip()
if not _raw_db_path:
    DB_PATH = DATA_DIR / "vocab_tutor.db"
elif Path(_raw_db_path).is_absolute() or _raw_db_path.startswith(("/", "\\")):
    DB_PATH = Path(_raw_db_path)
else:
    DB_PATH = BASE_DIR / _raw_db_path

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_API_KEYS = [
    k.strip() for k in os.getenv("GEMINI_API_KEYS", "").split(",") if k.strip()
]
if GEMINI_API_KEY and GEMINI_API_KEY not in GEMINI_API_KEYS:
    GEMINI_API_KEYS.insert(0, GEMINI_API_KEY)
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")
MYMEMORY_EMAIL = os.getenv("MYMEMORY_EMAIL", "").strip()
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
if not GROQ_API_KEY:
    for _candidate_env in (BASE_DIR.parent / "german_coach" / ".env", BASE_DIR.parent / ".env"):
        if _candidate_env.is_file():
            try:
                _val = str(dotenv_values(_candidate_env).get("GROQ_API_KEY") or "").strip()
                if _val:
                    GROQ_API_KEY = _val
                    break
            except Exception:
                continue

HOST = os.getenv("HOST", "127.0.0.1")
PORT = int(os.getenv("PORT", "8096"))
ENVIRONMENT = os.getenv("ENVIRONMENT", "production")
COACH_URL = os.getenv("COACH_URL", "http://127.0.0.1:8085")

