import hashlib
import json
import re
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from app.config import DB_PATH

_WAL_INIT_LOCK = threading.Lock()
_WAL_INITIALIZED_KEYS: set[tuple[str, int]] = set()


def get_db_path() -> Path:
    """Returns the Path to the SQLite database, ensuring its parent directory exists."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return DB_PATH


def get_connection() -> sqlite3.Connection:
    """Creates a connection to SQLite with row factory and foreign keys enabled."""
    db_file = get_db_path()
    conn = sqlite3.connect(str(db_file), timeout=20.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        st = db_file.stat()
        wal_key = (str(db_file.resolve()), int(getattr(st, "st_ino", 0)))
    except OSError:
        wal_key = (str(db_file), 0)
    if wal_key not in _WAL_INITIALIZED_KEYS:
        conn.execute("PRAGMA journal_mode = WAL")
        with _WAL_INIT_LOCK:
            _WAL_INITIALIZED_KEYS.add(wal_key)
    conn.execute("PRAGMA synchronous = NORMAL")
    conn.execute("PRAGMA busy_timeout = 5000")
    return conn


def init_db() -> None:
    """Initializes tables and indexes for German Coach if they do not exist."""
    conn = get_connection()
    try:
        with conn:
            # 1. Corrections History
            conn.execute("""
                CREATE TABLE IF NOT EXISTS corrections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    original_text TEXT NOT NULL,
                    corrected_text TEXT NOT NULL,
                    direct_correction TEXT DEFAULT '',
                    native_version TEXT DEFAULT '',
                    tone TEXT DEFAULT 'du',
                    direct_arabic_meaning TEXT DEFAULT '',
                    native_arabic_meaning TEXT DEFAULT '',
                    level TEXT NOT NULL,
                    explanation TEXT,
                    arabic_translations TEXT DEFAULT '[]',
                    diff_data TEXT DEFAULT '[]',
                    contextual_examples TEXT DEFAULT '[]',
                    created_at TEXT NOT NULL
                );
            """)

            # 2. Grammar Error Logs (for Radar)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS error_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    correction_id INTEGER NOT NULL,
                    category TEXT NOT NULL,
                    error_text TEXT,
                    correction_text TEXT,
                    explanation TEXT,
                    arabic_trap INTEGER DEFAULT 0,
                    rule_tag TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (correction_id) REFERENCES corrections(id) ON DELETE CASCADE
                );
            """)

            # 3. Correction Cache (Sub-5ms instant response for identical sentences)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS correction_cache (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    normalized_key TEXT UNIQUE NOT NULL,
                    level TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
            """)

            # 4. Word Meanings Cache (For Section 2 word click lookups)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS word_meanings_cache (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    word_lower TEXT UNIQUE NOT NULL,
                    german_word TEXT NOT NULL,
                    arabic_meaning TEXT NOT NULL,
                    examples_json TEXT DEFAULT '[]',
                    created_at TEXT NOT NULL
                );
            """)

            # 5. Conversation Turns (Section 3 persistent session)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_sentence TEXT NOT NULL,
                    corrected_german TEXT NOT NULL,
                    arabic_meaning TEXT,
                    is_correct INTEGER DEFAULT 0,
                    summary_ar TEXT,
                    created_at TEXT NOT NULL
                );
            """)

            # 6. Persistent Smart Clips (Section 6 Clipboard)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS clips (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    text TEXT UNIQUE COLLATE NOCASE NOT NULL,
                    arabic_meaning TEXT,
                    label TEXT,
                    grammar_explanation TEXT,
                    examples_json TEXT DEFAULT '[]',
                    synonyms_json TEXT DEFAULT '[]',
                    synonym_meta_json TEXT DEFAULT '',
                    is_open INTEGER DEFAULT 0,
                    is_special INTEGER DEFAULT 0,
                    usage_meta_json TEXT DEFAULT '',
                    preposition_meta_json TEXT DEFAULT '',
                    deep_explain_json TEXT DEFAULT '',
                    surface_form TEXT DEFAULT '',
                    rich_card_json TEXT DEFAULT '',
                    case_tag TEXT DEFAULT '',
                    pronominal_note TEXT DEFAULT '',
                    context_sentence TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
            """)

            # 7. AI Assistant Chat History (Section 3 quick grammar assistant)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS ai_chat (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    question TEXT NOT NULL,
                    answer_ar TEXT NOT NULL,
                    german_highlight TEXT,
                    examples_json TEXT DEFAULT '[]',
                    created_at TEXT NOT NULL
                );
            """)

            # Safe Automated Schema Migration for existing SQLite tables (run before index creation)
            cursor = conn.cursor()
            cursor.execute("PRAGMA table_info(error_logs);")
            existing_err_cols = {row["name"] for row in cursor.fetchall()}
            if "arabic_trap" not in existing_err_cols:
                conn.execute("ALTER TABLE error_logs ADD COLUMN arabic_trap INTEGER DEFAULT 0;")
            if "rule_tag" not in existing_err_cols:
                conn.execute("ALTER TABLE error_logs ADD COLUMN rule_tag TEXT DEFAULT '';")

            cursor.execute("PRAGMA table_info(corrections);")
            existing_corr_cols = {row["name"] for row in cursor.fetchall()}
            for col in ["direct_correction", "native_version", "tone", "direct_arabic_meaning", "native_arabic_meaning"]:
                if col not in existing_corr_cols:
                    conn.execute(f"ALTER TABLE corrections ADD COLUMN {col} TEXT DEFAULT '';")

            cursor.execute("PRAGMA table_info(clips);")
            existing_clip_cols = {row["name"] for row in cursor.fetchall()}
            if "is_special" not in existing_clip_cols:
                conn.execute("ALTER TABLE clips ADD COLUMN is_special INTEGER DEFAULT 0;")
            if "usage_meta_json" not in existing_clip_cols:
                conn.execute("ALTER TABLE clips ADD COLUMN usage_meta_json TEXT DEFAULT '';")
            if "preposition_meta_json" not in existing_clip_cols:
                conn.execute("ALTER TABLE clips ADD COLUMN preposition_meta_json TEXT DEFAULT '';")
            if "deep_explain_json" not in existing_clip_cols:
                conn.execute("ALTER TABLE clips ADD COLUMN deep_explain_json TEXT DEFAULT '';")
            if "synonym_meta_json" not in existing_clip_cols:
                conn.execute("ALTER TABLE clips ADD COLUMN synonym_meta_json TEXT DEFAULT '';")
            if "surface_form" not in existing_clip_cols:
                conn.execute("ALTER TABLE clips ADD COLUMN surface_form TEXT DEFAULT '';")
            if "rich_card_json" not in existing_clip_cols:
                conn.execute("ALTER TABLE clips ADD COLUMN rich_card_json TEXT DEFAULT '';")
            if "case_tag" not in existing_clip_cols:
                conn.execute("ALTER TABLE clips ADD COLUMN case_tag TEXT DEFAULT '';")
            if "pronominal_note" not in existing_clip_cols:
                conn.execute("ALTER TABLE clips ADD COLUMN pronominal_note TEXT DEFAULT '';")
            if "context_sentence" not in existing_clip_cols:
                conn.execute("ALTER TABLE clips ADD COLUMN context_sentence TEXT DEFAULT '';")

            # Indexes for maximum query performance
            conn.execute("CREATE INDEX IF NOT EXISTS idx_corrections_created ON corrections(created_at DESC);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_errors_category ON error_logs(category);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_errors_correction_id ON error_logs(correction_id);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_errors_arabic_trap ON error_logs(arabic_trap);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_correction_cache_key ON correction_cache(normalized_key);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_word_meanings_word ON word_meanings_cache(word_lower);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_turns_id ON turns(id ASC);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_clips_text ON clips(text COLLATE NOCASE);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_ai_chat_id ON ai_chat(id DESC);")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS translation_cache (
                    text_lower TEXT PRIMARY KEY,
                    source_text TEXT NOT NULL,
                    arabic_translation TEXT NOT NULL,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS context_word_translations (
                    cache_key TEXT PRIMARY KEY,
                    word TEXT NOT NULL,
                    sentence_hash TEXT NOT NULL,
                    context_meaning_ar TEXT NOT NULL,
                    other_meanings_ar TEXT DEFAULT '',
                    lemma TEXT DEFAULT '',
                    provider TEXT DEFAULT 'groq',
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                );
                """
            )
    finally:
        conn.close()


def check_db_health() -> bool:
    """Checks whether the database is accessible and working."""
    try:
        conn = get_connection()
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT 1")
            return cursor.fetchone()[0] == 1
        finally:
            conn.close()
    except Exception:
        return False


# ============================================================================
# Phase 1: Core Corrections & History
# ============================================================================

def save_correction(
    original_text: str,
    corrected_text: str,
    level: str,
    explanation: Optional[str] = None,
    arabic_translations: Optional[List[Dict[str, Any]]] = None,
    diff_data: Optional[List[Dict[str, Any]]] = None,
    contextual_examples: Optional[List[str]] = None,
    errors: Optional[List[Dict[str, Any]]] = None,
    direct_correction: Optional[str] = None,
    native_version: Optional[str] = None,
    tone: Optional[str] = "du",
    direct_arabic_meaning: Optional[str] = None,
    native_arabic_meaning: Optional[str] = None,
) -> Dict[str, Any]:
    """Saves a sentence correction and all its classified errors to SQLite."""
    arabic_translations = arabic_translations or []
    diff_data = diff_data or []
    contextual_examples = contextual_examples or []
    errors = errors or []
    direct_corr = direct_correction or corrected_text
    native_ver = native_version or corrected_text
    dir_ar = direct_arabic_meaning or ""
    nat_ar = native_arabic_meaning or ""
    now_iso = datetime.now(timezone.utc).isoformat()

    conn = get_connection()
    try:
        with conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO corrections (
                    original_text, corrected_text, direct_correction, native_version,
                    tone, direct_arabic_meaning, native_arabic_meaning, level, explanation,
                    arabic_translations, diff_data, contextual_examples, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    original_text,
                    corrected_text,
                    direct_corr,
                    native_ver,
                    tone or "du",
                    dir_ar,
                    nat_ar,
                    level.upper(),
                    explanation or "",
                    json.dumps(arabic_translations, ensure_ascii=False),
                    json.dumps(diff_data, ensure_ascii=False),
                    json.dumps(contextual_examples, ensure_ascii=False),
                    now_iso,
                ),
            )
            correction_id = cursor.lastrowid

            for err in errors:
                is_trap = 1 if err.get("arabic_trap") else 0
                r_tag = err.get("rule_tag", "")
                err_text = err.get("original") or err.get("error_text", "")
                corr_text = err.get("correction") or err.get("correction_text", "")
                expl = err.get("explanation_ar") or err.get("explanation", "")
                cat = err.get("category", "grammar")

                cursor.execute(
                    """
                    INSERT INTO error_logs (
                        correction_id, category, error_text, correction_text, explanation,
                        arabic_trap, rule_tag, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        correction_id,
                        cat,
                        err_text,
                        corr_text,
                        expl,
                        is_trap,
                        r_tag,
                        now_iso,
                    ),
                )

        return {
            "id": correction_id,
            "original_text": original_text,
            "corrected_text": corrected_text,
            "direct_correction": direct_corr,
            "native_version": native_ver,
            "tone": tone or "du",
            "direct_arabic_meaning": dir_ar,
            "native_arabic_meaning": nat_ar,
            "level": level.upper(),
            "explanation": explanation or "",
            "arabic_translations": arabic_translations,
            "diff_data": diff_data,
            "contextual_examples": contextual_examples,
            "errors": errors,
            "created_at": now_iso,
        }
    finally:
        conn.close()


def update_correction_details(
    correction_id: int,
    contextual_examples: Optional[List[str]] = None,
) -> None:
    """Updates contextual_examples on an existing corrections row after async Stage 2 completes."""
    if not correction_id:
        return
    conn = get_connection()
    try:
        with conn:
            conn.execute(
                "UPDATE corrections SET contextual_examples = ? WHERE id = ?",
                (json.dumps(contextual_examples or [], ensure_ascii=False), int(correction_id)),
            )
    finally:
        conn.close()


def get_history(limit: int = 20, offset: int = 0) -> List[Dict[str, Any]]:
    """Fetches the latest saved corrections with their categorized errors."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT id, original_text, corrected_text, direct_correction, native_version,
                   tone, direct_arabic_meaning, native_arabic_meaning, level, explanation,
                   arabic_translations, diff_data, contextual_examples, created_at
            FROM corrections
            ORDER BY id DESC
            LIMIT ? OFFSET ?
            """,
            (limit, offset),
        )
        rows = cursor.fetchall()
        result = []

        for row in rows:
            cid = row["id"]
            cursor.execute(
                """
                SELECT id, category, error_text, correction_text, explanation,
                       arabic_trap, rule_tag, created_at
                FROM error_logs
                WHERE correction_id = ?
                ORDER BY id ASC
                """,
                (cid,),
            )
            error_rows = cursor.fetchall()
            errors = [
                {
                    "id": er["id"],
                    "category": er["category"],
                    "error_text": er["error_text"],
                    "correction_text": er["correction_text"],
                    "explanation": er["explanation"],
                    "arabic_trap": bool(er["arabic_trap"]) if "arabic_trap" in er.keys() else False,
                    "rule_tag": er["rule_tag"] if "rule_tag" in er.keys() else "",
                    "created_at": er["created_at"],
                }
                for er in error_rows
            ]

            result.append({
                "id": row["id"],
                "original_text": row["original_text"],
                "corrected_text": row["corrected_text"],
                "direct_correction": row["direct_correction"] if "direct_correction" in row.keys() and row["direct_correction"] else row["corrected_text"],
                "native_version": row["native_version"] if "native_version" in row.keys() and row["native_version"] else row["corrected_text"],
                "tone": row["tone"] if "tone" in row.keys() and row["tone"] else "du",
                "direct_arabic_meaning": row["direct_arabic_meaning"] if "direct_arabic_meaning" in row.keys() else "",
                "native_arabic_meaning": row["native_arabic_meaning"] if "native_arabic_meaning" in row.keys() else "",
                "level": row["level"],
                "explanation": row["explanation"],
                "arabic_translations": json.loads(row["arabic_translations"] or "[]"),
                "diff_data": json.loads(row["diff_data"] or "[]"),
                "contextual_examples": json.loads(row["contextual_examples"] or "[]"),
                "errors": errors,
                "created_at": row["created_at"],
            })
        return result
    finally:
        conn.close()


def get_radar_stats() -> Dict[str, Any]:
    """Computes aggregated grammatical error statistics for the radar chart."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM corrections")
        total_corrections = cursor.fetchone()[0]

        cursor.execute("SELECT COUNT(*) FROM error_logs")
        total_errors = cursor.fetchone()[0]

        # Arabic traps count
        arabic_traps_count = 0
        try:
            cursor.execute("SELECT COUNT(*) FROM error_logs WHERE arabic_trap = 1")
            arabic_traps_count = cursor.fetchone()[0]
        except Exception:
            arabic_traps_count = 0

        # Category Breakdown
        category_breakdown = {"grammar": 0, "logic_l1": 0, "style": 0}
        cursor.execute(
            """
            SELECT category, COUNT(*) as count
            FROM error_logs
            GROUP BY category
            ORDER BY count DESC
            """
        )
        cat_rows = cursor.fetchall()

        categories = []
        for r in cat_rows:
            cat_name = r["category"]
            cat_count = r["count"]
            pct = round((cat_count / total_errors * 100), 1) if total_errors > 0 else 0.0

            if cat_name in category_breakdown:
                category_breakdown[cat_name] = cat_count

            cursor.execute(
                """
                SELECT error_text, correction_text, explanation, rule_tag, arabic_trap
                FROM error_logs
                WHERE category = ?
                ORDER BY id DESC
                LIMIT 3
                """,
                (cat_name,),
            )
            examples = [
                {
                    "error_text": er["error_text"],
                    "correction_text": er["correction_text"],
                    "explanation": er["explanation"],
                    "rule_tag": er["rule_tag"] if "rule_tag" in er.keys() else "",
                    "arabic_trap": bool(er["arabic_trap"]) if "arabic_trap" in er.keys() else False,
                }
                for er in cursor.fetchall()
            ]

            categories.append({
                "category": cat_name,
                "count": cat_count,
                "percentage": pct,
                "recent_examples": examples,
            })

        # Top Rule Tags
        top_rule_tags = []
        try:
            cursor.execute(
                """
                SELECT rule_tag, category, COUNT(*) as cnt
                FROM error_logs
                WHERE rule_tag IS NOT NULL AND rule_tag != ''
                GROUP BY rule_tag
                ORDER BY cnt DESC
                LIMIT 8
                """
            )
            top_rule_tags = [
                {"rule_tag": r["rule_tag"], "category": r["category"], "count": r["cnt"]}
                for r in cursor.fetchall()
            ]
        except Exception:
            top_rule_tags = []

        cursor.execute(
            """
            SELECT level, COUNT(*) as count
            FROM corrections
            GROUP BY level
            """
        )
        level_counts = {r["level"]: r["count"] for r in cursor.fetchall()}

        return {
            "total_corrections": total_corrections,
            "total_errors": total_errors,
            "arabic_traps_count": arabic_traps_count,
            "category_breakdown": category_breakdown,
            "top_rule_tags": top_rule_tags,
            "categories": categories,
            "level_breakdown": level_counts,
        }
    finally:
        conn.close()


# ============================================================================
# Phase 4A: SQLite Caching (Correction Cache & Word Meanings Cache)
# ============================================================================

def normalize_cache_key(text: str, level: str, tone: str = "du") -> str:
    """Normalizes sentence, level, and tone into a canonical cache key."""
    clean = " ".join(text.strip().lower().split())
    return f"{level.upper()}:{tone.lower()}:{clean}"


def get_cached_correction(normalized_key: str) -> Optional[Dict[str, Any]]:
    """Retrieves cached correction response if present."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT response_json FROM correction_cache WHERE normalized_key = ?",
            (normalized_key,),
        )
        row = cursor.fetchone()
        if row and row["response_json"]:
            try:
                return json.loads(row["response_json"])
            except json.JSONDecodeError:
                return None
        return None
    finally:
        conn.close()


def set_cached_correction(normalized_key: str, level: str, data: Dict[str, Any]) -> None:
    """Stores correction response in SQLite cache for fast sub-5ms lookups."""
    now_iso = datetime.now(timezone.utc).isoformat()
    json_str = json.dumps(data, ensure_ascii=False)
    conn = get_connection()
    try:
        with conn:
            conn.execute(
                """
                INSERT INTO correction_cache (normalized_key, level, response_json, created_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(normalized_key) DO UPDATE SET
                    response_json = excluded.response_json,
                    created_at = excluded.created_at
                """,
                (normalized_key, level.upper(), json_str, now_iso),
            )
    finally:
        conn.close()


def get_cached_word(word: str) -> Optional[Dict[str, Any]]:
    """Retrieves cached German word meaning and examples."""
    clean = word.strip().lower()
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT word_lower, german_word, arabic_meaning, examples_json FROM word_meanings_cache WHERE word_lower = ?",
            (clean,),
        )
        row = cursor.fetchone()
        if row:
            return {
                "word": row["word_lower"],
                "german_word": row["german_word"],
                "arabic_meaning": row["arabic_meaning"],
                "examples": json.loads(row["examples_json"] or "[]"),
            }
        return None
    finally:
        conn.close()


def set_cached_word(
    word: str,
    german_word: str,
    arabic_meaning: str,
    examples: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """Stores word meaning in SQLite cache."""
    clean = word.strip().lower()
    examples = examples or []
    now_iso = datetime.now(timezone.utc).isoformat()
    json_str = json.dumps(examples, ensure_ascii=False)

    conn = get_connection()
    try:
        with conn:
            conn.execute(
                """
                INSERT INTO word_meanings_cache (word_lower, german_word, arabic_meaning, examples_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(word_lower) DO UPDATE SET
                    german_word = excluded.german_word,
                    arabic_meaning = excluded.arabic_meaning,
                    examples_json = excluded.examples_json,
                    created_at = excluded.created_at
                """,
                (clean, german_word, arabic_meaning, json_str, now_iso),
            )
        return {
            "word": clean,
            "german_word": german_word,
            "arabic_meaning": arabic_meaning,
            "examples": examples,
        }
    finally:
        conn.close()


def _translation_cache_key(clean_text: str, source_lang: str = "de", target_lang: str = "ar") -> str:
    sl = (source_lang or "de").strip().lower()
    tl = (target_lang or "ar").strip().lower()
    base = clean_text.lower()
    return base if (sl == "de" and tl == "ar") else f"{sl}>{tl}:{base}"


def get_cached_translation(text: str, source_lang: str = "de", target_lang: str = "ar") -> str:
    """Retrieves cached fast translation from translation_cache (or word_meanings_cache for de->ar)."""
    clean = " ".join((text or "").split())
    if not clean:
        return ""
    sl = (source_lang or "de").strip().lower()
    tl = (target_lang or "ar").strip().lower()
    key = _translation_cache_key(clean, sl, tl)
    try:
        conn = get_connection()
        try:
            row = conn.execute(
                "SELECT arabic_translation FROM translation_cache WHERE text_lower = ?",
                (key,),
            ).fetchone()
            if row and row["arabic_translation"]:
                val = str(row["arabic_translation"]).strip()
                if "MYMEMORY WARNING" not in val.upper():
                    return val
            if sl == "de" and tl == "ar":
                row_w = conn.execute(
                    "SELECT arabic_meaning FROM word_meanings_cache WHERE word_lower = ? AND arabic_meaning != ''",
                    (clean.lower(),),
                ).fetchone()
                if row_w and row_w["arabic_meaning"]:
                    return str(row_w["arabic_meaning"]).strip()
            return ""
        finally:
            conn.close()
    except Exception:
        return ""


def save_cached_translation(
    text: str,
    translated_text: str,
    source_lang: str = "de",
    target_lang: str = "ar",
) -> None:
    """Persists fast translation permanently into SQLite translation_cache keyed by language pair."""
    clean = " ".join((text or "").split())
    tr = " ".join((translated_text or "").split())
    if not clean or not tr or "MYMEMORY WARNING" in tr.upper():
        return
    key = _translation_cache_key(clean, source_lang, target_lang)
    try:
        conn = get_connection()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO translation_cache (text_lower, source_text, arabic_translation)
                    VALUES (?, ?, ?)
                    ON CONFLICT(text_lower) DO UPDATE SET
                        source_text = excluded.source_text,
                        arabic_translation = excluded.arabic_translation,
                        created_at = CURRENT_TIMESTAMP
                    """,
                    (key, clean, tr),
                )
        finally:
            conn.close()
    except Exception:
        pass


def _ensure_context_translations_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS context_word_translations (
            cache_key TEXT PRIMARY KEY,
            word TEXT NOT NULL,
            sentence_hash TEXT NOT NULL,
            context_meaning_ar TEXT NOT NULL,
            other_meanings_ar TEXT DEFAULT '',
            lemma TEXT DEFAULT '',
            provider TEXT DEFAULT 'groq',
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        );
        """
    )


def context_translation_cache_key(word: str, context_sentence: str) -> tuple[str, str, str]:
    clean_word = " ".join((word or "").split())
    norm_sent = " ".join((context_sentence or "").split())[:300]
    sent_hash = hashlib.sha256(norm_sent.lower().encode("utf-8")).hexdigest()
    return f"{clean_word.lower()}::{sent_hash}", clean_word, sent_hash


def get_cached_context_translation(word: str, context_sentence: str) -> Optional[Dict[str, str]]:
    """Retrieves cached contextual meaning for (word, sentence_hash) in 0ms."""
    cache_key, clean_word, _ = context_translation_cache_key(word, context_sentence)
    if not clean_word or not (context_sentence or "").strip():
        return None
    try:
        conn = get_connection()
        try:
            _ensure_context_translations_table(conn)
            row = conn.execute(
                """
                SELECT context_meaning_ar, other_meanings_ar, lemma, provider
                FROM context_word_translations
                WHERE cache_key = ?
                """,
                (cache_key,),
            ).fetchone()
            if row and row["context_meaning_ar"]:
                return {
                    "context_meaning_ar": str(row["context_meaning_ar"]).strip(),
                    "other_meanings_ar": str(row["other_meanings_ar"] or "").strip(),
                    "lemma": str(row["lemma"] or "").strip(),
                    "provider": str(row["provider"] or "groq").strip(),
                }
            return None
        finally:
            conn.close()
    except Exception:
        return None


def save_cached_context_translation(
    word: str,
    context_sentence: str,
    context_meaning_ar: str,
    other_meanings_ar: str = "",
    lemma: str = "",
    provider: str = "groq",
) -> None:
    """Persists a contextual Arabic translation keyed by (word_lower, sha256(sentence))."""
    cache_key, clean_word, sent_hash = context_translation_cache_key(word, context_sentence)
    meaning = " ".join((context_meaning_ar or "").split())
    if not clean_word or not sent_hash or not meaning:
        return
    try:
        conn = get_connection()
        try:
            with conn:
                _ensure_context_translations_table(conn)
                conn.execute(
                    """
                    INSERT INTO context_word_translations (
                        cache_key, word, sentence_hash, context_meaning_ar,
                        other_meanings_ar, lemma, provider
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(cache_key) DO UPDATE SET
                        context_meaning_ar = excluded.context_meaning_ar,
                        other_meanings_ar = excluded.other_meanings_ar,
                        lemma = excluded.lemma,
                        provider = excluded.provider,
                        created_at = CURRENT_TIMESTAMP
                    """,
                    (
                        cache_key,
                        clean_word,
                        sent_hash,
                        meaning,
                        " ".join((other_meanings_ar or "").split()),
                        " ".join((lemma or "").split()),
                        (provider or "groq").strip(),
                    ),
                )
        finally:
            conn.close()
    except Exception:
        pass


# ============================================================================
# Phase 4A: Turns (Section 3 Persistent Conversation)
# ============================================================================

def get_turns(limit: int = 100, offset: int = 0) -> List[Dict[str, Any]]:
    """Retrieves conversation turns in chronological order."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT id, user_sentence, corrected_german, arabic_meaning, is_correct, summary_ar, created_at
            FROM turns
            ORDER BY id ASC
            LIMIT ? OFFSET ?
            """,
            (limit, offset),
        )
        rows = cursor.fetchall()
        return [
            {
                "id": r["id"],
                "user_sentence": r["user_sentence"],
                "corrected_german": r["corrected_german"],
                "arabic_meaning": r["arabic_meaning"] or "",
                "is_correct": bool(r["is_correct"]),
                "summary_ar": r["summary_ar"] or "",
                "created_at": r["created_at"],
            }
            for r in rows
        ]
    finally:
        conn.close()


def save_turn(
    user_sentence: str,
    corrected_german: str,
    arabic_meaning: Optional[str] = None,
    is_correct: bool = False,
    summary_ar: Optional[str] = None,
) -> Dict[str, Any]:
    """Saves a new conversation turn."""
    now_iso = datetime.now(timezone.utc).isoformat()
    conn = get_connection()
    try:
        with conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO turns (user_sentence, corrected_german, arabic_meaning, is_correct, summary_ar, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    user_sentence,
                    corrected_german,
                    arabic_meaning or "",
                    1 if is_correct else 0,
                    summary_ar or "",
                    now_iso,
                ),
            )
            turn_id = cursor.lastrowid
        return {
            "id": turn_id,
            "user_sentence": user_sentence,
            "corrected_german": corrected_german,
            "arabic_meaning": arabic_meaning or "",
            "is_correct": is_correct,
            "summary_ar": summary_ar or "",
            "created_at": now_iso,
        }
    finally:
        conn.close()


def delete_turn(turn_id: int) -> bool:
    """Deletes a conversation turn by id."""
    conn = get_connection()
    try:
        with conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM turns WHERE id = ?", (turn_id,))
            return cursor.rowcount > 0
    finally:
        conn.close()


def clear_turns() -> int:
    """Clears all conversation turns."""
    conn = get_connection()
    try:
        with conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM turns")
            return cursor.rowcount
    finally:
        conn.close()


def bulk_insert_turns(turns_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Inserts a list of turns (used for Undo/Restore)."""
    now_iso = datetime.now(timezone.utc).isoformat()
    conn = get_connection()
    inserted = []
    try:
        with conn:
            for t in turns_list:
                user_sentence = t.get("user_sentence", "")
                corrected = t.get("corrected_german", "")
                arabic_meaning = t.get("arabic_meaning", "")
                is_correct = 1 if t.get("is_correct") else 0
                summary_ar = t.get("summary_ar", "")
                created_at = t.get("created_at") or now_iso

                cursor = conn.cursor()
                cursor.execute(
                    """
                    INSERT INTO turns (user_sentence, corrected_german, arabic_meaning, is_correct, summary_ar, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (user_sentence, corrected, arabic_meaning, is_correct, summary_ar, created_at),
                )
                inserted.append({
                    "id": cursor.lastrowid,
                    "user_sentence": user_sentence,
                    "corrected_german": corrected,
                    "arabic_meaning": arabic_meaning,
                    "is_correct": bool(is_correct),
                    "summary_ar": summary_ar,
                    "created_at": created_at,
                })
        return inserted
    finally:
        conn.close()


# ============================================================================
# Phase 4A: Smart Clips (Section 6 Persistent Clipboard)
# ============================================================================

def _parse_usage_meta_json(raw: Any) -> Optional[Dict[str, Any]]:
    """Safely parses stored usage_meta JSON string into a dict or None."""
    if not raw:
        return None
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) and parsed else None
    except Exception:
        return None


_RE_PREP_TIP_AR_DE = re.compile(r"([\u0600-\u06FF])([A-Za-zÄÖÜäöüß])")
_RE_PREP_TIP_DE_AR = re.compile(r"([A-Za-zÄÖÜäöüß])([\u0600-\u06FF])")
_RE_PREP_TIP_SPRUCH = re.compile(r"\bspruch\s+haben\b", re.IGNORECASE)
_CLIP_VALIDATORS_CACHE: Optional[tuple] = None


def _get_clip_validators():
    global _CLIP_VALIDATORS_CACHE
    if _CLIP_VALIDATORS_CACHE is None:
        from app.clip_lemma_service import looks_inflected_german
        from app.gemini_service import is_usage_meta_valid_v6
        from app.preposition_service import is_preposition_meta_valid_v3
        from app.synonym_service import is_synonym_meta_valid
        _CLIP_VALIDATORS_CACHE = (
            is_usage_meta_valid_v6,
            is_preposition_meta_valid_v3,
            is_synonym_meta_valid,
            looks_inflected_german,
        )
    return _CLIP_VALIDATORS_CACHE


def _clip_row_to_dict(r: sqlite3.Row) -> Dict[str, Any]:
    """Maps a SQLite clip row into its API dictionary representation."""
    is_usage_meta_valid_v6, is_preposition_meta_valid_v3, is_synonym_meta_valid, looks_inflected_german = _get_clip_validators()
    row_keys = r.keys()
    usage_meta = _parse_usage_meta_json(r["usage_meta_json"] if "usage_meta_json" in row_keys else "")
    if isinstance(usage_meta, dict) and not is_usage_meta_valid_v6(usage_meta, r["text"]):
        usage_meta = None
    prep_meta = _parse_usage_meta_json(r["preposition_meta_json"] if "preposition_meta_json" in row_keys else "")
    if prep_meta and is_preposition_meta_valid_v3(prep_meta):
        if prep_meta.get("pattern_tip_ar"):
            tip = _RE_PREP_TIP_AR_DE.sub(r"\1 \2", str(prep_meta["pattern_tip_ar"]))
            tip = _RE_PREP_TIP_DE_AR.sub(r"\1 \2", tip)
            prep_meta["pattern_tip_ar"] = _RE_PREP_TIP_SPRUCH.sub("Anspruch haben", tip)
    else:
        prep_meta = None
    rich_card = _parse_usage_meta_json(r["rich_card_json"] if "rich_card_json" in row_keys else "")
    surface_form = str(r["surface_form"] or "").strip() if "surface_form" in row_keys else ""
    case_tag = str(r["case_tag"] or "").strip() if "case_tag" in row_keys else ""
    pronominal_note = str(r["pronominal_note"] or "").strip() if "pronominal_note" in row_keys else ""
    context_sentence = str(r["context_sentence"] or "").strip() if "context_sentence" in row_keys else ""
    if not case_tag and isinstance(rich_card, dict):
        case_tag = str(rich_card.get("case_tag") or "").strip()
    if not pronominal_note and isinstance(rich_card, dict):
        pronominal_note = str(rich_card.get("pronominal_note") or "").strip()
    if not context_sentence and isinstance(rich_card, dict):
        context_sentence = str(rich_card.get("context_sentence") or "").strip()
    synonyms_list = json.loads(r["synonyms_json"] or "[]")
    if not synonyms_list and isinstance(rich_card, dict) and isinstance(rich_card.get("synonyms"), list):
        derived = []
        for entry in rich_card["synonyms"]:
            w = str(entry.get("word") if isinstance(entry, dict) else entry).strip()
            if w:
                derived.append(w)
        synonyms_list = derived
    synonym_meta = None
    raw_syn_str = r["synonym_meta_json"] if "synonym_meta_json" in row_keys else ""
    if raw_syn_str:
        try:
            raw_syn_meta = raw_syn_str if isinstance(raw_syn_str, list) else json.loads(raw_syn_str)
            if isinstance(raw_syn_meta, list) and synonyms_list:
                u_q = usage_meta.get("quick_example", "") if isinstance(usage_meta, dict) else ""
                u_pos = usage_meta.get("headword_pos", "") if isinstance(usage_meta, dict) else ""
                if is_synonym_meta_valid(raw_syn_meta, synonyms_list, headword=r["text"], headword_pos=u_pos, quick_example=u_q):
                    synonym_meta = raw_syn_meta
        except Exception:
            synonym_meta = None
    has_synonyms = len(synonyms_list) > 0
    looks_inflected = bool(looks_inflected_german(r["text"], usage_meta))
    has_quick_ex = bool(isinstance(usage_meta, dict) and str(usage_meta.get("quick_example") or "").strip())
    needs_enrichment = (not has_synonyms) or looks_inflected or (not has_quick_ex) or (synonym_meta is None)
    extra_meanings_ar: List[str] = []
    if isinstance(rich_card, dict) and isinstance(rich_card.get("extra_meanings_ar"), list):
        extra_meanings_ar = [
            " ".join(str(x or "").split()).strip()
            for x in rich_card["extra_meanings_ar"]
            if str(x or "").strip()
        ][:3]
    multi_meaning_audited = bool(isinstance(rich_card, dict) and rich_card.get("multi_meaning_audited") is True)
    return {
        "id": r["id"],
        "text": r["text"],
        "arabic_meaning": r["arabic_meaning"] or "",
        "extra_meanings_ar": extra_meanings_ar,
        "multi_meaning_audited": multi_meaning_audited,
        "label": r["label"] or "",
        "grammar_explanation": r["grammar_explanation"] or "",
        "examples": json.loads(r["examples_json"] or "[]"),
        "synonyms": synonyms_list,
        "synonym_meta": synonym_meta,
        "is_open": bool(r["is_open"]),
        "is_special": bool(r["is_special"]),
        "usage_meta": usage_meta,
        "preposition_meta": prep_meta,
        "deep_explain": _parse_usage_meta_json(r["deep_explain_json"] if "deep_explain_json" in row_keys else ""),
        "surface_form": surface_form,
        "case_tag": case_tag,
        "pronominal_note": pronominal_note,
        "context_sentence": context_sentence,
        "rich_card": rich_card,
        "has_synonyms": has_synonyms,
        "looks_inflected": looks_inflected,
        "needs_enrichment": needs_enrichment,
        "created_at": r["created_at"],
        "updated_at": r["updated_at"],
    }


def get_clips() -> List[Dict[str, Any]]:
    """Fetches all smart clips sorted by latest update."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT id, text, arabic_meaning, label, grammar_explanation,
                   examples_json, synonyms_json,
                   COALESCE(synonym_meta_json, '') AS synonym_meta_json,
                   is_open,
                   COALESCE(is_special, 0) AS is_special,
                   COALESCE(usage_meta_json, '') AS usage_meta_json,
                   COALESCE(preposition_meta_json, '') AS preposition_meta_json,
                   COALESCE(deep_explain_json, '') AS deep_explain_json,
                   COALESCE(surface_form, '') AS surface_form,
                   COALESCE(case_tag, '') AS case_tag,
                   COALESCE(pronominal_note, '') AS pronominal_note,
                   COALESCE(context_sentence, '') AS context_sentence,
                   COALESCE(rich_card_json, '') AS rich_card_json,
                   created_at, updated_at
            FROM clips
            ORDER BY id DESC
            """
        )
        return [_clip_row_to_dict(r) for r in cursor.fetchall()]
    finally:
        conn.close()


def get_clip_by_id(clip_id: int) -> Optional[Dict[str, Any]]:
    """Fetches a single clip by id."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT id, text, arabic_meaning, label, grammar_explanation,
                   examples_json, synonyms_json,
                   COALESCE(synonym_meta_json, '') AS synonym_meta_json,
                   is_open,
                   COALESCE(is_special, 0) AS is_special,
                   COALESCE(usage_meta_json, '') AS usage_meta_json,
                   COALESCE(preposition_meta_json, '') AS preposition_meta_json,
                   COALESCE(deep_explain_json, '') AS deep_explain_json,
                   COALESCE(surface_form, '') AS surface_form,
                   COALESCE(case_tag, '') AS case_tag,
                   COALESCE(pronominal_note, '') AS pronominal_note,
                   COALESCE(context_sentence, '') AS context_sentence,
                   COALESCE(rich_card_json, '') AS rich_card_json,
                   created_at, updated_at
            FROM clips
            WHERE id = ?
            """,
            (clip_id,),
        )
        r = cursor.fetchone()
        return _clip_row_to_dict(r) if r else None
    finally:
        conn.close()


def save_clip(
    text: str,
    arabic_meaning: Optional[str] = None,
    label: Optional[str] = None,
    grammar_explanation: Optional[str] = None,
    examples: Optional[List[Dict[str, str]]] = None,
    synonyms: Optional[List[str]] = None,
    synonym_meta: Optional[List[Dict[str, Any]]] = None,
    is_open: bool = False,
    is_special: bool = False,
    usage_meta: Optional[Dict[str, Any]] = None,
    preposition_meta: Optional[Dict[str, Any]] = None,
    surface_form: Optional[str] = None,
    rich_card: Optional[Dict[str, Any]] = None,
    case_tag: Optional[str] = None,
    pronominal_note: Optional[str] = None,
    context_sentence: Optional[str] = None,
) -> Dict[str, Any]:
    """Saves or updates a clip by its unique German text. Never downgrades an existing special clip."""
    clean_text = text.strip()
    examples = examples or []
    synonyms = synonyms or []
    syn_meta_json = json.dumps(synonym_meta, ensure_ascii=False) if isinstance(synonym_meta, list) and synonym_meta else ""
    usage_json = json.dumps(usage_meta, ensure_ascii=False) if isinstance(usage_meta, dict) and usage_meta else ""
    prep_json = json.dumps(preposition_meta, ensure_ascii=False) if isinstance(preposition_meta, dict) and preposition_meta else ""
    clean_surface = str(surface_form or "").strip()
    clean_case_tag = str(case_tag or "").strip()
    clean_pronominal_note = str(pronominal_note or "").strip()
    clean_context_sentence = " ".join(str(context_sentence or "").split()).strip()[:1000]
    rich_json = json.dumps(rich_card, ensure_ascii=False) if isinstance(rich_card, dict) and rich_card else ""
    now_iso = datetime.now(timezone.utc).isoformat()
    req_special = 1 if is_special else 0

    conn = get_connection()
    try:
        already_existed = False
        was_special = False
        with conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT id, text, COALESCE(is_special, 0) AS is_special
                FROM clips
                WHERE text = ? COLLATE NOCASE
                   OR REPLACE(LOWER(text), '/', '') = REPLACE(LOWER(?), '/', '')
                LIMIT 1
                """,
                (clean_text, clean_text),
            )
            prev_row = cursor.fetchone()
            if prev_row:
                already_existed = True
                was_special = bool(prev_row["is_special"])
                db_text = prev_row["text"]
            else:
                db_text = clean_text

            cursor.execute(
                """
                INSERT INTO clips (
                    text, arabic_meaning, label, grammar_explanation,
                    examples_json, synonyms_json, synonym_meta_json, is_open, is_special,
                    usage_meta_json, preposition_meta_json, surface_form, case_tag, pronominal_note, context_sentence, rich_card_json,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(text COLLATE NOCASE) DO UPDATE SET
                    arabic_meaning = CASE WHEN excluded.arabic_meaning != '' THEN excluded.arabic_meaning ELSE clips.arabic_meaning END,
                    label = CASE WHEN excluded.label != '' THEN excluded.label ELSE clips.label END,
                    grammar_explanation = CASE WHEN excluded.grammar_explanation != '' THEN excluded.grammar_explanation ELSE clips.grammar_explanation END,
                    examples_json = CASE WHEN excluded.examples_json != '[]' THEN excluded.examples_json ELSE clips.examples_json END,
                    synonyms_json = CASE WHEN excluded.synonyms_json != '[]' THEN excluded.synonyms_json ELSE clips.synonyms_json END,
                    synonym_meta_json = CASE WHEN excluded.synonym_meta_json != '' THEN excluded.synonym_meta_json ELSE COALESCE(clips.synonym_meta_json, '') END,
                    is_open = excluded.is_open,
                    is_special = CASE WHEN excluded.is_special = 1 THEN 1 ELSE COALESCE(clips.is_special, 0) END,
                    usage_meta_json = CASE WHEN excluded.usage_meta_json != '' THEN excluded.usage_meta_json ELSE COALESCE(clips.usage_meta_json, '') END,
                    preposition_meta_json = CASE WHEN excluded.preposition_meta_json != '' THEN excluded.preposition_meta_json ELSE COALESCE(clips.preposition_meta_json, '') END,
                    surface_form = CASE WHEN COALESCE(clips.surface_form, '') = '' AND excluded.surface_form != '' THEN excluded.surface_form ELSE COALESCE(clips.surface_form, '') END,
                    case_tag = CASE WHEN excluded.case_tag != '' THEN excluded.case_tag ELSE COALESCE(clips.case_tag, '') END,
                    pronominal_note = CASE WHEN excluded.pronominal_note != '' THEN excluded.pronominal_note ELSE COALESCE(clips.pronominal_note, '') END,
                    context_sentence = CASE WHEN COALESCE(clips.context_sentence, '') = '' AND excluded.context_sentence != '' THEN excluded.context_sentence ELSE COALESCE(clips.context_sentence, '') END,
                    rich_card_json = CASE WHEN excluded.rich_card_json != '' THEN excluded.rich_card_json ELSE COALESCE(clips.rich_card_json, '') END,
                    updated_at = excluded.updated_at
                """,
                (
                    db_text,
                    arabic_meaning or "",
                    label or "",
                    grammar_explanation or "",
                    json.dumps(examples, ensure_ascii=False),
                    json.dumps(synonyms, ensure_ascii=False),
                    syn_meta_json,
                    1 if is_open else 0,
                    req_special,
                    usage_json,
                    prep_json,
                    clean_surface,
                    clean_case_tag,
                    clean_pronominal_note,
                    clean_context_sentence,
                    rich_json,
                    now_iso,
                    now_iso,
                ),
            )
            # Fetch the upserted row on the same connection
            cursor.execute(
                """
                SELECT id, text, arabic_meaning, label, grammar_explanation,
                       examples_json, synonyms_json,
                       COALESCE(synonym_meta_json, '') AS synonym_meta_json,
                       is_open,
                       COALESCE(is_special, 0) AS is_special,
                       COALESCE(usage_meta_json, '') AS usage_meta_json,
                       COALESCE(preposition_meta_json, '') AS preposition_meta_json,
                       COALESCE(deep_explain_json, '') AS deep_explain_json,
                       COALESCE(surface_form, '') AS surface_form,
                       COALESCE(case_tag, '') AS case_tag,
                       COALESCE(pronominal_note, '') AS pronominal_note,
                       COALESCE(context_sentence, '') AS context_sentence,
                       COALESCE(rich_card_json, '') AS rich_card_json,
                       created_at, updated_at
                FROM clips
                WHERE text = ? COLLATE NOCASE
                """,
                (db_text,),
            )
            row = cursor.fetchone()
            clip_id = row["id"] if row else cursor.lastrowid

        result = (_clip_row_to_dict(row) if row else None) or {
            "id": clip_id,
            "text": clean_text,
            "arabic_meaning": arabic_meaning or "",
            "extra_meanings_ar": [],
            "multi_meaning_audited": False,
            "label": label or "",
            "grammar_explanation": grammar_explanation or "",
            "examples": examples,
            "synonyms": synonyms,
            "synonym_meta": synonym_meta if isinstance(synonym_meta, list) else None,
            "is_open": is_open,
            "is_special": bool(req_special or was_special),
            "usage_meta": usage_meta if isinstance(usage_meta, dict) else None,
            "preposition_meta": preposition_meta if isinstance(preposition_meta, dict) else None,
            "surface_form": clean_surface,
            "case_tag": clean_case_tag,
            "pronominal_note": clean_pronominal_note,
            "context_sentence": clean_context_sentence,
            "rich_card": rich_card if isinstance(rich_card, dict) else None,
            "has_synonyms": len(synonyms) > 0,
            "looks_inflected": False,
            "needs_enrichment": len(synonyms) == 0,
            "created_at": now_iso,
            "updated_at": now_iso,
        }
        result["already_existed"] = already_existed
        result["was_special"] = was_special
        result["upgraded_to_special"] = bool(already_existed and not was_special and req_special == 1)
        return result
    finally:
        conn.close()


def update_clip(clip_id: int, **fields) -> Optional[Dict[str, Any]]:
    """Updates fields of an existing clip."""
    existing = get_clip_by_id(clip_id)
    if not existing:
        return None

    now_iso = datetime.now(timezone.utc).isoformat()
    arabic_meaning = fields.get("arabic_meaning", existing["arabic_meaning"])
    label = fields.get("label", existing["label"])
    grammar_explanation = fields.get("grammar_explanation", existing["grammar_explanation"])
    examples = fields.get("examples", existing["examples"])
    synonyms = fields.get("synonyms", existing["synonyms"])
    synonym_meta = fields.get("synonym_meta", existing.get("synonym_meta"))
    syn_meta_json = json.dumps(synonym_meta, ensure_ascii=False) if isinstance(synonym_meta, list) and synonym_meta else ""
    is_open = 1 if fields.get("is_open", existing["is_open"]) else 0
    is_special = 1 if fields.get("is_special", existing["is_special"]) else 0
    usage_meta = fields.get("usage_meta", existing.get("usage_meta"))
    usage_json = json.dumps(usage_meta, ensure_ascii=False) if isinstance(usage_meta, dict) and usage_meta else ""
    prep_meta = fields.get("preposition_meta", existing.get("preposition_meta"))
    prep_json = json.dumps(prep_meta, ensure_ascii=False) if isinstance(prep_meta, dict) and prep_meta else ""
    deep_exp = fields.get("deep_explain", existing.get("deep_explain"))
    deep_json = json.dumps(deep_exp, ensure_ascii=False) if isinstance(deep_exp, dict) and deep_exp else ""
    surface_form = str(fields.get("surface_form", existing.get("surface_form", "")) or "").strip()
    case_tag = str(fields.get("case_tag", existing.get("case_tag", "")) or "").strip()
    pronominal_note = str(fields.get("pronominal_note", existing.get("pronominal_note", "")) or "").strip()
    context_sentence = str(fields.get("context_sentence", existing.get("context_sentence", "")) or "").strip()
    rich_card = fields.get("rich_card", existing.get("rich_card"))
    rich_json = json.dumps(rich_card, ensure_ascii=False) if isinstance(rich_card, dict) and rich_card else ""

    conn = get_connection()
    try:
        with conn:
            conn.execute(
                """
                UPDATE clips SET
                    arabic_meaning = ?,
                    label = ?,
                    grammar_explanation = ?,
                    examples_json = ?,
                    synonyms_json = ?,
                    synonym_meta_json = ?,
                    is_open = ?,
                    is_special = ?,
                    usage_meta_json = ?,
                    preposition_meta_json = ?,
                    deep_explain_json = ?,
                    surface_form = ?,
                    case_tag = ?,
                    pronominal_note = ?,
                    context_sentence = ?,
                    rich_card_json = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    arabic_meaning,
                    label,
                    grammar_explanation,
                    json.dumps(examples, ensure_ascii=False),
                    json.dumps(synonyms, ensure_ascii=False),
                    syn_meta_json,
                    is_open,
                    is_special,
                    usage_json,
                    prep_json,
                    deep_json,
                    surface_form,
                    case_tag,
                    pronominal_note,
                    context_sentence,
                    rich_json,
                    now_iso,
                    clip_id,
                ),
            )
        return get_clip_by_id(clip_id)
    finally:
        conn.close()


def rename_or_merge_clip(clip_id: int, new_text: str, **fields) -> Optional[Dict[str, Any]]:
    """
    Safely updates a clip's headword to `new_text` (normalized base lemma) plus enriched fields.
    If another clip already exists with `new_text` (case/slash-insensitive), merges cleanly into
    the existing target without losing `is_special` or richer metadata, then deletes the duplicate.
    """
    existing = get_clip_by_id(clip_id)
    if not existing:
        return None

    clean_new = " ".join((new_text or existing["text"]).split()).strip() or existing["text"]
    now_iso = datetime.now(timezone.utc).isoformat()

    conn = get_connection()
    try:
        with conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT id FROM clips
                WHERE id != ?
                  AND (text = ? COLLATE NOCASE
                       OR REPLACE(LOWER(text), '/', '') = REPLACE(LOWER(?), '/', ''))
                LIMIT 1
                """,
                (clip_id, clean_new, clean_new),
            )
            colliding = cursor.fetchone()
            target_id = int(colliding["id"]) if colliding else clip_id
            target_existing = get_clip_by_id(target_id) if colliding else existing
            if not target_existing:
                target_id = clip_id
                target_existing = existing

            merged_special = 1 if (existing["is_special"] or target_existing["is_special"] or fields.get("is_special")) else 0
            arabic_meaning = (fields.get("arabic_meaning") or "").strip() or target_existing["arabic_meaning"] or existing["arabic_meaning"]
            label = fields.get("label") or target_existing["label"] or existing["label"]
            grammar_explanation = (fields.get("grammar_explanation") or "").strip() or target_existing["grammar_explanation"] or existing["grammar_explanation"]
            examples = fields.get("examples") if fields.get("examples") else (target_existing["examples"] or existing["examples"])
            synonyms = fields.get("synonyms") if fields.get("synonyms") else (target_existing["synonyms"] or existing["synonyms"])
            synonym_meta = fields.get("synonym_meta") if fields.get("synonym_meta") is not None else (target_existing.get("synonym_meta") or existing.get("synonym_meta"))
            syn_meta_json = json.dumps(synonym_meta, ensure_ascii=False) if isinstance(synonym_meta, list) and synonym_meta else ""
            usage_meta = fields.get("usage_meta") if fields.get("usage_meta") is not None else (target_existing.get("usage_meta") or existing.get("usage_meta"))
            usage_json = json.dumps(usage_meta, ensure_ascii=False) if isinstance(usage_meta, dict) and usage_meta else ""
            prep_meta = fields.get("preposition_meta") if fields.get("preposition_meta") is not None else (target_existing.get("preposition_meta") or existing.get("preposition_meta"))
            prep_json = json.dumps(prep_meta, ensure_ascii=False) if isinstance(prep_meta, dict) and prep_meta else ""
            deep_exp = fields.get("deep_explain") if fields.get("deep_explain") is not None else (target_existing.get("deep_explain") or existing.get("deep_explain"))
            deep_json = json.dumps(deep_exp, ensure_ascii=False) if isinstance(deep_exp, dict) and deep_exp else ""
            rich_card = fields.get("rich_card") if fields.get("rich_card") is not None else (target_existing.get("rich_card") or existing.get("rich_card"))
            rich_json = json.dumps(rich_card, ensure_ascii=False) if isinstance(rich_card, dict) and rich_card else ""
            surface_form = str(fields.get("surface_form") or target_existing.get("surface_form") or existing.get("surface_form") or "").strip()
            if surface_form.lower() == clean_new.lower():
                surface_form = ""
            case_tag = str(fields.get("case_tag") or target_existing.get("case_tag") or existing.get("case_tag") or "").strip()
            pronominal_note = str(fields.get("pronominal_note") or target_existing.get("pronominal_note") or existing.get("pronominal_note") or "").strip()
            context_sentence = str(fields.get("context_sentence") or target_existing.get("context_sentence") or existing.get("context_sentence") or "").strip()

            cursor.execute(
                """
                UPDATE clips SET
                    text = ?,
                    arabic_meaning = ?,
                    label = ?,
                    grammar_explanation = ?,
                    examples_json = ?,
                    synonyms_json = ?,
                    synonym_meta_json = ?,
                    is_special = ?,
                    usage_meta_json = ?,
                    preposition_meta_json = ?,
                    deep_explain_json = ?,
                    surface_form = ?,
                    case_tag = ?,
                    pronominal_note = ?,
                    context_sentence = ?,
                    rich_card_json = ?,
                    updated_at = ?
                WHERE id = ?
                """,
                (
                    clean_new,
                    arabic_meaning,
                    label,
                    grammar_explanation,
                    json.dumps(examples, ensure_ascii=False),
                    json.dumps(synonyms, ensure_ascii=False),
                    syn_meta_json,
                    merged_special,
                    usage_json,
                    prep_json,
                    deep_json,
                    surface_form,
                    case_tag,
                    pronominal_note,
                    context_sentence,
                    rich_json,
                    now_iso,
                    target_id,
                ),
            )
            deleted_dup_id = None
            if target_id != clip_id:
                cursor.execute("DELETE FROM clips WHERE id = ?", (clip_id,))
                deleted_dup_id = clip_id

        updated = get_clip_by_id(target_id)
        if updated and deleted_dup_id is not None:
            updated["merged_into_id"] = target_id
            updated["deleted_duplicate_id"] = deleted_dup_id
        return updated
    finally:
        conn.close()


def update_clip_special_by_text(text: str, is_special: bool) -> Optional[Dict[str, Any]]:
    """Updates is_special for a clip matched case- and slash-insensitively by German text."""
    clean_text = (text or "").strip()
    if not clean_text:
        return None
    now_iso = datetime.now(timezone.utc).isoformat()
    val = 1 if is_special else 0

    conn = get_connection()
    try:
        with conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT id FROM clips
                WHERE text = ? COLLATE NOCASE
                   OR REPLACE(LOWER(text), '/', '') = REPLACE(LOWER(?), '/', '')
                LIMIT 1
                """,
                (clean_text, clean_text),
            )
            row = cursor.fetchone()
            if not row:
                return None
            clip_id = row["id"]
            cursor.execute(
                "UPDATE clips SET is_special = ?, updated_at = ? WHERE id = ?",
                (val, now_iso, clip_id),
            )
        return get_clip_by_id(clip_id)
    finally:
        conn.close()


def delete_clip(clip_id: int) -> bool:
    """Deletes a clip by id."""
    conn = get_connection()
    try:
        with conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM clips WHERE id = ?", (clip_id,))
            return cursor.rowcount > 0
    finally:
        conn.close()


def clear_clips() -> int:
    """Deletes all clips."""
    conn = get_connection()
    try:
        with conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM clips")
            return cursor.rowcount
    finally:
        conn.close()


def bulk_import_clips(clips_list: List[Dict[str, Any]]) -> int:
    """Imports or merges a list of clips from JSON backup."""
    imported_count = 0
    for c in clips_list:
        text = c.get("text", "").strip()
        if not text:
            continue
        save_clip(
            text=text,
            arabic_meaning=c.get("arabic_meaning"),
            label=c.get("label"),
            grammar_explanation=c.get("grammar_explanation"),
            examples=c.get("examples") or [],
            synonyms=c.get("synonyms") or [],
            is_open=bool(c.get("is_open", False)),
            is_special=bool(c.get("is_special", False)),
            usage_meta=c.get("usage_meta"),
            preposition_meta=c.get("preposition_meta"),
            surface_form=c.get("surface_form"),
            rich_card=c.get("rich_card"),
        )
        imported_count += 1
    return imported_count


# ============================================================================
# Phase 4A: AI Assistant Chat History (Section 3 quick assistant)
# ============================================================================

def get_ai_chat(limit: int = 20) -> List[Dict[str, Any]]:
    """Fetches latest AI assistant chat messages."""
    conn = get_connection()
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT id, question, answer_ar, german_highlight, examples_json, created_at
            FROM ai_chat
            ORDER BY id ASC
            LIMIT ?
            """,
            (limit,),
        )
        rows = cursor.fetchall()
        return [
            {
                "id": r["id"],
                "question": r["question"],
                "answer_ar": r["answer_ar"],
                "german_highlight": r["german_highlight"] or "",
                "examples": json.loads(r["examples_json"] or "[]"),
                "created_at": r["created_at"],
            }
            for r in rows
        ]
    finally:
        conn.close()


def save_ai_chat(
    question: str,
    answer_ar: str,
    german_highlight: Optional[str] = None,
    examples: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Saves a question-answer pair into AI chat history."""
    now_iso = datetime.now(timezone.utc).isoformat()
    examples = examples or []
    conn = get_connection()
    try:
        with conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                INSERT INTO ai_chat (question, answer_ar, german_highlight, examples_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    question.strip(),
                    answer_ar.strip(),
                    (german_highlight or "").strip(),
                    json.dumps(examples, ensure_ascii=False),
                    now_iso,
                ),
            )
            chat_id = cursor.lastrowid
        return {
            "id": chat_id,
            "question": question.strip(),
            "answer_ar": answer_ar.strip(),
            "german_highlight": (german_highlight or "").strip(),
            "examples": examples,
            "created_at": now_iso,
        }
    finally:
        conn.close()


def clear_ai_chat() -> int:
    """Clears all AI chat history."""
    conn = get_connection()
    try:
        with conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM ai_chat")
            return cursor.rowcount
    finally:
        conn.close()
