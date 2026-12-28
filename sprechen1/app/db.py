import hashlib
import sqlite3
import logging
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Generator
from app import config as app_config

logger = logging.getLogger(__name__)

_SP_DB_LOCK = threading.Lock()
_SP_WAL_INITIALIZED_KEYS: set[tuple[str, int]] = set()
_SP_READER_TABLES_KEYS: set[tuple[str, int]] = set()


def get_db_path() -> Path:
    db_path = Path(app_config.DB_PATH)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return db_path


def _db_file_cache_key(db_path: Path) -> tuple[str, int]:
    try:
        st = db_path.stat()
        return (str(db_path.resolve()), int(getattr(st, "st_ino", 0)))
    except OSError:
        return (str(db_path), 0)


def get_connection() -> sqlite3.Connection:
    db_path = get_db_path()
    conn = sqlite3.connect(str(db_path), timeout=20.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    wal_key = _db_file_cache_key(db_path)
    if wal_key not in _SP_WAL_INITIALIZED_KEYS:
        conn.execute("PRAGMA journal_mode = WAL")
        with _SP_DB_LOCK:
            _SP_WAL_INITIALIZED_KEYS.add(wal_key)
    conn.execute("PRAGMA synchronous = NORMAL")
    conn.execute("PRAGMA busy_timeout = 5000")
    return conn


@contextmanager
def get_db() -> Generator[sqlite3.Connection, None, None]:
    conn = get_connection()
    try:
        yield conn
        conn.commit()
    except Exception as e:
        try:
            conn.rollback()
        except Exception:
            pass
        logger.error(f"Database transaction rolled back due to error: {e}")
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Initializes tables and indexes with foreign keys and WAL mode."""
    with get_db() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            filename TEXT NOT NULL,
            file_type TEXT NOT NULL,
            total_words INTEGER DEFAULT 0,
            doc_format TEXT DEFAULT 'standard',
            glossar_meta_json TEXT DEFAULT '',
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS vocabulary_words (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            page_number INTEGER DEFAULT 1,
            word TEXT NOT NULL,
            spoken_word TEXT NOT NULL,
            youglish_query TEXT NOT NULL,
            arabic TEXT NOT NULL,
            synonym TEXT DEFAULT '',
            synonym_list_json TEXT DEFAULT '[]',
            synonym_meta_json TEXT DEFAULT '',
            is_verb BOOLEAN DEFAULT 0,
            perfekt TEXT DEFAULT '',
            praeteritum TEXT DEFAULT '',
            grammatical_case TEXT DEFAULT 'none',
            is_special BOOLEAN DEFAULT 0,
            usage_meta_json TEXT DEFAULT '',
            preposition_meta_json TEXT DEFAULT '',
            deep_explain_json TEXT DEFAULT '',
            exam_unit TEXT DEFAULT '',
            skill TEXT DEFAULT '',
            teil TEXT DEFAULT '',
            book_page TEXT DEFAULT '',
            extra_meanings_ar_json TEXT DEFAULT '[]',
            grammar_note TEXT DEFAULT '',
            rich_card_json TEXT DEFAULT '',
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS word_examples (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            word_id INTEGER NOT NULL REFERENCES vocabulary_words(id) ON DELETE CASCADE,
            tag TEXT NOT NULL,
            de_sentence TEXT NOT NULL,
            ar_sentence TEXT NOT NULL,
            order_index INTEGER DEFAULT 0
        );

        CREATE TABLE IF NOT EXISTS user_progress (
            word_id INTEGER PRIMARY KEY REFERENCES vocabulary_words(id) ON DELETE CASCADE,
            is_learned BOOLEAN DEFAULT 0,
            is_review BOOLEAN DEFAULT 0,
            custom_example_de TEXT DEFAULT NULL,
            custom_example_ar TEXT DEFAULT NULL,
            updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
        );

        -- Indexes for high-speed queries and filtering
        CREATE INDEX IF NOT EXISTS idx_vocab_doc_page ON vocabulary_words(document_id, page_number);
        CREATE INDEX IF NOT EXISTS idx_vocab_word ON vocabulary_words(word);
        CREATE INDEX IF NOT EXISTS idx_vocab_is_verb ON vocabulary_words(is_verb);
        CREATE INDEX IF NOT EXISTS idx_progress_status ON user_progress(is_learned, is_review);
        CREATE INDEX IF NOT EXISTS idx_examples_word ON word_examples(word_id);
        """)

        # Migration: ensure praeteritum column exists in vocabulary_words
        cols = [r["name"] for r in conn.execute("PRAGMA table_info(vocabulary_words)").fetchall()]
        if "praeteritum" not in cols:
            conn.execute("ALTER TABLE vocabulary_words ADD COLUMN praeteritum TEXT DEFAULT ''")

        # Migration: ensure grammatical_case column exists in vocabulary_words
        if "grammatical_case" not in cols:
            conn.execute("ALTER TABLE vocabulary_words ADD COLUMN grammatical_case TEXT DEFAULT 'none'")
        if "is_special" not in cols:
            conn.execute("ALTER TABLE vocabulary_words ADD COLUMN is_special BOOLEAN DEFAULT 0")
        if "usage_meta_json" not in cols:
            conn.execute("ALTER TABLE vocabulary_words ADD COLUMN usage_meta_json TEXT DEFAULT ''")
        if "preposition_meta_json" not in cols:
            conn.execute("ALTER TABLE vocabulary_words ADD COLUMN preposition_meta_json TEXT DEFAULT ''")
        if "deep_explain_json" not in cols:
            conn.execute("ALTER TABLE vocabulary_words ADD COLUMN deep_explain_json TEXT DEFAULT ''")
        if "synonym_meta_json" not in cols:
            conn.execute("ALTER TABLE vocabulary_words ADD COLUMN synonym_meta_json TEXT DEFAULT ''")
        if "exam_unit" not in cols:
            conn.execute("ALTER TABLE vocabulary_words ADD COLUMN exam_unit TEXT DEFAULT ''")
        if "skill" not in cols:
            conn.execute("ALTER TABLE vocabulary_words ADD COLUMN skill TEXT DEFAULT ''")
        if "teil" not in cols:
            conn.execute("ALTER TABLE vocabulary_words ADD COLUMN teil TEXT DEFAULT ''")
        if "book_page" not in cols:
            conn.execute("ALTER TABLE vocabulary_words ADD COLUMN book_page TEXT DEFAULT ''")
        if "extra_meanings_ar_json" not in cols:
            conn.execute("ALTER TABLE vocabulary_words ADD COLUMN extra_meanings_ar_json TEXT DEFAULT '[]'")
        if "grammar_note" not in cols:
            conn.execute("ALTER TABLE vocabulary_words ADD COLUMN grammar_note TEXT DEFAULT ''")
        if "rich_card_json" not in cols:
            conn.execute("ALTER TABLE vocabulary_words ADD COLUMN rich_card_json TEXT DEFAULT ''")

        doc_cols = [r["name"] for r in conn.execute("PRAGMA table_info(documents)").fetchall()]
        if "doc_format" not in doc_cols:
            conn.execute("ALTER TABLE documents ADD COLUMN doc_format TEXT DEFAULT 'standard'")
        if "glossar_meta_json" not in doc_cols:
            conn.execute("ALTER TABLE documents ADD COLUMN glossar_meta_json TEXT DEFAULT ''")

        conn.execute("CREATE INDEX IF NOT EXISTS idx_vocab_case ON vocabulary_words(grammatical_case)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_vocab_doc_section ON vocabulary_words(document_id, exam_unit, skill, teil)")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS translation_cache (
                text_lower TEXT PRIMARY KEY,
                source_text TEXT NOT NULL,
                arabic_translation TEXT NOT NULL,
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS group_review_dialogues (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                group_index INTEGER NOT NULL,
                start_pos INTEGER NOT NULL,
                end_pos INTEGER NOT NULL,
                word_ids_json TEXT NOT NULL,
                recycled_word_ids_json TEXT DEFAULT '[]',
                dialogue_json TEXT NOT NULL,
                provider TEXT DEFAULT '',
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(doc_id, group_index)
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_group_review_doc ON group_review_dialogues(doc_id, group_index)")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS word_review_sentences (
                word_id INTEGER PRIMARY KEY REFERENCES vocabulary_words(id) ON DELETE CASCADE,
                doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                sentence_de TEXT NOT NULL,
                sentence_ar TEXT NOT NULL,
                recycled_words_json TEXT DEFAULT '[]',
                provider TEXT DEFAULT '',
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_word_review_doc ON word_review_sentences(doc_id)")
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
            )
            """
        )
        _ensure_clipboard_item_sentences_table(conn)
        _ensure_memory_sentences_tables(conn)
        _ensure_trimmed_audio_table(conn)
        _ensure_trimmed_audio_transcripts_table(conn)
        _ensure_trimmed_audio_vocab_table(conn)
        _ensure_playlist_jobs_tables(conn)
        _ensure_reader_tables(conn)

        # Backfill grammatical_case for any existing vocabulary rows
        backfill_grammatical_cases(conn)

        logger.info("Database schema initialized successfully.")


def backfill_grammatical_cases(conn: sqlite3.Connection) -> None:
    """Classifies and populates grammatical_case for all existing vocabulary items."""
    try:
        from app.services.case_classifier import classify_case
        rows = conn.execute("SELECT id, synonym, word, is_verb, grammatical_case FROM vocabulary_words").fetchall()
        updates = []
        for r in rows:
            curr_case = r["grammatical_case"] if "grammatical_case" in r.keys() else None
            # Reclassify if missing or none
            if not curr_case or curr_case == "none":
                new_c = classify_case(r["synonym"], r["word"], bool(r["is_verb"]))
                if new_c != "none":
                    updates.append((new_c, r["id"]))
        if updates:
            conn.executemany("UPDATE vocabulary_words SET grammatical_case = ? WHERE id = ?", updates)
            logger.info(f"Backfilled grammatical_case for {len(updates)} vocabulary items.")
    except Exception as e:
        logger.warning(f"Could not backfill grammatical_case: {e}")


def _translation_cache_key(clean_text: str, source_lang: str = "de", target_lang: str = "ar") -> str:
    sl = (source_lang or "de").strip().lower()
    tl = (target_lang or "ar").strip().lower()
    base = clean_text.lower()
    return base if (sl == "de" and tl == "ar") else f"{sl}>{tl}:{base}"


def get_cached_translation(text: str, source_lang: str = "de", target_lang: str = "ar") -> str:
    """Returns permanently cached translation for a word/phrase, or empty string."""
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
                row_v = conn.execute(
                    "SELECT meaning FROM vocabulary_words WHERE lower(word) = ? AND meaning != '' LIMIT 1",
                    (clean.lower(),),
                ).fetchone()
                if row_v and row_v["meaning"]:
                    return str(row_v["meaning"]).strip()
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
    """Persists a non-empty translation in SQLite translation_cache keyed by language pair."""
    clean = " ".join((text or "").split())
    tr = " ".join((translated_text or "").split())
    if not clean or not tr or "MYMEMORY WARNING" in tr.upper():
        return
    key = _translation_cache_key(clean, source_lang, target_lang)
    try:
        with get_db() as conn:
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
    except Exception as e:
        logger.warning(f"Could not save translation_cache entry: {e}")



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
        )
        """
    )


CONTEXT_CACHE_SCHEMA_VERSION = "v2"


def context_translation_cache_key(word: str, context_sentence: str) -> tuple[str, str, str]:
    clean_word = " ".join((word or "").split())
    norm_sent = " ".join((context_sentence or "").split())[:800]
    sent_hash = hashlib.sha256(norm_sent.lower().encode("utf-8")).hexdigest()
    return f"{clean_word.lower()}::{CONTEXT_CACHE_SCHEMA_VERSION}::{sent_hash}", clean_word, sent_hash


def get_cached_context_translation(word: str, context_sentence: str):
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
        with get_db() as conn:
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
    except Exception as e:
        logger.warning(f"Could not save context_word_translations entry: {e}")


def _ensure_clipboard_item_sentences_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS clipboard_item_sentences (
            clip_key TEXT PRIMARY KEY,
            text_de TEXT NOT NULL,
            meaning_ar TEXT DEFAULT '',
            sentence_de TEXT NOT NULL,
            sentence_ar TEXT NOT NULL,
            provider TEXT DEFAULT 'gemini',
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        )
        """
    )


def get_all_clipboard_item_sentences() -> dict[str, dict[str, str]]:
    """Returns all permanently cached clipboard item sentences keyed by normalized clip_key."""
    try:
        conn = get_connection()
        try:
            _ensure_clipboard_item_sentences_table(conn)
            rows = conn.execute(
                """
                SELECT clip_key, text_de, meaning_ar, sentence_de, sentence_ar, provider
                FROM clipboard_item_sentences
                """
            ).fetchall()
            out: dict[str, dict[str, str]] = {}
            for r in rows:
                k = str(r["clip_key"] or "").strip()
                if not k:
                    continue
                out[k] = {
                    "clip_key": k,
                    "text_de": str(r["text_de"] or "").strip(),
                    "meaning_ar": str(r["meaning_ar"] or "").strip(),
                    "sentence_de": str(r["sentence_de"] or "").strip(),
                    "sentence_ar": str(r["sentence_ar"] or "").strip(),
                    "provider": str(r["provider"] or "gemini").strip(),
                }
            return out
        finally:
            conn.close()
    except Exception:
        return {}


def save_clipboard_item_sentence(
    clip_key: str,
    text_de: str,
    meaning_ar: str,
    sentence_de: str,
    sentence_ar: str,
    provider: str = "gemini",
) -> None:
    """Persists a generated German+Arabic sentence for a clipboard item keyed by clip_key."""
    key = " ".join((clip_key or "").split()).lower()
    sent_de = " ".join((sentence_de or "").split())
    if not key or not sent_de:
        return
    with get_db() as conn:
        _ensure_clipboard_item_sentences_table(conn)
        conn.execute(
            """
            INSERT INTO clipboard_item_sentences (
                clip_key, text_de, meaning_ar, sentence_de, sentence_ar, provider
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(clip_key) DO UPDATE SET
                text_de = excluded.text_de,
                meaning_ar = excluded.meaning_ar,
                sentence_de = excluded.sentence_de,
                sentence_ar = excluded.sentence_ar,
                provider = excluded.provider,
                created_at = CURRENT_TIMESTAMP
            """,
            (
                key,
                " ".join((text_de or "").split()),
                " ".join((meaning_ar or "").split()),
                sent_de,
                " ".join((sentence_ar or "").split()),
                (provider or "gemini").strip(),
            ),
        )


def _ensure_memory_sentences_tables(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS memory_sentences (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            text_de TEXT NOT NULL,
            manual_lines_text TEXT NOT NULL DEFAULT '',
            full_translation_ar TEXT NOT NULL,
            default_split_mode TEXT NOT NULL DEFAULT 'manual',
            glossary_json TEXT NOT NULL,
            tag TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL DEFAULT ''
        )
        """
    )
    ms_cols = [r["name"] for r in conn.execute("PRAGMA table_info(memory_sentences)").fetchall()]
    if "manual_lines_text" not in ms_cols:
        conn.execute("ALTER TABLE memory_sentences ADD COLUMN manual_lines_text TEXT NOT NULL DEFAULT ''")
        conn.execute("UPDATE memory_sentences SET manual_lines_text = text_de WHERE manual_lines_text = ''")
    if "updated_at" not in ms_cols:
        conn.execute("ALTER TABLE memory_sentences ADD COLUMN updated_at TEXT NOT NULL DEFAULT ''")
        conn.execute("UPDATE memory_sentences SET updated_at = created_at WHERE updated_at = ''")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS memory_sentence_splits (
            sentence_id INTEGER NOT NULL REFERENCES memory_sentences(id) ON DELETE CASCADE,
            split_mode TEXT NOT NULL,
            chunks_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY (sentence_id, split_mode)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS memory_chunk_translations (
            sentence_hash TEXT NOT NULL,
            chunk_de TEXT NOT NULL,
            translation_ar TEXT NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY (sentence_hash, chunk_de)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS memory_sentence_highlights (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            sentence_id INTEGER NOT NULL REFERENCES memory_sentences(id) ON DELETE CASCADE,
            target_scope TEXT NOT NULL DEFAULT 'full',
            chunk_index INTEGER NOT NULL DEFAULT -1,
            start_offset INTEGER NOT NULL,
            end_offset INTEGER NOT NULL,
            selected_text TEXT NOT NULL,
            color TEXT NOT NULL DEFAULT 'yellow',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_memory_sentence_highlights_sid ON memory_sentence_highlights(sentence_id, id ASC)"
    )


def _ensure_trimmed_audio_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS trimmed_audio_files (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            source_type TEXT NOT NULL,
            source_url TEXT DEFAULT '',
            original_filename TEXT NOT NULL,
            output_filename TEXT NOT NULL,
            original_duration_sec REAL NOT NULL,
            trimmed_duration_sec REAL NOT NULL,
            removed_pauses_count INTEGER NOT NULL,
            min_silence_sec REAL NOT NULL,
            keep_silence_sec REAL NOT NULL,
            noise_db INTEGER NOT NULL,
            has_raw_file INTEGER NOT NULL DEFAULT 1,
            pending_stage TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL
        )
        """
    )
    cols = {r[1] for r in conn.execute("PRAGMA table_info(trimmed_audio_files)").fetchall()}
    if "has_raw_file" not in cols:
        conn.execute("ALTER TABLE trimmed_audio_files ADD COLUMN has_raw_file INTEGER NOT NULL DEFAULT 1")
    if "pending_stage" not in cols:
        conn.execute("ALTER TABLE trimmed_audio_files ADD COLUMN pending_stage TEXT NOT NULL DEFAULT ''")


def _ensure_trimmed_audio_transcripts_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS trimmed_audio_transcripts (
            audio_item_id INTEGER PRIMARY KEY,
            language TEXT NOT NULL DEFAULT 'de',
            full_text TEXT NOT NULL,
            segments_json TEXT NOT NULL,
            words_json TEXT NOT NULL,
            provider TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )


def _ensure_trimmed_audio_vocab_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS trimmed_audio_vocab (
            audio_item_id INTEGER PRIMARY KEY,
            items_json TEXT NOT NULL,
            provider TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )


def _ensure_playlist_jobs_tables(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS playlist_jobs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            playlist_title TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'running',
            total_count INTEGER NOT NULL DEFAULT 0,
            completed_count INTEGER NOT NULL DEFAULT 0,
            failed_count INTEGER NOT NULL DEFAULT 0,
            pending_count INTEGER NOT NULL DEFAULT 0,
            run_trim INTEGER NOT NULL DEFAULT 1,
            run_transcribe INTEGER NOT NULL DEFAULT 1,
            run_extract_vocab INTEGER NOT NULL DEFAULT 1,
            delete_raw_after_trim INTEGER NOT NULL DEFAULT 1,
            min_silence_sec REAL NOT NULL DEFAULT 2.0,
            keep_silence_sec REAL NOT NULL DEFAULT 0.7,
            noise_db INTEGER NOT NULL DEFAULT -35,
            current_video_title TEXT DEFAULT '',
            current_stage TEXT DEFAULT '',
            cancel_requested INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS playlist_job_items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            job_id INTEGER NOT NULL,
            position INTEGER NOT NULL,
            video_id TEXT NOT NULL,
            url TEXT NOT NULL,
            title TEXT NOT NULL,
            audio_item_id INTEGER DEFAULT NULL,
            status TEXT NOT NULL DEFAULT 'queued',
            stage_label TEXT DEFAULT '',
            error_message TEXT DEFAULT '',
            updated_at TEXT NOT NULL
        )
        """
    )


def _ensure_reader_tables(conn: sqlite3.Connection) -> None:
    db_path = get_db_path()
    cache_key = _db_file_cache_key(db_path)
    if cache_key in _SP_READER_TABLES_KEYS and cache_key[1] != 0:
        return
    if cache_key in _SP_READER_TABLES_KEYS:
        cnt_row = conn.execute(
            """
            SELECT COUNT(*) AS cnt FROM sqlite_master
            WHERE type='table' AND name IN (
                'reader_b2_expansion_cache',
                'reader_b2_pinned_starters',
                'reader_b2_improvisations'
            )
            """
        ).fetchone()
        if cnt_row and int(cnt_row["cnt"]) == 3:
            return
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS reader_documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            file_type TEXT NOT NULL,
            original_filename TEXT NOT NULL,
            stored_filename TEXT NOT NULL,
            file_size_bytes INTEGER NOT NULL,
            page_count INTEGER NOT NULL DEFAULT 1,
            last_page INTEGER NOT NULL DEFAULT 1,
            last_zoom REAL NOT NULL DEFAULT 1.0,
            html_content TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    existing_cols = {
        str(row["name"]).lower()
        for row in conn.execute("PRAGMA table_info(reader_documents)").fetchall()
    }
    migrations = [
        ("clarity_boost", "ALTER TABLE reader_documents ADD COLUMN clarity_boost INTEGER NOT NULL DEFAULT 0"),
        ("ink_mode", "ALTER TABLE reader_documents ADD COLUMN ink_mode TEXT NOT NULL DEFAULT 'original'"),
        ("warm_paper", "ALTER TABLE reader_documents ADD COLUMN warm_paper INTEGER NOT NULL DEFAULT 0"),
        ("view_mode", "ALTER TABLE reader_documents ADD COLUMN view_mode TEXT NOT NULL DEFAULT 'original'"),
    ]
    for col_name, ddl in migrations:
        if col_name not in existing_cols:
            conn.execute(ddl)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS reader_highlights (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            doc_id INTEGER NOT NULL REFERENCES reader_documents(id) ON DELETE CASCADE,
            page_num INTEGER NOT NULL DEFAULT 1,
            color TEXT NOT NULL DEFAULT 'yellow',
            selected_text TEXT NOT NULL,
            rects_json TEXT NOT NULL,
            note TEXT DEFAULT '',
            created_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_reader_highlights_doc_page ON reader_highlights(doc_id, page_num)"
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS reader_drawings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            doc_id INTEGER NOT NULL,
            page_num INTEGER NOT NULL DEFAULT 1,
            tool TEXT NOT NULL,
            color TEXT NOT NULL,
            stroke_width REAL NOT NULL DEFAULT 0.004,
            opacity REAL NOT NULL DEFAULT 1.0,
            points_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_reader_drawings_doc_page ON reader_drawings(doc_id, page_num)"
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS reader_passage_translations (
            passage_hash TEXT PRIMARY KEY,
            text_de TEXT NOT NULL,
            translation_ar TEXT NOT NULL,
            provider TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS reader_ocr_pages (
            doc_id INTEGER NOT NULL,
            page_num INTEGER NOT NULL,
            words_json TEXT NOT NULL,
            clean_paragraphs_json TEXT NOT NULL,
            cleaned_ai_paragraphs_json TEXT DEFAULT '',
            engine TEXT NOT NULL,
            created_at TEXT NOT NULL,
            PRIMARY KEY (doc_id, page_num)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS reader_answer_keys (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            doc_id INTEGER NOT NULL,
            source_name TEXT NOT NULL,
            answers_json TEXT NOT NULL,
            tests_count INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_reader_answer_keys_doc ON reader_answer_keys(doc_id)"
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS reader_lesen_analyses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            doc_id INTEGER NOT NULL,
            modelltest_num INTEGER DEFAULT 0,
            teil_num INTEGER NOT NULL,
            page_start INTEGER NOT NULL,
            page_end INTEGER NOT NULL,
            used_answer_key INTEGER NOT NULL DEFAULT 0,
            analysis_json TEXT NOT NULL,
            highlights_json TEXT NOT NULL,
            provider TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS idx_reader_lesen_unique
        ON reader_lesen_analyses(doc_id, teil_num, page_start, page_end)
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS reader_notes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            doc_id INTEGER NOT NULL,
            page_num INTEGER NOT NULL DEFAULT 1,
            note_type TEXT NOT NULL DEFAULT 'callout',
            anchor_x REAL NOT NULL,
            anchor_y REAL NOT NULL,
            box_x REAL NOT NULL,
            box_y REAL NOT NULL,
            color TEXT NOT NULL DEFAULT 'amber',
            word_text TEXT DEFAULT '',
            body TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_reader_notes_doc_page ON reader_notes(doc_id, page_num)"
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS reader_lesen_mistakes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            doc_id INTEGER NOT NULL,
            analysis_id INTEGER NOT NULL,
            q_num INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            UNIQUE(doc_id, analysis_id, q_num)
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS reader_lesen_drawings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            doc_id INTEGER NOT NULL,
            analysis_id INTEGER NOT NULL,
            section_key TEXT NOT NULL,
            tool TEXT NOT NULL,
            color TEXT NOT NULL,
            stroke_width REAL NOT NULL DEFAULT 0.006,
            opacity REAL NOT NULL DEFAULT 1.0,
            points_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_reader_lesen_drawings_doc_ana ON reader_lesen_drawings(doc_id, analysis_id)"
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS reader_lesen_card_notes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            doc_id INTEGER NOT NULL,
            analysis_id INTEGER NOT NULL,
            q_num INTEGER NOT NULL,
            question_text TEXT NOT NULL DEFAULT '',
            answer_text TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_reader_lesen_card_notes_lookup ON reader_lesen_card_notes(doc_id, analysis_id, q_num)"
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS reader_lesen_rules (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_key TEXT NOT NULL DEFAULT '',
            doc_id INTEGER NOT NULL DEFAULT 0,
            doc_title TEXT NOT NULL DEFAULT '',
            analysis_id INTEGER NOT NULL DEFAULT 0,
            q_num INTEGER NOT NULL DEFAULT 0,
            modelltest_num INTEGER NOT NULL DEFAULT 0,
            teil_tag TEXT NOT NULL DEFAULT 'عام',
            meta_label TEXT NOT NULL DEFAULT '',
            reliability_tier TEXT NOT NULL DEFAULT '',
            rule_html TEXT NOT NULL DEFAULT '',
            rule_text TEXT NOT NULL DEFAULT '',
            evidence_html TEXT NOT NULL DEFAULT '',
            include_evidence INTEGER NOT NULL DEFAULT 1,
            personal_note_html TEXT NOT NULL DEFAULT '',
            personal_note_text TEXT NOT NULL DEFAULT '',
            is_collapsed INTEGER NOT NULL DEFAULT 0,
            sort_order INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_reader_lesen_rules_order ON reader_lesen_rules(sort_order ASC, id ASC)"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_reader_lesen_rules_source ON reader_lesen_rules(source_key)"
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS reader_personal_notes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL DEFAULT '',
            category_tag TEXT NOT NULL DEFAULT 'عام',
            body_html TEXT NOT NULL DEFAULT '',
            body_text TEXT NOT NULL DEFAULT '',
            is_collapsed INTEGER NOT NULL DEFAULT 0,
            sort_order INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_reader_personal_notes_order ON reader_personal_notes(sort_order ASC, id ASC)"
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS reader_notebook_drawings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            target_type TEXT NOT NULL,
            target_id INTEGER NOT NULL,
            tool TEXT NOT NULL,
            color TEXT NOT NULL,
            stroke_width REAL NOT NULL DEFAULT 0.006,
            opacity REAL NOT NULL DEFAULT 1.0,
            points_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_reader_notebook_drawings_target ON reader_notebook_drawings(target_type, target_id, id ASC)"
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS reader_text_edits (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            doc_id INTEGER NOT NULL,
            page_num INTEGER NOT NULL DEFAULT 1,
            edit_type TEXT NOT NULL DEFAULT 'replace',
            x_norm REAL NOT NULL DEFAULT 0.0,
            y_norm REAL NOT NULL DEFAULT 0.0,
            w_norm REAL NOT NULL DEFAULT 0.1,
            h_norm REAL NOT NULL DEFAULT 0.04,
            original_text TEXT NOT NULL DEFAULT '',
            new_text TEXT NOT NULL DEFAULT '',
            font_size REAL NOT NULL DEFAULT 16.0,
            font_weight TEXT NOT NULL DEFAULT 'normal',
            text_color TEXT NOT NULL DEFAULT '#111827',
            bg_mode TEXT NOT NULL DEFAULT 'auto',
            bg_color TEXT NOT NULL DEFAULT '#ffffff',
            text_dir TEXT NOT NULL DEFAULT 'auto',
            docx_anchor_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY (doc_id) REFERENCES reader_documents(id) ON DELETE CASCADE
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_reader_text_edits_doc_page ON reader_text_edits(doc_id, page_num, id ASC)"
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS reader_context_alternatives_cache (
            cache_key TEXT PRIMARY KEY,
            target_text TEXT NOT NULL,
            sentence_text TEXT NOT NULL,
            sentence_hash TEXT NOT NULL,
            mode TEXT NOT NULL DEFAULT 'word',
            result_json TEXT NOT NULL,
            provider TEXT NOT NULL DEFAULT 'groq',
            model TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_reader_alt_cache_sent ON reader_context_alternatives_cache(sentence_hash)"
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS reader_b2_expansion_cache (
            cache_key TEXT PRIMARY KEY,
            topic_title TEXT NOT NULL DEFAULT '',
            option_title TEXT NOT NULL DEFAULT '',
            selected_text TEXT NOT NULL,
            result_json TEXT NOT NULL,
            provider TEXT NOT NULL DEFAULT 'groq',
            model TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_reader_b2_exp_updated ON reader_b2_expansion_cache(updated_at DESC)"
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS reader_b2_pinned_starters (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            section TEXT NOT NULL,
            starter_text TEXT NOT NULL,
            is_active INTEGER NOT NULL DEFAULT 1,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL DEFAULT ''
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_reader_b2_starters_sec ON reader_b2_pinned_starters(section, id ASC)"
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS reader_b2_improvisations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            option_key TEXT NOT NULL,
            section TEXT NOT NULL,
            user_input TEXT NOT NULL,
            input_lang TEXT NOT NULL DEFAULT 'de',
            active_starter TEXT NOT NULL DEFAULT '',
            result_json TEXT NOT NULL,
            provider TEXT NOT NULL DEFAULT 'groq',
            model TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_reader_b2_improv_lookup ON reader_b2_improvisations(option_key, id DESC)"
    )
    with _SP_DB_LOCK:
        _SP_READER_TABLES_KEYS.add(_db_file_cache_key(get_db_path()))


if __name__ == "__main__":
    init_db()
    print("DB initialized successfully.")
