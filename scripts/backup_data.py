"""Safe 1-click private data backup for the self-contained videos1 monorepo.

Uses sqlite3.Connection.backup() so live WAL-mode databases are backed up
consistently without losing uncommitted WAL frames, verifies PRAGMA
integrity_check on every backed-up database, and packages ONLY private
non-Git files (.env files and SQLite databases) into a timestamped zip inside
D:\\DeutschApp_Backup.
"""

from __future__ import annotations

import argparse
import shutil
import sqlite3
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_BACKUP_DIR = Path(r"D:\DeutschApp_Backup")

ENV_REL_PATHS = [
    Path(".env"),
    Path("sprechen1") / ".env",
    Path("german_coach") / ".env",
    Path("english_vocab") / ".env",
    Path("english_coach") / ".env",
]

DB_REL_PATHS = [
    Path("cache.db"),
    Path("sprechen1") / "sprechen.db",
    Path("german_coach") / "data" / "german_coach.db",
    Path("english_vocab") / "english_vocab.db",
    Path("english_coach") / "data" / "english_coach.db",
]


def backup_sqlite_wal_safe(src_db: Path, dst_db: Path) -> str:
    """Copies a SQLite DB using sqlite3.Connection.backup() and returns integrity status."""
    dst_db.parent.mkdir(parents=True, exist_ok=True)
    src_conn = sqlite3.connect(str(src_db))
    dst_conn = sqlite3.connect(str(dst_db))
    try:
        with dst_conn:
            src_conn.backup(dst_conn)
        result = dst_conn.execute("PRAGMA integrity_check").fetchone()
        return str(result[0]) if result else "unknown"
    finally:
        dst_conn.close()
        src_conn.close()


def create_data_backup(base_dir: Path = BASE_DIR, backup_dir: Path = DEFAULT_BACKUP_DIR) -> Path:
    """Creates a timestamped backup zip of private .env and SQLite DB files."""
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    zip_path = backup_dir / f"deutsch_data_backup_{stamp}.zip"

    if zip_path.exists():
        stamp_sec = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        zip_path = backup_dir / f"deutsch_data_backup_{stamp_sec}.zip"

    staged_files: list[tuple[Path, Path]] = []

    with tempfile.TemporaryDirectory(prefix="deutsch_backup_") as tmp:
        tmp_root = Path(tmp)

        for rel in ENV_REL_PATHS:
            src = base_dir / rel
            if src.is_file():
                dst = tmp_root / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                staged_files.append((dst, rel))
                print(f"[ENV] {rel} ({dst.stat().st_size} bytes)")

        for rel in DB_REL_PATHS:
            src = base_dir / rel
            if src.is_file():
                dst = tmp_root / rel
                integrity = backup_sqlite_wal_safe(src, dst)
                if integrity != "ok":
                    raise RuntimeError(f"SQLite integrity check failed for {rel}: {integrity}")
                staged_files.append((dst, rel))
                print(f"[DB ] {rel} ({dst.stat().st_size} bytes, integrity={integrity})")

        if not staged_files:
            raise RuntimeError(f"No .env or .db files found under {base_dir}")

        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for file_path, arc_rel in staged_files:
                zf.write(file_path, arcname=arc_rel.as_posix())

    print(f"[OK ] Backup archive created: {zip_path} ({zip_path.stat().st_size} bytes, {len(staged_files)} files)")
    return zip_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a WAL-safe backup of private DeutschApp data.")
    parser.add_argument("--base-dir", type=Path, default=BASE_DIR)
    parser.add_argument("--backup-dir", type=Path, default=DEFAULT_BACKUP_DIR)
    args = parser.parse_args()
    create_data_backup(base_dir=args.base_dir, backup_dir=args.backup_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
