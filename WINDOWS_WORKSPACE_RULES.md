# DeutschApp — Single Standalone Windows Monorepo (`videos1`)

This file is the permanent source of truth for any AI coding assistant working in `D:\DeutschApp\deutsch_windows_bundle\videos1` on Windows (`DELL@DESKTOP-2G6DAK2`).

---

## 1. Standalone Monorepo Architecture

- **Monorepo Root (`APP_ROOT`):** `D:\DeutschApp\deutsch_windows_bundle\videos1`
- **Single GitHub Repository:** `git@github.com:abdoamazon093-hash/videos1.git` (`abdoamazon093-hash/videos1`)
- **Self-Contained Python Virtual Environment:** `D:\DeutschApp\deutsch_windows_bundle\videos1\.venv\Scripts\python.exe`
- **Local Backup Archive Directory:** `D:\DeutschApp_Backup\`
- **OS:** Windows (NO Linux `systemctl`, NO `/root/...` paths, NO `BASE_DIR.parent` dependencies)

### Active FastAPI Services Inside `videos1\`

| Sub-App / Component | Directory (Inside `videos1\`) | Local URL | Current `VERSION` | Production SQLite DB (DO NOT pollute) |
|---|---|---|---|---|
| Unified Portal (`videos1`) | `D:\DeutschApp\deutsch_windows_bundle\videos1` | `http://127.0.0.1:8095` (listens on `0.0.0.0:8095`) | `v56` | `cache.db` |
| Vocab Tutor (`sprechen1`) | `D:\DeutschApp\deutsch_windows_bundle\videos1\sprechen1` | `http://127.0.0.1:8085` | `v48` | `sprechen1\sprechen.db` |
| German Coach (`german_coach`) | `D:\DeutschApp\deutsch_windows_bundle\videos1\german_coach` | `http://127.0.0.1:8000` | `v57` | `german_coach\data\german_coach.db` |
| English Vocab (optional) | `D:\DeutschApp\deutsch_windows_bundle\videos1\english_vocab` | `http://127.0.0.1:8086` | `v51` | `english_vocab\english_vocab.db` |
| English Coach (optional) | `D:\DeutschApp\deutsch_windows_bundle\videos1\english_coach` | `http://127.0.0.1:8001` | `v51` | `english_coach\data\english_coach.db` |

> **Single Source of Truth:** All edits to the Portal, Vocab Tutor (`sprechen1/`), and German Coach (`german_coach/`) happen directly inside `D:\DeutschApp\deutsch_windows_bundle\videos1`. Do NOT depend on outer sibling directories.

---

## 2. Windows Start / Stop / Setup / Backup Scripts (Inside `videos1\`)

- **Setup `.venv`:** `D:\DeutschApp\deutsch_windows_bundle\videos1\1_setup_windows.bat`
- **Start all 3 apps:** `D:\DeutschApp\deutsch_windows_bundle\videos1\2_start_deutsch.bat`
- **Stop all 3 apps:** `D:\DeutschApp\deutsch_windows_bundle\videos1\3_stop_deutsch.bat`
- **1-Click Private Data Backup:** `D:\DeutschApp\deutsch_windows_bundle\videos1\4_backup_data.bat` (runs `scripts\backup_data.py` via `.venv\Scripts\python.exe`, uses `sqlite3.Connection.backup()` + `PRAGMA integrity_check`, and saves `D:\DeutschApp_Backup\deutsch_data_backup_YYYY-MM-DD_HHMM.zip`)
- **Silent Desktop App Launcher:** `D:\DeutschApp\deutsch_windows_bundle\videos1\launch_de_coach.vbs` (runs `scripts\launch_app.py` via `.venv\Scripts\pythonw.exe` with zero terminal windows and opens `http://localhost:8095` in standalone `--app` mode)
- **Desktop Shortcut:** Single clean `DE Coach.lnk` on Desktop (created by `create_shortcuts.vbs` with `static\icons\de_coach.ico`)

> **Agent note:** The `.bat` files end with `pause`, so do not run them directly inside non-interactive agent terminals. Verify live services via HTTP (`8095`, `8085`, `8000`) and run `scripts\backup_data.py` directly via `.venv\Scripts\python.exe` when testing backups.

---

## 3. Windows Git & SSH Configuration

- `ssh` and `scp` are not in default PowerShell `PATH`; use Git's bundled binaries (`C:\Program Files\Git\usr\bin\ssh.exe`).
- Passwordless SSH key: `C:\Users\DELL\.ssh\id_ed25519` (NEVER read/print/commit).
- Local Git config in `videos1\`:
  - `user.name`: `abdoamazon093-hash`
  - `user.email`: `abdoamazon093@gmail.com`
  - `core.sshCommand`: `C:/PROGRA~1/Git/usr/bin/ssh.exe -i C:/Users/DELL/.ssh/id_ed25519`

---

## 4. Strict Security & `.gitignore` Rules (ZERO EXCEPTIONS)

NEVER read, print, log, stage, commit, or push:
- `C:\Users\DELL\.ssh\id_ed25519`
- Any `.env` or `.env.*` file at any depth (`**/.env`, `**/.env.*`, except `.env.example`)
- Any SQLite database or journal (`*.db`, `*.db-journal`, `*.db-wal`, `*.db-shm`, `*.db.gz`, `*.raw.db`, `*.sqlite*`)
- `tts_cache/`, `**/tts_cache/`, `.venv/`, `venv/`, `__pycache__/`, `*.log`, `*.zip`, `.pytest_cache/`, `uploads/`, `backups/`

Always verify `git status` and `git diff --cached --name-only` before every commit.

---

## 5. Mandatory Testing & GitHub Release Workflow (Every Edit)

Every code modification in `videos1\` MUST follow this workflow:
1. **Isolated tests across all 3 suites:** Run `.\.venv\Scripts\python.exe -m pytest` on `tests/`, `sprechen1/tests/`, and `german_coach/tests/` using isolated temp DBs (never touching production SQLite files).
2. **Bump version:** Increment `VERSION` (and matching version references/tests).
3. **Security check:** Run `git status` and `git diff --cached --name-only` to confirm ZERO `.env`, `.db`, `tts_cache/`, `.venv/`, or secret files are staged.
4. **Hard-restart local servers & verify live output after EVERY edit:** Always stop old listeners on `8095/8085/8000`, launch fresh detached processes from `videos1\.venv` (redirecting `stdin/stdout/stderr` to `DEVNULL` with `DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW`), and verify live HTML/API output on `http://127.0.0.1:8095` (including `Cache-Control: no-store` headers and current version) before reporting completion.
5. **Commit, tag, and push immediately:**
   ```powershell
   git commit -m "<clear message>"
   git tag v<new_version>
   git push origin main
   git push origin --tags
   ```

---

## 6. Communication Style With the User

- Always reply in **simple Egyptian Arabic**, direct and practical, without coding jargon or guessing.
- **Accuracy > Confidence:** Inspect files first and verify every path, setting, and test result with real command output.
