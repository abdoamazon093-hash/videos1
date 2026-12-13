"""Local FFmpeg Silence Shortening & YouTube Audio Trimmer Engine (Zero AI API)."""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

from app import config as app_config
from app.db import _ensure_trimmed_audio_table, get_db

logger = logging.getLogger("audio_trimmer")

_WIN_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)
MAX_UPLOAD_BYTES = 200 * 1024 * 1024  # 200 MB

ALLOWED_AUDIO_EXTENSIONS = {
    ".mp3",
    ".wav",
    ".m4a",
    ".ogg",
    ".aac",
    ".flac",
    ".opus",
    ".mp4",
    ".webm",
    ".mkv",
    ".mov",
}

_YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
    "www.youtu.be",
    "youtube-nocookie.com",
    "www.youtube-nocookie.com",
}


def get_audio_trimmer_dir() -> Path:
    override = os.getenv("AUDIO_TRIMMER_DIR", "").strip()
    base = Path(override) if override else (Path(app_config.BASE_DIR) / "data" / "audio_trimmer")
    base.mkdir(parents=True, exist_ok=True)
    return base


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def clamp_trim_params(
    min_silence_sec: float = 2.0,
    keep_silence_sec: float = 0.7,
    noise_db: int = -35,
) -> Tuple[float, float, int]:
    try:
        min_s = round(max(0.5, min(10.0, float(min_silence_sec))), 2)
    except Exception:
        min_s = 2.0
    try:
        keep_s = round(max(0.1, min(2.0, float(keep_silence_sec))), 2)
    except Exception:
        keep_s = 0.7
    try:
        db = int(round(max(-55, min(-20, float(noise_db)))))
    except Exception:
        db = -35
    # Ensure keep_silence never exceeds min_silence
    if keep_s > min_s:
        keep_s = min_s
    return min_s, keep_s, db


def _find_ffmpeg_exe() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg  # type: ignore

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).is_file():
            return exe
    except Exception:
        pass
    raise RuntimeError("لم يتم العثور على أداة FFmpeg على النظام.")


def _find_ffprobe_exe() -> Optional[str]:
    return shutil.which("ffprobe")


def _run_subprocess(cmd: List[str], timeout_sec: int = 300) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        stdin=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_sec,
        creationflags=_WIN_FLAGS,
    )


def probe_duration_sec(file_path: Path) -> float:
    ffprobe = _find_ffprobe_exe()
    if ffprobe:
        res = _run_subprocess(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(file_path),
            ],
            timeout_sec=30,
        )
        if res.returncode == 0 and res.stdout.strip():
            try:
                val = float(res.stdout.strip())
                if val > 0:
                    return val
            except ValueError:
                pass

    ffmpeg = _find_ffmpeg_exe()
    res = _run_subprocess([ffmpeg, "-i", str(file_path)], timeout_sec=30)
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", res.stderr or "")
    if not m:
        raise RuntimeError("تعذر قراءة مدة الملف الصوتي عبر FFmpeg.")
    hh, mm, ss = int(m.group(1)), int(m.group(2)), float(m.group(3))
    return hh * 3600.0 + mm * 60.0 + ss


def detect_silences(
    input_path: Path,
    original_duration_sec: float,
    min_silence_sec: float,
    noise_db: int,
) -> List[Tuple[float, float]]:
    ffmpeg = _find_ffmpeg_exe()
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-nostats",
        "-i",
        str(input_path),
        "-af",
        f"silencedetect=noise={noise_db}dB:d={min_silence_sec}",
        "-f",
        "null",
        "-",
    ]
    res = _run_subprocess(cmd, timeout_sec=300)
    if res.returncode != 0 and "silence_" not in (res.stderr or "") and "Audio:" not in (res.stderr or ""):
        raise RuntimeError("فشل تحليل الفواصل الصوتية في الملف عبر FFmpeg.")

    silences: List[Tuple[float, float]] = []
    cur_start: Optional[float] = None
    for line in (res.stderr or "").splitlines():
        ms = re.search(r"silence_start:\s*([0-9]+(?:\.[0-9]+)?)", line)
        if ms:
            cur_start = float(ms.group(1))
            continue
        me = re.search(r"silence_end:\s*([0-9]+(?:\.[0-9]+)?)", line)
        if me:
            end_t = float(me.group(1))
            start_t = cur_start if cur_start is not None else max(0.0, end_t - min_silence_sec)
            if end_t - start_t >= (min_silence_sec - 0.02):
                silences.append((max(0.0, start_t), min(original_duration_sec, end_t)))
            cur_start = None

    if cur_start is not None and (original_duration_sec - cur_start) >= (min_silence_sec - 0.02):
        silences.append((max(0.0, cur_start), original_duration_sec))

    return silences


def compute_kept_speech_segments(
    original_duration_sec: float,
    silences: List[Tuple[float, float]],
    keep_silence_sec: float,
) -> List[Tuple[float, float]]:
    if original_duration_sec <= 0.05:
        return [(0.0, max(0.05, original_duration_sec))]
    if not silences:
        return [(0.0, original_duration_sec)]

    half_pad = keep_silence_sec / 2.0
    raw_kept: List[Tuple[float, float]] = []
    cursor = 0.0

    for idx, (s_start, s_end) in enumerate(silences):
        # Leading silence right at file start: keep at most min(half_pad, 0.35s) before speech starts
        if idx == 0 and s_start <= 0.05:
            cursor = max(0.0, s_end - min(half_pad, keep_silence_sec))
            continue

        seg_end = min(original_duration_sec, s_start + half_pad)
        if seg_end - cursor >= 0.04:
            raw_kept.append((cursor, seg_end))

        # Trailing silence at very end of file: already padded above, nothing left after s_end
        if s_end >= original_duration_sec - 0.05:
            cursor = original_duration_sec
        else:
            cursor = max(0.0, s_end - half_pad)

    if original_duration_sec - cursor >= 0.04:
        raw_kept.append((cursor, original_duration_sec))

    if not raw_kept:
        return [(0.0, min(original_duration_sec, max(0.2, keep_silence_sec)))]

    # Merge any overlapping or nearly touching intervals cleanly
    merged: List[Tuple[float, float]] = [raw_kept[0]]
    for st, en in raw_kept[1:]:
        prev_st, prev_en = merged[-1]
        if st <= prev_en + 0.02:
            merged[-1] = (prev_st, max(prev_en, en))
        else:
            merged.append((st, en))
    return merged


def trim_audio_silences_ffmpeg(
    input_path: Path,
    output_path: Path,
    min_silence_sec: float = 2.0,
    keep_silence_sec: float = 0.7,
    noise_db: int = -35,
) -> Dict[str, Any]:
    min_s, keep_s, db = clamp_trim_params(min_silence_sec, keep_silence_sec, noise_db)
    original_dur = probe_duration_sec(input_path)
    silences = detect_silences(input_path, original_dur, min_s, db)
    removed_count = len(silences)
    ffmpeg = _find_ffmpeg_exe()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if removed_count == 0:
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(input_path),
            "-vn",
            "-acodec",
            "libmp3lame",
            "-b:a",
            "128k",
            "-ar",
            "44100",
            str(output_path),
        ]
        res = _run_subprocess(cmd, timeout_sec=300)
        if res.returncode != 0 or not output_path.is_file():
            raise RuntimeError(f"فشل تحويل الصوت عبر FFmpeg: {(res.stderr or '')[:220]}")
    else:
        kept = compute_kept_speech_segments(original_dur, silences, keep_s)
        filter_lines: List[str] = []
        concat_inputs: List[str] = []
        for idx, (st, en) in enumerate(kept):
            dur = max(0.05, en - st)
            fade_d = min(0.015, dur / 3.0)
            parts = [f"[0:a]atrim=start={st:.3f}:end={en:.3f},asetpts=PTS-STARTPTS"]
            if idx > 0:
                parts.append(f"afade=t=in:st=0:d={fade_d:.4f}")
            if idx < len(kept) - 1:
                out_st = max(0.0, dur - fade_d)
                parts.append(f"afade=t=out:st={out_st:.4f}:d={fade_d:.4f}")
            label = f"a{idx}"
            filter_lines.append(f"{','.join(parts)}[{label}]")
            concat_inputs.append(f"[{label}]")

        if len(kept) == 1:
            # Single slice: rename directly without concat
            filter_lines[-1] = filter_lines[-1].rsplit("[a0]", 1)[0] + "[outa]"
        else:
            filter_lines.append(f"{''.join(concat_inputs)}concat=n={len(kept)}:v=0:a=1[outa]")

        filter_script = ";\n".join(filter_lines)
        with tempfile.NamedTemporaryFile("w", suffix=".txt", encoding="utf-8", delete=False) as tf:
            tf.write(filter_script)
            script_path = Path(tf.name)

        try:
            cmd = [
                ffmpeg,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(input_path),
                "-filter_complex_script",
                str(script_path),
                "-map",
                "[outa]",
                "-vn",
                "-acodec",
                "libmp3lame",
                "-b:a",
                "128k",
                "-ar",
                "44100",
                str(output_path),
            ]
            res = _run_subprocess(cmd, timeout_sec=300)
            if res.returncode != 0 or not output_path.is_file():
                raise RuntimeError(f"فشل قص ودمج الصوت عبر FFmpeg: {(res.stderr or '')[:220]}")
        finally:
            try:
                script_path.unlink(missing_ok=True)
            except Exception:
                pass

    trimmed_dur = probe_duration_sec(output_path)
    return {
        "original_duration_sec": round(original_dur, 2),
        "trimmed_duration_sec": round(trimmed_dur, 2),
        "removed_pauses_count": removed_count,
        "min_silence_sec": min_s,
        "keep_silence_sec": keep_s,
        "noise_db": db,
    }


def is_valid_youtube_url(url: str) -> bool:
    try:
        parsed = urlparse(str(url or "").strip())
        if parsed.scheme not in ("http", "https"):
            return False
        host = (parsed.hostname or "").lower()
        return host in _YOUTUBE_HOSTS
    except Exception:
        return False


def download_youtube_audio(url: str, dest_dir: Path, file_stem: str) -> Tuple[Path, str]:
    clean_url = str(url or "").strip()
    if not is_valid_youtube_url(clean_url):
        raise ValueError("رابط يوتيوب غير صالح. استخدم رابطاً يبدأ بـ https://www.youtube.com أو https://youtu.be")

    try:
        import yt_dlp  # type: ignore
    except ImportError as exc:
        raise RuntimeError("مكتبة yt-dlp غير مثبتة في البيئة الحالية.") from exc

    dest_dir.mkdir(parents=True, exist_ok=True)
    out_tmpl = str(dest_dir / f"{file_stem}.%(ext)s")
    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": out_tmpl,
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "socket_timeout": 30,
        "retries": 2,
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(clean_url, download=True)
            title = str((info or {}).get("title") or "").strip()
            downloaded = Path(ydl.prepare_filename(info))
            if not downloaded.is_file():
                matches = sorted(dest_dir.glob(f"{file_stem}.*"))
                if not matches:
                    raise RuntimeError("لم يتم العثور على الملف الصوتي بعد التحميل من يوتيوب.")
                downloaded = matches[0]
            return downloaded, title
    except Exception as exc:
        msg = str(exc)
        low = msg.lower()
        if "private" in low or "unavailable" in low or "copyright" in low or "blocked" in low:
            raise RuntimeError("الفيديو غير متاح أو محجوب أو خاص على يوتيوب.") from exc
        if "sign in" in low or "bot" in low:
            raise RuntimeError("يوتيوب طلب تسجيل دخول لهذا الفيديو حالياً — يمكنك تحميل الصوت على جهازك ثم رفعه مباشرة من تبويب «رفع ملف».") from exc
        raise RuntimeError(f"تعذر تحميل الصوت من يوتيوب: {msg[:180]}") from exc


def _serialize_audio_row(row: Any) -> Dict[str, Any]:
    orig_sec = float(row["original_duration_sec"])
    trim_sec = float(row["trimmed_duration_sec"])
    saved_sec = round(max(0.0, orig_sec - trim_sec), 2)
    return {
        "id": int(row["id"]),
        "title": str(row["title"]),
        "source_type": str(row["source_type"]),
        "source_url": str(row["source_url"] or ""),
        "original_filename": str(row["original_filename"]),
        "output_filename": str(row["output_filename"]),
        "original_duration_sec": orig_sec,
        "trimmed_duration_sec": trim_sec,
        "saved_duration_sec": saved_sec,
        "removed_pauses_count": int(row["removed_pauses_count"]),
        "min_silence_sec": float(row["min_silence_sec"]),
        "keep_silence_sec": float(row["keep_silence_sec"]),
        "noise_db": int(row["noise_db"]),
        "created_at": str(row["created_at"]),
    }


def list_trimmed_audio_items() -> List[Dict[str, Any]]:
    with get_db() as conn:
        _ensure_trimmed_audio_table(conn)
        rows = conn.execute(
            """
            SELECT * FROM trimmed_audio_files
            ORDER BY id DESC
            """
        ).fetchall()
    return [_serialize_audio_row(r) for r in rows]


def get_trimmed_audio_item(item_id: int) -> Optional[Dict[str, Any]]:
    with get_db() as conn:
        _ensure_trimmed_audio_table(conn)
        row = conn.execute(
            "SELECT * FROM trimmed_audio_files WHERE id = ?",
            (item_id,),
        ).fetchone()
    return _serialize_audio_row(row) if row else None


def save_trimmed_audio_record(
    *,
    title: str,
    source_type: str,
    source_url: str,
    original_filename: str,
    output_filename: str,
    metrics: Dict[str, Any],
) -> Dict[str, Any]:
    now_iso = _utc_now_iso()
    with get_db() as conn:
        _ensure_trimmed_audio_table(conn)
        cur = conn.execute(
            """
            INSERT INTO trimmed_audio_files (
                title, source_type, source_url, original_filename, output_filename,
                original_duration_sec, trimmed_duration_sec, removed_pauses_count,
                min_silence_sec, keep_silence_sec, noise_db, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                title,
                source_type,
                source_url,
                original_filename,
                output_filename,
                metrics["original_duration_sec"],
                metrics["trimmed_duration_sec"],
                metrics["removed_pauses_count"],
                metrics["min_silence_sec"],
                metrics["keep_silence_sec"],
                metrics["noise_db"],
                now_iso,
            ),
        )
        new_id = int(cur.lastrowid)
        row = conn.execute("SELECT * FROM trimmed_audio_files WHERE id = ?", (new_id,)).fetchone()
    return _serialize_audio_row(row)


def process_uploaded_audio(
    *,
    raw_file_path: Path,
    original_name: str,
    title: str = "",
    min_silence_sec: float = 2.0,
    keep_silence_sec: float = 0.7,
    noise_db: int = -35,
) -> Dict[str, Any]:
    storage_dir = get_audio_trimmer_dir()
    uid = uuid.uuid4().hex[:10]
    ext = Path(original_name).suffix.lower() or ".mp3"
    if ext not in ALLOWED_AUDIO_EXTENSIONS:
        ext = ".mp3"
    stored_orig_name = f"orig_{uid}{ext}"
    stored_orig_path = storage_dir / stored_orig_name
    if raw_file_path.resolve() != stored_orig_path.resolve():
        shutil.move(str(raw_file_path), str(stored_orig_path))

    out_name = f"trimmed_{uid}.mp3"
    out_path = storage_dir / out_name
    clean_title = " ".join(str(title or "").split()) or Path(original_name).stem or f"Audio {uid}"

    try:
        metrics = trim_audio_silences_ffmpeg(
            input_path=stored_orig_path,
            output_path=out_path,
            min_silence_sec=min_silence_sec,
            keep_silence_sec=keep_silence_sec,
            noise_db=noise_db,
        )
        return save_trimmed_audio_record(
            title=clean_title[:160],
            source_type="upload",
            source_url="",
            original_filename=stored_orig_name,
            output_filename=out_name,
            metrics=metrics,
        )
    except Exception:
        stored_orig_path.unlink(missing_ok=True)
        out_path.unlink(missing_ok=True)
        raise


def process_youtube_audio(
    *,
    url: str,
    title: str = "",
    min_silence_sec: float = 2.0,
    keep_silence_sec: float = 0.7,
    noise_db: int = -35,
) -> Dict[str, Any]:
    if not is_valid_youtube_url(url):
        raise ValueError("رابط يوتيوب غير صالح. استخدم رابطاً يبدأ بـ https://www.youtube.com أو https://youtu.be")
    storage_dir = get_audio_trimmer_dir()
    uid = uuid.uuid4().hex[:10]
    orig_path, yt_title = download_youtube_audio(url, storage_dir, f"orig_{uid}")
    out_name = f"trimmed_{uid}.mp3"
    out_path = storage_dir / out_name
    clean_title = " ".join(str(title or "").split()) or yt_title or f"YouTube {uid}"

    try:
        metrics = trim_audio_silences_ffmpeg(
            input_path=orig_path,
            output_path=out_path,
            min_silence_sec=min_silence_sec,
            keep_silence_sec=keep_silence_sec,
            noise_db=noise_db,
        )
        return save_trimmed_audio_record(
            title=clean_title[:160],
            source_type="youtube",
            source_url=str(url).strip(),
            original_filename=orig_path.name,
            output_filename=out_name,
            metrics=metrics,
        )
    except Exception:
        orig_path.unlink(missing_ok=True)
        out_path.unlink(missing_ok=True)
        raise


def reprocess_trimmed_audio(
    item_id: int,
    *,
    min_silence_sec: float = 2.0,
    keep_silence_sec: float = 0.7,
    noise_db: int = -35,
) -> Dict[str, Any]:
    existing = get_trimmed_audio_item(item_id)
    if not existing:
        raise KeyError(f"Trimmed audio item {item_id} not found")

    storage_dir = get_audio_trimmer_dir()
    orig_path = storage_dir / existing["original_filename"]
    if not orig_path.is_file():
        raise FileNotFoundError("الملف الأصلي غير موجود على القرص لإعادة المعالجة.")

    out_path = storage_dir / existing["output_filename"]
    metrics = trim_audio_silences_ffmpeg(
        input_path=orig_path,
        output_path=out_path,
        min_silence_sec=min_silence_sec,
        keep_silence_sec=keep_silence_sec,
        noise_db=noise_db,
    )
    with get_db() as conn:
        _ensure_trimmed_audio_table(conn)
        conn.execute(
            """
            UPDATE trimmed_audio_files
            SET original_duration_sec = ?,
                trimmed_duration_sec = ?,
                removed_pauses_count = ?,
                min_silence_sec = ?,
                keep_silence_sec = ?,
                noise_db = ?
            WHERE id = ?
            """,
            (
                metrics["original_duration_sec"],
                metrics["trimmed_duration_sec"],
                metrics["removed_pauses_count"],
                metrics["min_silence_sec"],
                metrics["keep_silence_sec"],
                metrics["noise_db"],
                item_id,
            ),
        )
        row = conn.execute("SELECT * FROM trimmed_audio_files WHERE id = ?", (item_id,)).fetchone()
    return _serialize_audio_row(row)


def delete_trimmed_audio_item(item_id: int) -> bool:
    existing = get_trimmed_audio_item(item_id)
    if not existing:
        return False
    storage_dir = get_audio_trimmer_dir()
    for fname in (existing["original_filename"], existing["output_filename"]):
        if fname:
            try:
                (storage_dir / fname).unlink(missing_ok=True)
            except Exception:
                pass
    with get_db() as conn:
        _ensure_trimmed_audio_table(conn)
        conn.execute("DELETE FROM trimmed_audio_files WHERE id = ?", (item_id,))
    return True
