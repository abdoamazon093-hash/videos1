"""Local FFmpeg Silence Shortening & YouTube Audio Trimmer Engine (Zero AI API)."""

from __future__ import annotations

import json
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

import httpx

from app import config as app_config
from app.db import (
    _ensure_trimmed_audio_table,
    _ensure_trimmed_audio_transcripts_table,
    _ensure_trimmed_audio_vocab_table,
    get_db,
)
from app.services.b2_extractor import enrich_vocab_items_with_live_status, extract_b2_vocabulary
from app.services.review_generator import _resolve_groq_api_key

logger = logging.getLogger("audio_trimmer")

_WIN_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)
MAX_UPLOAD_BYTES = 200 * 1024 * 1024  # 200 MB
GROQ_TRANSCRIPTION_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
DEFAULT_WHISPER_MODEL = "whisper-large-v3-turbo"
ALLOWED_WHISPER_MODELS = {"whisper-large-v3-turbo", "whisper-large-v3"}
MAX_GROQ_AUDIO_BYTES = 24 * 1024 * 1024  # 24 MB safe under Groq 25 MB limit
TRANSCRIPT_CHUNK_SEC = 900.0  # 15-minute chunking for very long recordings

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
        _ensure_trimmed_audio_transcripts_table(conn)
        _ensure_trimmed_audio_vocab_table(conn)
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
        # Reprocessing shifts audio timestamps, so drop any stale word-level transcript & cached vocab
        conn.execute("DELETE FROM trimmed_audio_transcripts WHERE audio_item_id = ?", (item_id,))
        conn.execute("DELETE FROM trimmed_audio_vocab WHERE audio_item_id = ?", (item_id,))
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
        _ensure_trimmed_audio_transcripts_table(conn)
        _ensure_trimmed_audio_vocab_table(conn)
        conn.execute("DELETE FROM trimmed_audio_vocab WHERE audio_item_id = ?", (item_id,))
        conn.execute("DELETE FROM trimmed_audio_transcripts WHERE audio_item_id = ?", (item_id,))
        conn.execute("DELETE FROM trimmed_audio_files WHERE id = ?", (item_id,))
    return True


def _serialize_transcript_row(row: Any) -> Dict[str, Any]:
    segments = json.loads(row["segments_json"] or "[]")
    words = json.loads(row["words_json"] or "[]")
    return {
        "has_transcript": True,
        "audio_item_id": int(row["audio_item_id"]),
        "language": str(row["language"] or "de"),
        "full_text": str(row["full_text"] or ""),
        "segments": segments,
        "words": words,
        "provider": str(row["provider"] or DEFAULT_WHISPER_MODEL),
        "created_at": str(row["created_at"] or ""),
    }


def get_cached_transcript(item_id: int) -> Optional[Dict[str, Any]]:
    with get_db() as conn:
        _ensure_trimmed_audio_transcripts_table(conn)
        row = conn.execute(
            "SELECT * FROM trimmed_audio_transcripts WHERE audio_item_id = ?",
            (item_id,),
        ).fetchone()
    return _serialize_transcript_row(row) if row else None


def prepare_speech_audio_chunks(input_path: Path, temp_dir: Path) -> List[Tuple[Path, float]]:
    """Compresses trimmed audio to speech-grade mono MP3 (<24 MB) and splits into 15m chunks only if needed."""
    ffmpeg = _find_ffmpeg_exe()
    speech_mp3 = temp_dir / "speech_full.mp3"
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(input_path),
        "-vn",
        "-ar",
        "16000",
        "-ac",
        "1",
        "-b:a",
        "32k",
        str(speech_mp3),
    ]
    res = _run_subprocess(cmd, timeout_sec=180)
    if res.returncode != 0 or not speech_mp3.is_file():
        raise RuntimeError(f"فشل ضغط الصوت للتفريغ: {(res.stderr or '')[-250:]}")

    if speech_mp3.stat().st_size <= MAX_GROQ_AUDIO_BYTES:
        return [(speech_mp3, 0.0)]

    total_sec = probe_duration_sec(speech_mp3) or probe_duration_sec(input_path)
    if total_sec <= 0:
        raise RuntimeError("تعذر تحديد مدة الملف الصوتي لتقسيمه.")

    chunks: List[Tuple[Path, float]] = []
    offset = 0.0
    idx = 0
    while offset < total_sec - 0.05:
        chunk_path = temp_dir / f"chunk_{idx:03d}.mp3"
        c_cmd = [
            ffmpeg,
            "-y",
            "-ss",
            f"{offset:.3f}",
            "-t",
            f"{TRANSCRIPT_CHUNK_SEC:.3f}",
            "-i",
            str(speech_mp3),
            "-vn",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-b:a",
            "32k",
            str(chunk_path),
        ]
        c_res = _run_subprocess(c_cmd, timeout_sec=180)
        if c_res.returncode != 0 or not chunk_path.is_file():
            raise RuntimeError(f"فشل تقسيم المقطع الصوتي ({idx + 1}).")
        if chunk_path.stat().st_size > 0:
            chunks.append((chunk_path, round(offset, 3)))
        offset += TRANSCRIPT_CHUNK_SEC
        idx += 1

    if not chunks:
        raise RuntimeError("لم يتم إنتاج أي مقاطع صوتية صالحة للتفريغ.")
    return chunks


def _create_whisper_http_client() -> httpx.Client:
    return httpx.Client(timeout=httpx.Timeout(120.0, connect=10.0))


def _call_groq_whisper_chunk(
    chunk_path: Path,
    api_key: str,
    model: str = DEFAULT_WHISPER_MODEL,
) -> Dict[str, Any]:
    chosen_model = model if model in ALLOWED_WHISPER_MODELS else DEFAULT_WHISPER_MODEL
    headers = {"Authorization": f"Bearer {api_key}"}
    audio_bytes = chunk_path.read_bytes()
    upload_filename = chunk_path.name if chunk_path.name.lower().endswith(".mp3") else "audio.mp3"

    def _post_once(target_model: str) -> httpx.Response:
        # httpx MultipartStream expects a dict where repeated keys map to a list of strings
        form_data = {
            "model": target_model,
            "language": "de",
            "response_format": "verbose_json",
            "temperature": "0",
            "timestamp_granularities[]": ["word", "segment"],
        }
        files = {"file": (upload_filename, audio_bytes, "audio/mpeg")}
        with _create_whisper_http_client() as client:
            return client.post(
                GROQ_TRANSCRIPTION_URL,
                headers=headers,
                data=form_data,
                files=files,
            )

    try:
        resp = _post_once(chosen_model)
    except httpx.TimeoutException as exc:
        raise RuntimeError("انتهت مهلة الاتصال بخدمة تفريغ الصوت Groq Whisper. جرّب مرة أخرى.") from exc
    except Exception as exc:
        raise RuntimeError(f"تعذر الاتصال بخدمة Groq Whisper: {str(exc)[:180]}") from exc

    if resp.status_code in (400, 404) and chosen_model == "whisper-large-v3-turbo" and "model" in (resp.text or "").lower():
        chosen_model = "whisper-large-v3"
        try:
            resp = _post_once(chosen_model)
        except Exception as exc:
            raise RuntimeError(f"تعذر الاتصال بخدمة Groq Whisper: {str(exc)[:180]}") from exc

    if resp.status_code == 429:
        raise RuntimeError("تم الوصول للحد المؤقت لخدمة تفريغ الصوت Groq Whisper — انتظر دقيقة ثم حاول مجدداً.")
    if resp.status_code in (401, 403):
        raise RuntimeError("مفتاح GROQ_API_KEY غير صالح أو غير مفعّل لخدمة تفريغ الصوت.")
    if resp.status_code == 413:
        raise RuntimeError("حجم المقطع الصوتي يتجاوز الحد المسموح (25 ميجابايت).")
    if resp.status_code >= 400:
        detail = (resp.text or "").strip()[:200]
        raise RuntimeError(f"تعذر تفريغ الصوت من Groq ({resp.status_code}): {detail}")

    try:
        payload = resp.json()
    except Exception as exc:
        raise RuntimeError("استجابة غير صالحة من خدمة تفريغ الصوت.") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("صيغة غير متوقعة لاستجابة تفريغ الصوت.")
    payload["_used_model"] = chosen_model
    return payload


def _assign_word_segment(start_t: float, end_t: float, segments: List[Dict[str, Any]]) -> int:
    if not segments:
        return 0
    mid = 0.5 * (start_t + end_t)
    best_idx = 0
    best_dist = float("inf")
    for idx, seg in enumerate(segments):
        s0 = float(seg["start"])
        s1 = float(seg["end"])
        if s0 - 0.05 <= mid <= s1 + 0.05:
            return idx
        dist = min(abs(mid - s0), abs(mid - s1))
        if dist < best_dist:
            best_dist = dist
            best_idx = idx
    return best_idx


def _normalize_whisper_chunks(
    chunk_results: List[Tuple[float, Dict[str, Any]]],
    duration_sec: float,
) -> Dict[str, Any]:
    raw_segments: List[Dict[str, Any]] = []
    raw_words: List[Dict[str, Any]] = []
    max_t = max(0.0, float(duration_sec or 0.0))

    def _clamp(val: Any) -> float:
        try:
            num = float(val)
        except Exception:
            num = 0.0
        if num < 0.0:
            num = 0.0
        if max_t > 0.0 and num > max_t:
            num = max_t
        return round(num, 3)

    for offset, payload in chunk_results:
        segs = payload.get("segments") or []
        words = payload.get("words") or []

        for seg in segs:
            if not isinstance(seg, dict):
                continue
            txt = " ".join(str(seg.get("text") or "").split())
            if not txt:
                continue
            s_t = _clamp(offset + float(seg.get("start") or 0.0))
            e_t = _clamp(offset + float(seg.get("end") or s_t))
            if e_t < s_t:
                e_t = s_t
            raw_segments.append(
                {
                    "id": len(raw_segments),
                    "start": s_t,
                    "end": e_t,
                    "text": txt,
                }
            )

        for w in words:
            if not isinstance(w, dict):
                continue
            token = " ".join(str(w.get("word") or "").split())
            if not token:
                continue
            s_t = _clamp(offset + float(w.get("start") or 0.0))
            e_t = _clamp(offset + float(w.get("end") or s_t))
            if e_t < s_t:
                e_t = s_t
            raw_words.append({"word": token, "start": s_t, "end": e_t})

    # Fallback: if Groq returned segments without word-level items, interpolate words per segment
    if not raw_words and raw_segments:
        for seg in raw_segments:
            tokens = [tok for tok in seg["text"].split() if tok]
            if not tokens:
                continue
            span = max(0.2, seg["end"] - seg["start"])
            step = span / len(tokens)
            for k, tok in enumerate(tokens):
                ws = round(seg["start"] + k * step, 3)
                we = round(seg["start"] + (k + 1) * step, 3)
                raw_words.append({"word": tok, "start": ws, "end": max(ws, we)})

    # If Groq returned words without segments, group them into clean sentence/phrase segments
    if not raw_segments and raw_words:
        cur_tokens: List[str] = []
        seg_start = raw_words[0]["start"]
        for idx, w in enumerate(raw_words):
            cur_tokens.append(w["word"])
            is_end_punct = bool(re.search(r"[.!?]$", w["word"]))
            if is_end_punct or len(cur_tokens) >= 18 or idx == len(raw_words) - 1:
                raw_segments.append(
                    {
                        "id": len(raw_segments),
                        "start": seg_start,
                        "end": w["end"],
                        "text": " ".join(cur_tokens),
                    }
                )
                cur_tokens = []
                if idx + 1 < len(raw_words):
                    seg_start = raw_words[idx + 1]["start"]

    # Sort monotonically & assign sequential word indices and segment mapping
    raw_segments.sort(key=lambda s: (s["start"], s["end"]))
    for idx, seg in enumerate(raw_segments):
        seg["id"] = idx

    raw_words.sort(key=lambda w: (w["start"], w["end"]))
    prev_start = 0.0
    normalized_words: List[Dict[str, Any]] = []
    for idx, w in enumerate(raw_words):
        s_t = max(prev_start, w["start"])
        e_t = max(s_t, w["end"])
        prev_start = s_t
        seg_idx = _assign_word_segment(s_t, e_t, raw_segments)
        normalized_words.append(
            {
                "i": idx,
                "word": w["word"],
                "start": round(s_t, 3),
                "end": round(e_t, 3),
                "seg_idx": seg_idx,
            }
        )

    full_text = " ".join(seg["text"] for seg in raw_segments).strip()
    if not full_text and normalized_words:
        full_text = " ".join(w["word"] for w in normalized_words).strip()

    return {
        "full_text": full_text,
        "segments": raw_segments,
        "words": normalized_words,
    }


def transcribe_trimmed_audio(
    item_id: int,
    *,
    force: bool = False,
    model: str = DEFAULT_WHISPER_MODEL,
) -> Dict[str, Any]:
    item = get_trimmed_audio_item(item_id)
    if not item:
        raise KeyError(f"Trimmed audio item {item_id} not found")

    if not force:
        cached = get_cached_transcript(item_id)
        if cached:
            return cached

    out_path = get_audio_trimmer_dir() / item["output_filename"]
    if not out_path.is_file():
        raise FileNotFoundError("ملف MP3 المخرج غير موجود على القرص لتفريغ النص.")

    api_key = _resolve_groq_api_key()
    if not api_key:
        raise RuntimeError("مفتاح GROQ_API_KEY غير مضبوط في .env — مطلوب لتفريغ الصوت.")

    chosen_model = model if model in ALLOWED_WHISPER_MODELS else DEFAULT_WHISPER_MODEL
    used_provider = chosen_model
    chunk_results: List[Tuple[float, Dict[str, Any]]] = []

    with tempfile.TemporaryDirectory(prefix="goethe_whisper_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        chunks = prepare_speech_audio_chunks(out_path, tmp_dir)
        for chunk_path, offset_sec in chunks:
            payload = _call_groq_whisper_chunk(chunk_path, api_key=api_key, model=chosen_model)
            used_provider = str(payload.get("_used_model") or chosen_model)
            chunk_results.append((offset_sec, payload))

    normalized = _normalize_whisper_chunks(chunk_results, duration_sec=float(item.get("trimmed_duration_sec") or 0.0))
    now_iso = _utc_now_iso()

    with get_db() as conn:
        _ensure_trimmed_audio_transcripts_table(conn)
        _ensure_trimmed_audio_vocab_table(conn)
        conn.execute(
            """
            INSERT OR REPLACE INTO trimmed_audio_transcripts (
                audio_item_id, language, full_text, segments_json, words_json, provider, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                item_id,
                "de",
                normalized["full_text"],
                json.dumps(normalized["segments"], ensure_ascii=False),
                json.dumps(normalized["words"], ensure_ascii=False),
                used_provider,
                now_iso,
            ),
        )
        if force:
            conn.execute("DELETE FROM trimmed_audio_vocab WHERE audio_item_id = ?", (item_id,))
        row = conn.execute(
            "SELECT * FROM trimmed_audio_transcripts WHERE audio_item_id = ?",
            (item_id,),
        ).fetchone()
    return _serialize_transcript_row(row)


def _serialize_audio_vocab_row(row: Any) -> Dict[str, Any]:
    raw_items = json.loads(row["items_json"] or "[]")
    live_items = enrich_vocab_items_with_live_status(raw_items if isinstance(raw_items, list) else [])
    new_cnt = sum(1 for it in live_items if not it.get("already_in_db"))
    return {
        "has_vocab": True,
        "audio_item_id": int(row["audio_item_id"]),
        "items": live_items,
        "total_extracted": len(live_items),
        "new_count": new_cnt,
        "duplicate_count": len(live_items) - new_cnt,
        "provider": str(row["provider"] or "groq"),
        "created_at": str(row["created_at"] or ""),
    }


def get_cached_audio_vocab(item_id: int) -> Optional[Dict[str, Any]]:
    with get_db() as conn:
        _ensure_trimmed_audio_vocab_table(conn)
        row = conn.execute(
            "SELECT * FROM trimmed_audio_vocab WHERE audio_item_id = ?",
            (item_id,),
        ).fetchone()
    return _serialize_audio_vocab_row(row) if row else None


def extract_vocab_for_trimmed_audio(
    item_id: int,
    *,
    force: bool = False,
    levels: Optional[List[str]] = None,
) -> Dict[str, Any]:
    item = get_trimmed_audio_item(item_id)
    if not item:
        raise KeyError(f"Trimmed audio item {item_id} not found")

    if not force:
        cached = get_cached_audio_vocab(item_id)
        if cached:
            return cached

    tr = get_cached_transcript(item_id)
    if not tr or not str(tr.get("full_text") or "").strip():
        raise ValueError("يرجى تفريغ النص الصوتي أولاً قبل استخراج المفردات.")

    extracted = extract_b2_vocabulary(
        text_de=tr["full_text"],
        include_b1_plus=True,
        include_c1=True,
        levels=levels,
    )
    items = extracted.get("items") or []
    provider = str(extracted.get("provider") or "groq")
    now_iso = _utc_now_iso()

    with get_db() as conn:
        _ensure_trimmed_audio_vocab_table(conn)
        conn.execute(
            """
            INSERT OR REPLACE INTO trimmed_audio_vocab (
                audio_item_id, items_json, provider, created_at
            ) VALUES (?, ?, ?, ?)
            """,
            (
                item_id,
                json.dumps(items, ensure_ascii=False),
                provider,
                now_iso,
            ),
        )
        row = conn.execute(
            "SELECT * FROM trimmed_audio_vocab WHERE audio_item_id = ?",
            (item_id,),
        ).fetchone()
    return _serialize_audio_vocab_row(row)
