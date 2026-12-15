"""Local FFmpeg Silence Shortening & YouTube Audio Trimmer Engine (Zero AI API)."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

import httpx

from app import config as app_config
from app.db import (
    _ensure_playlist_jobs_tables,
    _ensure_trimmed_audio_table,
    _ensure_trimmed_audio_transcripts_table,
    _ensure_trimmed_audio_vocab_table,
    get_db,
)
from app.services.b2_extractor import enrich_vocab_items_with_live_status, extract_b2_vocabulary
from app.services.gemini_keys import GeminiRateLimitError
from app.services.review_generator import _resolve_groq_api_key

logger = logging.getLogger("audio_trimmer")

_WIN_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)
MAX_UPLOAD_BYTES = 200 * 1024 * 1024  # 200 MB
GROQ_TRANSCRIPTION_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
DEFAULT_WHISPER_MODEL = "whisper-large-v3-turbo"
ALLOWED_WHISPER_MODELS = {"whisper-large-v3-turbo", "whisper-large-v3"}
MAX_GROQ_AUDIO_BYTES = 24 * 1024 * 1024  # 24 MB safe under Groq 25 MB limit
TRANSCRIPT_CHUNK_SEC = 900.0  # 15-minute chunking for very long recordings
PLAYLIST_DOWNLOAD_DELAY_SEC = 4.0
MAX_PLAYLIST_PREVIEW_ITEMS = 100
_DISALLOWED_PLAYLIST_PREFIXES = ("RD", "LL", "WL", "FL")

_PLAYLIST_JOB_LOCK = threading.Lock()
_PLAYLIST_ACTIVE_THREAD: Optional[threading.Thread] = None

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


def extract_youtube_video_id(url: str) -> str:
    raw = str(url or "").strip()
    if not raw or not is_valid_youtube_url(raw):
        return ""
    try:
        parsed = urlparse(raw)
        host = (parsed.hostname or "").lower()
        path = parsed.path or ""
        if "youtu.be" in host:
            seg = path.strip("/").split("/")[0] if path.strip("/") else ""
            if re.fullmatch(r"[A-Za-z0-9_-]{11}", seg):
                return seg
        qs = parse_qs(parsed.query or "")
        v_list = qs.get("v") or []
        if v_list and re.fullmatch(r"[A-Za-z0-9_-]{11}", v_list[0].strip()):
            return v_list[0].strip()
        m = re.match(r"^/(?:shorts|live|embed|v)/([A-Za-z0-9_-]{11})(?:[/?#]|$)", path)
        if m:
            return m.group(1)
    except Exception:
        return ""
    return ""


def validate_youtube_playlist_url(url: str) -> str:
    clean = str(url or "").strip()
    if not is_valid_youtube_url(clean):
        raise ValueError("رابط يوتيوب غير صالح. استخدم رابطاً رسمياً من youtube.com أو youtu.be")
    parsed = urlparse(clean)
    qs = parse_qs(parsed.query or "")
    list_vals = qs.get("list") or []
    list_id = str(list_vals[0] if list_vals else "").strip()
    if not list_id:
        raise ValueError("هذا الرابط لا يحتوي على معرّف قائمة تشغيل (list=...). استخدم رابط قائمة تشغيل من يوتيوب.")
    upper_id = list_id.upper()
    if any(upper_id.startswith(pref) for pref in _DISALLOWED_PLAYLIST_PREFIXES) or len(list_id) < 6:
        raise ValueError("لا يمكن استيراد قوائم Mix التلقائية اللانهائية؛ استخدم رابط قائمة تشغيل حقيقية.")
    return f"https://www.youtube.com/playlist?list={list_id}"


def _format_duration_text(sec_val: Any) -> str:
    try:
        total = max(0, int(round(float(sec_val or 0))))
    except Exception:
        return ""
    if total <= 0:
        return ""
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def _extract_flat_playlist_info(playlist_url: str) -> Dict[str, Any]:
    try:
        import yt_dlp  # type: ignore
    except ImportError as exc:
        raise RuntimeError("مكتبة yt-dlp غير مثبتة في البيئة الحالية.") from exc

    ydl_opts = {
        "extract_flat": "in_playlist",
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "playlistend": MAX_PLAYLIST_PREVIEW_ITEMS,
        "socket_timeout": 25,
        "retries": 1,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(playlist_url, download=False)
    if not isinstance(info, dict):
        raise RuntimeError("تعذر قراءة بيانات قائمة التشغيل من يوتيوب.")
    return info


def preview_youtube_playlist(url: str) -> Dict[str, Any]:
    normalized_url = validate_youtube_playlist_url(url)
    try:
        info = _extract_flat_playlist_info(normalized_url)
    except ValueError:
        raise
    except Exception as exc:
        msg = str(exc)
        low = msg.lower()
        if "private" in low or "unavailable" in low or "not exist" in low:
            raise RuntimeError("قائمة التشغيل غير متاحة أو خاصة.") from exc
        raise RuntimeError(f"تعذر معاينة قائمة التشغيل: {msg[:180]}") from exc

    raw_entries = list(info.get("entries") or [])
    playlist_title = " ".join(str(info.get("title") or "").split()) or "قائمة تشغيل يوتيوب"

    existing_by_vid: Dict[str, int] = {}
    with get_db() as conn:
        _ensure_trimmed_audio_table(conn)
        rows = conn.execute("SELECT id, source_url FROM trimmed_audio_files ORDER BY id DESC").fetchall()
        for r in rows:
            vid = extract_youtube_video_id(str(r["source_url"] or ""))
            if vid and vid not in existing_by_vid:
                existing_by_vid[vid] = int(r["id"])

    seen_vids: set[str] = set()
    entries: List[Dict[str, Any]] = []
    for entry in raw_entries[:MAX_PLAYLIST_PREVIEW_ITEMS]:
        if not isinstance(entry, dict):
            continue
        raw_url = str(entry.get("webpage_url") or entry.get("url") or "").strip()
        vid = str(entry.get("id") or "").strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]{11}", vid):
            vid = extract_youtube_video_id(raw_url)
        if not vid and raw_url and re.fullmatch(r"[A-Za-z0-9_-]{11}", raw_url):
            vid = raw_url
        if not vid or vid in seen_vids:
            continue
        seen_vids.add(vid)

        canonical_url = f"https://www.youtube.com/watch?v={vid}"
        title = " ".join(str(entry.get("title") or "").split()) or f"Video {vid}"
        low_title = title.lower()
        avail = str(entry.get("availability") or "").lower()
        live_status = str(entry.get("live_status") or "").lower()
        is_live = bool(entry.get("is_live")) or live_status == "is_live"

        selectable = True
        unavailable_reason = ""
        if (
            "[deleted" in low_title
            or "[private" in low_title
            or "[unavailable" in low_title
            or avail in ("private", "needs_auth", "subscriber_only", "unavailable")
        ):
            selectable = False
            unavailable_reason = "فيديو محذوف أو خاص"
        elif is_live:
            selectable = False
            unavailable_reason = "بث مباشر"

        dur_raw = entry.get("duration")
        try:
            dur_sec = int(round(float(dur_raw))) if dur_raw is not None else 0
        except Exception:
            dur_sec = 0

        existing_id = existing_by_vid.get(vid)
        entries.append(
            {
                "video_id": vid,
                "url": canonical_url,
                "title": title,
                "duration_sec": dur_sec,
                "duration_text": _format_duration_text(dur_sec),
                "selectable": selectable,
                "unavailable_reason": unavailable_reason,
                "already_in_library": existing_id is not None,
                "existing_item_id": existing_id,
            }
        )

    return {
        "playlist_title": playlist_title,
        "playlist_url": normalized_url,
        "total_found": len(entries),
        "capped_at_100": len(raw_entries) >= MAX_PLAYLIST_PREVIEW_ITEMS,
        "entries": entries,
    }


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


def _serialize_audio_row(
    row: Any,
    *,
    has_transcript: bool = False,
    has_vocab: bool = False,
    vocab_count: int = 0,
    storage_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    orig_sec = float(row["original_duration_sec"])
    trim_sec = float(row["trimmed_duration_sec"])
    saved_sec = round(max(0.0, orig_sec - trim_sec), 2)
    keys = row.keys() if hasattr(row, "keys") else ()
    raw_flag = bool(row["has_raw_file"]) if "has_raw_file" in keys else True
    orig_name = str(row["original_filename"] or "")
    if raw_flag and storage_dir is not None and orig_name:
        if not (storage_dir / orig_name).is_file():
            raw_flag = False
    pending_stage = str(row["pending_stage"] or "") if "pending_stage" in keys else ""
    return {
        "id": int(row["id"]),
        "title": str(row["title"]),
        "source_type": str(row["source_type"]),
        "source_url": str(row["source_url"] or ""),
        "original_filename": orig_name,
        "output_filename": str(row["output_filename"]),
        "original_duration_sec": orig_sec,
        "trimmed_duration_sec": trim_sec,
        "saved_duration_sec": saved_sec,
        "removed_pauses_count": int(row["removed_pauses_count"]),
        "min_silence_sec": float(row["min_silence_sec"]),
        "keep_silence_sec": float(row["keep_silence_sec"]),
        "noise_db": int(row["noise_db"]),
        "has_raw_file": raw_flag,
        "pending_stage": pending_stage,
        "has_transcript": bool(has_transcript),
        "has_vocab": bool(has_vocab),
        "vocab_count": int(vocab_count),
        "created_at": str(row["created_at"]),
    }


def list_trimmed_audio_items() -> List[Dict[str, Any]]:
    storage_dir = get_audio_trimmer_dir()
    with get_db() as conn:
        _ensure_trimmed_audio_table(conn)
        _ensure_trimmed_audio_transcripts_table(conn)
        _ensure_trimmed_audio_vocab_table(conn)
        rows = conn.execute(
            """
            SELECT * FROM trimmed_audio_files
            ORDER BY id DESC
            """
        ).fetchall()
        tr_ids = {
            int(r[0])
            for r in conn.execute("SELECT audio_item_id FROM trimmed_audio_transcripts").fetchall()
        }
        vocab_counts: Dict[int, int] = {}
        for vr in conn.execute("SELECT audio_item_id, items_json FROM trimmed_audio_vocab").fetchall():
            try:
                vocab_counts[int(vr[0])] = len(json.loads(vr[1] or "[]"))
            except Exception:
                vocab_counts[int(vr[0])] = 0
    return [
        _serialize_audio_row(
            r,
            has_transcript=(int(r["id"]) in tr_ids),
            has_vocab=(int(r["id"]) in vocab_counts),
            vocab_count=vocab_counts.get(int(r["id"]), 0),
            storage_dir=storage_dir,
        )
        for r in rows
    ]


def get_trimmed_audio_item(item_id: int) -> Optional[Dict[str, Any]]:
    storage_dir = get_audio_trimmer_dir()
    with get_db() as conn:
        _ensure_trimmed_audio_table(conn)
        _ensure_trimmed_audio_transcripts_table(conn)
        _ensure_trimmed_audio_vocab_table(conn)
        row = conn.execute(
            "SELECT * FROM trimmed_audio_files WHERE id = ?",
            (item_id,),
        ).fetchone()
        if not row:
            return None
        has_tr = bool(
            conn.execute(
                "SELECT 1 FROM trimmed_audio_transcripts WHERE audio_item_id = ?",
                (item_id,),
            ).fetchone()
        )
        vrow = conn.execute(
            "SELECT items_json FROM trimmed_audio_vocab WHERE audio_item_id = ?",
            (item_id,),
        ).fetchone()
        vcount = len(json.loads(vrow["items_json"] or "[]")) if vrow else 0
    return _serialize_audio_row(
        row,
        has_transcript=has_tr,
        has_vocab=(vrow is not None),
        vocab_count=vcount,
        storage_dir=storage_dir,
    )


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
    if not existing.get("has_raw_file"):
        raise ValueError("تم حذف الملف الخام لتوفير المساحة، لا يمكن إعادة القص لهذا الملف.")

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
        conn.execute("UPDATE trimmed_audio_files SET pending_stage = '' WHERE id = ?", (item_id,))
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
        conn.execute("UPDATE trimmed_audio_files SET pending_stage = '' WHERE id = ?", (item_id,))
        row = conn.execute(
            "SELECT * FROM trimmed_audio_vocab WHERE audio_item_id = ?",
            (item_id,),
        ).fetchone()
    return _serialize_audio_vocab_row(row)


# ============================================================================
# Sequential Background Playlist Job Queue & Graceful 429 Resilience
# ============================================================================

def _is_rate_limit_msg(msg: str) -> bool:
    low = str(msg or "").lower()
    return "429" in low or "rate limit" in low or "rate_limit" in low or "الحد المؤقت" in msg


def _count_pending_resume_items() -> int:
    with get_db() as conn:
        _ensure_trimmed_audio_table(conn)
        row = conn.execute(
            "SELECT COUNT(*) FROM trimmed_audio_files WHERE pending_stage IN ('transcript', 'vocab')"
        ).fetchone()
    return int(row[0] if row else 0)


def _serialize_playlist_job(conn: Any, job_row: Any) -> Dict[str, Any]:
    items_rows = conn.execute(
        "SELECT * FROM playlist_job_items WHERE job_id = ? ORDER BY position ASC, id ASC",
        (int(job_row["id"]),),
    ).fetchall()
    return {
        "id": int(job_row["id"]),
        "playlist_title": str(job_row["playlist_title"]),
        "status": str(job_row["status"]),
        "total_count": int(job_row["total_count"]),
        "completed_count": int(job_row["completed_count"]),
        "failed_count": int(job_row["failed_count"]),
        "pending_count": int(job_row["pending_count"]),
        "run_trim": bool(job_row["run_trim"]),
        "run_transcribe": bool(job_row["run_transcribe"]),
        "run_extract_vocab": bool(job_row["run_extract_vocab"]),
        "delete_raw_after_trim": bool(job_row["delete_raw_after_trim"]),
        "min_silence_sec": float(job_row["min_silence_sec"]),
        "keep_silence_sec": float(job_row["keep_silence_sec"]),
        "noise_db": int(job_row["noise_db"]),
        "current_video_title": str(job_row["current_video_title"] or ""),
        "current_stage": str(job_row["current_stage"] or ""),
        "cancel_requested": bool(job_row["cancel_requested"]),
        "created_at": str(job_row["created_at"]),
        "updated_at": str(job_row["updated_at"]),
        "items": [
            {
                "id": int(r["id"]),
                "position": int(r["position"]),
                "video_id": str(r["video_id"]),
                "url": str(r["url"]),
                "title": str(r["title"]),
                "audio_item_id": int(r["audio_item_id"]) if r["audio_item_id"] is not None else None,
                "status": str(r["status"]),
                "stage_label": str(r["stage_label"] or ""),
                "error_message": str(r["error_message"] or ""),
                "updated_at": str(r["updated_at"]),
            }
            for r in items_rows
        ],
    }


def _recover_stale_jobs_if_worker_dead(conn: Any) -> None:
    global _PLAYLIST_ACTIVE_THREAD
    if _PLAYLIST_ACTIVE_THREAD is not None and _PLAYLIST_ACTIVE_THREAD.is_alive():
        return
    running = conn.execute("SELECT id FROM playlist_jobs WHERE status = 'running'").fetchall()
    if running:
        now_iso = _utc_now_iso()
        for jr in running:
            jid = int(jr[0])
            conn.execute(
                "UPDATE playlist_jobs SET status = 'cancelled', current_stage = 'تم الإيقاف', updated_at = ? WHERE id = ?",
                (now_iso, jid),
            )
            conn.execute(
                "UPDATE playlist_job_items SET status = 'cancelled', stage_label = 'متوقف', updated_at = ? WHERE job_id = ? AND status IN ('queued', 'trimming', 'transcribing', 'extracting')",
                (now_iso, jid),
            )


def get_playlist_job(job_id: int) -> Optional[Dict[str, Any]]:
    with get_db() as conn:
        _ensure_playlist_jobs_tables(conn)
        row = conn.execute("SELECT * FROM playlist_jobs WHERE id = ?", (job_id,)).fetchone()
        if not row:
            return None
        return _serialize_playlist_job(conn, row)


def get_active_playlist_job_state() -> Dict[str, Any]:
    with get_db() as conn:
        _ensure_playlist_jobs_tables(conn)
        _recover_stale_jobs_if_worker_dead(conn)
        running_row = conn.execute(
            "SELECT * FROM playlist_jobs WHERE status = 'running' ORDER BY id DESC LIMIT 1"
        ).fetchone()
        target_row = running_row or conn.execute(
            "SELECT * FROM playlist_jobs ORDER BY id DESC LIMIT 1"
        ).fetchone()
        job_data = _serialize_playlist_job(conn, target_row) if target_row else None
    return {
        "has_active": running_row is not None,
        "job": job_data,
        "pending_resume_count": _count_pending_resume_items(),
    }


def cancel_playlist_job(job_id: int) -> Dict[str, Any]:
    with get_db() as conn:
        _ensure_playlist_jobs_tables(conn)
        row = conn.execute("SELECT * FROM playlist_jobs WHERE id = ?", (job_id,)).fetchone()
        if not row:
            raise KeyError(f"Playlist job {job_id} not found")
        now_iso = _utc_now_iso()
        conn.execute(
            "UPDATE playlist_jobs SET cancel_requested = 1, current_stage = 'جاري الإيقاف الآمن...', updated_at = ? WHERE id = ?",
            (now_iso, job_id),
        )
        updated = conn.execute("SELECT * FROM playlist_jobs WHERE id = ?", (job_id,)).fetchone()
        return _serialize_playlist_job(conn, updated)


def _is_job_cancelled(job_id: int) -> bool:
    with get_db() as conn:
        row = conn.execute("SELECT cancel_requested FROM playlist_jobs WHERE id = ?", (job_id,)).fetchone()
        return bool(row and row["cancel_requested"])


def _update_job_and_item(
    job_id: int,
    *,
    job_fields: Optional[Dict[str, Any]] = None,
    item_id: Optional[int] = None,
    item_fields: Optional[Dict[str, Any]] = None,
) -> None:
    now_iso = _utc_now_iso()
    with get_db() as conn:
        if job_fields:
            fields = dict(job_fields)
            fields["updated_at"] = now_iso
            assign = ", ".join(f"{k} = ?" for k in fields)
            conn.execute(f"UPDATE playlist_jobs SET {assign} WHERE id = ?", [*fields.values(), job_id])
        if item_id is not None and item_fields:
            ifields = dict(item_fields)
            ifields["updated_at"] = now_iso
            assign = ", ".join(f"{k} = ?" for k in ifields)
            conn.execute(f"UPDATE playlist_job_items SET {assign} WHERE id = ?", [*ifields.values(), item_id])


def _run_playlist_job_worker(job_id: int) -> None:
    try:
        with get_db() as conn:
            job_row = conn.execute("SELECT * FROM playlist_jobs WHERE id = ?", (job_id,)).fetchone()
            if not job_row:
                return
            job_cfg = dict(job_row)
            items = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM playlist_job_items WHERE job_id = ? ORDER BY position ASC, id ASC",
                    (job_id,),
                ).fetchall()
            ]

        run_trim = bool(job_cfg["run_trim"])
        run_transcribe = bool(job_cfg["run_transcribe"])
        run_extract_vocab = bool(job_cfg["run_extract_vocab"]) and run_transcribe
        delete_raw = bool(job_cfg["delete_raw_after_trim"])
        min_s = float(job_cfg["min_silence_sec"])
        keep_s = float(job_cfg["keep_silence_sec"])
        noise_db = int(job_cfg["noise_db"])

        completed_cnt = 0
        failed_cnt = 0
        pending_cnt = 0
        whisper_rate_limited = False
        vocab_rate_limited = False
        downloaded_any = False

        for item in items:
            item_row_id = int(item["id"])
            title = str(item["title"])
            url = str(item["url"])
            audio_item_id = int(item["audio_item_id"]) if item["audio_item_id"] is not None else None

            if _is_job_cancelled(job_id):
                _update_job_and_item(
                    job_id,
                    item_id=item_row_id,
                    item_fields={"status": "cancelled", "stage_label": "ملغي"},
                )
                continue

            # Stage 1: Download & FFmpeg Silence Trim
            if run_trim and audio_item_id is None:
                if downloaded_any and PLAYLIST_DOWNLOAD_DELAY_SEC > 0:
                    _update_job_and_item(
                        job_id,
                        job_fields={"current_video_title": title, "current_stage": "انتظار قصير لحماية التحميل..."},
                        item_id=item_row_id,
                        item_fields={"status": "trimming", "stage_label": "انتظار التحميل"},
                    )
                    waited = 0.0
                    while waited < PLAYLIST_DOWNLOAD_DELAY_SEC:
                        if _is_job_cancelled(job_id):
                            break
                        step = min(0.25, PLAYLIST_DOWNLOAD_DELAY_SEC - waited)
                        time.sleep(step)
                        waited += step
                    if _is_job_cancelled(job_id):
                        _update_job_and_item(
                            job_id,
                            item_id=item_row_id,
                            item_fields={"status": "cancelled", "stage_label": "ملغي"},
                        )
                        continue

                _update_job_and_item(
                    job_id,
                    job_fields={"current_video_title": title, "current_stage": "جاري التحميل وقص الصمت"},
                    item_id=item_row_id,
                    item_fields={"status": "trimming", "stage_label": "جاري القص"},
                )
                downloaded_any = True
                try:
                    created = process_youtube_audio(
                        url=url,
                        title=title,
                        min_silence_sec=min_s,
                        keep_silence_sec=keep_s,
                        noise_db=noise_db,
                    )
                    audio_item_id = int(created["id"])
                    if delete_raw:
                        sdir = get_audio_trimmer_dir()
                        out_p = sdir / created["output_filename"]
                        raw_p = sdir / created["original_filename"]
                        if out_p.is_file() and out_p.stat().st_size > 0:
                            try:
                                raw_p.unlink(missing_ok=True)
                            except Exception:
                                pass
                            with get_db() as conn:
                                conn.execute(
                                    "UPDATE trimmed_audio_files SET has_raw_file = 0 WHERE id = ?",
                                    (audio_item_id,),
                                )
                    _update_job_and_item(
                        job_id,
                        item_id=item_row_id,
                        item_fields={"audio_item_id": audio_item_id},
                    )
                except Exception as exc:
                    failed_cnt += 1
                    _update_job_and_item(
                        job_id,
                        job_fields={"failed_count": failed_cnt},
                        item_id=item_row_id,
                        item_fields={"status": "failed", "stage_label": "خطأ في التحميل/القص", "error_message": str(exc)[:220]},
                    )
                    continue

            if audio_item_id is None:
                failed_cnt += 1
                _update_job_and_item(
                    job_id,
                    job_fields={"failed_count": failed_cnt},
                    item_id=item_row_id,
                    item_fields={"status": "failed", "stage_label": "غير متاح", "error_message": "لم يتم إنشاء الملف الصوتي."},
                )
                continue

            if _is_job_cancelled(job_id):
                _update_job_and_item(
                    job_id,
                    item_id=item_row_id,
                    item_fields={"status": "cancelled", "stage_label": "تم القص وأُلغيت المراحل التالية"},
                )
                continue

            # Determine which stages this item still needs
            need_transcribe = run_transcribe
            need_vocab = run_extract_vocab
            existing_tr = get_cached_transcript(audio_item_id) if need_transcribe else None
            if existing_tr:
                need_transcribe = False

            # Stage 2: Groq Whisper Word-Level Transcript
            if need_transcribe:
                if whisper_rate_limited:
                    pending_cnt += 1
                    with get_db() as conn:
                        conn.execute(
                            "UPDATE trimmed_audio_files SET pending_stage = 'transcript' WHERE id = ?",
                            (audio_item_id,),
                        )
                    _update_job_and_item(
                        job_id,
                        job_fields={"pending_count": pending_cnt},
                        item_id=item_row_id,
                        item_fields={
                            "status": "rate_limited_pending",
                            "stage_label": "جاهز للتفريغ لاحقاً",
                            "error_message": "تم تجاوز حد Groq المؤقت — تم حفظ الصوت المقصوص واستمر التحميل.",
                        },
                    )
                    continue

                _update_job_and_item(
                    job_id,
                    job_fields={"current_video_title": title, "current_stage": "جاري تفريغ النص بالهايلايتر"},
                    item_id=item_row_id,
                    item_fields={"status": "transcribing", "stage_label": "جاري التفريغ"},
                )
                try:
                    transcribe_trimmed_audio(audio_item_id, force=False)
                except Exception as exc:
                    msg = str(exc)
                    if _is_rate_limit_msg(msg):
                        whisper_rate_limited = True
                        pending_cnt += 1
                        with get_db() as conn:
                            conn.execute(
                                "UPDATE trimmed_audio_files SET pending_stage = 'transcript' WHERE id = ?",
                                (audio_item_id,),
                            )
                        _update_job_and_item(
                            job_id,
                            job_fields={"pending_count": pending_cnt},
                            item_id=item_row_id,
                            item_fields={
                                "status": "rate_limited_pending",
                                "stage_label": "جاهز للتفريغ لاحقاً",
                                "error_message": msg[:220],
                            },
                        )
                    else:
                        failed_cnt += 1
                        _update_job_and_item(
                            job_id,
                            job_fields={"failed_count": failed_cnt},
                            item_id=item_row_id,
                            item_fields={"status": "failed", "stage_label": "خطأ في التفريغ", "error_message": msg[:220]},
                        )
                    continue

            if _is_job_cancelled(job_id):
                _update_job_and_item(
                    job_id,
                    item_id=item_row_id,
                    item_fields={"status": "cancelled", "stage_label": "ملغي قبل استخراج الكلمات"},
                )
                continue

            # Stage 3: High-Level Vocabulary Extraction (B1+/B2/C1)
            if need_vocab:
                existing_voc = get_cached_audio_vocab(audio_item_id)
                if not existing_voc:
                    if vocab_rate_limited:
                        pending_cnt += 1
                        with get_db() as conn:
                            conn.execute(
                                "UPDATE trimmed_audio_files SET pending_stage = 'vocab' WHERE id = ?",
                                (audio_item_id,),
                            )
                        _update_job_and_item(
                            job_id,
                            job_fields={"pending_count": pending_cnt},
                            item_id=item_row_id,
                            item_fields={
                                "status": "rate_limited_pending",
                                "stage_label": "جاهز لاستخراج الكلمات لاحقاً",
                                "error_message": "تم الوصول للحد المؤقت لاستخراج الكلمات.",
                            },
                        )
                        continue

                    _update_job_and_item(
                        job_id,
                        job_fields={"current_video_title": title, "current_stage": "جاري فرز كلمات B2+ والمستويات"},
                        item_id=item_row_id,
                        item_fields={"status": "extracting", "stage_label": "فرز الكلمات"},
                    )
                    try:
                        extract_vocab_for_trimmed_audio(audio_item_id, force=False)
                    except Exception as exc:
                        msg = str(exc)
                        if _is_rate_limit_msg(msg):
                            vocab_rate_limited = True
                            pending_cnt += 1
                            with get_db() as conn:
                                conn.execute(
                                    "UPDATE trimmed_audio_files SET pending_stage = 'vocab' WHERE id = ?",
                                    (audio_item_id,),
                                )
                            _update_job_and_item(
                                job_id,
                                job_fields={"pending_count": pending_cnt},
                                item_id=item_row_id,
                                item_fields={
                                    "status": "rate_limited_pending",
                                    "stage_label": "جاهز لاستخراج الكلمات لاحقاً",
                                    "error_message": msg[:220],
                                },
                            )
                        else:
                            failed_cnt += 1
                            _update_job_and_item(
                                job_id,
                                job_fields={"failed_count": failed_cnt},
                                item_id=item_row_id,
                                item_fields={"status": "failed", "stage_label": "خطأ في فرز الكلمات", "error_message": msg[:220]},
                            )
                        continue

            completed_cnt += 1
            _update_job_and_item(
                job_id,
                job_fields={"completed_count": completed_cnt},
                item_id=item_row_id,
                item_fields={"status": "completed", "stage_label": "مكتمل ✓"},
            )

        was_cancelled = _is_job_cancelled(job_id)
        if was_cancelled:
            final_status = "cancelled"
            final_stage = "تم الإيقاف الآمن"
        elif pending_cnt > 0:
            final_status = "completed_with_pending"
            final_stage = f"اكتمل القص مع {pending_cnt} ملف بانتظار الاستكمال"
        else:
            final_status = "completed"
            final_stage = "اكتملت المعالجة ✓"

        _update_job_and_item(
            job_id,
            job_fields={
                "status": final_status,
                "completed_count": completed_cnt,
                "failed_count": failed_cnt,
                "pending_count": pending_cnt,
                "current_video_title": "",
                "current_stage": final_stage,
            },
        )
    except Exception as exc:
        logger.exception("Playlist job %s crashed unexpectedly: %s", job_id, exc)
        _update_job_and_item(
            job_id,
            job_fields={"status": "failed", "current_stage": f"خطأ غير متوقع: {str(exc)[:150]}"},
        )


def start_playlist_job(
    *,
    playlist_title: str,
    videos: List[Dict[str, Any]],
    run_trim: bool = True,
    run_transcribe: bool = True,
    run_extract_vocab: bool = True,
    delete_raw_after_trim: bool = True,
    min_silence_sec: float = 2.0,
    keep_silence_sec: float = 0.7,
    noise_db: int = -35,
) -> Dict[str, Any]:
    global _PLAYLIST_ACTIVE_THREAD
    if not videos:
        raise ValueError("يرجى اختيار فيديو واحد على الأقل من القائمة.")

    clean_videos: List[Dict[str, Any]] = []
    for idx, raw in enumerate(videos):
        url = str((raw or {}).get("url") or "").strip()
        if not is_valid_youtube_url(url):
            raise ValueError(f"رابط غير صالح في القائمة: {url[:80]}")
        vid = str((raw or {}).get("video_id") or "").strip() or extract_youtube_video_id(url) or f"v{idx}"
        title = " ".join(str((raw or {}).get("title") or "").split()) or f"YouTube {vid}"
        clean_videos.append(
            {
                "video_id": vid,
                "url": url,
                "title": title[:160],
                "audio_item_id": raw.get("audio_item_id"),
            }
        )

    min_s, keep_s, db = clamp_trim_params(min_silence_sec, keep_silence_sec, noise_db)
    eff_transcribe = bool(run_transcribe)
    eff_vocab = bool(run_extract_vocab) and eff_transcribe
    clean_title = " ".join(str(playlist_title or "").split()) or "قائمة تشغيل يوتيوب"
    now_iso = _utc_now_iso()

    with _PLAYLIST_JOB_LOCK:
        with get_db() as conn:
            _ensure_playlist_jobs_tables(conn)
            _recover_stale_jobs_if_worker_dead(conn)
            active = conn.execute("SELECT id FROM playlist_jobs WHERE status = 'running' LIMIT 1").fetchone()
            if active:
                raise RuntimeError("توجد مهمة معالجة قائمة تشغيل قيد التنفيذ حالياً. انتظر انتهاءها أو أوقفها أولاً.")

            cur = conn.execute(
                """
                INSERT INTO playlist_jobs (
                    playlist_title, status, total_count, completed_count, failed_count, pending_count,
                    run_trim, run_transcribe, run_extract_vocab, delete_raw_after_trim,
                    min_silence_sec, keep_silence_sec, noise_db,
                    current_video_title, current_stage, cancel_requested, created_at, updated_at
                ) VALUES (?, 'running', ?, 0, 0, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (
                    clean_title[:160],
                    len(clean_videos),
                    1 if run_trim else 0,
                    1 if eff_transcribe else 0,
                    1 if eff_vocab else 0,
                    1 if delete_raw_after_trim else 0,
                    min_s,
                    keep_s,
                    db,
                    clean_videos[0]["title"],
                    "بدء المهمة...",
                    now_iso,
                    now_iso,
                ),
            )
            job_id = int(cur.lastrowid)
            for pos, v in enumerate(clean_videos):
                conn.execute(
                    """
                    INSERT INTO playlist_job_items (
                        job_id, position, video_id, url, title, audio_item_id,
                        status, stage_label, error_message, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 'queued', 'في الانتظار', '', ?)
                    """,
                    (job_id, pos, v["video_id"], v["url"], v["title"], v.get("audio_item_id"), now_iso),
                )
            job_row = conn.execute("SELECT * FROM playlist_jobs WHERE id = ?", (job_id,)).fetchone()
            job_snapshot = _serialize_playlist_job(conn, job_row)

        t = threading.Thread(target=_run_playlist_job_worker, args=(job_id,), daemon=True, name=f"playlist-job-{job_id}")
        _PLAYLIST_ACTIVE_THREAD = t
        t.start()

    return job_snapshot


def start_resume_pending_job() -> Dict[str, Any]:
    with get_db() as conn:
        _ensure_trimmed_audio_table(conn)
        rows = conn.execute(
            """
            SELECT id, title, source_url, pending_stage
            FROM trimmed_audio_files
            WHERE pending_stage IN ('transcript', 'vocab')
            ORDER BY id ASC
            """
        ).fetchall()

    if not rows:
        raise ValueError("لا توجد ملفات معلقة لاستكمال التفريغ أو استخراج الكلمات.")

    videos = []
    for r in rows:
        src_url = str(r["source_url"] or "").strip()
        if not is_valid_youtube_url(src_url):
            src_url = f"https://www.youtube.com/watch?v=local{int(r['id']):06d}"
        vid = extract_youtube_video_id(src_url) or f"item{int(r['id'])}"
        videos.append(
            {
                "video_id": vid,
                "url": src_url,
                "title": str(r["title"]),
                "audio_item_id": int(r["id"]),
            }
        )

    return start_playlist_job(
        playlist_title="استكمال التفريغ والكلمات للملفات المعلقة",
        videos=videos,
        run_trim=False,
        run_transcribe=True,
        run_extract_vocab=True,
        delete_raw_after_trim=False,
    )
