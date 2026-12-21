"""Async Background MP3 Playlist Builder using Edge TTS cache + FFmpeg."""

from __future__ import annotations

import asyncio
import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import edge_tts

from app.services import fast_media
from app.services.audio_trimmer import _find_ffmpeg_exe
from app.services.extractor import clean_for_tts

logger = logging.getLogger("tts_export")

DEFAULT_DE_VOICE = "de-DE-KatjaNeural"
DEFAULT_AR_VOICE = "ar-EG-SalmaNeural"
ALLOWED_AR_VOICES = {"ar-EG-SalmaNeural", "ar-SA-ZariyahNeural"}
MAX_EXPORT_ITEMS = 200
EXPORT_TTL_SEC = 1800  # 30 minutes
TTS_CONCURRENCY = 4
_WIN_FLAGS = getattr(subprocess, "CREATE_NO_WINDOW", 0)

_JOBS: Dict[str, "ExportMp3Job"] = {}


def get_export_temp_root() -> Path:
    override = os.getenv("TTS_EXPORT_DIR", "").strip()
    root = Path(override) if override else (Path(tempfile.gettempdir()) / "de_coach_mp3_exports")
    root.mkdir(parents=True, exist_ok=True)
    return root


def normalize_tts_rate(rate: Union[str, float, int, None]) -> Tuple[str, float]:
    """Converts numeric speed (e.g. 0.85, 1.0, 1.15) or Edge percentage into ('+0%', 1.0)."""
    if rate is None or rate == "":
        return "+0%", 1.0
    if isinstance(rate, str):
        raw = rate.strip()
        if raw.endswith("%"):
            try:
                pct = int(round(float(raw[:-1].strip())))
                pct = max(-50, min(75, pct))
                mult = round(1.0 + (pct / 100.0), 2)
                return f"{pct:+d}%", mult
            except ValueError:
                pass
        try:
            mult = float(raw)
        except ValueError as exc:
            raise ValueError(f"Invalid TTS rate: {rate!r}") from exc
    else:
        mult = float(rate)

    mult = max(0.5, min(1.75, mult))
    pct = int(round((mult - 1.0) * 100.0))
    pct = max(-50, min(75, pct))
    return f"{pct:+d}%", round(1.0 + (pct / 100.0), 2)


def sanitize_export_filename(label: Optional[str], fallback: str = "vocab_playlist") -> str:
    raw = (label or "").strip()
    if raw.lower().endswith(".mp3"):
        raw = raw[:-4]
    cleaned = re.sub(r"[^A-Za-z0-9_\-]+", "_", raw).strip("._-")
    if not cleaned:
        cleaned = fallback
    return f"{cleaned[:60]}.mp3"


def _validate_voice(voice: Optional[str], default_voice: str) -> str:
    val = (voice or "").strip()
    if not val:
        return default_voice
    if not re.fullmatch(r"[A-Za-z0-9\-]{4,64}", val):
        raise ValueError(f"Invalid voice identifier: {val!r}")
    return val


def _clean_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def prepare_tts_segment_text(text: str, lang: str, is_headword: bool = False) -> str:
    if lang == "ar":
        cleaned = fast_media.clean_arabic_tts_text(text)
        return cleaned or _clean_whitespace(text)
    if is_headword:
        cleaned = clean_for_tts(text)
        return cleaned or _clean_whitespace(text)
    return _clean_whitespace(text)


async def synthesize_edge_tts_cached(
    text: str,
    *,
    lang: str = "de",
    voice: Optional[str] = None,
    rate: str = "+0%",
    is_headword: bool = False,
    semaphore: Optional[asyncio.Semaphore] = None,
) -> Path:
    """Returns cached MP3 path from TTS_CACHE_DIR or synthesizes via Edge TTS on cache miss."""
    norm_lang = fast_media.normalize_tts_lang(lang)
    chosen_voice = _validate_voice(
        voice,
        DEFAULT_AR_VOICE if norm_lang == "ar" else DEFAULT_DE_VOICE,
    )
    rate_str, _ = normalize_tts_rate(rate)
    clean_text = prepare_tts_segment_text(text, norm_lang, is_headword=is_headword)
    if not clean_text:
        raise ValueError("Cannot synthesize empty text")

    cache_dir = fast_media.TTS_CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    digest = fast_media.get_tts_cache_key(
        clean_text,
        lang=norm_lang,
        voice=chosen_voice,
        rate=rate_str,
    )
    target_path = cache_dir / f"{digest}.mp3"
    if target_path.exists() and target_path.stat().st_size > 128:
        return target_path

    async def _run_save() -> None:
        tmp_path = cache_dir / f".{digest}.{os.getpid()}.{uuid.uuid4().hex[:6]}.tmp"
        last_exc: Optional[Exception] = None
        for attempt in range(2):
            try:
                comm = edge_tts.Communicate(clean_text, voice=chosen_voice, rate=rate_str)
                await comm.save(str(tmp_path))
                if not tmp_path.is_file() or tmp_path.stat().st_size <= 64:
                    raise RuntimeError("Edge TTS returned empty audio")
                tmp_path.replace(target_path)
                return
            except Exception as exc:
                last_exc = exc
                tmp_path.unlink(missing_ok=True)
                if attempt == 0:
                    await asyncio.sleep(0.25)
        raise RuntimeError(f"فشل توليد الصوت ({clean_text[:30]}): {last_exc}") from last_exc

    if semaphore is not None:
        async with semaphore:
            # Re-check cache after waiting on semaphore in case sibling task generated it
            if target_path.exists() and target_path.stat().st_size > 128:
                return target_path
            await _run_save()
    else:
        await _run_save()
    return target_path


def _run_ffmpeg_sync(cmd: List[str], timeout_sec: int = 300) -> subprocess.CompletedProcess[str]:
    kwargs: Dict[str, Any] = {
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
        "stdin": subprocess.DEVNULL,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": timeout_sec,
    }
    if os.name == "nt":
        kwargs["creationflags"] = _WIN_FLAGS
    return subprocess.run(cmd, **kwargs)


def _create_silence_mp3_sync(ffmpeg_exe: str, duration_sec: float, out_path: Path) -> Path:
    dur = max(0.1, min(30.0, float(duration_sec)))
    cmd = [
        ffmpeg_exe,
        "-y",
        "-f",
        "lavfi",
        "-i",
        "anullsrc=r=24000:cl=mono",
        "-t",
        f"{dur:.3f}",
        "-ar",
        "24000",
        "-ac",
        "1",
        "-b:a",
        "48k",
        "-c:a",
        "libmp3lame",
        str(out_path),
    ]
    res = _run_ffmpeg_sync(cmd, timeout_sec=60)
    if res.returncode != 0 or not out_path.is_file() or out_path.stat().st_size == 0:
        raise RuntimeError(f"فشل إنشاء مقطع الصمت عبر FFmpeg: {(res.stderr or '')[:220]}")
    return out_path


def _concat_mp3_segments_sync(ffmpeg_exe: str, segment_paths: List[Path], job_dir: Path, out_path: Path) -> Path:
    if not segment_paths:
        raise RuntimeError("لا توجد مقاطع صوتية للدمج.")
    list_file = job_dir / "concat_list.txt"
    lines: List[str] = []
    for seg in segment_paths:
        posix_p = seg.resolve().as_posix().replace("'", "'\\''")
        lines.append(f"file '{posix_p}'")
    list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    tmp_out = job_dir / f".out_{uuid.uuid4().hex[:8]}.mp3"
    cmd = [
        ffmpeg_exe,
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(list_file),
        "-ar",
        "24000",
        "-ac",
        "1",
        "-b:a",
        "64k",
        "-c:a",
        "libmp3lame",
        str(tmp_out),
    ]
    res = _run_ffmpeg_sync(cmd, timeout_sec=300)
    if res.returncode != 0 or not tmp_out.is_file() or tmp_out.stat().st_size <= 64:
        tmp_out.unlink(missing_ok=True)
        raise RuntimeError(f"فشل دمج ملف MP3 عبر FFmpeg: {(res.stderr or '')[:240]}")
    tmp_out.replace(out_path)
    return out_path


@dataclass
class ExportItemPayload:
    word: str
    arabic: str = ""
    example_de: str = ""


@dataclass
class ExportMp3Config:
    items: List[ExportItemPayload]
    repeat_count: int = 2
    silence_seconds: float = 2.0
    between_words_silence: Optional[float] = None
    include_arabic: bool = False
    arabic_position: Literal["after", "before"] = "after"
    include_example: bool = False
    rate: Union[str, float, int] = 1.0
    voice_de: str = DEFAULT_DE_VOICE
    voice_ar: str = DEFAULT_AR_VOICE
    filename_label: str = ""


@dataclass
class ExportMp3Job:
    job_id: str
    total: int
    filename: str
    job_dir: Path
    status: str = "running"  # running | done | cancelled | error
    completed: int = 0
    stage_ar: str = "جاري تجهيز المقاطع الصوتية..."
    error: Optional[str] = None
    file_path: Optional[Path] = None
    file_size_bytes: Optional[int] = None
    created_at: float = field(default_factory=time.time)
    cancel_event: asyncio.Event = field(default_factory=asyncio.Event)
    task: Optional[asyncio.Task[None]] = None

    def to_status_dict(self, url_prefix: str = "/api/tts/export-mp3") -> Dict[str, Any]:
        is_done = self.status == "done" and self.file_path is not None and self.file_path.is_file()
        return {
            "job_id": self.job_id,
            "status": self.status,
            "completed": self.completed,
            "total": self.total,
            "stage_ar": self.stage_ar,
            "error": self.error,
            "download_url": f"{url_prefix}/{self.job_id}/download" if is_done else None,
            "file_size_bytes": self.file_size_bytes if is_done else None,
            "filename": self.filename,
        }


def cleanup_stale_exports(max_age_sec: int = EXPORT_TTL_SEC) -> None:
    now = time.time()
    stale_ids = [
        jid
        for jid, job in list(_JOBS.items())
        if job.status != "running" and (now - job.created_at) > max_age_sec
    ]
    for jid in stale_ids:
        job = _JOBS.pop(jid, None)
        if job and job.job_dir.exists():
            shutil.rmtree(job.job_dir, ignore_errors=True)

    root = get_export_temp_root()
    try:
        for entry in root.iterdir():
            if not entry.is_dir():
                continue
            if entry.name in _JOBS:
                continue
            try:
                if (now - entry.stat().st_mtime) > max_age_sec:
                    shutil.rmtree(entry, ignore_errors=True)
            except Exception:
                pass
    except Exception:
        pass


def _build_item_sequence_refs(
    item_clips: Tuple[Path, Optional[Path], Optional[Path]],
    cfg: ExportMp3Config,
    silence_for_dur: Dict[int, Path],
) -> List[Path]:
    word_clip, ar_clip, ex_clip = item_clips
    between_sec = cfg.between_words_silence if cfg.between_words_silence is not None else cfg.silence_seconds
    word_silence = silence_for_dur[int(round(cfg.silence_seconds * 1000))]
    between_silence = silence_for_dur[int(round(between_sec * 1000))]
    one_sec_silence = silence_for_dur.get(1000) or between_silence

    has_after_ar = bool(cfg.include_arabic and ar_clip is not None and cfg.arabic_position == "after")
    has_before_ar = bool(cfg.include_arabic and ar_clip is not None and cfg.arabic_position == "before")
    has_ex = bool(cfg.include_example and ex_clip is not None)

    seq: List[Path] = []
    if has_before_ar and ar_clip is not None:
        seq.append(ar_clip)
        seq.append(one_sec_silence)

    for rep_idx in range(cfg.repeat_count):
        seq.append(word_clip)
        is_last_rep = rep_idx == (cfg.repeat_count - 1)
        if is_last_rep and not has_after_ar and not has_ex:
            seq.append(between_silence)
        else:
            seq.append(word_silence)

    if has_after_ar and ar_clip is not None:
        seq.append(ar_clip)
        seq.append(one_sec_silence if has_ex else between_silence)

    if has_ex and ex_clip is not None:
        seq.append(ex_clip)
        seq.append(between_silence)

    return seq


async def _run_export_job(job: ExportMp3Job, cfg: ExportMp3Config, ffmpeg_exe: str) -> None:
    try:
        rate_str, _ = normalize_tts_rate(cfg.rate)
        sem = asyncio.Semaphore(TTS_CONCURRENCY)
        clip_futures: Dict[Tuple[str, str, str, bool], asyncio.Task[Path]] = {}

        def _get_or_schedule_clip(text: str, lang: str, voice: str, is_headword: bool) -> asyncio.Task[Path]:
            clean = prepare_tts_segment_text(text, lang, is_headword=is_headword)
            key = (clean, lang, voice, is_headword)
            if key not in clip_futures:
                clip_futures[key] = asyncio.create_task(
                    synthesize_edge_tts_cached(
                        clean,
                        lang=lang,
                        voice=voice,
                        rate=rate_str,
                        is_headword=False,  # already cleaned once
                        semaphore=sem,
                    )
                )
            return clip_futures[key]

        per_item_clips: List[Optional[Tuple[Path, Optional[Path], Optional[Path]]]] = [None] * len(cfg.items)

        async def _prepare_one(idx: int, item: ExportItemPayload) -> None:
            if job.cancel_event.is_set():
                return
            w_task = _get_or_schedule_clip(item.word, "de", cfg.voice_de, True)
            ar_task = (
                _get_or_schedule_clip(item.arabic, "ar", cfg.voice_ar, False)
                if cfg.include_arabic and _clean_whitespace(item.arabic)
                else None
            )
            ex_task = (
                _get_or_schedule_clip(item.example_de, "de", cfg.voice_de, False)
                if cfg.include_example and _clean_whitespace(item.example_de)
                else None
            )
            word_path = await w_task
            if job.cancel_event.is_set():
                return
            ar_path = await ar_task if ar_task is not None else None
            if job.cancel_event.is_set():
                return
            ex_path = await ex_task if ex_task is not None else None
            per_item_clips[idx] = (word_path, ar_path, ex_path)
            if not job.cancel_event.is_set():
                job.completed += 1
                job.stage_ar = f"جاري تجهيز الصوت {job.completed} / {job.total}..."

        worker_tasks = [asyncio.create_task(_prepare_one(i, it)) for i, it in enumerate(cfg.items)]
        try:
            await asyncio.gather(*worker_tasks)
        except Exception:
            for t in worker_tasks:
                t.cancel()
            for t in clip_futures.values():
                t.cancel()
            raise

        if job.cancel_event.is_set():
            job.status = "cancelled"
            job.stage_ar = "تم إلغاء التجهيز"
            shutil.rmtree(job.job_dir, ignore_errors=True)
            return

        job.stage_ar = "جاري دمج ملف MP3..."
        between_sec = cfg.between_words_silence if cfg.between_words_silence is not None else cfg.silence_seconds
        needed_durs_ms = {
            int(round(cfg.silence_seconds * 1000)),
            int(round(between_sec * 1000)),
        }
        if (cfg.include_arabic and cfg.arabic_position == "before") or (cfg.include_arabic and cfg.include_example):
            needed_durs_ms.add(1000)

        silence_map: Dict[int, Path] = {}
        for dur_ms in sorted(needed_durs_ms):
            if job.cancel_event.is_set():
                job.status = "cancelled"
                job.stage_ar = "تم إلغاء التجهيز"
                shutil.rmtree(job.job_dir, ignore_errors=True)
                return
            sil_path = job.job_dir / f"silence_{dur_ms}ms.mp3"
            await asyncio.to_thread(_create_silence_mp3_sync, ffmpeg_exe, dur_ms / 1000.0, sil_path)
            silence_map[dur_ms] = sil_path

        segments: List[Path] = []
        for clip_tuple in per_item_clips:
            if clip_tuple is None:
                continue
            segments.extend(_build_item_sequence_refs(clip_tuple, cfg, silence_map))

        out_path = job.job_dir / job.filename
        await asyncio.to_thread(_concat_mp3_segments_sync, ffmpeg_exe, segments, job.job_dir, out_path)

        if job.cancel_event.is_set():
            job.status = "cancelled"
            job.stage_ar = "تم إلغاء التجهيز"
            shutil.rmtree(job.job_dir, ignore_errors=True)
            return

        job.file_path = out_path
        job.file_size_bytes = out_path.stat().st_size
        job.completed = job.total
        job.status = "done"
        job.stage_ar = "جاهز للتحميل"
    except asyncio.CancelledError:
        job.status = "cancelled"
        job.stage_ar = "تم إلغاء التجهيز"
        shutil.rmtree(job.job_dir, ignore_errors=True)
    except Exception as exc:
        logger.warning("MP3 export job %s failed: %s", job.job_id, exc)
        if job.cancel_event.is_set():
            job.status = "cancelled"
            job.stage_ar = "تم إلغاء التجهيز"
        else:
            job.status = "error"
            job.error = str(exc) or "تعذر تجهيز ملف الصوت."
            job.stage_ar = "حدث خطأ أثناء التجهيز"
        shutil.rmtree(job.job_dir, ignore_errors=True)


def start_export_mp3_job(cfg: ExportMp3Config) -> ExportMp3Job:
    cleanup_stale_exports()
    _validate_voice(cfg.voice_de, DEFAULT_DE_VOICE)
    _validate_voice(cfg.voice_ar, DEFAULT_AR_VOICE)
    normalize_tts_rate(cfg.rate)
    ffmpeg_exe = _find_ffmpeg_exe()
    job_id = uuid.uuid4().hex
    job_dir = get_export_temp_root() / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    fallback_name = f"vocab_1_to_{len(cfg.items)}"
    filename = sanitize_export_filename(cfg.filename_label, fallback=fallback_name)

    job = ExportMp3Job(
        job_id=job_id,
        total=len(cfg.items),
        filename=filename,
        job_dir=job_dir,
    )
    _JOBS[job_id] = job
    job.task = asyncio.create_task(_run_export_job(job, cfg, ffmpeg_exe))
    return job


def get_export_mp3_job(job_id: str) -> Optional[ExportMp3Job]:
    return _JOBS.get(job_id)


def cancel_export_mp3_job(job_id: str) -> Optional[ExportMp3Job]:
    job = _JOBS.get(job_id)
    if not job:
        return None
    if job.status == "running":
        job.cancel_event.set()
        job.status = "cancelled"
        job.stage_ar = "تم إلغاء التجهيز"
        if job.task and not job.task.done():
            job.task.cancel()
        shutil.rmtree(job.job_dir, ignore_errors=True)
    return job
