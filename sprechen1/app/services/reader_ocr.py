"""On-Demand Page-by-Page German OCR & Clean Reading Service (Zero Gemini)."""

from __future__ import annotations

import asyncio
import ctypes
import json
import logging
import os
import re
import shutil
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
import pymupdf
import pytesseract
from PIL import Image, ImageFilter, ImageOps
from pytesseract import Output

from app import config as app_config
from app.db import _ensure_reader_tables, get_db
from app.services.fast_media import (
    GROQ_CHAT_URL,
    _resolve_groq_api_key,
    _strip_json_response,
)

logger = logging.getLogger("reader_ocr")

DEFAULT_OCR_DPI = 280
MAX_OCR_IMAGE_EDGE_PX = 4200
MAX_OCR_BATCH_PAGES = 50
WINGET_TESSERACT_INSTALL_CMD = "winget install --id tesseract-ocr.tesseract -e"

GROQ_OCR_CLEANUP_MODELS = [
    m
    for m in dict.fromkeys(
        [
            os.getenv("GROQ_OCR_CLEANUP_MODEL", "").strip(),
            "openai/gpt-oss-120b",
            "qwen/qwen3.8-27b",
            "openai/gpt-oss-20b",
        ]
    )
    if m
]

_GERMAN_SUSPENDED_CONJ = frozenset({"und", "oder", "bzw", "sowie", "bis", "zu"})
_SUBPROCESS_PATCHED = False
_SUBPROCESS_PATCH_LOCK = threading.Lock()
_ACTIVE_TESSDATA_DIR: Optional[Path] = None

_BATCH_LOCK = threading.Lock()
_BATCH_JOBS: Dict[int, Dict[str, Any]] = {}
_BATCH_ACTIVE_THREAD: Optional[threading.Thread] = None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def get_tessdata_dir() -> Path:
    """Returns gitignored local tessdata directory storing deu.traineddata."""
    override = os.getenv("READER_TESSDATA_DIR", "").strip()
    if override:
        return Path(override)
    return Path(app_config.BASE_DIR) / "data" / "tessdata"


def find_tesseract_cmd() -> Optional[str]:
    """Resolves tesseract.exe from TESSERACT_CMD env, PATH, or standard Windows locations."""
    env_cmd = os.getenv("TESSERACT_CMD", "").strip()
    if env_cmd:
        env_path = Path(env_cmd)
        if env_path.is_file():
            return str(env_path)
        which_env = shutil.which(env_cmd)
        if which_env:
            return which_env

    on_path = shutil.which("tesseract")
    if on_path:
        return on_path

    local_app = os.environ.get("LOCALAPPDATA", "").strip()
    candidates = [
        Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
        Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
    ]
    if local_app:
        candidates.extend(
            [
                Path(local_app) / "Programs" / "Tesseract-OCR" / "tesseract.exe",
                Path(local_app) / "Tesseract-OCR" / "tesseract.exe",
            ]
        )
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return None


def get_ocr_readiness() -> Dict[str, Any]:
    """Reports local Tesseract binary + German deu.traineddata availability without running OCR."""
    tess_cmd = find_tesseract_cmd()
    tessdata_dir = get_tessdata_dir()
    deu_file = tessdata_dir / "deu.traineddata"
    has_deu = deu_file.is_file() and deu_file.stat().st_size > 10000
    ready = bool(tess_cmd) and has_deu

    missing_reason_ar = ""
    if not tess_cmd and not has_deu:
        missing_reason_ar = (
            "محرك Tesseract OCR وحزمة اللغة الألمانية (deu.traineddata) غير موجودين حالياً. "
            f"ثبّت المحرك بأمر واحد: {WINGET_TESSERACT_INSTALL_CMD}"
        )
    elif not tess_cmd:
        missing_reason_ar = (
            "محرك Tesseract OCR غير مثبت على الويندوز حالياً. "
            f"لتفعيله فوراً شغّل في Terminal كمسؤول: {WINGET_TESSERACT_INSTALL_CMD}"
        )
    elif not has_deu:
        missing_reason_ar = (
            f"ملف اللغة الألمانية deu.traineddata غير موجود داخل {tessdata_dir}."
        )

    return {
        "tesseract_ready": ready,
        "tesseract_cmd": tess_cmd or "",
        "has_deu_traineddata": has_deu,
        "tessdata_dir": str(tessdata_dir),
        "missing_reason_ar": missing_reason_ar,
        "install_cmd": WINGET_TESSERACT_INSTALL_CMD,
    }


def _ensure_pytesseract_no_window_patched() -> None:
    """Ensures pytesseract spawns tesseract.exe with CREATE_NO_WINDOW on Windows."""
    global _SUBPROCESS_PATCHED
    if _SUBPROCESS_PATCHED:
        return
    with _SUBPROCESS_PATCH_LOCK:
        if _SUBPROCESS_PATCHED:
            return
        orig_subprocess_args = pytesseract.pytesseract.subprocess_args

        def _patched_subprocess_args(include_stdout: bool = True) -> Dict[str, Any]:
            kwargs = orig_subprocess_args(include_stdout=include_stdout)
            if os.name == "nt":
                create_no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
                kwargs["creationflags"] = int(kwargs.get("creationflags", 0)) | create_no_window
            if _ACTIVE_TESSDATA_DIR is not None:
                env = dict(kwargs.get("env") or os.environ)
                env["TESSDATA_PREFIX"] = str(_ACTIVE_TESSDATA_DIR)
                kwargs["env"] = env
            return kwargs

        pytesseract.pytesseract.subprocess_args = _patched_subprocess_args
        _SUBPROCESS_PATCHED = True


def _windows_short_path(path: Path) -> str:
    """Returns Windows 8.3 short path without spaces if available, else original path."""
    raw = str(path)
    if os.name != "nt" or " " not in raw:
        return raw
    try:
        buf = ctypes.create_unicode_buffer(1024)
        res = ctypes.windll.kernel32.GetShortPathNameW(raw, buf, len(buf))
        if res and " " not in buf.value:
            return buf.value
    except Exception:
        pass
    return raw


def _build_tesseract_config(tessdata_dir: Path) -> str:
    """Builds safe --tessdata-dir config avoiding Windows shlex embedded-quote pitfalls."""
    if os.name == "nt":
        safe_dir = _windows_short_path(tessdata_dir)
        if " " not in safe_dir:
            return f"--tessdata-dir {safe_dir} --oem 3 --psm 3"
        # Fall back to TESSDATA_PREFIX injected in subprocess_args when path keeps spaces
        return "--oem 3 --psm 3"
    return f'--tessdata-dir "{tessdata_dir}" --oem 3 --psm 3'


def _should_keep_ocr_token(raw_text: str, conf: float) -> bool:
    if not raw_text or conf < 15.0:
        return False
    if conf < 25.0:
        return (
            len(raw_text) <= 4
            and bool(re.fullmatch(r"[A-Za-zÄÖÜäöüß0-9.,;:!?„“\"'()\-–—]+", raw_text))
            and any(ch.isalnum() for ch in raw_text)
        )
    if conf < 50.0 and len(raw_text) == 1 and raw_text in "|~^_`":
        return False
    return True


def _join_german_lines_with_dehyphenation(lines: List[List[str]]) -> str:
    """Joins OCR lines into a paragraph while rejoining soft German end-of-line hyphenation."""
    merged_tokens: List[str] = []
    for line_tokens in lines:
        clean_line = [t.strip() for t in line_tokens if t and t.strip()]
        if not clean_line:
            continue
        if not merged_tokens:
            merged_tokens.extend(clean_line)
            continue

        prev_tok = merged_tokens[-1]
        next_tok = clean_line[0]
        joined = False

        if prev_tok.endswith("\u00ad") and len(prev_tok) >= 2:
            stem = prev_tok[:-1]
            if re.match(r"^[A-Za-zÄÖÜäöüß]", next_tok):
                merged_tokens[-1] = stem + next_tok
                merged_tokens.extend(clean_line[1:])
                joined = True
        elif (
            prev_tok.endswith("-")
            and not prev_tok.endswith("--")
            and len(prev_tok) >= 2
        ):
            stem = prev_tok[:-1]
            next_word_clean = re.sub(
                r"^[^A-Za-zÄÖÜäöüß]+|[^A-Za-zÄÖÜäöüß]+$", "", next_tok
            ).lower()
            if (
                re.search(r"[A-Za-zÄÖÜäöüß]{2,}$", stem)
                and re.match(r"^[a-zäöüß]", next_tok)
                and next_word_clean not in _GERMAN_SUSPENDED_CONJ
            ):
                # Soft German hyphenation across line break: eingeschli- + chen -> eingeschlichen
                merged_tokens[-1] = stem + next_tok
                merged_tokens.extend(clean_line[1:])
                joined = True
            elif (
                re.search(r"[A-Za-zÄÖÜäöüß\"„“”']$", stem)
                and re.match(r"^[A-ZÄÖÜ]", next_tok)
            ):
                # Preserved hyphenated compound across line break: „Tatort“- + Krimi / E- + Mail
                merged_tokens[-1] = prev_tok + next_tok
                merged_tokens.extend(clean_line[1:])
                joined = True

        if not joined:
            merged_tokens.extend(clean_line)

    text = " ".join(merged_tokens)
    text = re.sub(r"\u00ad", "", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_clean_paragraphs_from_words(words: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Groups normalized OCR words by (block, par, line) into clean German paragraphs."""
    if not words:
        return []

    par_groups: Dict[Tuple[int, int], Dict[int, List[Tuple[float, int, str]]]] = {}
    for w in words:
        txt = str(w.get("text") or "").strip()
        if not txt:
            continue
        blk = int(w.get("block", 1))
        par = int(w.get("par", 1))
        line = int(w.get("line", 1))
        x_val = float(w.get("x", 0.0))
        idx = int(w.get("i", 0))
        par_groups.setdefault((blk, par), {}).setdefault(line, []).append((x_val, idx, txt))

    paragraphs: List[Dict[str, Any]] = []
    for _, lines_map in sorted(par_groups.items(), key=lambda kv: kv[0]):
        ordered_lines: List[List[str]] = []
        for line_num in sorted(lines_map.keys()):
            items = sorted(lines_map[line_num], key=lambda it: (it[0], it[1]))
            ordered_lines.append([it[2] for it in items])
        para_text = _join_german_lines_with_dehyphenation(ordered_lines)
        if para_text:
            paragraphs.append({"id": len(paragraphs) + 1, "text": para_text})
    return paragraphs


def configure_tesseract_runtime(tess_cmd: str, tessdata_dir: Any) -> str:
    """Configures pytesseract executable, headless Windows flags, and tessdata dir."""
    global _ACTIVE_TESSDATA_DIR
    _ensure_pytesseract_no_window_patched()
    pytesseract.pytesseract.tesseract_cmd = tess_cmd
    tess_path = Path(tessdata_dir) if tessdata_dir else get_tessdata_dir()
    _ACTIVE_TESSDATA_DIR = tess_path
    return _build_tesseract_config(tess_path)


def _coerce_to_grayscale_pil(image_or_array: Any) -> Image.Image:
    """Converts a PIL Image or NumPy array cleanly into a standalone grayscale PIL Image."""
    if isinstance(image_or_array, Image.Image):
        return image_or_array.convert("L")
    import numpy as np

    if isinstance(image_or_array, np.ndarray) or (
        hasattr(image_or_array, "shape") and hasattr(image_or_array, "dtype")
    ):
        arr = np.asarray(image_or_array)
        if arr.ndim == 3:
            if arr.shape[2] == 1:
                arr = arr[:, :, 0]
            elif arr.shape[2] >= 3:
                arr = np.ascontiguousarray(arr[:, :, :3])
        elif arr.ndim != 2:
            raise ValueError(f"Unsupported image array shape for OCR preprocessing: {arr.shape}")
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        arr = np.ascontiguousarray(arr)
        return Image.fromarray(arr).convert("L")
    if hasattr(image_or_array, "convert"):
        return image_or_array.convert("L")
    raise TypeError(f"Expected PIL.Image.Image or numpy.ndarray, got {type(image_or_array).__name__}")


def _preprocess_scan_image(gray_img: Any) -> Image.Image:
    """Gentle grayscale contrast + sharpen preserving German umlaut dots."""
    img = _coerce_to_grayscale_pil(gray_img)
    img = ImageOps.autocontrast(img, cutoff=0.5)
    img = img.filter(ImageFilter.UnsharpMask(radius=1.2, percent=130, threshold=3))
    return img


def _render_single_pdf_page_image(pdf_path: Path, page_num: int, dpi: int = DEFAULT_OCR_DPI) -> Image.Image:
    """Renders ONLY page `page_num` (1-indexed) in grayscale with bounded RAM."""
    doc = pymupdf.open(str(pdf_path))
    try:
        total_pages = len(doc)
        if page_num < 1 or page_num > total_pages:
            raise ValueError(f"رقم الصفحة خارج النطاق (1 إلى {total_pages}).")
        page = doc.load_page(page_num - 1)
        rect = page.rect
        max_pts = max(1.0, float(rect.width), float(rect.height))
        effective_dpi = float(dpi)
        if (max_pts * effective_dpi / 72.0) > MAX_OCR_IMAGE_EDGE_PX:
            effective_dpi = max(120.0, (MAX_OCR_IMAGE_EDGE_PX * 72.0) / max_pts)

        pix = page.get_pixmap(dpi=int(round(effective_dpi)), colorspace=pymupdf.csGRAY, alpha=False)
        try:
            img = Image.frombytes("L", (pix.width, pix.height), pix.samples)
            return img.copy()
        finally:
            pix = None
    finally:
        doc.close()


def _extract_ocr_words_from_image(
    img: Image.Image,
    tess_cmd: str,
    tessdata_dir: Path,
) -> List[Dict[str, Any]]:
    """Runs pytesseract word-level OCR (`deu`) and returns normalized 0..1 word boxes."""
    config = configure_tesseract_runtime(tess_cmd, tessdata_dir)

    raw_data = pytesseract.image_to_data(
        img,
        lang="deu",
        config=config,
        output_type=Output.DICT,
    )

    img_w = max(1, int(img.width))
    img_h = max(1, int(img.height))
    texts = raw_data.get("text") or []
    confs = raw_data.get("conf") or []
    lefts = raw_data.get("left") or []
    tops = raw_data.get("top") or []
    widths = raw_data.get("width") or []
    heights = raw_data.get("height") or []
    blocks = raw_data.get("block_num") or []
    pars = raw_data.get("par_num") or []
    lines = raw_data.get("line_num") or []

    words: List[Dict[str, Any]] = []
    for idx in range(len(texts)):
        raw_text = str(texts[idx] or "").strip()
        if not raw_text:
            continue
        try:
            conf_val = float(confs[idx])
        except Exception:
            conf_val = -1.0
        if not _should_keep_ocr_token(raw_text, conf_val):
            continue

        try:
            px_l = float(lefts[idx])
            px_t = float(tops[idx])
            px_w = float(widths[idx])
            px_h = float(heights[idx])
        except Exception:
            continue
        if px_w < 2 or px_h < 2:
            continue

        nx = round(max(0.0, min(1.0, px_l / img_w)), 5)
        ny = round(max(0.0, min(1.0, px_t / img_h)), 5)
        nw = round(max(0.001, min(1.0 - nx, px_w / img_w)), 5)
        nh = round(max(0.001, min(1.0 - ny, px_h / img_h)), 5)

        words.append(
            {
                "i": len(words),
                "text": raw_text,
                "x": nx,
                "y": ny,
                "w": nw,
                "h": nh,
                "block": int(blocks[idx]) if idx < len(blocks) else 1,
                "par": int(pars[idx]) if idx < len(pars) else 1,
                "line": int(lines[idx]) if idx < len(lines) else 1,
                "conf": round(conf_val, 1),
            }
        )
    return words


def _get_reader_pdf_meta(doc_id: int) -> Optional[Dict[str, Any]]:
    with get_db() as conn:
        _ensure_reader_tables(conn)
        row = conn.execute(
            "SELECT id, title, file_type, stored_filename, page_count FROM reader_documents WHERE id = ?",
            (doc_id,),
        ).fetchone()
        if not row:
            return None
        return {
            "id": int(row["id"]),
            "title": str(row["title"]),
            "file_type": str(row["file_type"]),
            "stored_filename": str(row["stored_filename"]),
            "page_count": int(row["page_count"] or 1),
        }


def _load_cached_ocr_row(doc_id: int, page_num: int) -> Optional[Dict[str, Any]]:
    with get_db() as conn:
        _ensure_reader_tables(conn)
        row = conn.execute(
            """
            SELECT words_json, clean_paragraphs_json, cleaned_ai_paragraphs_json, engine, created_at
            FROM reader_ocr_pages
            WHERE doc_id = ? AND page_num = ?
            """,
            (doc_id, page_num),
        ).fetchone()
        if not row:
            return None
        try:
            words = json.loads(row["words_json"] or "[]")
        except Exception:
            words = []
        try:
            paragraphs = json.loads(row["clean_paragraphs_json"] or "[]")
        except Exception:
            paragraphs = []
        raw_ai = str(row["cleaned_ai_paragraphs_json"] or "").strip()
        try:
            cleaned_paragraphs = json.loads(raw_ai) if raw_ai else []
        except Exception:
            cleaned_paragraphs = []
        return {
            "words": words if isinstance(words, list) else [],
            "paragraphs": paragraphs if isinstance(paragraphs, list) else [],
            "cleaned_paragraphs": cleaned_paragraphs if isinstance(cleaned_paragraphs, list) else [],
            "engine": str(row["engine"] or "tesseract-deu"),
            "created_at": str(row["created_at"] or ""),
        }


def _save_ocr_page_row(
    doc_id: int,
    page_num: int,
    words: List[Dict[str, Any]],
    paragraphs: List[Dict[str, Any]],
    engine: str = "tesseract-deu",
) -> None:
    now = _utc_now_iso()
    with get_db() as conn:
        _ensure_reader_tables(conn)
        conn.execute(
            """
            INSERT INTO reader_ocr_pages (
                doc_id, page_num, words_json, clean_paragraphs_json,
                cleaned_ai_paragraphs_json, engine, created_at
            ) VALUES (?, ?, ?, ?, '', ?, ?)
            ON CONFLICT(doc_id, page_num) DO UPDATE SET
                words_json = excluded.words_json,
                clean_paragraphs_json = excluded.clean_paragraphs_json,
                cleaned_ai_paragraphs_json = '',
                engine = excluded.engine,
                created_at = excluded.created_at
            """,
            (
                doc_id,
                page_num,
                json.dumps(words, ensure_ascii=False),
                json.dumps(paragraphs, ensure_ascii=False),
                engine,
                now,
            ),
        )


def _save_cleaned_ai_paragraphs(
    doc_id: int,
    page_num: int,
    cleaned_paragraphs: List[Dict[str, Any]],
) -> None:
    with get_db() as conn:
        _ensure_reader_tables(conn)
        conn.execute(
            """
            UPDATE reader_ocr_pages
            SET cleaned_ai_paragraphs_json = ?
            WHERE doc_id = ? AND page_num = ?
            """,
            (json.dumps(cleaned_paragraphs, ensure_ascii=False), doc_id, page_num),
        )


def _validate_pdf_doc_and_page(doc_id: int, page_num: int) -> Dict[str, Any]:
    meta = _get_reader_pdf_meta(doc_id)
    if not meta:
        raise KeyError("المستند غير موجود.")
    if meta["file_type"] != "pdf":
        raise ValueError("ميزة قراءة الصور (OCR) متاحة لملفات PDF فقط.")
    if page_num < 1 or page_num > max(1, meta["page_count"]):
        raise ValueError(f"رقم الصفحة غير صالح (المتاح: 1 إلى {meta['page_count']}).")
    return meta


def get_cached_page_ocr(doc_id: int, page_num: int) -> Dict[str, Any]:
    """Returns cached OCR result in 0ms without running Tesseract."""
    _validate_pdf_doc_and_page(doc_id, page_num)
    readiness = get_ocr_readiness()
    cached = _load_cached_ocr_row(doc_id, page_num)
    if cached:
        return {
            "doc_id": doc_id,
            "page_num": page_num,
            "cached": True,
            "words": cached["words"],
            "paragraphs": cached["paragraphs"],
            "cleaned_paragraphs": cached["cleaned_paragraphs"],
            "engine": cached["engine"],
            "tesseract_ready": readiness["tesseract_ready"],
            "has_deu_traineddata": readiness["has_deu_traineddata"],
            "missing_reason_ar": readiness["missing_reason_ar"],
            "install_cmd": readiness["install_cmd"],
        }
    return {
        "doc_id": doc_id,
        "page_num": page_num,
        "cached": False,
        "words": [],
        "paragraphs": [],
        "cleaned_paragraphs": [],
        "engine": "",
        "tesseract_ready": readiness["tesseract_ready"],
        "has_deu_traineddata": readiness["has_deu_traineddata"],
        "missing_reason_ar": readiness["missing_reason_ar"],
        "install_cmd": readiness["install_cmd"],
    }


def run_single_page_ocr_sync(
    doc_id: int,
    page_num: int,
    force: bool = False,
) -> Dict[str, Any]:
    """Runs or retrieves single-page German OCR and persists it permanently in SQLite."""
    from app.services.reader_service import get_reader_files_dir

    meta = _validate_pdf_doc_and_page(doc_id, page_num)
    if not force:
        cached = _load_cached_ocr_row(doc_id, page_num)
        if cached:
            return {
                "doc_id": doc_id,
                "page_num": page_num,
                "cached": True,
                "words": cached["words"],
                "paragraphs": cached["paragraphs"],
                "cleaned_paragraphs": cached["cleaned_paragraphs"],
                "engine": cached["engine"],
                "elapsed_ms": 0,
            }

    readiness = get_ocr_readiness()
    if not readiness["tesseract_ready"]:
        raise RuntimeError(readiness["missing_reason_ar"])

    pdf_path = get_reader_files_dir() / meta["stored_filename"]
    if not pdf_path.is_file():
        raise FileNotFoundError("ملف الـ PDF غير موجود على القرص.")

    t0 = time.perf_counter()
    raw_img = _render_single_pdf_page_image(pdf_path, page_num=page_num, dpi=DEFAULT_OCR_DPI)
    try:
        proc_img = _preprocess_scan_image(raw_img)
    finally:
        raw_img.close()

    try:
        words = _extract_ocr_words_from_image(
            proc_img,
            tess_cmd=readiness["tesseract_cmd"],
            tessdata_dir=Path(readiness["tessdata_dir"]),
        )
    finally:
        proc_img.close()

    paragraphs = build_clean_paragraphs_from_words(words)
    engine_name = "tesseract-deu"
    _save_ocr_page_row(doc_id, page_num, words, paragraphs, engine=engine_name)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)

    return {
        "doc_id": doc_id,
        "page_num": page_num,
        "cached": False,
        "words": words,
        "paragraphs": paragraphs,
        "cleaned_paragraphs": [],
        "engine": engine_name,
        "elapsed_ms": elapsed_ms,
    }


async def run_single_page_ocr(
    doc_id: int,
    page_num: int,
    force: bool = False,
) -> Dict[str, Any]:
    return await asyncio.to_thread(run_single_page_ocr_sync, doc_id, page_num, force)


async def _call_groq_ocr_typo_cleanup(paragraphs: List[Dict[str, Any]]) -> Optional[List[Dict[str, Any]]]:
    """Groq-only (llama-3.3-70b-versatile) typo/hyphen cleaner for scanned German OCR pages (ZERO Gemini)."""
    api_key = _resolve_groq_api_key()
    if not api_key:
        return None

    clean_inputs = [
        {"id": int(p["id"]), "text": str(p["text"]).strip()}
        for p in paragraphs
        if isinstance(p, dict) and str(p.get("text") or "").strip()
    ]
    if not clean_inputs:
        return []

    system_prompt = (
        "You are a strict German proofreading assistant for OCR output from scanned German textbooks. "
        "Your ONLY job is to fix obvious OCR scan typos, broken German umlauts (ä, ö, ü, ß), "
        "spacing artifacts, and broken line-wrap hyphenations while keeping every sentence intact. "
        "DO NOT translate into Arabic or English. DO NOT summarize, shorten, paraphrase, or omit any text. "
        "Keep the exact paragraph IDs. Respond ONLY with valid JSON: "
        '{"paragraphs": [{"id": 1, "text": "..."}]}.'
    )
    user_prompt = (
        "Fix ONLY obvious OCR typos/spacing/broken words in these German paragraphs and return JSON:\n"
        + json.dumps({"paragraphs": clean_inputs}, ensure_ascii=False)
    )

    async with httpx.AsyncClient(timeout=httpx.Timeout(25.0, connect=4.0)) as client:
        for model in GROQ_OCR_CLEANUP_MODELS:
            try:
                resp = await client.post(
                    GROQ_CHAT_URL,
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": model,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        "temperature": 0.1,
                        "response_format": {"type": "json_object"},
                    },
                )
                if resp.status_code != 200:
                    logger.debug("Groq OCR cleanup model %s returned HTTP %s", model, resp.status_code)
                    continue
                body = resp.json()
                raw_content = (
                    body.get("choices", [{}])[0]
                    .get("message", {})
                    .get("content", "")
                )
                parsed = json.loads(_strip_json_response(raw_content))
                raw_pars = parsed.get("paragraphs") if isinstance(parsed, dict) else None
                if not isinstance(raw_pars, list) or not raw_pars:
                    continue

                by_id: Dict[int, str] = {}
                for item in raw_pars:
                    if isinstance(item, dict) and item.get("id") is not None:
                        txt = re.sub(r"\s+", " ", str(item.get("text") or "")).strip()
                        if txt:
                            by_id[int(item["id"])] = txt

                out: List[Dict[str, Any]] = []
                for idx, orig in enumerate(clean_inputs):
                    pid = orig["id"]
                    fixed_txt = by_id.get(pid)
                    if not fixed_txt and idx < len(raw_pars) and isinstance(raw_pars[idx], dict):
                        fixed_txt = re.sub(r"\s+", " ", str(raw_pars[idx].get("text") or "")).strip()
                    out.append({"id": pid, "text": fixed_txt or orig["text"]})
                return out
            except Exception as exc:
                logger.debug("Groq OCR cleanup model %s failed: %s", model, exc)
                continue
    return None


async def cleanup_ocr_page_with_groq(
    doc_id: int,
    page_num: int,
    force: bool = False,
) -> Dict[str, Any]:
    """Runs or returns permanently cached Groq typo cleanup for Clean Reading Mode (ZERO Gemini)."""
    _validate_pdf_doc_and_page(doc_id, page_num)
    cached = await asyncio.to_thread(_load_cached_ocr_row, doc_id, page_num)
    if not cached:
        raise ValueError("يرجى قراءة الصفحة بالـ OCR أولاً قبل تنضيف النص.")

    if not force and cached["cleaned_paragraphs"]:
        return {
            "doc_id": doc_id,
            "page_num": page_num,
            "cleaned_paragraphs": cached["cleaned_paragraphs"],
            "cached": True,
            "provider": "cache",
            "elapsed_ms": 0,
        }

    if not cached["paragraphs"]:
        return {
            "doc_id": doc_id,
            "page_num": page_num,
            "cleaned_paragraphs": [],
            "cached": False,
            "provider": "groq",
            "elapsed_ms": 0,
        }

    t0 = time.perf_counter()
    cleaned = await _call_groq_ocr_typo_cleanup(cached["paragraphs"])
    if cleaned is None:
        raise RuntimeError("تعذر تنضيف أخطاء الاسكانر عبر Groq حالياً. تأكد من مفتاح GROQ_API_KEY واتصالك.")

    await asyncio.to_thread(_save_cleaned_ai_paragraphs, doc_id, page_num, cleaned)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    return {
        "doc_id": doc_id,
        "page_num": page_num,
        "cleaned_paragraphs": cleaned,
        "cached": False,
        "provider": "groq",
        "elapsed_ms": elapsed_ms,
    }


def _count_cached_ocr_pages(doc_id: int) -> int:
    with get_db() as conn:
        _ensure_reader_tables(conn)
        row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM reader_ocr_pages WHERE doc_id = ?",
            (doc_id,),
        ).fetchone()
        return int(row["cnt"] if row else 0)


def _batch_worker_loop(doc_id: int, start_page: int, end_page: int, force: bool) -> None:
    try:
        for pg in range(start_page, end_page + 1):
            with _BATCH_LOCK:
                job = _BATCH_JOBS.get(doc_id)
                if not job or job.get("cancel_requested"):
                    if job:
                        job["status"] = "cancelled"
                        job["updated_at"] = _utc_now_iso()
                    return
                job["current_page"] = pg
                job["updated_at"] = _utc_now_iso()

            try:
                res = run_single_page_ocr_sync(doc_id, pg, force=force)
                was_cached = bool(res.get("cached"))
            except Exception as exc:
                logger.warning("Batch OCR failed for doc=%s page=%s: %s", doc_id, pg, exc)
                with _BATCH_LOCK:
                    job = _BATCH_JOBS.get(doc_id)
                    if job:
                        job["status"] = "error"
                        job["error_message"] = str(exc)
                        job["updated_at"] = _utc_now_iso()
                return

            with _BATCH_LOCK:
                job = _BATCH_JOBS.get(doc_id)
                if not job:
                    return
                job["completed_pages"] += 1
                if was_cached:
                    job["skipped_cached"] += 1
                else:
                    job["newly_ocred"] += 1
                job["updated_at"] = _utc_now_iso()
                if job.get("cancel_requested"):
                    job["status"] = "cancelled"
                    return

        with _BATCH_LOCK:
            job = _BATCH_JOBS.get(doc_id)
            if job and job.get("status") == "running":
                job["status"] = "cancelled" if job.get("cancel_requested") else "completed"
                job["updated_at"] = _utc_now_iso()
    finally:
        global _BATCH_ACTIVE_THREAD
        with _BATCH_LOCK:
            _BATCH_ACTIVE_THREAD = None


def start_ocr_batch(
    doc_id: int,
    start_page: int,
    end_page: int,
    force: bool = False,
) -> Dict[str, Any]:
    """Starts a single sequential background thread to pre-OCR a range of up to 50 pages."""
    global _BATCH_ACTIVE_THREAD
    meta = _get_reader_pdf_meta(doc_id)
    if not meta:
        raise KeyError("المستند غير موجود.")
    if meta["file_type"] != "pdf":
        raise ValueError("تجهيز الصفحات (OCR) متاح لملفات PDF فقط.")

    total_doc_pages = max(1, meta["page_count"])
    if start_page < 1 or end_page < start_page or end_page > total_doc_pages:
        raise ValueError(f"نطاق الصفحات غير صالح (المتاح: 1 إلى {total_doc_pages}).")
    span = end_page - start_page + 1
    if span > MAX_OCR_BATCH_PAGES:
        raise ValueError(f"الحد الأقصى للدفعة الواحدة هو {MAX_OCR_BATCH_PAGES} صفحة.")

    readiness = get_ocr_readiness()
    if not readiness["tesseract_ready"]:
        raise RuntimeError(readiness["missing_reason_ar"])

    with _BATCH_LOCK:
        if _BATCH_ACTIVE_THREAD is not None and _BATCH_ACTIVE_THREAD.is_alive():
            raise ValueError("يوجد تجهيز صفحات قيد التشغيل حالياً. انتظر انتهاءه أو أوقفه أولاً.")

        job = {
            "doc_id": doc_id,
            "status": "running",
            "start_page": int(start_page),
            "end_page": int(end_page),
            "total_pages": span,
            "completed_pages": 0,
            "current_page": int(start_page),
            "skipped_cached": 0,
            "newly_ocred": 0,
            "cancel_requested": False,
            "error_message": "",
            "started_at": _utc_now_iso(),
            "updated_at": _utc_now_iso(),
        }
        _BATCH_JOBS[doc_id] = job
        th = threading.Thread(
            target=_batch_worker_loop,
            args=(doc_id, int(start_page), int(end_page), bool(force)),
            name=f"reader_ocr_batch_{doc_id}",
            daemon=True,
        )
        _BATCH_ACTIVE_THREAD = th
        th.start()
        return dict(job)


def get_ocr_batch_status(doc_id: int) -> Dict[str, Any]:
    meta = _get_reader_pdf_meta(doc_id)
    if not meta:
        raise KeyError("المستند غير موجود.")
    cached_count = _count_cached_ocr_pages(doc_id)
    with _BATCH_LOCK:
        job = _BATCH_JOBS.get(doc_id)
        if not job:
            return {
                "doc_id": doc_id,
                "status": "idle",
                "start_page": 0,
                "end_page": 0,
                "total_pages": 0,
                "completed_pages": 0,
                "current_page": 0,
                "skipped_cached": 0,
                "newly_ocred": 0,
                "cancel_requested": False,
                "error_message": "",
                "cached_pages_count": cached_count,
            }
        snap = dict(job)
        snap["cached_pages_count"] = cached_count
        return snap


def cancel_ocr_batch(doc_id: int) -> Dict[str, Any]:
    meta = _get_reader_pdf_meta(doc_id)
    if not meta:
        raise KeyError("المستند غير موجود.")
    with _BATCH_LOCK:
        job = _BATCH_JOBS.get(doc_id)
        if not job:
            return {"doc_id": doc_id, "cancelling": False, "status": "idle"}
        if job.get("status") == "running":
            job["cancel_requested"] = True
            job["updated_at"] = _utc_now_iso()
            return {"doc_id": doc_id, "cancelling": True, **dict(job)}
        return {"doc_id": doc_id, "cancelling": False, **dict(job)}


def wait_for_batch_worker_for_tests(timeout_sec: float = 5.0) -> None:
    """Test helper allowing isolated pytest cases to wait cleanly for active batch worker completion."""
    th = _BATCH_ACTIVE_THREAD
    if th is not None and th.is_alive():
        th.join(timeout=timeout_sec)
