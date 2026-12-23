"""
Structured Bilingual Exam Glossar PDF & Scanned-OCR Importer.

Designed for structured German exam glossaries such as *Projekt B2 neu Glossar*
(108 pages, bilingual German left / Greek right, mixed native text + scanned
pages 103-110) and generalized for other German exam glossaries (*Werkstatt B2*,
Test/Kapitel/Lektion structures).

Key guarantees:
1. Extracts ONLY left-column German text using PyMuPDF coordinates (`get_text("words")`)
   and strips right-column translations (especially Greek), running headers/footers,
   standalone page numbers, and left-margin markers (`a`, `b`, `§ 28`, `Aufgaben`, `Thema A/B`).
2. Tracks full structural hierarchy across pages:
   - `exam_unit`: Modelltest N / Test N / Kapitel N / Lektion N / Modul N / Übungstest N
   - `skill`: Lesen / Hören / Schreiben / Sprechen / Sprachbausteine
   - `teil`: Teil 1 .. Teil 5
   - `book_page`: Seite N
3. Automatically detects image-only / low-text scanned pages and falls back to
   local Tesseract (`deu`) OCR cropped strictly to headers and the left German column.
4. Stitches wrapped multi-line German entries back into coherent single entries while
   preserving articles, plural endings, separable verb slashes (`zu/treffen`),
   preposition+case notations (`berichten über + A`), and irregular verb parens.
5. Performs ZERO external API calls (completely offline & deterministic).
"""

from __future__ import annotations

import os
import re
import statistics
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

import pymupdf as fitz  # PyMuPDF

from app.services.case_classifier import classify_case
from app.services.extractor import clean_for_tts, clean_for_youglish
from app.services.reader_ocr import (
    MAX_OCR_IMAGE_EDGE_PX,
    _preprocess_scan_image,
    configure_tesseract_runtime,
    get_ocr_readiness,
)


# Greek Unicode blocks (Basic Greek + Extended/Polytonic Greek)
GREEK_CHAR_RE = re.compile(r"[\u0370-\u03FF\u1F00-\u1FFF]")
LATIN_LETTER_RE = re.compile(r"[A-Za-zÄÖÜäöüß]")

# Ligature / unicode cleanup
LIGATURE_MAP = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\u00a0": " ",
    "\u200b": "",
    "\ufeff": "",
}

# Structural hierarchy patterns (order matters)
EXAM_UNIT_RE = re.compile(
    r"^(Modell\s*-?\s*test|Model\s*-?\s*test|Prüfungs\s*-?\s*test|Übungs\s*-?\s*test|"
    r"Test|Kapitel|Lektion|Modul|Einheit)\s+([0-9Il]{1,3})\b(?:\s*[-–—:|].*)?$",
    re.IGNORECASE,
)

SKILL_LIST = r"(?:Lesen|H[öo]ren|Schreiben|Sprechen|Sprachbausteine)"
SKILL_WITH_TEIL_RE = re.compile(
    rf"^(?:{SKILL_LIST})\s*(?:[-–—:,/]|\s)+\s*Teil\s*([1-9][0-9]?|[A-D])\b.*$",
    re.IGNORECASE,
)
SKILL_ONLY_RE = re.compile(
    rf"^({SKILL_LIST})$",
    re.IGNORECASE,
)
TEIL_ONLY_RE = re.compile(
    r"^Teil\s*([1-9][0-9]?|[A-D])\b.*$",
    re.IGNORECASE,
)
SEITE_HEADER_RE = re.compile(
    r"^(?:Seite|S\.)\s*(\d{1,4})(?:\s*[-–/,]\s*\d{1,4})?\b.*$",
    re.IGNORECASE,
)

# Running page headers / footers / noise lines to discard completely
RUNNING_HEADER_RE = re.compile(
    r"^(?:Projekt\s+B2(?:\s+neu)?(?:\s*[-–—]?\s*Glossar)?(?:\s+\d{1,4})?|"
    r"Werkstatt\s+B2(?:\s*[-–—]?\s*Glossar)?(?:\s+\d{1,4})?|"
    r"Glossar(?:\s+\d{1,4})?|"
    r"(?:©|Copyright).*)$",
    re.IGNORECASE,
)
STANDALONE_NUMBER_RE = re.compile(r"^\d{1,4}$")

# Small left-margin markers / non-vocabulary subheaders to ignore
MARGIN_SUBMARKER_ONLY_RE = re.compile(
    r"^(?:[a-f]|[a-f]\)|§\s*\d*[A-Za-z]?|§|Aufgaben?(?:\s+\d+[a-z]?)?|"
    r"Thema\s+[A-Z0-9](?:\s*/\s*[A-Z0-9])*|Text\s+[A-Z0-9]|"
    r"Hinweise?|Situation\s+\d+|Beispiel)$",
    re.IGNORECASE,
)
LEADING_MARGIN_PREFIX_RE = re.compile(
    r"^(?:§\s*\d+[a-z]?\s+|[a-f]\)\s+)",
    re.IGNORECASE,
)
LEADING_LOWER_LETTER_MARGIN_RE = re.compile(
    r"^([a-f])\s+(?=(?:der|die|das|ein|eine|sich|etwas|jmd[mn]?\.?|[A-Za-zÄÖÜäöüß(]))"
)

# Plural / grammatical continuation clues
PLURAL_CONT_START_RE = re.compile(
    r"^(?:,|\-|¨-|\"-|/(?!\s*[a-zäöüß]+\s*\+)|\(|\+|Sg\.|Pl\.|meist\s+Pl\.|nur\s+Pl\.|nur\s+Sg\.)"
)
CONJUGATION_PAREN_RE = re.compile(
    r"\(((?:(?:er|sie|es|man|er/sie/es)\s+[^()]{3,90}|"
    r"(?:hat|ist|war)\s+[^()]{2,60}|"
    r"Prät\.[^()]*|Perf\.[^()]*))\)",
    re.IGNORECASE,
)
PAREN_CONJUGATION_START_RE = re.compile(
    r"^\((?:(?:er|sie|es|man|er/sie/es)\s+|"
    r"(?:hat|ist|war)\s+|"
    r"(?:Sg\.|Pl\.|meist\s+Pl\.|nur\s+Pl\.|nur\s+Sg\.|Prät\.|Perf\.|Präs\.|"
    r"Gen\.|Dat\.|Akk\.|A|D|G|auch:|hier:|ugs\.|ohne\b|mit\s+[ADG]))",
    re.IGNORECASE,
)
REFLEXIVE_OR_PRONOUN_START_RE = re.compile(
    r"^\((?:sich|jmd[mn]?\.?|etw\.?)\)\s+[a-zäöüßA-ZÄÖÜ]",
    re.IGNORECASE,
)
PREP_CASE_START_RE = re.compile(
    r"^(?:auf|über|mit|von|für|gegen|bei|aus|nach|zu|an|in|vor|unter|durch|um|als|wie)\b.*\+\s*[ADGN]\b|^\+\s*[ADGN]\b",
    re.IGNORECASE,
)
INCOMPLETE_TRAILING_WORDS = {
    "über", "auf", "mit", "von", "für", "gegen", "bei", "aus", "nach", "zu",
    "an", "in", "vor", "unter", "durch", "um", "als", "wie", "und", "oder",
    "sich", "jemanden", "jemandem", "jemandes", "jmdn.", "jmdm.", "etwas", "etw.",
    "der", "die", "das", "ein", "eine", "einen", "einem", "einer", "eines",
}
LOWERCASE_INFLECTION_STOP = re.compile(r"^[a-zäöüß]")
NEW_ENTRY_HEAD_START_RE = re.compile(
    r"^(?:der|die|das|ein|eine)\s+(?!\(Pl\.\)$)[A-ZÄÖÜ]",
)


@dataclass
class WordBox:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    conf: float = 100.0

    @property
    def y_mid(self) -> float:
        return (self.y0 + self.y1) * 0.5

    @property
    def height(self) -> float:
        return max(1.0, self.y1 - self.y0)


@dataclass
class VisualRow:
    top: float
    bottom: float
    y_mid: float
    tokens: List[WordBox] = field(default_factory=list)
    full_text: str = ""
    left_tokens: List[WordBox] = field(default_factory=list)
    right_tokens: List[WordBox] = field(default_factory=list)
    left_text: str = ""
    has_greek_right: bool = False
    has_any_right: bool = False
    section_state: Dict[str, str] = field(default_factory=dict)

    @property
    def left_x0(self) -> float:
        if not self.left_tokens:
            return 0.0
        return min(t.x0 for t in self.left_tokens)


def _normalize_glyphs(text: str) -> str:
    if not text:
        return ""
    out = str(text)
    for k, v in LIGATURE_MAP.items():
        out = out.replace(k, v)
    # Combining diaeresis after space or hyphen -> ¨-
    out = re.sub(r"\s*\u0308\s*-", " ¨-", out)
    out = re.sub(r"\s*¨\s+-", " ¨-", out)
    out = re.sub(r"\s+", " ", out).strip()
    return out


def _strip_greek(text: str) -> str:
    if not text:
        return ""
    cleaned = GREEK_CHAR_RE.sub("", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _normalize_exam_unit(kind_raw: str, num_raw: str) -> str:
    k_low = (kind_raw or "").strip().lower().replace("-", "").replace(" ", "")
    if "modell" in k_low or "model" in k_low:
        kind = "Modelltest"
    elif "prüfung" in k_low or "prufung" in k_low:
        kind = "Prüfungstest"
    elif "übung" in k_low or "ubung" in k_low:
        kind = "Übungstest"
    elif "kapitel" in k_low:
        kind = "Kapitel"
    elif "lektion" in k_low:
        kind = "Lektion"
    elif "modul" in k_low:
        kind = "Modul"
    elif "einheit" in k_low:
        kind = "Einheit"
    else:
        kind = "Test"
    num_clean = (num_raw or "").strip()
    if num_clean in ("I", "l"):
        num_clean = "1"
    return f"{kind} {num_clean}".strip()


def _normalize_skill(raw: str) -> str:
    low = (raw or "").strip().lower()
    if low.startswith("lesen"):
        return "Lesen"
    if low.startswith("hören") or low.startswith("horen"):
        return "Hören"
    if low.startswith("schreiben"):
        return "Schreiben"
    if low.startswith("sprechen"):
        return "Sprechen"
    if low.startswith("sprachbausteine"):
        return "Sprachbausteine"
    return raw.strip().capitalize() if raw else ""


def _normalize_teil(raw: str) -> str:
    clean = (raw or "").strip().upper()
    if not clean:
        return ""
    return f"Teil {clean}"


def _normalize_join_tokens(tokens: List[WordBox]) -> str:
    if not tokens:
        return ""
    ordered = sorted(tokens, key=lambda t: (t.x0, t.y0))
    raw_parts: List[str] = []
    for tok in ordered:
        txt = _normalize_glyphs(tok.text)
        if not txt:
            continue
        raw_parts.append(txt)
    joined = " ".join(raw_parts)
    # Fix punctuation spacing from PDF tokenization
    joined = re.sub(r"\s+,", ",", joined)
    joined = re.sub(r"\(\s+", "(", joined)
    joined = re.sub(r"\s+\)", ")", joined)
    joined = re.sub(r"\s*/\s*", "/", joined)
    # Preserve slash spaces around articles only if "der / die" vs separable "zu/treffen"
    # Note: for separable verbs (lowercase before and after '/'), ensure no spaces: zu/treffen
    joined = re.sub(r"(?<=[a-zäöüß])\s+/\s+(?=[a-zäöüß])", "/", joined)
    joined = re.sub(r",\s*¨\s*-", ", ¨-", joined)
    joined = re.sub(r"\s+-\s*(e|en|er|n|s|nen|se)\b", r" -\1", joined)
    joined = re.sub(r",\s+-", ", -", joined)
    joined = re.sub(r"\s*\+\s*([ADGN])\b", r" + \1", joined)
    joined = re.sub(r"\s+", " ", joined).strip()
    return joined


def _is_running_header_or_footer(text: str, y_ratio: float) -> bool:
    t = (text or "").strip()
    if not t:
        return True
    if RUNNING_HEADER_RE.match(t):
        return True
    if STANDALONE_NUMBER_RE.match(t) and (y_ratio < 0.12 or y_ratio > 0.88):
        return True
    # Standalone tiny page footer/header even slightly further inside
    if STANDALONE_NUMBER_RE.match(t) and len(t) <= 3:
        return True
    return False


def _match_section_header(
    candidate_text: str,
    next_row_text: str = "",
    has_right_greek: bool = False,
) -> Optional[Dict[str, Any]]:
    """
    Recognize structural headers: Modelltest N, Lesen - Teil 1, Hören Teil 2, Seite 6,
    including compound single-line headers like `Modelltest 1 • Lesen - Teil 1 • Seite 6`.
    Returns dict describing matched updates and how many rows were consumed (`consume_next`).
    """
    t = _normalize_glyphs(_strip_greek(candidate_text))
    if not t:
        return None

    result: Dict[str, Any] = {}
    matched_any = False

    # 1. Exam unit at start (Modelltest N, Test N, Kapitel N, Lektion N, etc.)
    exam_prefix_re = re.compile(
        r"^(Modell\s*-?\s*test|Model\s*-?\s*test|Prüfungs\s*-?\s*test|Übungs\s*-?\s*test|"
        r"Test|Kapitel|Lektion|Modul|Einheit)\s+([0-9Il]{1,3})\b(.*)$",
        re.IGNORECASE,
    )
    m_exam = exam_prefix_re.match(t)
    remainder = t
    if m_exam:
        result["exam_unit"] = _normalize_exam_unit(m_exam.group(1), m_exam.group(2))
        result["reset_skill"] = True
        matched_any = True
        remainder = re.sub(r"^[\s\-–—:|•·,./()]+", "", m_exam.group(3) or "").strip()

    # Check if remainder or full line starts with Seite header
    if not matched_any:
        m_seite_only = re.match(
            r"^(?:Seite|S\.)\s*(\d{1,4})(?:\s*[-–/,]\s*\d{1,4})?\s*$",
            t,
            re.IGNORECASE,
        )
        if m_seite_only:
            return {
                "book_page": f"Seite {m_seite_only.group(1)}",
                "consume_next": False,
            }

    # Check remainder for Skill + Teil (e.g. `Lesen - Teil 1` or after `Modelltest 1`)
    if remainder:
        m_st = re.match(
            rf"^({SKILL_LIST})\s*(?:[-–—:,/]|\s)+\s*Teil\s*([1-9][0-9]?|[A-D])\b(.*)$",
            remainder,
            re.IGNORECASE,
        )
        if m_st:
            result["skill"] = _normalize_skill(m_st.group(1))
            result["teil"] = _normalize_teil(m_st.group(2))
            result["reset_skill"] = False
            matched_any = True
            remainder = re.sub(r"^[\s\-–—:|•·,./()]+", "", m_st.group(3) or "").strip()
        elif not matched_any:
            # Stacked header: standalone capitalized Skill followed optionally by `Teil N` on next row
            m_skill = SKILL_ONLY_RE.match(remainder)
            if m_skill and not has_right_greek:
                nxt_clean = _normalize_glyphs(_strip_greek(next_row_text))
                m_t = TEIL_ONLY_RE.match(nxt_clean)
                if m_t:
                    return {
                        "skill": _normalize_skill(m_skill.group(1)),
                        "teil": _normalize_teil(m_t.group(1)),
                        "consume_next": True,
                    }
                if remainder[0].isupper():
                    return {
                        "skill": _normalize_skill(m_skill.group(1)),
                        "teil": "",
                        "reset_teil": True,
                        "consume_next": False,
                    }
            m_teil = TEIL_ONLY_RE.match(remainder)
            if m_teil and not has_right_greek and len(remainder) <= 22:
                result["teil"] = _normalize_teil(m_teil.group(1))
                matched_any = True
                remainder = ""

    # Finally check trailing Seite N in compound header (e.g. `Modelltest 1 • Lesen - Teil 1 • Seite 6`)
    if matched_any and remainder:
        m_rem_seite = re.search(r"(?:Seite|S\.)\s*(\d{1,4})\b", remainder, re.IGNORECASE)
        if m_rem_seite:
            result["book_page"] = f"Seite {m_rem_seite.group(1)}"

    if not matched_any:
        return None
    result.setdefault("consume_next", False)
    return result


def _group_tokens_into_rows(tokens: List[WordBox]) -> List[VisualRow]:
    if not tokens:
        return []
    # Sort primarily by y_mid, secondarily by x0
    ordered = sorted(tokens, key=lambda t: (t.y_mid, t.x0))
    heights = [t.height for t in ordered if 4.0 <= t.height <= 40.0]
    med_h = statistics.median(heights) if heights else 11.0
    tol = max(3.5, med_h * 0.48)

    rows: List[VisualRow] = []
    for tok in ordered:
        if not tok.text or not tok.text.strip():
            continue
        if not rows:
            rows.append(VisualRow(top=tok.y0, bottom=tok.y1, y_mid=tok.y_mid, tokens=[tok]))
            continue
        cur = rows[-1]
        if abs(tok.y_mid - cur.y_mid) <= tol:
            cur.tokens.append(tok)
            n = len(cur.tokens)
            cur.top = min(cur.top, tok.y0)
            cur.bottom = max(cur.bottom, tok.y1)
            cur.y_mid = (cur.y_mid * (n - 1) + tok.y_mid) / n
        else:
            rows.append(VisualRow(top=tok.y0, bottom=tok.y1, y_mid=tok.y_mid, tokens=[tok]))

    for row in rows:
        row.tokens.sort(key=lambda t: t.x0)
        row.full_text = _normalize_join_tokens(row.tokens)
    return rows


def _detect_page_split_x(
    tokens: List[WordBox],
    page_width: float,
    page_height: float,
    fallback_ratio: Optional[float] = None,
) -> Tuple[float, bool, Optional[float]]:
    """
    Detect X boundary separating left German column from right column (Greek/translations).
    Returns `(split_x, has_bilingual_columns, detected_ratio)`.
    """
    body_tokens = [
        t for t in tokens
        if 0.06 * page_height <= t.y_mid <= 0.94 * page_height and t.text.strip()
    ]
    if not body_tokens:
        ratio = fallback_ratio if fallback_ratio is not None else 0.50
        return page_width * ratio, False, None

    rows = _group_tokens_into_rows(body_tokens)
    gap_mids: List[float] = []
    greek_x0s: List[float] = []

    for row in rows:
        row_greek = [t for t in row.tokens if GREEK_CHAR_RE.search(t.text)]
        if row_greek:
            g_min_x0 = min(t.x0 for t in row_greek)
            # Only consider Greek starts that are clearly not isolated typo symbols at extreme left
            if g_min_x0 >= page_width * 0.30:
                greek_x0s.append(g_min_x0)
                row_left = [
                    t for t in row.tokens
                    if not GREEK_CHAR_RE.search(t.text) and t.x1 <= g_min_x0 + 4.0
                ]
                if row_left:
                    l_max_x1 = max(t.x1 for t in row_left)
                    if g_min_x0 > l_max_x1:
                        gap_mids.append((l_max_x1 + g_min_x0) * 0.5)

    if gap_mids:
        split_x = float(statistics.median(gap_mids))
        # Ensure split_x is slightly before earliest median Greek column start
        if greek_x0s:
            early_greek = sorted(greek_x0s)[max(0, int(len(greek_x0s) * 0.1))]
            split_x = min(split_x, max(page_width * 0.32, early_greek - 3.0))
        ratio = max(0.35, min(0.65, split_x / max(1.0, page_width)))
        return page_width * ratio, True, ratio

    if greek_x0s:
        early_greek = sorted(greek_x0s)[max(0, int(len(greek_x0s) * 0.1))]
        split_x = max(page_width * 0.35, early_greek - 6.0)
        ratio = max(0.35, min(0.65, split_x / max(1.0, page_width)))
        return page_width * ratio, True, ratio

    # General 2-column whitespace gutter detection (e.g. non-Greek bilingual glossary)
    gutter_gaps: List[float] = []
    for row in rows:
        ordered = row.tokens
        if len(ordered) < 2:
            continue
        best_gap = 0.0
        best_mid = None
        for idx in range(len(ordered) - 1):
            a = ordered[idx]
            b = ordered[idx + 1]
            gap = b.x0 - a.x1
            mid = (a.x1 + b.x0) * 0.5
            if (0.38 * page_width <= mid <= 0.62 * page_width) and gap > max(24.0, page_width * 0.045):
                if gap > best_gap:
                    best_gap = gap
                    best_mid = mid
        if best_mid is not None:
            gutter_gaps.append(best_mid)

    if len(gutter_gaps) >= 4:
        split_x = float(statistics.median(gutter_gaps))
        ratio = max(0.38, min(0.62, split_x / max(1.0, page_width)))
        return page_width * ratio, True, ratio

    ratio = fallback_ratio if fallback_ratio is not None else 0.50
    return page_width * ratio, False, None


def _strip_left_margin_markers(tokens: List[WordBox], body_margin_x0: float) -> str:
    """
    Remove small margin markers positioned noticeably to the left of the main
    German vocabulary column (e.g., `a`, `b`, `§`, `28`), as well as inline
    leading margin markers.
    """
    if not tokens:
        return ""
    filtered: List[WordBox] = []
    for tok in sorted(tokens, key=lambda t: t.x0):
        raw = tok.text.strip()
        if not raw:
            continue
        is_far_left = (tok.x0 + 3.0 < body_margin_x0) and (tok.x1 <= body_margin_x0 + 8.0)
        if is_far_left and MARGIN_SUBMARKER_ONLY_RE.match(raw):
            continue
        if is_far_left and STANDALONE_NUMBER_RE.match(raw) and len(raw) <= 2:
            continue
        filtered.append(tok)

    text = _strip_greek(_normalize_join_tokens(filtered))
    if not text:
        return ""

    text = LEADING_MARGIN_PREFIX_RE.sub("", text).strip()
    text = LEADING_LOWER_LETTER_MARGIN_RE.sub("", text).strip()
    if MARGIN_SUBMARKER_ONLY_RE.match(text):
        return ""
    if STANDALONE_NUMBER_RE.match(text):
        return ""
    return text


def _should_stitch_lines(
    cur_text: str,
    next_text: str,
    cur_row: Optional[VisualRow] = None,
    next_row: Optional[VisualRow] = None,
    body_margin_x0: float = 0.0,
    median_entry_gap: float = 12.0,
) -> Tuple[bool, str]:
    """
    Decide if `next_text` continues `cur_text`.
    Returns `(should_stitch, join_mode)` where join_mode is `'space'` or `'direct'`.
    """
    if not cur_text or not next_text:
        return False, "space"

    cur = cur_text.strip()
    nxt = next_text.strip()

    # Never stitch if next line is an explicit standalone article + capitalized noun headword
    # UNLESS current line has unclosed parens or ends mid-preposition/comma/article.
    open_parens = cur.count("(") - cur.count(")")
    if open_parens > 0:
        return True, "space"

    # Hyphenated word wrap at end of line (excluding plural markers like ", -e" or "Vor- und")
    if re.search(r"[A-Za-zÄÖÜäöüß]{2,}-$", cur) and not re.search(r",\s*¨?-$", cur):
        if re.match(r"^(?:und|oder|bzw\.|sowie)\b", nxt, re.IGNORECASE):
            return True, "space"
        if re.match(r"^[a-zäöüß]{2,}", nxt):
            return True, "direct"

    # Ends with comma, slash, plus, colon
    if cur.endswith((",", "/", "+", ":")):
        return True, "space"

    # Explicit plural / grammatical continuation on next line
    if PLURAL_CONT_START_RE.match(nxt):
        # Exception: `(sich) verb ...` starts a brand-new entry when cur looks complete!
        if nxt.startswith("("):
            if REFLEXIVE_OR_PRONOUN_START_RE.match(nxt):
                # New entry like `(sich) erinnern (an + A)` UNLESS cur ends incomplete
                last_word = re.sub(r"[,.;:]+$", "", cur.split()[-1]).lower() if cur.split() else ""
                if last_word not in INCOMPLETE_TRAILING_WORDS:
                    return False, "space"
            if PAREN_CONJUGATION_START_RE.match(nxt) or (nxt.endswith(")") and "(" not in nxt[1:]):
                return True, "space"
            return False, "space"
        return True, "space"

    # Preposition + case continuation (`sich verlassen` + `auf + A`)
    if PREP_CASE_START_RE.match(nxt):
        return True, "space"

    # Trailing incomplete preposition / pronoun / article / conjunction
    cur_tokens = cur.split()
    last_tok = re.sub(r"[,.;:]+$", "", cur_tokens[-1]).lower() if cur_tokens else ""
    if last_tok in INCOMPLETE_TRAILING_WORDS:
        if not NEW_ENTRY_HEAD_START_RE.match(nxt):
            return True, "space"

    # Geometry signals when both VisualRows exist:
    if cur_row is not None and next_row is not None:
        # 1. Right column Greek translation started on cur_row and right column is EMPTY on next_row
        #    while next_row is indented or does NOT begin a brand new noun/reflexive entry
        if cur_row.has_greek_right and not next_row.has_greek_right:
            if not NEW_ENTRY_HEAD_START_RE.match(nxt) and not REFLEXIVE_OR_PRONOUN_START_RE.match(nxt):
                return True, "space"

        # 2. Clearly indented continuation line (left margin shifted right >= 8pt)
        if body_margin_x0 > 0 and (next_row.left_x0 - body_margin_x0) >= 8.0:
            if not NEW_ENTRY_HEAD_START_RE.match(nxt):
                return True, "space"

        # 3. Tight vertical wrap spacing + lowercase continuation word
        dy = next_row.top - cur_row.bottom
        if (
            0.0 <= dy <= max(2.5, median_entry_gap * 0.55)
            and LOWERCASE_INFLECTION_STOP.match(nxt)
            and not cur.endswith((")", "+ A", "+ D", "+ G", "+ N"))
            and not re.search(r",\s*(?:¨?-)?[A-Za-zÄÖÜäöüß]*$", cur)
            and not re.match(r"^(?:sich|jmd[mn]?\.|etw\.)\b", nxt)
        ):
            # Avoid accidentally gluing two single-word infinitives (`arbeiten` + `arbeitslos`)
            # when current row already has a Greek translation AND next row ALSO has Greek.
            if not (cur_row.has_greek_right and next_row.has_greek_right):
                return True, "space"

    return False, "space"


def parse_glossar_entry_fields(raw_entry: str) -> Optional[Dict[str, Any]]:
    """
    Parse a stitched German Glossar line into clean Vocab Tutor fields while
    preserving all printed grammatical metadata.
    """
    text = _normalize_glyphs(_strip_greek(raw_entry))
    text = re.sub(r"\s+", " ", text).strip()
    if not text or len(text) < 2:
        return None
    if not LATIN_LETTER_RE.search(text):
        return None
    if MARGIN_SUBMARKER_ONLY_RE.match(text) or STANDALONE_NUMBER_RE.match(text):
        return None

    notes: List[str] = []
    perfekt = ""
    praeteritum = ""

    # 1. Extract explicit verb conjugation parenthesis e.g. `(er trifft zu, traf zu, hat zugetroffen)`
    #    or `(hat eingebüßt)` so headword stays clean AND forms remain preserved!
    head = text
    conj_matches = list(CONJUGATION_PAREN_RE.finditer(head))
    if conj_matches:
        extracted_spans: List[str] = []
        for m in reversed(conj_matches):
            inner = (m.group(1) or "").strip()
            if not inner:
                continue
            # Double-check it looks like conjugation forms rather than `(sich)`
            looks_like_conj = bool(
                re.search(r"\b(?:hat|ist|war)\s+[a-zäöüß]+", inner, re.IGNORECASE)
                or "," in inner
                or re.search(r"^(?:Prät\.|Perf\.|er|sie|es|er/sie/es)\b", inner, re.IGNORECASE)
            )
            if not looks_like_conj:
                continue
            extracted_spans.insert(0, inner)
            head = (head[: m.start()] + " " + head[m.end() :]).strip()
            parts = [p.strip() for p in inner.split(",") if p.strip()]
            for p in reversed(parts):
                if re.search(r"\b(?:hat|ist)\s+\S+", p, re.IGNORECASE) and not perfekt:
                    perfekt = re.sub(r"^Perf\.\s*:?\s*", "", p, flags=re.IGNORECASE).strip()
                elif not praeteritum and not re.match(r"^(?:er|sie|es|man|er/sie/es)\s+", p, re.IGNORECASE):
                    praeteritum = re.sub(r"^Prät\.\s*:?\s*", "", p, flags=re.IGNORECASE).strip()
                elif not praeteritum and len(parts) >= 2 and parts.index(p) == 1:
                    praeteritum = p
        if extracted_spans:
            notes.append(f"تصريف: {' | '.join(extracted_spans)}")

    head = re.sub(r"\s+", " ", head).strip(" ;")
    if not head or not LATIN_LETTER_RE.search(head):
        head = text

    # 2. Detect separable verb `/` marker (`zu/treffen`, `ein/büßen`, `vor/bereiten`)
    #    Exclude article/conjunction slashes like `der/die`, `und/oder`, `man/frau`.
    non_separable_slash_parts = {
        "der", "die", "das", "ein", "eine", "einer", "eines", "einem", "einen",
        "dem", "den", "des", "und", "oder", "bzw", "man", "frau", "jmd", "etw",
    }
    sep_candidates = re.findall(r"\b([a-zäöüß]{2,8})/([a-zäöüß]{3,})\b", head)
    is_separable = any(
        left not in non_separable_slash_parts and right not in non_separable_slash_parts
        for left, right in sep_candidates
    )
    if is_separable:
        notes.append("فعل منفصل (trennbar)")

    # 3. Detect noun article + plural marker (`der Anspruch, ¨-e` or `der/die Bekannte, -n`)
    m_noun = re.match(r"^((?:der|die|das)(?:/(?:der|die|das))?)\s+([^,]+?)(?:,\s*(.+))?$", head)
    if m_noun:
        art = m_noun.group(1)
        plural_raw = (m_noun.group(3) or "").strip()
        if plural_raw:
            notes.append(f"الجمع: {art} … ({plural_raw})")

    # 4. Preposition / case classification (`+ A`, `+ D`, `+ G`, `über + A`, etc.)
    grammatical_case = classify_case(head) or "none"
    case_matches = re.findall(r"\+\s*([ADGN])\b", head, flags=re.IGNORECASE)
    if case_matches:
        upper_cases = {c.upper() for c in case_matches}
        if grammatical_case == "none":
            if "A" in upper_cases and "D" in upper_cases:
                grammatical_case = "both"
            elif "A" in upper_cases:
                grammatical_case = "akk"
            elif "D" in upper_cases:
                grammatical_case = "dat"

    if case_matches:
        case_labels = {"A": "Akkusativ", "D": "Dativ", "G": "Genitiv", "N": "Nominativ"}
        joined_cases = ", ".join(f"+ {c.upper()} ({case_labels.get(c.upper(), c)})" for c in case_matches)
        notes.append(f"الحالة: {joined_cases}")

    is_verb = bool(
        is_separable
        or bool(perfekt or praeteritum)
        or re.search(r"^\(sich\)\s+|\+\s*[ADGN]\b", head, re.IGNORECASE)
        or (
            not m_noun
            and bool(re.match(r"^(?:[a-zäöüß]+(?:/[a-zäöüß]+)?)(?:\s|$)", head))
            and re.search(r"(?:en|ern|eln)$", head.split()[0].lstrip("(").rstrip(",)"))
        )
    )

    spoken_word = clean_for_tts(head)
    if not spoken_word or not LATIN_LETTER_RE.search(spoken_word):
        spoken_word = clean_for_tts(text)
    youglish_query = clean_for_youglish(spoken_word or head)

    return {
        "word": head,
        "spoken_word": spoken_word or head,
        "youglish_query": youglish_query or spoken_word or head,
        "arabic": "",
        "synonym": "",
        "synonym_list": [],
        "is_verb": is_verb,
        "perfekt": perfekt,
        "praeteritum": praeteritum,
        "grammatical_case": grammatical_case,
        "grammar_note": " • ".join(dict.fromkeys(notes)),
        "is_separable": is_separable,
        "examples": [],
    }


def _find_vertical_gutter_split(
    gray_img: Any,
    expected_ratio: float = 0.50,
) -> float:
    """
    Locate vertical whitespace gutter near the center of a grayscale scan image
    (cropped vertically to body area [0.14*H .. 0.88*H]) so Greek right column ink
    never leaks into the left German crop.
    """
    try:
        h, w = gray_img.shape[:2]
    except Exception:
        return expected_ratio
    if w < 100 or h < 100:
        return expected_ratio

    y0 = int(h * 0.14)
    y1 = int(h * 0.88)
    x_start = int(w * 0.36)
    x_end = int(w * 0.64)
    band = gray_img[y0:y1, x_start:x_end]
    if band.size == 0:
        return expected_ratio

    # Fraction of dark pixels (< 195) in each column
    dark_frac = (band < 195).mean(axis=0)
    is_clear = dark_frac < 0.015

    # Find widest contiguous run of clear columns
    best_len = 0
    best_center = None
    run_start: Optional[int] = None
    expected_local = int(w * expected_ratio) - x_start

    best_score = -1.0
    for idx, clear in enumerate(is_clear):
        if clear and run_start is None:
            run_start = idx
        elif (not clear or idx == len(is_clear) - 1) and run_start is not None:
            end_idx = idx if not clear else idx + 1
            run_len = end_idx - run_start
            if run_len >= 6:
                center = (run_start + end_idx) * 0.5
                dist_penalty = abs(center - expected_local) / max(1.0, (x_end - x_start))
                score = run_len - dist_penalty * 25.0
                if score > best_score:
                    best_score = score
                    best_len = run_len
                    best_center = center
            run_start = None

    if best_center is not None and best_len >= 6:
        ratio = (x_start + best_center) / float(w)
        return max(0.38, min(0.62, ratio))
    return max(0.38, min(0.62, expected_ratio))


def _find_horizontal_header_split(
    gray_img: Any,
    default_ratio: float = 0.14,
) -> int:
    """
    Find a clean horizontal whitespace row near `default_ratio * H` so the top
    header crop never slices across a line of text.
    """
    try:
        h, w = gray_img.shape[:2]
    except Exception:
        return 0
    default_y = int(h * default_ratio)
    if h < 120 or w < 100:
        return default_y

    y_lo = max(16, int(h * 0.11))
    y_hi = min(h - 16, int(h * 0.18))
    if y_hi <= y_lo:
        return default_y

    band = gray_img[y_lo:y_hi, int(w * 0.04):int(w * 0.96)]
    if band.size == 0:
        return default_y

    row_dark = (band < 195).mean(axis=1)
    is_clear = row_dark < 0.006
    best_center = None
    best_score = -1.0
    run_start: Optional[int] = None
    expected_local = default_y - y_lo

    for idx, clear in enumerate(is_clear):
        if clear and run_start is None:
            run_start = idx
        elif (not clear or idx == len(is_clear) - 1) and run_start is not None:
            end_idx = idx if not clear else idx + 1
            run_len = end_idx - run_start
            if run_len >= 4:
                center = (run_start + end_idx) * 0.5
                dist_penalty = abs(center - expected_local) * 0.25
                score = run_len - dist_penalty
                if score > best_score:
                    best_score = score
                    best_center = center
            run_start = None

    if best_center is not None:
        return y_lo + int(round(best_center))
    return default_y


def _default_ocr_scanned_page(
    page: fitz.Page,
    expected_split_ratio: float = 0.50,
    dpi: int = 220,
) -> Tuple[List[WordBox], List[WordBox], float, float]:
    """
    Render a scanned image page via PyMuPDF and run local Tesseract (`deu`) OCR on:
    1. Top full-width header strip (0 .. header_y1) for Modelltest / Seite / Skill headers
    2. Cropped left German column (0 .. gutter_split_x) for vocabulary & mid-page headers
    Returns `(header_tokens, left_body_tokens, page_w_px, page_h_px)`.
    """
    readiness = get_ocr_readiness()
    if not readiness.get("tesseract_ready"):
        return [], [], 1.0, 1.0

    import numpy as np
    import pytesseract
    from PIL import Image

    cfg = configure_tesseract_runtime(
        readiness["tesseract_cmd"],
        readiness.get("tessdata_dir", ""),
    )

    rect = page.rect
    max_pts = max(1.0, float(rect.width or 595.0), float(rect.height or 842.0))
    effective_dpi = float(dpi)
    if (max_pts * effective_dpi / 72.0) > MAX_OCR_IMAGE_EDGE_PX:
        effective_dpi = max(120.0, (MAX_OCR_IMAGE_EDGE_PX * 72.0) / max_pts)

    pix = page.get_pixmap(dpi=int(round(effective_dpi)), colorspace=fitz.csGRAY, alpha=False)
    try:
        img_w, img_h = int(pix.width), int(pix.height)
        stride = int(getattr(pix, "stride", img_w) or img_w)
        gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(img_h, stride)[:, :img_w].copy()
    finally:
        pix = None

    split_ratio = _find_vertical_gutter_split(gray, expected_ratio=expected_split_ratio)
    split_px = int(img_w * split_ratio)

    def _run_crop_ocr(crop_gray: Any, x_offset: int, y_offset: int) -> List[WordBox]:
        if crop_gray.size == 0 or crop_gray.shape[0] < 16 or crop_gray.shape[1] < 16:
            return []
        crop_pil = Image.fromarray(np.ascontiguousarray(crop_gray, dtype=np.uint8)).convert("L")
        pre = None
        try:
            pre = _preprocess_scan_image(crop_pil)
            data = pytesseract.image_to_data(
                pre,
                lang="deu",
                config=cfg,
                output_type=pytesseract.Output.DICT,
                timeout=60,
            )
        finally:
            try:
                crop_pil.close()
            except Exception:
                pass
            if pre is not None:
                try:
                    pre.close()
                except Exception:
                    pass
        out: List[WordBox] = []
        n = len(data.get("text", []))
        for i in range(n):
            raw_t = (data["text"][i] or "").strip()
            if not raw_t:
                continue
            try:
                conf = float(data["conf"][i])
            except Exception:
                conf = 0.0
            if conf < 20.0:
                continue
            # Keep single-letter margin markers only briefly so column filter handles them cleanly,
            # discard pure punctuation noise
            if re.fullmatch(r"[|~`_=•·°]+", raw_t):
                continue
            bx = float(data["left"][i]) + x_offset
            by = float(data["top"][i]) + y_offset
            bw = max(1.0, float(data["width"][i]))
            bh = max(1.0, float(data["height"][i]))
            out.append(WordBox(x0=bx, y0=by, x1=bx + bw, y1=by + bh, text=raw_t, conf=conf))
        return out

    # Top header band (full width) captures top Modelltest / Seite / Skill lines even if centered
    header_y1 = _find_horizontal_header_split(gray, default_ratio=0.14)
    header_tokens = _run_crop_ocr(gray[:header_y1, :], 0, 0)

    # Strict left German column (0 .. split_px) below top strip
    left_tokens = _run_crop_ocr(gray[header_y1:, :split_px], 0, header_y1)
    return header_tokens, left_tokens, float(img_w), float(img_h)


def _is_page_image_only_or_low_text(page: fitz.Page, native_tokens: List[WordBox], page_h: float) -> bool:
    """
    Detect scanned image pages (such as pages 103-110 of Projekt B2 neu Glossar)
    that lack selectable German vocabulary text.
    """
    body_chars = sum(
        len(t.text.strip())
        for t in native_tokens
        if 0.08 * page_h <= t.y_mid <= 0.92 * page_h
        and not GREEK_CHAR_RE.search(t.text)
    )
    if body_chars < 20 and len(native_tokens) < 8:
        return True
    # Even if running header `Projekt B2 neu - Glossar 104` exists natively in top/bottom,
    # body chars will still be < 15 on scanned pages with an embedded image.
    has_images = len(page.get_images(full=False)) > 0
    if has_images and body_chars < 35 and len([t for t in native_tokens if 0.10 * page_h <= t.y_mid <= 0.90 * page_h]) < 6:
        return True
    return False


def _detect_doc_is_glossar(
    filename: str,
    title: str,
    page_texts: List[str],
    greek_token_count: int,
    header_hits: int,
) -> bool:
    combined_sample = "\n".join(page_texts[:20])
    fn_low = (filename or "").lower()
    title_low = (title or "").lower()
    if "glossar" in fn_low or "glossar" in title_low:
        return True
    if greek_token_count >= 8 and (header_hits >= 1 or "glossar" in combined_sample.lower()):
        return True
    if greek_token_count >= 25:
        return True
    if header_hits >= 3 and re.search(r"\b(?:Modelltest|Lesen|Hören|Horen|Schreiben|Sprechen|Teil\s+\d+)\b", combined_sample, re.IGNORECASE):
        return True
    return False


def extract_glossar_from_pdf_bytes(
    pdf_bytes: bytes,
    filename: str = "",
    title: str = "",
    *,
    force_glossar: Optional[bool] = None,
    ocr_page_fn: Optional[Callable[[Any, float], Tuple[List[WordBox], List[WordBox], float, float]]] = None,
    progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """
    Inspect and extract structured German exam Glossar entries from PDF bytes.

    Returns:
        {
          "is_glossar": bool,
          "total_pages": int,
          "ocr_pages_count": int,
          "scanned_page_numbers": [int, ...],
          "entries": [dict, ...],
          "sections_summary": {
             "exam_units": [...],
             "skills": [...],
             "skills_parts": {skill: [teil, ...]},
          }
        }
    """
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        total_pages = len(doc)
        if total_pages == 0:
            return {
                "is_glossar": False,
                "total_pages": 0,
                "ocr_pages_count": 0,
                "scanned_page_numbers": [],
                "entries": [],
                "sections_summary": {},
            }

        # Quick first pass: sample native words across pages to determine if bilingual/structured glossar
        native_page_words: List[List[WordBox]] = []
        page_dims: List[Tuple[float, float]] = []
        page_texts: List[str] = []
        greek_total = 0
        header_hits_sample = 0

        for idx in range(total_pages):
            page = doc[idx]
            rect = page.rect
            pw, ph = float(rect.width or 595.0), float(rect.height or 842.0)
            page_dims.append((pw, ph))
            raw_words = page.get_text("words") or []
            tokens = [
                WordBox(x0=float(w[0]), y0=float(w[1]), x1=float(w[2]), y1=float(w[3]), text=str(w[4]))
                for w in raw_words
                if len(w) >= 5 and str(w[4]).strip()
            ]
            native_page_words.append(tokens)
            if idx < 25:
                txt = page.get_text("text") or ""
                page_texts.append(txt)
                greek_total += sum(1 for t in tokens if GREEK_CHAR_RE.search(t.text))
                if re.search(r"\b(?:Modell\s*-?\s*test|Projekt\s+B2|Werkstatt\s+B2|Lesen\s*[-–]?\s*Teil|Hören\s*[-–]?\s*Teil)\b", txt, re.IGNORECASE):
                    header_hits_sample += 1

        if force_glossar is False:
            is_glossar = False
        elif force_glossar is True:
            is_glossar = True
        else:
            is_glossar = _detect_doc_is_glossar(filename, title, page_texts, greek_total, header_hits_sample)

        if not is_glossar:
            return {
                "is_glossar": False,
                "total_pages": total_pages,
                "ocr_pages_count": 0,
                "scanned_page_numbers": [],
                "entries": [],
                "sections_summary": {},
            }

        ocr_fn = ocr_page_fn or _default_ocr_scanned_page

        # First determine median split_x_ratio from bilingual native pages
        known_ratios: List[float] = []
        for idx in range(total_pages):
            tokens = native_page_words[idx]
            pw, ph = page_dims[idx]
            if tokens:
                _, has_bi, det_ratio = _detect_page_split_x(tokens, pw, ph)
                if has_bi and det_ratio is not None:
                    known_ratios.append(det_ratio)
        median_split_ratio = float(statistics.median(known_ratios)) if known_ratios else 0.50

        state: Dict[str, str] = {
            "exam_unit": "",
            "skill": "",
            "teil": "",
            "book_page": "",
        }

        all_entries: List[Dict[str, Any]] = []
        seen_global_keys = set()
        scanned_page_numbers: List[int] = []

        for page_idx in range(total_pages):
            page = doc[page_idx]
            pw, ph = page_dims[page_idx]
            pdf_page_num = page_idx + 1
            tokens = native_page_words[page_idx]

            is_scanned = _is_page_image_only_or_low_text(page, tokens, ph)
            header_tokens_extra: List[WordBox] = []

            if is_scanned:
                scanned_page_numbers.append(pdf_page_num)
                if progress_cb is not None:
                    try:
                        progress_cb({
                            "phase": "ocr",
                            "current_page": pdf_page_num,
                            "total_pages": total_pages,
                            "ocr_pages": len(scanned_page_numbers),
                            "extracted_words": len(all_entries),
                        })
                    except Exception:
                        pass
                h_toks, left_toks, img_w, img_h = ocr_fn(page, median_split_ratio)
                # Operate in OCR pixel coordinates when scanned
                header_tokens_extra = h_toks
                tokens = left_toks
                pw = img_w if img_w > 1 else pw
                ph = img_h if img_h > 1 else ph
                # In OCR mode, all left_toks are already cropped left of split_x
                split_x = pw + 1.0
                has_bilingual = False
            else:
                split_x, has_bilingual, det_ratio = _detect_page_split_x(
                    tokens, pw, ph, fallback_ratio=median_split_ratio
                )
                if progress_cb is not None:
                    try:
                        progress_cb({
                            "phase": "extract",
                            "current_page": pdf_page_num,
                            "total_pages": total_pages,
                            "ocr_pages": len(scanned_page_numbers),
                            "extracted_words": len(all_entries),
                        })
                    except Exception:
                        pass

            # Build visual rows
            if is_scanned:
                header_rows = _group_tokens_into_rows(header_tokens_extra)
                body_rows = _group_tokens_into_rows(tokens)
                rows = header_rows + body_rows
                # On scanned pages body left_tokens are already strictly cropped left of gutter.
                # For full-width header rows, keep full row.tokens for centered section detection
                # while restricting left_tokens to left of the column split so right-column text
                # cannot leak if a vocab entry appears near the top band.
                header_split_x = pw * max(0.38, min(0.62, median_split_ratio))
                for r in body_rows:
                    r.left_tokens = list(r.tokens)
                    r.right_tokens = []
                for r in header_rows:
                    r.left_tokens = [t for t in r.tokens if t.x0 < header_split_x]
                    r.right_tokens = [t for t in r.tokens if t.x0 >= header_split_x]
                    r.has_greek_right = any(GREEK_CHAR_RE.search(t.text) for t in r.right_tokens)
                    r.has_any_right = bool(r.right_tokens)
            else:
                rows = _group_tokens_into_rows(tokens)
                for r in rows:
                    r.left_tokens = [t for t in r.tokens if t.x0 < split_x]
                    r.right_tokens = [t for t in r.tokens if t.x0 >= split_x]
                    r.has_greek_right = any(GREEK_CHAR_RE.search(t.text) for t in r.right_tokens)
                    r.has_any_right = bool(r.right_tokens)

            # Estimate body left margin X0 from rows that are not headers/footers,
            # skipping narrow far-left margin sub-markers (`a`, `b`, `§`, `28`) when followed by body text.
            left_x0_samples: List[float] = []
            for r in rows:
                if (
                    r.left_tokens
                    and 0.08 * ph <= r.y_mid <= 0.92 * ph
                    and not _is_running_header_or_footer(r.full_text, r.y_mid / max(1.0, ph))
                ):
                    first_tok = r.left_tokens[0]
                    first_txt = first_tok.text.strip()
                    if (
                        len(r.left_tokens) >= 2
                        and (
                            MARGIN_SUBMARKER_ONLY_RE.match(first_txt)
                            or (STANDALONE_NUMBER_RE.match(first_txt) and len(first_txt) <= 2)
                        )
                        and (r.left_tokens[1].x0 - first_tok.x0) >= 6.0
                    ):
                        left_x0_samples.append(r.left_tokens[1].x0)
                    else:
                        left_x0_samples.append(first_tok.x0)
            body_margin_x0 = float(statistics.quantiles(left_x0_samples, n=10)[1]) if len(left_x0_samples) >= 5 else (
                min(left_x0_samples) if left_x0_samples else 0.0
            )

            # Collect vertical gaps between left-column rows for wrapping vs entry boundary heuristic
            body_left_rows: List[VisualRow] = []
            dy_samples: List[float] = []

            skip_next = False
            for r_idx, row in enumerate(rows):
                if skip_next:
                    skip_next = False
                    continue

                y_ratio = row.y_mid / max(1.0, ph)
                next_row_text = rows[r_idx + 1].full_text if r_idx + 1 < len(rows) else ""

                if _is_running_header_or_footer(row.full_text, y_ratio):
                    continue

                # Check centered / full-row structural header FIRST when no Greek translation shares this line
                full_cand = _normalize_glyphs(_strip_greek(row.full_text))
                if not row.has_greek_right and full_cand:
                    hdr = _match_section_header(full_cand, next_row_text, has_right_greek=False)
                    if hdr:
                        if "exam_unit" in hdr:
                            state["exam_unit"] = hdr["exam_unit"]
                        if hdr.get("reset_skill"):
                            state["skill"] = ""
                            state["teil"] = ""
                        if "skill" in hdr:
                            state["skill"] = hdr["skill"]
                        if hdr.get("reset_teil"):
                            state["teil"] = ""
                        if "teil" in hdr and hdr["teil"]:
                            state["teil"] = hdr["teil"]
                        if "book_page" in hdr:
                            state["book_page"] = hdr["book_page"]
                        if hdr.get("consume_next"):
                            skip_next = True
                        continue

                # Clean left-column tokens for this row
                clean_left = _strip_left_margin_markers(row.left_tokens, body_margin_x0)
                if not clean_left:
                    continue

                # Also check left-column explicit structural header (e.g. "Seite 6" printed in left col
                # on same line or standalone before entries)
                if _is_running_header_or_footer(clean_left, y_ratio):
                    continue
                left_next = ""
                if r_idx + 1 < len(rows):
                    left_next = _strip_greek(_normalize_join_tokens(rows[r_idx + 1].left_tokens or rows[r_idx + 1].tokens))
                hdr_left = _match_section_header(clean_left, left_next, has_right_greek=row.has_greek_right)
                if hdr_left:
                    if "exam_unit" in hdr_left:
                        state["exam_unit"] = hdr_left["exam_unit"]
                    if hdr_left.get("reset_skill"):
                        state["skill"] = ""
                        state["teil"] = ""
                    if "skill" in hdr_left:
                        state["skill"] = hdr_left["skill"]
                    if hdr_left.get("reset_teil"):
                        state["teil"] = ""
                    if "teil" in hdr_left and hdr_left["teil"]:
                        state["teil"] = hdr_left["teil"]
                    if "book_page" in hdr_left:
                        state["book_page"] = hdr_left["book_page"]
                    if hdr_left.get("consume_next"):
                        skip_next = True
                    continue

                row.left_text = clean_left
                row.section_state = dict(state)
                if body_left_rows:
                    gap = row.top - body_left_rows[-1].bottom
                    if 0.0 <= gap <= ph * 0.12:
                        dy_samples.append(gap)
                body_left_rows.append(row)

            median_gap = float(statistics.median(dy_samples)) if dy_samples else 10.0

            # Stitch multi-line entries cleanly within this page, keeping starting row's section snapshot
            stitched_entries: List[Tuple[str, Dict[str, str]]] = []
            prev_row: Optional[VisualRow] = None
            for row in body_left_rows:
                txt = row.left_text
                if not txt:
                    continue
                if stitched_entries:
                    prev_text, prev_sec = stitched_entries[-1]
                    do_stitch, join_mode = _should_stitch_lines(
                        prev_text,
                        txt,
                        cur_row=prev_row,
                        next_row=row,
                        body_margin_x0=body_margin_x0,
                        median_entry_gap=median_gap,
                    )
                    if do_stitch:
                        if join_mode == "direct" and prev_text.endswith("-"):
                            new_text = prev_text[:-1] + txt
                        elif txt.startswith(","):
                            new_text = prev_text + txt
                        else:
                            new_text = f"{prev_text} {txt}"
                        stitched_entries[-1] = (new_text, prev_sec)
                        prev_row = row
                        continue
                stitched_entries.append((txt, dict(row.section_state)))
                prev_row = row

            # Convert stitched German entries to structured records with exact row hierarchy metadata
            for raw_entry, row_sec in stitched_entries:
                parsed = parse_glossar_entry_fields(raw_entry)
                if not parsed:
                    continue
                eu = row_sec.get("exam_unit", "")
                sk = row_sec.get("skill", "")
                tl = row_sec.get("teil", "")
                bp = row_sec.get("book_page", "")
                # Deduplicate identical word within the exact same exam_unit + skill + teil
                dedup_key = (
                    parsed["word"].lower(),
                    eu.lower(),
                    sk.lower(),
                    tl.lower(),
                )
                if dedup_key in seen_global_keys:
                    continue
                seen_global_keys.add(dedup_key)

                parsed["page_number"] = pdf_page_num
                parsed["exam_unit"] = eu
                parsed["skill"] = sk
                parsed["teil"] = tl
                parsed["book_page"] = bp
                all_entries.append(parsed)

            if progress_cb is not None and is_scanned:
                try:
                    progress_cb({
                        "phase": "ocr",
                        "current_page": pdf_page_num,
                        "total_pages": total_pages,
                        "ocr_pages": len(scanned_page_numbers),
                        "extracted_words": len(all_entries),
                    })
                except Exception:
                    pass

        sections_summary = summarize_glossar_sections(all_entries)
        return {
            "is_glossar": True,
            "total_pages": total_pages,
            "ocr_pages_count": len(scanned_page_numbers),
            "scanned_page_numbers": scanned_page_numbers,
            "entries": all_entries,
            "sections_summary": sections_summary,
        }
    finally:
        try:
            doc.close()
        except Exception:
            pass


def _natural_sort_key(label: str) -> Tuple[int, str]:
    m = re.search(r"(\d+)", label or "")
    if m:
        return (int(m.group(1)), label or "")
    return (999999, label or "")


def summarize_glossar_sections(entries: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Build ordered navigation metadata for UI filter controls."""
    exam_units_set = set()
    skills_order = ["Lesen", "Hören", "Schreiben", "Sprechen", "Sprachbausteine"]
    skills_set = set()
    skills_parts: Dict[str, set] = {}
    exam_skill_parts: Dict[str, Dict[str, set]] = {}

    for e in entries:
        eu = (e.get("exam_unit") or "").strip()
        sk = (e.get("skill") or "").strip()
        tl = (e.get("teil") or "").strip()
        if eu:
            exam_units_set.add(eu)
        if sk:
            skills_set.add(sk)
            skills_parts.setdefault(sk, set())
            if tl:
                skills_parts[sk].add(tl)
        if eu or sk or tl:
            eu_key = eu or "__all__"
            sk_key = sk or "__all__"
            exam_skill_parts.setdefault(eu_key, {}).setdefault(sk_key, set())
            if tl:
                exam_skill_parts[eu_key][sk_key].add(tl)

    exam_units = sorted(exam_units_set, key=_natural_sort_key)
    ordered_skills = [s for s in skills_order if s in skills_set]
    for s in sorted(skills_set):
        if s not in ordered_skills:
            ordered_skills.append(s)

    skills_parts_out = {
        sk: sorted(parts, key=_natural_sort_key)
        for sk, parts in skills_parts.items()
    }
    exam_skill_parts_out = {
        eu: {
            sk: sorted(parts, key=_natural_sort_key)
            for sk, parts in sk_map.items()
        }
        for eu, sk_map in exam_skill_parts.items()
    }

    return {
        "exam_units": exam_units,
        "skills": ordered_skills,
        "skills_parts": skills_parts_out,
        "exam_skill_parts": exam_skill_parts_out,
    }
