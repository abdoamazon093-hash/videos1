"""Persistent Rules & Personal Notes Hub Service ('دفتر القواعد وملاحظاتي') — Zero LLM calls."""

from __future__ import annotations

import html
import json
import re
from datetime import datetime, timezone
from html.parser import HTMLParser
from typing import Any, Dict, List, Optional

from app.db import _ensure_reader_tables, get_db
from app.services.reader_service import validate_drawing_payload

ALLOWED_NOTEBOOK_TARGET_TYPES = frozenset({"rule", "note"})
MAX_RULE_HTML_CHARS = 32000
MAX_EVIDENCE_HTML_CHARS = 24000
MAX_NOTE_HTML_CHARS = 120000
MAX_TITLE_CHARS = 240
MAX_META_CHARS = 140
MAX_TAG_CHARS = 36

_DROP_WITH_BODY_TAGS = frozenset(
    {
        "script",
        "style",
        "iframe",
        "object",
        "embed",
        "svg",
        "math",
        "form",
        "input",
        "button",
        "textarea",
        "select",
        "option",
        "meta",
        "link",
        "base",
        "noscript",
        "template",
        "applet",
        "frame",
        "frameset",
    }
)

_VOID_TAGS = frozenset({"br", "hr", "img", "col"})

_RICH_ALLOWED_TAGS = frozenset(
    {
        "p",
        "div",
        "span",
        "br",
        "hr",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "strong",
        "b",
        "em",
        "i",
        "u",
        "s",
        "strike",
        "del",
        "ins",
        "sub",
        "sup",
        "mark",
        "small",
        "big",
        "font",
        "ul",
        "ol",
        "li",
        "dl",
        "dt",
        "dd",
        "table",
        "caption",
        "colgroup",
        "col",
        "thead",
        "tbody",
        "tfoot",
        "tr",
        "th",
        "td",
        "blockquote",
        "pre",
        "code",
        "kbd",
        "a",
        "img",
        "section",
        "article",
        "header",
        "footer",
    }
)

_ALLOWED_STYLE_PROPS = frozenset(
    {
        "color",
        "background",
        "background-color",
        "font-weight",
        "font-style",
        "font-size",
        "font-family",
        "font-variant",
        "text-decoration",
        "text-decoration-line",
        "text-decoration-color",
        "text-decoration-style",
        "text-transform",
        "text-align",
        "direction",
        "unicode-bidi",
        "line-height",
        "letter-spacing",
        "white-space",
        "word-break",
        "margin",
        "margin-top",
        "margin-bottom",
        "margin-left",
        "margin-right",
        "margin-inline",
        "margin-inline-start",
        "margin-inline-end",
        "padding",
        "padding-top",
        "padding-bottom",
        "padding-left",
        "padding-right",
        "padding-inline",
        "padding-inline-start",
        "padding-inline-end",
        "border",
        "border-top",
        "border-bottom",
        "border-left",
        "border-right",
        "border-color",
        "border-width",
        "border-style",
        "border-radius",
        "border-collapse",
        "border-spacing",
        "width",
        "max-width",
        "min-width",
        "vertical-align",
        "display",
        "list-style",
        "list-style-type",
        "--nb-hl-bg",
        "--nb-hl-border",
    }
)

_SAFE_DISPLAY_VALUES = frozenset(
    {"block", "inline", "inline-block", "flex", "inline-flex", "table", "table-row", "table-cell", "list-item", "none"}
)
_UNSAFE_CSS_RE = re.compile(
    r"(?:url\s*\(|expression\s*\(|javascript:|vbscript:|data:|@import|-moz-binding|behavior:|\\|/\*|\*/|[<>{}\x00])",
    re.IGNORECASE,
)
_SAFE_IMG_DATA_RE = re.compile(
    r"^data:image/(?:png|jpeg|jpg|gif|webp);base64,[A-Za-z0-9+/=\s]+$",
    re.IGNORECASE,
)
_SAFE_CLASS_RE = re.compile(r"^[A-Za-z0-9_\-\s]{1,200}$")
_SAFE_HL_DATA_RE = re.compile(r"^[A-Za-z0-9_#-]{1,32}$")
_SAFE_CSS_PROP_RE = re.compile(r"^(?:--nb-hl-(?:bg|border)|[a-z-]+)$")
_SAFE_FONT_VAL_RE = re.compile(r"^[A-Za-z0-9\s,#+\-]{1,80}$")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sanitize_inline_style(raw_style: str) -> str:
    """Preserves visual CSS formatting declarations while blocking CSS XSS vectors."""
    if not raw_style:
        return ""
    # Strip CSS comments first, then inspect each declaration carefully
    no_comments = re.sub(r"/\*.*?\*/", "", str(raw_style), flags=re.S)
    kept: List[str] = []
    for chunk in no_comments.split(";"):
        part = chunk.strip()
        if not part or ":" not in part:
            continue
        prop_raw, val_raw = part.split(":", 1)
        prop = prop_raw.strip().lower()
        val = " ".join(val_raw.split()).strip()
        if not prop or not val:
            continue
        if not _SAFE_CSS_PROP_RE.match(prop) or prop not in _ALLOWED_STYLE_PROPS:
            continue
        if _UNSAFE_CSS_RE.search(val):
            continue
        if prop == "display" and val.lower() not in _SAFE_DISPLAY_VALUES:
            continue
        if len(val) > 220:
            continue
        kept.append(f"{prop}: {val}")
    return "; ".join(kept)


class _RichNotebookHTMLSanitizer(HTMLParser):
    """Security-only HTML sanitizer preserving copied tables, lists, colors, highlights, and RTL/LTR."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self._out: List[str] = []
        self._drop_depth = 0

    def _clean_attrs(self, tag: str, attrs: List[tuple[str, Optional[str]]]) -> List[tuple[str, str]]:
        cleaned: List[tuple[str, str]] = []
        is_ext_link = False
        for raw_name, raw_val in attrs:
            name = (raw_name or "").strip().lower()
            if not name or name.startswith("on") or name in ("srcdoc", "formaction", "xmlns"):
                continue
            val = "" if raw_val is None else str(raw_val).strip()

            if name == "dir" and val.lower() in ("rtl", "ltr", "auto"):
                cleaned.append(("dir", val.lower()))
            elif name == "align" and val.lower() in ("left", "right", "center", "justify"):
                cleaned.append(("align", val.lower()))
            elif name == "style":
                safe_style = _sanitize_inline_style(val)
                if safe_style:
                    cleaned.append(("style", safe_style))
            elif name == "class" and _SAFE_CLASS_RE.match(val):
                cleaned.append(("class", " ".join(val.split())))
            elif name == "data-nb-hl" and _SAFE_HL_DATA_RE.match(val):
                cleaned.append(("data-nb-hl", val.lower()))
            elif tag == "font" and name in ("color", "face", "size") and _SAFE_FONT_VAL_RE.match(val):
                cleaned.append((name, val))
            elif tag in ("td", "th") and name in ("colspan", "rowspan") and val.isdigit():
                cleaned.append((name, val))
            elif tag in ("td", "th") and name == "scope" and val.lower() in ("col", "row", "colgroup", "rowgroup"):
                cleaned.append(("scope", val.lower()))
            elif tag == "table" and name in ("border", "cellpadding", "cellspacing") and val.isdigit():
                cleaned.append((name, val))
            elif tag in ("ol", "ul") and name == "start" and val.isdigit():
                cleaned.append(("start", val))
            elif tag in ("ol", "ul") and name == "type" and val in ("1", "a", "A", "i", "I", "disc", "circle", "square"):
                cleaned.append(("type", val))
            elif tag == "a" and name == "href":
                low = val.lower()
                if low.startswith(("http://", "https://", "mailto:")):
                    cleaned.append(("href", val))
                    is_ext_link = True
                elif low.startswith(("#", "/")):
                    cleaned.append(("href", val))
            elif tag == "img" and name == "src":
                low = val.lower()
                if low.startswith(("http://", "https://")) or _SAFE_IMG_DATA_RE.match(val):
                    cleaned.append(("src", val))
            elif tag in ("img", "a", "span", "mark") and name in ("alt", "title"):
                cleaned.append((name, val[:200]))
        if is_ext_link:
            cleaned.append(("target", "_blank"))
            cleaned.append(("rel", "noopener noreferrer"))
        return cleaned

    def handle_starttag(self, tag: str, attrs: List[tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if t in _DROP_WITH_BODY_TAGS:
            self._drop_depth += 1
            return
        if self._drop_depth > 0 or t not in _RICH_ALLOWED_TAGS:
            return
        attr_str = "".join(
            f' {k}="{html.escape(v, quote=True)}"' for k, v in self._clean_attrs(t, attrs)
        )
        self._out.append(f"<{t}{attr_str}>")

    def handle_startendtag(self, tag: str, attrs: List[tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if self._drop_depth > 0 or t in _DROP_WITH_BODY_TAGS or t not in _RICH_ALLOWED_TAGS:
            return
        attr_str = "".join(
            f' {k}="{html.escape(v, quote=True)}"' for k, v in self._clean_attrs(t, attrs)
        )
        self._out.append(f"<{t}{attr_str}>")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in _DROP_WITH_BODY_TAGS:
            if self._drop_depth > 0:
                self._drop_depth -= 1
            return
        if self._drop_depth > 0 or t not in _RICH_ALLOWED_TAGS or t in _VOID_TAGS:
            return
        self._out.append(f"</{t}>")

    def handle_data(self, data: str) -> None:
        if self._drop_depth == 0:
            self._out.append(html.escape(data, quote=False))

    def handle_entityref(self, name: str) -> None:
        if self._drop_depth == 0:
            self._out.append(f"&{name};")

    def handle_charref(self, name: str) -> None:
        if self._drop_depth == 0:
            self._out.append(f"&#{name};")

    def get_html(self) -> str:
        return "".join(self._out).strip()


class _PlainTextExtractor(HTMLParser):
    """Extracts clean searchable text from sanitized HTML without mangling spacing."""

    _BLOCK_BREAK_TAGS = frozenset(
        {"p", "div", "br", "hr", "li", "tr", "td", "th", "h1", "h2", "h3", "h4", "h5", "h6", "blockquote"}
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[tuple[str, Optional[str]]]) -> None:
        if tag.lower() in self._BLOCK_BREAK_TAGS:
            self._parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in self._BLOCK_BREAK_TAGS:
            self._parts.append(" ")

    def handle_data(self, data: str) -> None:
        self._parts.append(data)

    def get_text(self) -> str:
        return " ".join("".join(self._parts).split()).strip()


def sanitize_rich_notebook_html(raw_html: str, max_chars: int = MAX_NOTE_HTML_CHARS) -> str:
    """Strips dangerous XSS payloads while faithfully preserving rich copied formatting."""
    clipped = str(raw_html or "")[:max_chars]
    parser = _RichNotebookHTMLSanitizer()
    parser.feed(clipped)
    parser.close()
    return parser.get_html()


def html_to_plain_text(safe_html: str) -> str:
    parser = _PlainTextExtractor()
    parser.feed(safe_html or "")
    parser.close()
    return parser.get_text()


def _normalize_teil_tag(raw_tag: Optional[str]) -> str:
    clean = " ".join(str(raw_tag or "").split()).strip()[:MAX_TAG_CHARS]
    if not clean:
        return "عام"
    m = re.match(r"^(?:teil\s*)?([1-5])$", clean, flags=re.IGNORECASE)
    if m:
        return f"Teil {m.group(1)}"
    return clean


def _normalize_category_tag(raw_tag: Optional[str]) -> str:
    clean = " ".join(str(raw_tag or "").split()).strip()[:MAX_TAG_CHARS]
    return clean or "عام"


def _row_to_rule_dict(row: Any, drawings_count: int = 0) -> Dict[str, Any]:
    return {
        "id": int(row["id"]),
        "source_key": str(row["source_key"] or ""),
        "doc_id": int(row["doc_id"] or 0),
        "doc_title": str(row["doc_title"] or ""),
        "analysis_id": int(row["analysis_id"] or 0),
        "q_num": int(row["q_num"] or 0),
        "modelltest_num": int(row["modelltest_num"] or 0),
        "teil_tag": str(row["teil_tag"] or "عام"),
        "meta_label": str(row["meta_label"] or ""),
        "reliability_tier": str(row["reliability_tier"] or ""),
        "rule_html": str(row["rule_html"] or ""),
        "rule_text": str(row["rule_text"] or ""),
        "evidence_html": str(row["evidence_html"] or ""),
        "include_evidence": bool(int(row["include_evidence"] if row["include_evidence"] is not None else 1)),
        "personal_note_html": str(row["personal_note_html"] or ""),
        "personal_note_text": str(row["personal_note_text"] or ""),
        "is_collapsed": bool(int(row["is_collapsed"] or 0)),
        "sort_order": int(row["sort_order"] or 0),
        "drawings_count": int(drawings_count),
        "created_at": str(row["created_at"] or ""),
        "updated_at": str(row["updated_at"] or ""),
    }


def _row_to_personal_note_dict(row: Any, drawings_count: int = 0) -> Dict[str, Any]:
    return {
        "id": int(row["id"]),
        "title": str(row["title"] or ""),
        "category_tag": str(row["category_tag"] or "عام"),
        "body_html": str(row["body_html"] or ""),
        "body_text": str(row["body_text"] or ""),
        "is_collapsed": bool(int(row["is_collapsed"] or 0)),
        "sort_order": int(row["sort_order"] or 0),
        "drawings_count": int(drawings_count),
        "created_at": str(row["created_at"] or ""),
        "updated_at": str(row["updated_at"] or ""),
    }


def _row_to_notebook_drawing_dict(row: Any) -> Dict[str, Any]:
    raw_points = str(row["points_json"] or "[]")
    try:
        parsed_points = json.loads(raw_points)
        if not isinstance(parsed_points, list):
            parsed_points = []
    except Exception:
        parsed_points = []
    return {
        "id": int(row["id"]),
        "target_type": str(row["target_type"]),
        "target_id": int(row["target_id"]),
        "tool": str(row["tool"]),
        "color": str(row["color"]),
        "stroke_width": float(row["stroke_width"]),
        "opacity": float(row["opacity"]),
        "points": parsed_points,
        "created_at": str(row["created_at"] or ""),
    }


def get_notebook_summary() -> Dict[str, int]:
    """Returns global rule & personal note counts for the toolbar badge."""
    with get_db() as conn:
        _ensure_reader_tables(conn)
        rules_count = int(conn.execute("SELECT COUNT(*) FROM reader_lesen_rules").fetchone()[0])
        notes_count = int(conn.execute("SELECT COUNT(*) FROM reader_personal_notes").fetchone()[0])
    return {
        "rules_count": rules_count,
        "notes_count": notes_count,
        "total_count": rules_count + notes_count,
    }


def list_lesen_rules(
    teil_tag: Optional[str] = None,
    q: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Lists saved global Lesen rules in persistent user-defined drag-and-drop order."""
    with get_db() as conn:
        _ensure_reader_tables(conn)
        rows = conn.execute(
            """
            SELECT r.*,
                   (SELECT COUNT(*) FROM reader_notebook_drawings d
                    WHERE d.target_type = 'rule' AND d.target_id = r.id) AS drawings_count
            FROM reader_lesen_rules r
            ORDER BY r.sort_order ASC, r.id ASC
            """
        ).fetchall()

    items = [_row_to_rule_dict(r, drawings_count=int(r["drawings_count"] or 0)) for r in rows]
    clean_tag = _normalize_teil_tag(teil_tag) if (teil_tag and teil_tag.strip() and teil_tag.strip() != "الكل") else ""
    if clean_tag:
        items = [it for it in items if it["teil_tag"].lower() == clean_tag.lower()]

    needle = " ".join(str(q or "").split()).strip().casefold()
    if needle:
        filtered: List[Dict[str, Any]] = []
        for it in items:
            hay = " ".join(
                [
                    it["teil_tag"],
                    it["meta_label"],
                    it["doc_title"],
                    it["rule_text"],
                    html_to_plain_text(it["evidence_html"]),
                    it["personal_note_text"],
                ]
            ).casefold()
            if needle in hay:
                filtered.append(it)
        items = filtered
    return items


def create_lesen_rule(
    rule_html: str,
    source_key: str = "",
    doc_id: int = 0,
    doc_title: str = "",
    analysis_id: int = 0,
    q_num: int = 0,
    modelltest_num: int = 0,
    teil_tag: str = "عام",
    meta_label: str = "",
    reliability_tier: str = "",
    evidence_html: str = "",
    include_evidence: bool = True,
    personal_note_html: str = "",
) -> Dict[str, Any]:
    """Saves a Lesen rule card (with exact formatting + optional evidence) with sensible deduplication."""
    safe_rule_html = sanitize_rich_notebook_html(rule_html, max_chars=MAX_RULE_HTML_CHARS)
    rule_text = html_to_plain_text(safe_rule_html)
    if not rule_text:
        raise ValueError("محتوى القاعدة لا يمكن أن يكون فارغاً.")

    safe_evidence_html = sanitize_rich_notebook_html(evidence_html, max_chars=MAX_EVIDENCE_HTML_CHARS)
    safe_note_html = sanitize_rich_notebook_html(personal_note_html, max_chars=MAX_NOTE_HTML_CHARS)
    note_text = html_to_plain_text(safe_note_html)

    clean_source_key = " ".join(str(source_key or "").split()).strip()[:140]
    clean_tag = _normalize_teil_tag(teil_tag)
    clean_meta = " ".join(str(meta_label or "").split()).strip()[:MAX_META_CHARS]
    clean_doc_title = " ".join(str(doc_title or "").split()).strip()[:MAX_TITLE_CHARS]
    clean_tier = " ".join(str(reliability_tier or "").split()).strip()[:32]
    safe_doc_id = max(0, int(doc_id or 0))
    safe_analysis_id = max(0, int(analysis_id or 0))
    safe_q_num = max(0, int(q_num or 0))
    safe_mt = max(0, int(modelltest_num or 0))
    now = _utc_now_iso()

    with get_db() as conn:
        _ensure_reader_tables(conn)
        existing = None
        if clean_source_key:
            existing = conn.execute(
                """
                SELECT r.*,
                       (SELECT COUNT(*) FROM reader_notebook_drawings d
                        WHERE d.target_type = 'rule' AND d.target_id = r.id) AS drawings_count
                FROM reader_lesen_rules r
                WHERE r.source_key = ?
                LIMIT 1
                """,
                (clean_source_key,),
            ).fetchone()
        if not existing and safe_doc_id > 0 and safe_q_num > 0:
            existing = conn.execute(
                """
                SELECT r.*,
                       (SELECT COUNT(*) FROM reader_notebook_drawings d
                        WHERE d.target_type = 'rule' AND d.target_id = r.id) AS drawings_count
                FROM reader_lesen_rules r
                WHERE r.doc_id = ? AND r.q_num = ? AND r.rule_text = ?
                LIMIT 1
                """,
                (safe_doc_id, safe_q_num, rule_text),
            ).fetchone()
        if existing:
            res = _row_to_rule_dict(existing, drawings_count=int(existing["drawings_count"] or 0))
            res["already_saved"] = True
            return res

        next_order = int(
            conn.execute("SELECT COALESCE(MAX(sort_order), 0) + 1 FROM reader_lesen_rules").fetchone()[0]
        )
        cur = conn.execute(
            """
            INSERT INTO reader_lesen_rules (
                source_key, doc_id, doc_title, analysis_id, q_num, modelltest_num,
                teil_tag, meta_label, reliability_tier,
                rule_html, rule_text, evidence_html, include_evidence,
                personal_note_html, personal_note_text, is_collapsed,
                sort_order, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?)
            """,
            (
                clean_source_key,
                safe_doc_id,
                clean_doc_title,
                safe_analysis_id,
                safe_q_num,
                safe_mt,
                clean_tag,
                clean_meta,
                clean_tier,
                safe_rule_html,
                rule_text,
                safe_evidence_html,
                1 if include_evidence else 0,
                safe_note_html,
                note_text,
                next_order,
                now,
                now,
            ),
        )
        rule_id = int(cur.lastrowid)
        row = conn.execute("SELECT * FROM reader_lesen_rules WHERE id = ?", (rule_id,)).fetchone()
        res = _row_to_rule_dict(row, drawings_count=0)
        res["already_saved"] = False
        return res


def update_lesen_rule(
    rule_id: int,
    teil_tag: Optional[str] = None,
    meta_label: Optional[str] = None,
    rule_html: Optional[str] = None,
    evidence_html: Optional[str] = None,
    include_evidence: Optional[bool] = None,
    personal_note_html: Optional[str] = None,
    is_collapsed: Optional[bool] = None,
) -> Optional[Dict[str, Any]]:
    """Updates any fields on a saved Lesen rule card while sanitizing HTML for security only."""
    updates: List[str] = []
    params: List[Any] = []

    if teil_tag is not None:
        updates.append("teil_tag = ?")
        params.append(_normalize_teil_tag(teil_tag))
    if meta_label is not None:
        updates.append("meta_label = ?")
        params.append(" ".join(str(meta_label).split()).strip()[:MAX_META_CHARS])
    if rule_html is not None:
        safe_rule = sanitize_rich_notebook_html(rule_html, max_chars=MAX_RULE_HTML_CHARS)
        plain_rule = html_to_plain_text(safe_rule)
        if not plain_rule:
            raise ValueError("محتوى القاعدة لا يمكن أن يكون فارغاً.")
        updates.append("rule_html = ?")
        params.append(safe_rule)
        updates.append("rule_text = ?")
        params.append(plain_rule)
    if evidence_html is not None:
        safe_ev = sanitize_rich_notebook_html(evidence_html, max_chars=MAX_EVIDENCE_HTML_CHARS)
        updates.append("evidence_html = ?")
        params.append(safe_ev)
    if include_evidence is not None:
        updates.append("include_evidence = ?")
        params.append(1 if include_evidence else 0)
    if personal_note_html is not None:
        safe_note = sanitize_rich_notebook_html(personal_note_html, max_chars=MAX_NOTE_HTML_CHARS)
        updates.append("personal_note_html = ?")
        params.append(safe_note)
        updates.append("personal_note_text = ?")
        params.append(html_to_plain_text(safe_note))
    if is_collapsed is not None:
        updates.append("is_collapsed = ?")
        params.append(1 if is_collapsed else 0)

    with get_db() as conn:
        _ensure_reader_tables(conn)
        existing = conn.execute("SELECT id FROM reader_lesen_rules WHERE id = ?", (int(rule_id),)).fetchone()
        if not existing:
            return None
        if updates:
            updates.append("updated_at = ?")
            params.append(_utc_now_iso())
            params.append(int(rule_id))
            conn.execute(
                f"UPDATE reader_lesen_rules SET {', '.join(updates)} WHERE id = ?",
                params,
            )
        row = conn.execute(
            """
            SELECT r.*,
                   (SELECT COUNT(*) FROM reader_notebook_drawings d
                    WHERE d.target_type = 'rule' AND d.target_id = r.id) AS drawings_count
            FROM reader_lesen_rules r
            WHERE r.id = ?
            """,
            (int(rule_id),),
        ).fetchone()
        return _row_to_rule_dict(row, drawings_count=int(row["drawings_count"] or 0))


def reorder_lesen_rules(ordered_ids: List[int]) -> List[int]:
    """Persists custom drag-and-drop sequence for Lesen rules in SQLite."""
    clean_ids: List[int] = []
    seen = set()
    for raw in ordered_ids or []:
        try:
            rid = int(raw)
        except Exception as exc:
            raise ValueError("معرف القاعدة غير صالح.") from exc
        if rid >= 1 and rid not in seen:
            seen.add(rid)
            clean_ids.append(rid)

    with get_db() as conn:
        _ensure_reader_tables(conn)
        existing_rows = conn.execute(
            "SELECT id FROM reader_lesen_rules ORDER BY sort_order ASC, id ASC"
        ).fetchall()
        existing_ids = [int(r["id"]) for r in existing_rows]
        existing_set = set(existing_ids)

        final_order = [rid for rid in clean_ids if rid in existing_set]
        final_set = set(final_order)
        for rid in existing_ids:
            if rid not in final_set:
                final_order.append(rid)

        conn.executemany(
            "UPDATE reader_lesen_rules SET sort_order = ? WHERE id = ?",
            [(idx + 1, rid) for idx, rid in enumerate(final_order)],
        )
    return final_order


def delete_lesen_rule(rule_id: int) -> bool:
    """Deletes a saved rule and all per-card freehand drawings anchored to it."""
    with get_db() as conn:
        _ensure_reader_tables(conn)
        cur = conn.execute("DELETE FROM reader_lesen_rules WHERE id = ?", (int(rule_id),))
        if cur.rowcount > 0:
            conn.execute(
                "DELETE FROM reader_notebook_drawings WHERE target_type = 'rule' AND target_id = ?",
                (int(rule_id),),
            )
            return True
    return False


def list_personal_notes(
    category_tag: Optional[str] = None,
    q: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Lists rich personal notes ordered by user-defined drag-and-drop sequence."""
    with get_db() as conn:
        _ensure_reader_tables(conn)
        rows = conn.execute(
            """
            SELECT n.*,
                   (SELECT COUNT(*) FROM reader_notebook_drawings d
                    WHERE d.target_type = 'note' AND d.target_id = n.id) AS drawings_count
            FROM reader_personal_notes n
            ORDER BY n.sort_order ASC, n.id ASC
            """
        ).fetchall()

    items = [_row_to_personal_note_dict(r, drawings_count=int(r["drawings_count"] or 0)) for r in rows]
    clean_cat = " ".join(str(category_tag or "").split()).strip()
    if clean_cat and clean_cat != "الكل":
        items = [it for it in items if it["category_tag"].lower() == clean_cat.lower()]

    needle = " ".join(str(q or "").split()).strip().casefold()
    if needle:
        items = [
            it
            for it in items
            if needle in f"{it['title']} {it['category_tag']} {it['body_text']}".casefold()
        ]
    return items


def create_personal_note(
    title: str = "",
    category_tag: str = "عام",
    body_html: str = "",
    is_collapsed: bool = False,
) -> Dict[str, Any]:
    """Creates a movable rich personal note card preserving copied formatting."""
    clean_title = " ".join(str(title or "").split()).strip()[:MAX_TITLE_CHARS] or "ملاحظة جديدة"
    clean_cat = _normalize_category_tag(category_tag)
    safe_body = sanitize_rich_notebook_html(body_html, max_chars=MAX_NOTE_HTML_CHARS)
    plain_body = html_to_plain_text(safe_body)
    now = _utc_now_iso()

    with get_db() as conn:
        _ensure_reader_tables(conn)
        next_order = int(
            conn.execute("SELECT COALESCE(MAX(sort_order), 0) + 1 FROM reader_personal_notes").fetchone()[0]
        )
        cur = conn.execute(
            """
            INSERT INTO reader_personal_notes (
                title, category_tag, body_html, body_text, is_collapsed,
                sort_order, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                clean_title,
                clean_cat,
                safe_body,
                plain_body,
                1 if is_collapsed else 0,
                next_order,
                now,
                now,
            ),
        )
        note_id = int(cur.lastrowid)
        row = conn.execute("SELECT * FROM reader_personal_notes WHERE id = ?", (note_id,)).fetchone()
        return _row_to_personal_note_dict(row, drawings_count=0)


def update_personal_note(
    note_id: int,
    title: Optional[str] = None,
    category_tag: Optional[str] = None,
    body_html: Optional[str] = None,
    is_collapsed: Optional[bool] = None,
) -> Optional[Dict[str, Any]]:
    """Updates title, category, collapse state, or rich formatted body with security-only sanitization."""
    updates: List[str] = []
    params: List[Any] = []

    if title is not None:
        clean_title = " ".join(str(title).split()).strip()[:MAX_TITLE_CHARS] or "ملاحظة بدون عنوان"
        updates.append("title = ?")
        params.append(clean_title)
    if category_tag is not None:
        updates.append("category_tag = ?")
        params.append(_normalize_category_tag(category_tag))
    if body_html is not None:
        safe_body = sanitize_rich_notebook_html(body_html, max_chars=MAX_NOTE_HTML_CHARS)
        updates.append("body_html = ?")
        params.append(safe_body)
        updates.append("body_text = ?")
        params.append(html_to_plain_text(safe_body))
    if is_collapsed is not None:
        updates.append("is_collapsed = ?")
        params.append(1 if is_collapsed else 0)

    with get_db() as conn:
        _ensure_reader_tables(conn)
        existing = conn.execute("SELECT id FROM reader_personal_notes WHERE id = ?", (int(note_id),)).fetchone()
        if not existing:
            return None
        if updates:
            updates.append("updated_at = ?")
            params.append(_utc_now_iso())
            params.append(int(note_id))
            conn.execute(
                f"UPDATE reader_personal_notes SET {', '.join(updates)} WHERE id = ?",
                params,
            )
        row = conn.execute(
            """
            SELECT n.*,
                   (SELECT COUNT(*) FROM reader_notebook_drawings d
                    WHERE d.target_type = 'note' AND d.target_id = n.id) AS drawings_count
            FROM reader_personal_notes n
            WHERE n.id = ?
            """,
            (int(note_id),),
        ).fetchone()
        return _row_to_personal_note_dict(row, drawings_count=int(row["drawings_count"] or 0))


def reorder_personal_notes(ordered_ids: List[int]) -> List[int]:
    """Persists custom drag-and-drop sequence for personal note cards in SQLite."""
    clean_ids: List[int] = []
    seen = set()
    for raw in ordered_ids or []:
        try:
            nid = int(raw)
        except Exception as exc:
            raise ValueError("معرف الملاحظة غير صالح.") from exc
        if nid >= 1 and nid not in seen:
            seen.add(nid)
            clean_ids.append(nid)

    with get_db() as conn:
        _ensure_reader_tables(conn)
        existing_rows = conn.execute(
            "SELECT id FROM reader_personal_notes ORDER BY sort_order ASC, id ASC"
        ).fetchall()
        existing_ids = [int(r["id"]) for r in existing_rows]
        existing_set = set(existing_ids)

        final_order = [nid for nid in clean_ids if nid in existing_set]
        final_set = set(final_order)
        for nid in existing_ids:
            if nid not in final_set:
                final_order.append(nid)

        conn.executemany(
            "UPDATE reader_personal_notes SET sort_order = ? WHERE id = ?",
            [(idx + 1, nid) for idx, nid in enumerate(final_order)],
        )
    return final_order


def delete_personal_note(note_id: int) -> bool:
    """Deletes a personal note card and all per-card freehand drawings anchored to it."""
    with get_db() as conn:
        _ensure_reader_tables(conn)
        cur = conn.execute("DELETE FROM reader_personal_notes WHERE id = ?", (int(note_id),))
        if cur.rowcount > 0:
            conn.execute(
                "DELETE FROM reader_notebook_drawings WHERE target_type = 'note' AND target_id = ?",
                (int(note_id),),
            )
            return True
    return False


def _validate_target_type(target_type: str) -> str:
    clean = str(target_type or "").strip().lower()
    if clean not in ALLOWED_NOTEBOOK_TARGET_TYPES:
        raise ValueError("نوع البطاقة غير صالح. المتاح: rule, note")
    return clean


def _ensure_target_card_exists(conn: Any, target_type: str, target_id: int) -> None:
    table = "reader_lesen_rules" if target_type == "rule" else "reader_personal_notes"
    row = conn.execute(f"SELECT id FROM {table} WHERE id = ?", (int(target_id),)).fetchone()
    if not row:
        raise KeyError("البطاقة المطلوبة غير موجودة.")


def list_notebook_drawings(
    target_type: Optional[str] = None,
    target_id: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Lists per-card freehand drawings anchored strictly to rule/note cards."""
    clauses: List[str] = []
    params: List[Any] = []
    if target_type is not None and str(target_type).strip():
        clauses.append("target_type = ?")
        params.append(_validate_target_type(target_type))
    if target_id is not None:
        clauses.append("target_id = ?")
        params.append(int(target_id))

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with get_db() as conn:
        _ensure_reader_tables(conn)
        rows = conn.execute(
            f"""
            SELECT id, target_type, target_id, tool, color, stroke_width, opacity, points_json, created_at
            FROM reader_notebook_drawings
            {where_sql}
            ORDER BY id ASC
            """,
            params,
        ).fetchall()
    return [_row_to_notebook_drawing_dict(r) for r in rows]


def create_notebook_drawing(
    target_type: str,
    target_id: int,
    tool: str,
    color: str,
    stroke_width: float = 0.006,
    opacity: float = 1.0,
    points: Any = None,
) -> Dict[str, Any]:
    """Validates and inserts a normalized per-card drawing stroke anchored to a specific rule or note."""
    clean_type = _validate_target_type(target_type)
    if int(target_id or 0) < 1:
        raise ValueError("معرف البطاقة غير صالح.")

    clean_tool, clean_color, sw, op, _norm_points, points_json = validate_drawing_payload(
        tool=tool,
        color=color,
        stroke_width=stroke_width,
        opacity=opacity,
        points=points,
        max_stroke_width=0.12,
    )
    now = _utc_now_iso()

    with get_db() as conn:
        _ensure_reader_tables(conn)
        _ensure_target_card_exists(conn, clean_type, int(target_id))
        cur = conn.execute(
            """
            INSERT INTO reader_notebook_drawings (
                target_type, target_id, tool, color, stroke_width, opacity, points_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (clean_type, int(target_id), clean_tool, clean_color, sw, op, points_json, now),
        )
        drawing_id = int(cur.lastrowid)
        row = conn.execute(
            """
            SELECT id, target_type, target_id, tool, color, stroke_width, opacity, points_json, created_at
            FROM reader_notebook_drawings
            WHERE id = ?
            """,
            (drawing_id,),
        ).fetchone()
    return _row_to_notebook_drawing_dict(row)


def delete_notebook_drawing(drawing_id: int) -> bool:
    with get_db() as conn:
        _ensure_reader_tables(conn)
        cur = conn.execute("DELETE FROM reader_notebook_drawings WHERE id = ?", (int(drawing_id),))
        return cur.rowcount > 0


def clear_notebook_drawings(target_type: str, target_id: int) -> int:
    clean_type = _validate_target_type(target_type)
    if int(target_id or 0) < 1:
        raise ValueError("معرف البطاقة غير صالح.")
    with get_db() as conn:
        _ensure_reader_tables(conn)
        _ensure_target_card_exists(conn, clean_type, int(target_id))
        cur = conn.execute(
            "DELETE FROM reader_notebook_drawings WHERE target_type = ? AND target_id = ?",
            (clean_type, int(target_id)),
        )
        return int(cur.rowcount)
