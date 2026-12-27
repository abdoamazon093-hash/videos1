"""High-fidelity .docx -> PDF (LibreOffice headless only) and .docx -> Styled HTML converter.

NEVER invokes Microsoft Word COM / WINWORD.EXE / win32com / docx2pdf.
Preserves Word run highlights (w:highlight), run/paragraph/cell shading (w:shd),
font colors (w:color & theme colors), borders, merged cells (gridSpan / vMerge),
lists, images, and exact Arabic RTL + German LTR BiDi isolation.
"""

from __future__ import annotations

import base64
import html
import logging
import os
import posixpath
import re
import shutil
import subprocess
import tempfile
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from xml.etree import ElementTree as ET

logger = logging.getLogger("reader_docx")

_W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
_R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
_V_NS = "urn:schemas-microsoft-com:vml"
_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"

_HEX6_RE = re.compile(r"^[0-9a-fA-F]{6}$")
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
_SAFE_CLASS_RE = re.compile(r"^[A-Za-z0-9_\-\s]{1,200}$")
_SAFE_IMG_DATA_RE = re.compile(
    r"^data:image/(?:png|jpeg|jpg|gif|webp);base64,[A-Za-z0-9+/=\s]+$",
    re.IGNORECASE,
)
_UNSAFE_CSS_RE = re.compile(
    r"(?:url\s*\(|expression\s*\(|javascript:|vbscript:|data:|@import|-moz-binding|behavior:|\\|/\*|\*/|[<>{}\x00])",
    re.IGNORECASE,
)

_VOID_TAGS = frozenset({"br", "hr", "img", "col"})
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
        "meta",
        "link",
        "base",
        "noscript",
    }
)
_ALLOWED_HTML_TAGS = frozenset(
    {
        "p",
        "h1",
        "h2",
        "h3",
        "h4",
        "h5",
        "h6",
        "ul",
        "ol",
        "li",
        "table",
        "thead",
        "tbody",
        "tfoot",
        "tr",
        "th",
        "td",
        "caption",
        "colgroup",
        "col",
        "blockquote",
        "pre",
        "code",
        "strong",
        "b",
        "em",
        "i",
        "u",
        "s",
        "del",
        "ins",
        "sub",
        "sup",
        "br",
        "hr",
        "a",
        "img",
        "span",
        "div",
        "section",
        "article",
        "mark",
        "bdi",
    }
)
_ALLOWED_DOCX_STYLE_PROPS = frozenset(
    {
        "color",
        "background-color",
        "font-weight",
        "font-style",
        "font-size",
        "font-family",
        "text-decoration",
        "text-align",
        "direction",
        "unicode-bidi",
        "line-height",
        "margin",
        "margin-top",
        "margin-bottom",
        "margin-left",
        "margin-right",
        "margin-inline-start",
        "padding",
        "padding-top",
        "padding-bottom",
        "padding-left",
        "padding-right",
        "padding-inline-start",
        "border",
        "border-top",
        "border-bottom",
        "border-left",
        "border-right",
        "border-collapse",
        "border-radius",
        "width",
        "max-width",
        "vertical-align",
        "text-indent",
        "list-style-type",
        "display",
    }
)
_SAFE_CSS_PROP_RE = re.compile(r"^[a-z-]+$")
_SAFE_DISPLAY_VALUES = frozenset({"block", "inline", "inline-block", "table", "table-row", "table-cell", "list-item"})

_WORD_HIGHLIGHT_HEX: Dict[str, str] = {
    "yellow": "#ffff00",
    "green": "#00ff00",
    "cyan": "#00ffff",
    "magenta": "#ff00ff",
    "blue": "#0000ff",
    "red": "#ff0000",
    "darkblue": "#00008b",
    "darkcyan": "#008b8b",
    "darkgreen": "#006400",
    "darkmagenta": "#8b008b",
    "darkred": "#8b0000",
    "darkyellow": "#808000",
    "darkgray": "#a9a9a9",
    "lightgray": "#d3d3d3",
    "black": "#000000",
    "white": "#ffffff",
}

_IMAGE_MIME_BY_EXT: Dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
}

_ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]")
_LATIN_CHAR_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]")


def _qn(ns: str, tag: str) -> str:
    return f"{{{ns}}}{tag}"


def _w(tag: str) -> str:
    return f"{{{_W_NS}}}{tag}"


def _attr_w(el: Optional[ET.Element], name: str, default: str = "") -> str:
    if el is None:
        return default
    return str(el.attrib.get(_w(name), el.attrib.get(name, default)) or default)


def _bool_prop(el: Optional[ET.Element]) -> Optional[bool]:
    if el is None:
        return None
    val = _attr_w(el, "val", "").strip().lower()
    if val in ("0", "false", "off", "none"):
        return False
    return True


def _relative_luminance(hex_color: str) -> float:
    clean = hex_color.lstrip("#")
    if not _HEX6_RE.match(clean):
        return 1.0
    r = int(clean[0:2], 16) / 255.0
    g = int(clean[2:4], 16) / 255.0
    b = int(clean[4:6], 16) / 255.0
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def _apply_tint_shade(hex_color: str, tint_hex: str = "", shade_hex: str = "") -> str:
    clean = hex_color.lstrip("#")
    if not _HEX6_RE.match(clean):
        return ""
    r = int(clean[0:2], 16)
    g = int(clean[2:4], 16)
    b = int(clean[4:6], 16)
    if tint_hex and re.match(r"^[0-9a-fA-F]{2}$", tint_hex):
        t = int(tint_hex, 16) / 255.0
        r = round(255 - (255 - r) * t)
        g = round(255 - (255 - g) * t)
        b = round(255 - (255 - b) * t)
    if shade_hex and re.match(r"^[0-9a-fA-F]{2}$", shade_hex):
        s = int(shade_hex, 16) / 255.0
        r = round(r * s)
        g = round(g * s)
        b = round(b * s)
    return f"#{max(0, min(255, r)):02x}{max(0, min(255, g)):02x}{max(0, min(255, b)):02x}"


def _sanitize_docx_inline_style(raw_style: str) -> str:
    if not raw_style:
        return ""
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
        if not _SAFE_CSS_PROP_RE.match(prop) or prop not in _ALLOWED_DOCX_STYLE_PROPS:
            continue
        if _UNSAFE_CSS_RE.search(val):
            continue
        if prop == "display" and val.lower() not in _SAFE_DISPLAY_VALUES:
            continue
        if len(val) > 220:
            continue
        kept.append(f"{prop}: {val}")
    return "; ".join(kept)


class SafeDocxHTMLSanitizer(HTMLParser):
    """Allow-list HTML sanitizer. Strips inline styles by default (XSS-safe backward compat)
    or preserves strictly validated visual CSS when preserve_safe_styles=True.
    """

    def __init__(self, preserve_safe_styles: bool = False) -> None:
        super().__init__(convert_charrefs=False)
        self._out: List[str] = []
        self._drop_depth = 0
        self._preserve_safe_styles = bool(preserve_safe_styles)

    def _clean_attrs(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> List[Tuple[str, str]]:
        cleaned: List[Tuple[str, str]] = []
        is_ext_link = False
        for raw_name, raw_val in attrs:
            name = (raw_name or "").strip().lower()
            if not name or name.startswith("on") or name in ("srcdoc", "formaction"):
                continue
            if name == "style" and not self._preserve_safe_styles:
                continue
            val = "" if raw_val is None else str(raw_val).strip()

            if name == "id" and _SAFE_ID_RE.match(val):
                cleaned.append(("id", val))
            elif self._preserve_safe_styles and name == "style":
                safe_css = _sanitize_docx_inline_style(val)
                if safe_css:
                    cleaned.append(("style", safe_css))
            elif self._preserve_safe_styles and name == "dir" and val.lower() in ("rtl", "ltr", "auto"):
                cleaned.append(("dir", val.lower()))
            elif self._preserve_safe_styles and name == "class" and _SAFE_CLASS_RE.match(val):
                cleaned.append(("class", " ".join(val.split())))
            elif self._preserve_safe_styles and name in ("data-docx-bg", "data-docx-color", "data-docx-hl", "data-docx-render") and re.match(r"^[A-Za-z0-9_-]{1,32}$", val):
                cleaned.append((name, val))
            elif tag == "a" and name == "href":
                low = val.lower()
                if low.startswith(("http://", "https://")):
                    cleaned.append(("href", val))
                    is_ext_link = True
                elif low.startswith(("#", "/")):
                    cleaned.append(("href", val))
            elif tag == "img" and name == "src":
                low = val.lower()
                if low.startswith(("http://", "https://")) or _SAFE_IMG_DATA_RE.match(val):
                    cleaned.append(("src", val))
            elif tag == "img" and name in ("alt", "title"):
                cleaned.append((name, val[:200]))
            elif tag in ("td", "th") and name in ("colspan", "rowspan") and val.isdigit():
                cleaned.append((name, val))
        if is_ext_link:
            cleaned.append(("target", "_blank"))
            cleaned.append(("rel", "noopener noreferrer"))
        return cleaned

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if t in _DROP_WITH_BODY_TAGS:
            self._drop_depth += 1
            return
        if self._drop_depth > 0 or t not in _ALLOWED_HTML_TAGS:
            return
        attr_str = "".join(
            f' {k}="{html.escape(v, quote=True)}"' for k, v in self._clean_attrs(t, attrs)
        )
        self._out.append(f"<{t}{attr_str}>")

    def handle_startendtag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        t = tag.lower()
        if self._drop_depth > 0 or t in _DROP_WITH_BODY_TAGS or t not in _ALLOWED_HTML_TAGS:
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
        if self._drop_depth > 0 or t not in _ALLOWED_HTML_TAGS or t in _VOID_TAGS:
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


def sanitize_docx_html(raw_html: str, preserve_safe_styles: bool = False) -> str:
    """Strips dangerous tags/attributes from HTML while keeping semantic elements & optional safe styles."""
    parser = SafeDocxHTMLSanitizer(preserve_safe_styles=preserve_safe_styles)
    parser.feed(raw_html or "")
    parser.close()
    return parser.get_html()


def find_libreoffice_cmd() -> Optional[str]:
    """Finds LibreOffice soffice binary ONLY (NEVER Microsoft Word / WINWORD.EXE)."""
    env_override = os.getenv("READER_LIBREOFFICE_CMD", "").strip()
    if env_override:
        if env_override.lower() in ("none", "disabled", "0"):
            return None
        if Path(env_override).is_file():
            return env_override
    for name in ("soffice", "libreoffice"):
        hit = shutil.which(name)
        if hit and Path(hit).is_file():
            return hit
    if os.name == "nt":
        for cand in (
            r"C:\Program Files\LibreOffice\program\soffice.exe",
            r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
        ):
            if Path(cand).is_file():
                return cand
    return None


def try_convert_docx_to_pdf_libreoffice(
    docx_path: Path,
    timeout_sec: float = 60.0,
) -> Optional[Path]:
    """Attempts silent LibreOffice headless .docx -> .pdf conversion.

    Returns path to generated PDF inside a temporary folder on success (caller owns/cleans),
    or None if LibreOffice is unavailable or conversion fails. NEVER invokes Microsoft Word.
    """
    soffice_bin = find_libreoffice_cmd()
    if not soffice_bin:
        return None
    if not docx_path.is_file():
        return None

    out_dir = Path(tempfile.mkdtemp(prefix="reader_lo_pdf_"))
    user_profile_dir = out_dir / "lo_profile"
    user_profile_dir.mkdir(parents=True, exist_ok=True)
    profile_uri = user_profile_dir.as_uri()

    cmd = [
        soffice_bin,
        f"-env:UserInstallation={profile_uri}",
        "--headless",
        "--norestore",
        "--nodefault",
        "--nolockcheck",
        "--nofirststartwizard",
        "--convert-to",
        "pdf",
        "--outdir",
        str(out_dir),
        str(docx_path),
    ]
    popen_kw: Dict[str, Any] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.PIPE,
    }
    if os.name == "nt":
        popen_kw["creationflags"] = (
            getattr(subprocess, "CREATE_NO_WINDOW", 0)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        )
        si = subprocess.STARTUPINFO()
        si.dwFlags |= getattr(subprocess, "STARTF_USESHOWWINDOW", 0)
        si.wShowWindow = getattr(subprocess, "SW_HIDE", 0)
        popen_kw["startupinfo"] = si

    proc: Optional[subprocess.Popen[bytes]] = None
    try:
        proc = subprocess.Popen(cmd, **popen_kw)
        proc.communicate(timeout=max(5.0, float(timeout_sec)))
    except subprocess.TimeoutExpired:
        logger.warning("LibreOffice conversion timed out after %.1fs for %s", timeout_sec, docx_path.name)
        if proc is not None:
            try:
                proc.kill()
                proc.wait(timeout=3)
            except Exception:
                pass
        shutil.rmtree(out_dir, ignore_errors=True)
        return None
    except Exception as exc:
        logger.warning("LibreOffice invocation failed for %s: %s", docx_path.name, exc)
        shutil.rmtree(out_dir, ignore_errors=True)
        return None

    expected_pdf = out_dir / f"{docx_path.stem}.pdf"
    if not expected_pdf.is_file():
        pdfs = list(out_dir.glob("*.pdf"))
        expected_pdf = pdfs[0] if pdfs else expected_pdf
    if not expected_pdf.is_file() or expected_pdf.stat().st_size < 16:
        shutil.rmtree(out_dir, ignore_errors=True)
        return None
    try:
        with open(expected_pdf, "rb") as fh:
            if b"%PDF-" not in fh.read(1024):
                shutil.rmtree(out_dir, ignore_errors=True)
                return None
    except Exception:
        shutil.rmtree(out_dir, ignore_errors=True)
        return None
    return expected_pdf


class _DocxThemeAndStyles:
    """Parses theme1.xml, styles.xml, numbering.xml, and document.xml.rels from a .docx zip."""

    def __init__(self, zf: zipfile.ZipFile) -> None:
        self.theme_colors: Dict[str, str] = {
            "dk1": "#000000",
            "lt1": "#ffffff",
            "dk2": "#1f497d",
            "lt2": "#eeece1",
            "accent1": "#4f81bd",
            "accent2": "#c0504d",
            "accent3": "#9bbb59",
            "accent4": "#8064a2",
            "accent5": "#4bacc6",
            "accent6": "#f79646",
            "hlink": "#0000ff",
            "folhlink": "#800080",
        }
        self.styles: Dict[str, ET.Element] = {}
        self.default_ppr: Optional[ET.Element] = None
        self.default_rpr: Optional[ET.Element] = None
        self.default_para_style_id: str = ""
        self.rels: Dict[str, Tuple[str, str, str]] = {}  # rId -> (type_short, target, target_mode)
        self.media_data_uris: Dict[str, str] = {}
        self.num_to_abstract: Dict[str, str] = {}
        self.abstract_lvl_fmt: Dict[Tuple[str, str], str] = {}

        self._load_theme(zf)
        self._load_styles(zf)
        self._load_numbering(zf)
        self._load_rels_and_media(zf)

    def _read_xml(self, zf: zipfile.ZipFile, member: str) -> Optional[ET.Element]:
        try:
            raw = zf.read(member)
            return ET.fromstring(raw)
        except Exception:
            return None

    def _load_theme(self, zf: zipfile.ZipFile) -> None:
        root = self._read_xml(zf, "word/theme/theme1.xml")
        if root is None:
            return
        clr_scheme = root.find(f".//{_qn(_A_NS, 'clrScheme')}")
        if clr_scheme is None:
            return
        for child in list(clr_scheme):
            tag_local = child.tag.split("}")[-1].lower()
            srgb = child.find(_qn(_A_NS, "srgbClr"))
            sys_clr = child.find(_qn(_A_NS, "sysClr"))
            val = ""
            if srgb is not None:
                val = str(srgb.attrib.get("val", "")).strip()
            elif sys_clr is not None:
                val = str(sys_clr.attrib.get("lastClr", "")).strip()
            if _HEX6_RE.match(val):
                self.theme_colors[tag_local] = f"#{val.lower()}"
        alias_map = {
            "tx1": "dk1",
            "bg1": "lt1",
            "tx2": "dk2",
            "bg2": "lt2",
            "text1": "dk1",
            "background1": "lt1",
            "text2": "dk2",
            "background2": "lt2",
        }
        for k, target in alias_map.items():
            if target in self.theme_colors:
                self.theme_colors[k] = self.theme_colors[target]

    def _load_styles(self, zf: zipfile.ZipFile) -> None:
        root = self._read_xml(zf, "word/styles.xml")
        if root is None:
            return
        doc_def = root.find(_w("docDefaults"))
        if doc_def is not None:
            p_def = doc_def.find(_w("pPrDefault"))
            if p_def is not None:
                self.default_ppr = p_def.find(_w("pPr"))
            r_def = doc_def.find(_w("rPrDefault"))
            if r_def is not None:
                self.default_rpr = r_def.find(_w("rPr"))
        for st in root.findall(_w("style")):
            sid = _attr_w(st, "styleId", "").strip()
            if sid:
                self.styles[sid] = st
                if _attr_w(st, "type", "").lower() == "paragraph" and _attr_w(st, "default", "") in ("1", "true"):
                    self.default_para_style_id = sid

    def _load_numbering(self, zf: zipfile.ZipFile) -> None:
        root = self._read_xml(zf, "word/numbering.xml")
        if root is None:
            return
        for abs_el in root.findall(_w("abstractNum")):
            aid = _attr_w(abs_el, "abstractNumId", "")
            if not aid:
                continue
            for lvl in abs_el.findall(_w("lvl")):
                ilvl = _attr_w(lvl, "ilvl", "0")
                fmt_el = lvl.find(_w("numFmt"))
                fmt = _attr_w(fmt_el, "val", "bullet").lower()
                self.abstract_lvl_fmt[(aid, ilvl)] = fmt
        for num_el in root.findall(_w("num")):
            nid = _attr_w(num_el, "numId", "")
            abs_ref = num_el.find(_w("abstractNumId"))
            aid = _attr_w(abs_ref, "val", "")
            if nid and aid:
                self.num_to_abstract[nid] = aid

    def _load_rels_and_media(self, zf: zipfile.ZipFile) -> None:
        rel_root = self._read_xml(zf, "word/_rels/document.xml.rels")
        if rel_root is None:
            return
        for rel in rel_root.findall(_qn(_REL_NS, "Relationship")):
            rid = str(rel.attrib.get("Id", "")).strip()
            rtype = str(rel.attrib.get("Type", "")).strip().rsplit("/", 1)[-1].lower()
            target = str(rel.attrib.get("Target", "")).strip()
            mode = str(rel.attrib.get("TargetMode", "")).strip().lower()
            if not rid:
                continue
            self.rels[rid] = (rtype, target, mode)
            if rtype == "image" and mode != "external" and target:
                norm_path = posixpath.normpath(posixpath.join("word", target.lstrip("/")))
                if norm_path.startswith("word/"):
                    ext = Path(norm_path).suffix.lower()
                    mime = _IMAGE_MIME_BY_EXT.get(ext)
                    if mime:
                        try:
                            raw = zf.read(norm_path)
                            if len(raw) <= 12 * 1024 * 1024:
                                b64 = base64.b64encode(raw).decode("ascii")
                                self.media_data_uris[rid] = f"data:{mime};base64,{b64}"
                        except Exception:
                            pass

    def resolve_color(self, hex_val: str, theme_col: str = "", tint: str = "", shade: str = "") -> str:
        hv = (hex_val or "").strip()
        if hv and hv.lower() not in ("auto", "nil"):
            clean = hv.lstrip("#")
            if _HEX6_RE.match(clean):
                return f"#{clean.lower()}"
        tc = (theme_col or "").strip().lower()
        if tc and tc in self.theme_colors:
            return _apply_tint_shade(self.theme_colors[tc], tint_hex=tint, shade_hex=shade)
        return ""

    def style_chain(self, style_id: str) -> List[ET.Element]:
        chain: List[ET.Element] = []
        seen = set()
        cur = style_id
        while cur and cur not in seen and cur in self.styles:
            seen.add(cur)
            st = self.styles[cur]
            chain.append(st)
            based = st.find(_w("basedOn"))
            cur = _attr_w(based, "val", "").strip() if based is not None else ""
        chain.reverse()
        return chain

    def is_ordered_list(self, num_id: str, ilvl: str) -> bool:
        aid = self.num_to_abstract.get(str(num_id), "")
        fmt = self.abstract_lvl_fmt.get((aid, str(ilvl or "0")), "bullet")
        return fmt not in ("bullet", "none", "")

    def heading_level_for_style(self, style_id: str) -> Optional[int]:
        if not style_id:
            return None
        m = re.match(r"^(?:heading|überschrift)\s*([1-6])$", style_id.strip(), re.IGNORECASE)
        if m:
            return int(m.group(1))
        for st in self.style_chain(style_id):
            name_el = st.find(_w("name"))
            sname = _attr_w(name_el, "val", "")
            m2 = re.match(r"^(?:heading|überschrift)\s*([1-6])$", sname.strip(), re.IGNORECASE)
            if m2:
                return int(m2.group(1))
            ppr = st.find(_w("pPr"))
            if ppr is not None:
                ol = ppr.find(_w("outlineLvl"))
                if ol is not None:
                    val = _attr_w(ol, "val", "")
                    if val.isdigit() and 0 <= int(val) <= 5:
                        return int(val) + 1
        return None


def _merge_props(layers: List[Optional[ET.Element]], resolver: _DocxThemeAndStyles, kind: str) -> Dict[str, Any]:
    """Resolves effective paragraph (`p`) or run (`r`) properties across inherited style layers."""
    props: Dict[str, Any] = {}
    for el in layers:
        if el is None:
            continue
        if kind == "p":
            bidi_el = el.find(_w("bidi"))
            if bidi_el is not None:
                props["bidi"] = _bool_prop(bidi_el)
            jc_el = el.find(_w("jc"))
            if jc_el is not None:
                props["jc"] = _attr_w(jc_el, "val", "").lower()
            shd_el = el.find(_w("shd"))
            if shd_el is not None:
                bg = _extract_shd_color(shd_el, resolver)
                if bg:
                    props["bg"] = bg
            pbdr_el = el.find(_w("pBdr"))
            if pbdr_el is not None:
                props["borders"] = _extract_borders(pbdr_el, resolver, ("top", "bottom", "left", "right"))
            sp_el = el.find(_w("spacing"))
            if sp_el is not None:
                for attr in ("before", "after", "line", "lineRule"):
                    v = _attr_w(sp_el, attr, "")
                    if v:
                        props[f"sp_{attr}"] = v
            ind_el = el.find(_w("ind"))
            if ind_el is not None:
                for attr in ("left", "start", "right", "end", "firstLine", "hanging"):
                    v = _attr_w(ind_el, attr, "")
                    if v:
                        props[f"ind_{attr}"] = v
            ol_el = el.find(_w("outlineLvl"))
            if ol_el is not None:
                ov = _attr_w(ol_el, "val", "")
                if ov.isdigit() and 0 <= int(ov) <= 5:
                    props["outline_lvl"] = int(ov) + 1
        elif kind == "r":
            for flag, tag in (("bold", "b"), ("italic", "i"), ("strike", "strike"), ("dstrike", "dstrike")):
                f_el = el.find(_w(tag))
                if f_el is not None:
                    props[flag] = _bool_prop(f_el)
            rtl_el = el.find(_w("rtl"))
            if rtl_el is not None:
                props["rtl"] = _bool_prop(rtl_el)
            u_el = el.find(_w("u"))
            if u_el is not None:
                uv = _attr_w(u_el, "val", "single").lower()
                props["underline"] = uv not in ("none", "0", "false")
            va_el = el.find(_w("vertAlign"))
            if va_el is not None:
                props["vert_align"] = _attr_w(va_el, "val", "").lower()
            col_el = el.find(_w("color"))
            if col_el is not None:
                col = resolver.resolve_color(
                    _attr_w(col_el, "val", ""),
                    _attr_w(col_el, "themeColor", ""),
                    _attr_w(col_el, "themeTint", ""),
                    _attr_w(col_el, "themeShade", ""),
                )
                if col:
                    props["color"] = col
            hl_el = el.find(_w("highlight"))
            if hl_el is not None:
                hv = _attr_w(hl_el, "val", "").strip().lower()
                if hv == "none":
                    props.pop("highlight", None)
                    props.pop("highlight_name", None)
                elif hv in _WORD_HIGHLIGHT_HEX:
                    props["highlight"] = _WORD_HIGHLIGHT_HEX[hv]
                    props["highlight_name"] = hv
            shd_el = el.find(_w("shd"))
            if shd_el is not None:
                rbg = _extract_shd_color(shd_el, resolver)
                if rbg:
                    props["bg"] = rbg
            sz_el = el.find(_w("sz"))
            if sz_el is None:
                sz_el = el.find(_w("szCs"))
            if sz_el is not None:
                sv = _attr_w(sz_el, "val", "")
                if sv.isdigit() and int(sv) > 0:
                    props["font_pt"] = round(int(sv) / 2.0, 1)
            rf_el = el.find(_w("rFonts"))
            if rf_el is not None:
                fname = (
                    _attr_w(rf_el, "ascii", "")
                    or _attr_w(rf_el, "hAnsi", "")
                    or _attr_w(rf_el, "cs", "")
                ).strip()
                if fname and re.match(r"^[A-Za-z0-9\s\-_]{1,60}$", fname):
                    props["font_family"] = fname
    return props


def _extract_shd_color(shd_el: Optional[ET.Element], resolver: _DocxThemeAndStyles) -> str:
    if shd_el is None:
        return ""
    val = _attr_w(shd_el, "val", "clear").lower()
    if val == "nil":
        return ""
    if val == "solid":
        col = resolver.resolve_color(
            _attr_w(shd_el, "color", ""),
            _attr_w(shd_el, "themeColor", ""),
            _attr_w(shd_el, "themeTint", ""),
            _attr_w(shd_el, "themeShade", ""),
        )
        if col:
            return col
    fill = resolver.resolve_color(
        _attr_w(shd_el, "fill", ""),
        _attr_w(shd_el, "themeFill", ""),
        _attr_w(shd_el, "themeFillTint", ""),
        _attr_w(shd_el, "themeFillShade", ""),
    )
    if fill:
        return fill
    return ""


def _extract_borders(
    bdr_parent: Optional[ET.Element],
    resolver: _DocxThemeAndStyles,
    sides: Tuple[str, ...],
) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if bdr_parent is None:
        return out
    style_map = {
        "single": "solid",
        "thick": "solid",
        "double": "double",
        "dotted": "dotted",
        "dashed": "dashed",
        "dashsmallgap": "dashed",
        "dotdash": "dashed",
        "dotdotdash": "dotted",
        "triple": "double",
    }
    for side in sides:
        el = bdr_parent.find(_w(side))
        if el is None:
            continue
        bval = _attr_w(el, "val", "").lower()
        if not bval or bval in ("none", "nil"):
            out[side] = "none"
            continue
        css_style = style_map.get(bval, "solid")
        sz_raw = _attr_w(el, "sz", "4")
        try:
            px = max(1, min(8, round(int(sz_raw) / 6.0)))
        except Exception:
            px = 1
        bcol = resolver.resolve_color(
            _attr_w(el, "color", ""),
            _attr_w(el, "themeColor", ""),
            _attr_w(el, "themeTint", ""),
            _attr_w(el, "themeShade", ""),
        ) or "#334155"
        out[side] = f"{px}px {css_style} {bcol}"
    return out


def _detect_dominant_dir(text: str) -> Optional[str]:
    for ch in text:
        if _ARABIC_CHAR_RE.match(ch):
            return "rtl"
        if _LATIN_CHAR_RE.match(ch):
            return "ltr"
    return None


def _split_bidi_segments(text: str, para_dir: str, explicit_run_rtl: Optional[bool]) -> str:
    """Renders text with BiDi isolation (<bdi>) for embedded opposite-script spans so punctuation never jumps."""
    if not text:
        return ""
    if explicit_run_rtl is True:
        if para_dir != "rtl":
            return f'<bdi dir="rtl" style="unicode-bidi: isolate;">{html.escape(text, quote=False)}</bdi>'
        return html.escape(text, quote=False)
    if explicit_run_rtl is False:
        if para_dir == "rtl" and _LATIN_CHAR_RE.search(text) and not _ARABIC_CHAR_RE.search(text):
            return _isolate_latin_core_in_rtl(text)
        return html.escape(text, quote=False)

    # Automatic script segmentation for mixed runs inside one w:r
    if para_dir == "rtl":
        if not _LATIN_CHAR_RE.search(text):
            return html.escape(text, quote=False)
        # If purely Latin + internal connectors (no Arabic), isolate core Latin phrase while keeping outer boundary punctuation in RTL flow
        if not _ARABIC_CHAR_RE.search(text):
            return _isolate_latin_core_in_rtl(text)
        # Mixed Arabic + Latin in one run: isolate each Latin/digit phrase
        parts: List[str] = []
        pos = 0
        for m in re.finditer(r"[A-Za-zÀ-ÖØ-öø-ÿ][A-Za-zÀ-ÖØ-öø-ÿ0-9\s\-–/.,'\"()]*[A-Za-zÀ-ÖØ-öø-ÿ0-9]|[A-Za-zÀ-ÖØ-öø-ÿ]+", text):
            if m.start() > pos:
                parts.append(html.escape(text[pos:m.start()], quote=False))
            seg = m.group(0)
            parts.append(f'<bdi dir="ltr" style="unicode-bidi: isolate;">{html.escape(seg, quote=False)}</bdi>')
            pos = m.end()
        if pos < len(text):
            parts.append(html.escape(text[pos:], quote=False))
        return "".join(parts)

    # para_dir == "ltr"
    if not _ARABIC_CHAR_RE.search(text):
        return html.escape(text, quote=False)
    parts = []
    pos = 0
    for m in re.finditer(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF]+(?:[\s\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF،؛؟.!()\-]*[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFF])?", text):
        if m.start() > pos:
            parts.append(html.escape(text[pos:m.start()], quote=False))
        seg = m.group(0)
        parts.append(f'<bdi dir="rtl" style="unicode-bidi: isolate;">{html.escape(seg, quote=False)}</bdi>')
        pos = m.end()
    if pos < len(text):
        parts.append(html.escape(text[pos:], quote=False))
    return "".join(parts)


def _isolate_latin_core_in_rtl(text: str) -> str:
    m = re.match(r"^([\s:.,;!?()\[\]\"'«»„“‚‘—–-]*)(.*?)([\s:.,;!?()\[\]\"'«»„“‚‘—–-]*)$", text, re.DOTALL)
    if not m or not m.group(2):
        return html.escape(text, quote=False)
    lead, core, trail = m.group(1), m.group(2), m.group(3)
    return (
        f"{html.escape(lead, quote=False)}"
        f'<bdi dir="ltr" style="unicode-bidi: isolate;">{html.escape(core, quote=False)}</bdi>'
        f"{html.escape(trail, quote=False)}"
    )


def _render_run_el(
    r_el: ET.Element,
    resolver: _DocxThemeAndStyles,
    para_rpr_layers: List[Optional[ET.Element]],
    para_dir: str,
    dark_parent_bg: bool = False,
) -> str:
    rpr = r_el.find(_w("rPr"))
    layers: List[Optional[ET.Element]] = [resolver.default_rpr] + para_rpr_layers
    if rpr is not None:
        r_style = rpr.find(_w("rStyle"))
        if r_style is not None:
            rsid = _attr_w(r_style, "val", "")
            for st in resolver.style_chain(rsid):
                layers.append(st.find(_w("rPr")))
        layers.append(rpr)
    eff = _merge_props(layers, resolver, "r")

    inner_parts: List[str] = []
    for child in list(r_el):
        local = child.tag.split("}")[-1]
        if local == "rPr":
            continue
        if local == "t":
            txt = child.text or ""
            if txt:
                inner_parts.append(_split_bidi_segments(txt, para_dir, eff.get("rtl")))
        elif local == "br":
            btype = _attr_w(child, "type", "").lower()
            if btype == "page":
                inner_parts.append('<hr class="docx-page-break">')
            else:
                inner_parts.append("<br>")
        elif local == "cr":
            inner_parts.append("<br>")
        elif local == "tab":
            inner_parts.append(" &emsp; ")
        elif local == "noBreakHyphen":
            inner_parts.append("&#8209;")
        elif local == "softHyphen":
            inner_parts.append("")
        elif local == "sym":
            ch_hex = _attr_w(child, "char", "")
            if re.match(r"^[0-9a-fA-F]{2,4}$", ch_hex):
                try:
                    inner_parts.append(html.escape(chr(int(ch_hex, 16)), quote=False))
                except Exception:
                    pass
        elif local in ("drawing", "pict"):
            img_html = _render_embedded_image(child, resolver)
            if img_html:
                inner_parts.append(img_html)

    content = "".join(inner_parts)
    if not content:
        return ""

    styles: List[str] = []
    data_attrs: List[str] = []
    bg_color = eff.get("highlight") or eff.get("bg") or ""
    is_hl = bool(eff.get("highlight"))
    if bg_color:
        styles.append(f"background-color: {bg_color}")
        if is_hl:
            styles.append("padding: 0 2px")
            styles.append("border-radius: 2px")
            hl_tag_val = str(eff.get("highlight_name") or "1").strip().lower()
            data_attrs.append(f'data-docx-hl="{html.escape(hl_tag_val, quote=True)}"')
        else:
            data_attrs.append('data-docx-bg="1"')

    text_color = eff.get("color") or ""
    if text_color:
        styles.append(f"color: {text_color}")
        data_attrs.append('data-docx-color="1"')
    elif bg_color and _relative_luminance(bg_color) < 0.36:
        styles.append("color: #ffffff")
        data_attrs.append('data-docx-color="1"')
    elif dark_parent_bg and not bg_color:
        styles.append("color: #ffffff")
        data_attrs.append('data-docx-color="1"')

    if eff.get("bold") is True:
        styles.append("font-weight: 700")
    elif eff.get("bold") is False:
        styles.append("font-weight: 400")
    if eff.get("italic") is True:
        styles.append("font-style: italic")
    decos: List[str] = []
    if eff.get("underline"):
        decos.append("underline")
    if eff.get("strike") or eff.get("dstrike"):
        decos.append("line-through")
    if decos:
        styles.append(f"text-decoration: {' '.join(decos)}")
    if eff.get("font_pt"):
        styles.append(f"font-size: {eff['font_pt']}pt")
    if eff.get("font_family"):
        styles.append(f"font-family: '{eff['font_family']}', inherit")

    out = content
    va = eff.get("vert_align", "")
    if va == "superscript":
        out = f"<sup>{out}</sup>"
    elif va == "subscript":
        out = f"<sub>{out}</sub>"

    if styles or data_attrs:
        tag_name = "mark" if is_hl else "span"
        cls_attr = ' class="docx-run-hl"' if is_hl else ""
        style_attr = f' style="{"; ".join(styles)}"' if styles else ""
        d_attr = (" " + " ".join(data_attrs)) if data_attrs else ""
        return f"<{tag_name}{cls_attr}{d_attr}{style_attr}>{out}</{tag_name}>"
    return out


def _render_embedded_image(container_el: ET.Element, resolver: _DocxThemeAndStyles) -> str:
    rid = ""
    blip = container_el.find(f".//{_qn(_A_NS, 'blip')}")
    if blip is not None:
        rid = str(blip.attrib.get(_qn(_R_NS, "embed"), "") or blip.attrib.get(_qn(_R_NS, "link"), "")).strip()
    if not rid:
        imdata = container_el.find(f".//{_qn(_V_NS, 'imagedata')}")
        if imdata is not None:
            rid = str(imdata.attrib.get(_qn(_R_NS, "id"), "")).strip()
    if not rid or rid not in resolver.media_data_uris:
        return ""
    src = resolver.media_data_uris[rid]
    width_css = ""
    extent = container_el.find(f".//{_qn('http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing', 'extent')}")
    if extent is not None:
        cx = extent.attrib.get("cx", "")
        if cx.isdigit() and int(cx) > 0:
            px = max(16, min(900, round(int(cx) / 9525.0)))
            width_css = f' style="max-width: 100%; width: {px}px"'
    return f'<img src="{html.escape(src, quote=True)}" alt="Word image"{width_css}>'


def _collect_paragraph_raw_text(p_el: ET.Element) -> str:
    texts: List[str] = []
    for node in p_el.iter():
        local = node.tag.split("}")[-1]
        if local == "del":
            continue
        if local == "t" and node.text:
            texts.append(node.text)
    return "".join(texts)


def _render_paragraph_children(
    p_el: ET.Element,
    resolver: _DocxThemeAndStyles,
    para_rpr_layers: List[Optional[ET.Element]],
    para_dir: str,
    dark_parent_bg: bool = False,
) -> str:
    out: List[str] = []

    def _walk_inline(node: ET.Element) -> None:
        for ch in list(node):
            local = ch.tag.split("}")[-1]
            if local in ("pPr", "del", "bookmarkStart", "bookmarkEnd", "proofErr", "rPr"):
                continue
            if local == "r":
                out.append(_render_run_el(ch, resolver, para_rpr_layers, para_dir, dark_parent_bg=dark_parent_bg))
            elif local == "hyperlink":
                rid = str(ch.attrib.get(_qn(_R_NS, "id"), "")).strip()
                anchor = _attr_w(ch, "anchor", "").strip()
                href = ""
                if rid and rid in resolver.rels:
                    rtype, target, mode = resolver.rels[rid]
                    if rtype == "hyperlink" and target.lower().startswith(("http://", "https://")):
                        href = target
                elif anchor and _SAFE_ID_RE.match(anchor):
                    href = f"#{anchor}"
                link_inner: List[str] = []
                for sub in ch.findall(_w("r")):
                    link_inner.append(_render_run_el(sub, resolver, para_rpr_layers, para_dir, dark_parent_bg=dark_parent_bg))
                inner_html = "".join(link_inner)
                if href and inner_html:
                    out.append(f'<a href="{html.escape(href, quote=True)}">{inner_html}</a>')
                else:
                    out.append(inner_html)
            elif local == "sdt":
                sdt_c = ch.find(_w("sdtContent"))
                if sdt_c is not None:
                    _walk_inline(sdt_c)
            elif local in ("ins", "smartTag", "fldSimple"):
                _walk_inline(ch)

    _walk_inline(p_el)
    return "".join(out)


def _render_paragraph_el(
    p_el: ET.Element,
    resolver: _DocxThemeAndStyles,
    sect_bidi: bool = False,
    in_table_cell: bool = False,
    parent_dark_bg: bool = False,
) -> Tuple[str, Optional[Tuple[str, bool]]]:
    """Returns (html_str, list_info=(num_id, is_ordered) or None)."""
    ppr = p_el.find(_w("pPr"))
    style_id = resolver.default_para_style_id
    if ppr is not None:
        ps_el = ppr.find(_w("pStyle"))
        if ps_el is not None:
            sid = _attr_w(ps_el, "val", "").strip()
            if sid:
                style_id = sid

    style_chain = resolver.style_chain(style_id)
    ppr_layers: List[Optional[ET.Element]] = [resolver.default_ppr] + [st.find(_w("pPr")) for st in style_chain] + [ppr]
    rpr_layers: List[Optional[ET.Element]] = [st.find(_w("rPr")) for st in style_chain]
    if ppr is not None and ppr.find(_w("rPr")) is not None:
        rpr_layers.append(ppr.find(_w("rPr")))

    eff_p = _merge_props(ppr_layers, resolver, "p")
    raw_text = _collect_paragraph_raw_text(p_el)
    dom_dir = _detect_dominant_dir(raw_text)

    if eff_p.get("bidi") is True:
        para_dir = "rtl"
    elif eff_p.get("bidi") is False:
        para_dir = "ltr"
    elif sect_bidi and dom_dir != "ltr":
        para_dir = "rtl"
    elif dom_dir == "rtl":
        para_dir = "rtl"
    else:
        para_dir = "ltr"

    jc = eff_p.get("jc", "")
    jc_map = {
        "left": "left",
        "right": "right",
        "center": "center",
        "both": "justify",
        "distribute": "justify",
        "start": "start",
        "end": "end",
    }
    text_align = jc_map.get(jc, "right" if para_dir == "rtl" else "left")

    bg_color = eff_p.get("bg", "")
    dark_bg = (bool(bg_color) and _relative_luminance(bg_color) < 0.36) or (not bg_color and parent_dark_bg)

    inner_html = _render_paragraph_children(p_el, resolver, rpr_layers, para_dir, dark_parent_bg=dark_bg)
    if not inner_html.strip():
        inner_html = "&nbsp;" if not in_table_cell else ""
        if not inner_html:
            return "", None

    num_info: Optional[Tuple[str, bool]] = None
    if ppr is not None:
        num_pr = ppr.find(_w("numPr"))
        if num_pr is not None:
            nid_el = num_pr.find(_w("numId"))
            ilvl_el = num_pr.find(_w("ilvl"))
            nid = _attr_w(nid_el, "val", "")
            ilvl = _attr_w(ilvl_el, "val", "0")
            if nid and nid != "0":
                num_info = (nid, resolver.is_ordered_list(nid, ilvl))

    heading_lvl = None
    if not num_info:
        heading_lvl = resolver.heading_level_for_style(style_id) or eff_p.get("outline_lvl")

    if num_info:
        tag = "li"
    elif heading_lvl and 1 <= heading_lvl <= 6:
        tag = f"h{heading_lvl}"
    else:
        tag = "p"

    styles: List[str] = [f"text-align: {text_align}"]
    data_attrs: List[str] = []
    if bg_color:
        styles.append(f"background-color: {bg_color}")
        styles.append("padding: 7px 11px")
        styles.append("border-radius: 5px")
        data_attrs.append('data-docx-bg="1"')
        if dark_bg:
            styles.append("color: #ffffff")
            data_attrs.append('data-docx-color="1"')

    borders = eff_p.get("borders") or {}
    has_box_bdr = False
    for side in ("top", "bottom", "left", "right"):
        if side in borders and borders[side] != "none":
            styles.append(f"border-{side}: {borders[side]}")
            has_box_bdr = True
    if has_box_bdr and not bg_color:
        styles.append("padding: 6px 10px")

    if not in_table_cell:
        if "sp_before" in eff_p and str(eff_p["sp_before"]).isdigit():
            pt = round(int(eff_p["sp_before"]) / 20.0, 1)
            styles.append(f"margin-top: {min(48, pt)}pt")
        if "sp_after" in eff_p and str(eff_p["sp_after"]).isdigit():
            pt = round(int(eff_p["sp_after"]) / 20.0, 1)
            styles.append(f"margin-bottom: {min(48, pt)}pt")
    else:
        styles.append("margin-top: 0")
        styles.append("margin-bottom: 3pt")

    if "ind_left" in eff_p and str(eff_p["ind_left"]).lstrip("-").isdigit():
        pt = max(0.0, round(int(eff_p["ind_left"]) / 20.0, 1))
        if pt > 0:
            styles.append(f"margin-inline-start: {min(120, pt)}pt")
    elif "ind_start" in eff_p and str(eff_p["ind_start"]).lstrip("-").isdigit():
        pt = max(0.0, round(int(eff_p["ind_start"]) / 20.0, 1))
        if pt > 0:
            styles.append(f"margin-inline-start: {min(120, pt)}pt")

    d_attr = (" " + " ".join(data_attrs)) if data_attrs else ""
    style_attr = f' style="{"; ".join(styles)}"' if styles else ""
    return f'<{tag} dir="{para_dir}"{d_attr}{style_attr}>{inner_html}</{tag}>', num_info


def _render_table_el(
    tbl_el: ET.Element,
    resolver: _DocxThemeAndStyles,
    sect_bidi: bool = False,
) -> str:
    tbl_pr = tbl_el.find(_w("tblPr"))
    tbl_style_id = ""
    if tbl_pr is not None:
        ts_el = tbl_pr.find(_w("tblStyle"))
        tbl_style_id = _attr_w(ts_el, "val", "") if ts_el is not None else ""

    tbl_borders_layers: List[Optional[ET.Element]] = []
    tbl_shd_el: Optional[ET.Element] = None
    tbl_bidi = False
    for st in resolver.style_chain(tbl_style_id):
        st_tbl_pr = st.find(_w("tblPr"))
        if st_tbl_pr is not None:
            if st_tbl_pr.find(_w("tblBorders")) is not None:
                tbl_borders_layers.append(st_tbl_pr.find(_w("tblBorders")))
            if st_tbl_pr.find(_w("shd")) is not None:
                tbl_shd_el = st_tbl_pr.find(_w("shd"))
            if st_tbl_pr.find(_w("bidiVisual")) is not None:
                tbl_bidi = bool(_bool_prop(st_tbl_pr.find(_w("bidiVisual"))))
    if tbl_pr is not None:
        if tbl_pr.find(_w("tblBorders")) is not None:
            tbl_borders_layers.append(tbl_pr.find(_w("tblBorders")))
        if tbl_pr.find(_w("shd")) is not None:
            tbl_shd_el = tbl_pr.find(_w("shd"))
        if tbl_pr.find(_w("bidiVisual")) is not None:
            tbl_bidi = bool(_bool_prop(tbl_pr.find(_w("bidiVisual"))))

    tbl_borders: Dict[str, str] = {}
    for b_el in tbl_borders_layers:
        tbl_borders.update(_extract_borders(b_el, resolver, ("top", "bottom", "left", "right", "insideH", "insideV")))

    default_cell_border = "1px solid #cbd5e1"
    if tbl_borders.get("insideH") == "none" and tbl_borders.get("insideV") == "none" and tbl_borders.get("top") == "none":
        default_cell_border = ""

    tbl_bg = _extract_shd_color(tbl_shd_el, resolver)

    # First pass: collect rows and resolve gridSpan + vMerge (rowspan)
    raw_rows = tbl_el.findall(_w("tr"))
    if not raw_rows:
        return ""

    grid_rows: List[Dict[str, Any]] = []
    active_vmerge: Dict[int, Dict[str, Any]] = {}  # col_idx -> anchor cell dict

    for r_el in raw_rows:
        tr_pr = r_el.find(_w("trPr"))
        is_header = bool(tr_pr is not None and tr_pr.find(_w("tblHeader")) is not None)
        row_cells: List[Optional[Dict[str, Any]]] = []
        col_cursor = 0
        for tc_el in r_el.findall(_w("tc")):
            tc_pr = tc_el.find(_w("tcPr"))
            span = 1
            if tc_pr is not None:
                gs = tc_pr.find(_w("gridSpan"))
                if gs is not None:
                    gval = _attr_w(gs, "val", "1")
                    if gval.isdigit() and int(gval) >= 1:
                        span = int(gval)
            vm_el = tc_pr.find(_w("vMerge")) if tc_pr is not None else None
            if vm_el is not None:
                vm_val = _attr_w(vm_el, "val", "").lower()
                if vm_val == "restart":
                    cell_dict: Dict[str, Any] = {
                        "tc": tc_el,
                        "colspan": span,
                        "rowspan": 1,
                        "is_header": is_header,
                        "col_start": col_cursor,
                    }
                    row_cells.append(cell_dict)
                    for ci in range(col_cursor, col_cursor + span):
                        active_vmerge[ci] = cell_dict
                else:
                    anchor = active_vmerge.get(col_cursor)
                    if anchor is not None:
                        anchor["rowspan"] += 1
                    row_cells.append(None)
            else:
                for ci in range(col_cursor, col_cursor + span):
                    active_vmerge.pop(ci, None)
                cell_dict = {
                    "tc": tc_el,
                    "colspan": span,
                    "rowspan": 1,
                    "is_header": is_header,
                    "col_start": col_cursor,
                }
                row_cells.append(cell_dict)
            col_cursor += span
        grid_rows.append({"cells": row_cells, "is_header": is_header})

    total_rows = len(grid_rows)
    row_htmls: List[str] = []
    for r_idx, r_obj in enumerate(grid_rows):
        cells_html: List[str] = []
        for c_obj in r_obj["cells"]:
            if c_obj is None:
                continue
            tc_el = c_obj["tc"]
            tc_pr = tc_el.find(_w("tcPr"))
            cell_bg = ""
            cell_borders: Dict[str, str] = {}
            valign = "top"
            if tc_pr is not None:
                cell_bg = _extract_shd_color(tc_pr.find(_w("shd")), resolver)
                cb = tc_pr.find(_w("tcBorders"))
                if cb is not None:
                    cell_borders = _extract_borders(cb, resolver, ("top", "bottom", "left", "right"))
                va_el = tc_pr.find(_w("vAlign"))
                if va_el is not None:
                    vv = _attr_w(va_el, "val", "top").lower()
                    if vv in ("top", "middle", "center", "bottom"):
                        valign = "middle" if vv in ("middle", "center") else vv

            eff_bg = cell_bg or tbl_bg
            dark_cell_bg = bool(eff_bg) and _relative_luminance(eff_bg) < 0.36

            inner_blocks: List[str] = []
            for p_el in tc_el.findall(_w("p")):
                p_html, _ = _render_paragraph_el(
                    p_el,
                    resolver,
                    sect_bidi=(sect_bidi or tbl_bidi),
                    in_table_cell=True,
                    parent_dark_bg=dark_cell_bg,
                )
                if p_html:
                    inner_blocks.append(p_html)
            for sub_tbl in tc_el.findall(_w("tbl")):
                st_html = _render_table_el(sub_tbl, resolver, sect_bidi=(sect_bidi or tbl_bidi))
                if st_html:
                    inner_blocks.append(st_html)

            cell_content = "".join(inner_blocks) or "&nbsp;"
            c_styles: List[str] = [f"vertical-align: {valign}", "padding: 7px 10px"]
            c_data: List[str] = []
            if eff_bg:
                c_styles.append(f"background-color: {eff_bg}")
                c_data.append('data-docx-bg="1"')
                if dark_cell_bg:
                    c_styles.append("color: #ffffff")
                    c_data.append('data-docx-color="1"')
            else:
                c_styles.append("background-color: transparent")

            # Resolve cell borders cleanly against table borders
            for side in ("top", "bottom", "left", "right"):
                b_val = cell_borders.get(side)
                if not b_val:
                    if side == "top":
                        b_val = tbl_borders.get("top" if r_idx == 0 else "insideH")
                    elif side == "bottom":
                        b_val = tbl_borders.get("bottom" if r_idx + c_obj["rowspan"] >= total_rows else "insideH")
                    elif side == "left":
                        b_val = tbl_borders.get("left" if c_obj["col_start"] == 0 else "insideV")
                    elif side == "right":
                        b_val = tbl_borders.get("right") or tbl_borders.get("insideV")
                if not b_val and default_cell_border:
                    b_val = default_cell_border
                if b_val and b_val != "none":
                    c_styles.append(f"border-{side}: {b_val}")
                elif b_val == "none":
                    c_styles.append(f"border-{side}: none")

            tag = "th" if c_obj["is_header"] else "td"
            attrs_list = []
            if c_obj["colspan"] > 1:
                attrs_list.append(f'colspan="{c_obj["colspan"]}"')
            if c_obj["rowspan"] > 1:
                attrs_list.append(f'rowspan="{c_obj["rowspan"]}"')
            attrs_list.extend(c_data)
            attrs_list.append(f'style="{"; ".join(c_styles)}"')
            cells_html.append(f"<{tag} {' '.join(attrs_list)}>{cell_content}</{tag}>")
        row_htmls.append(f"<tr>{''.join(cells_html)}</tr>")

    tbl_dir_attr = ' dir="rtl"' if tbl_bidi else ""
    return (
        f'<table{tbl_dir_attr} style="width: 100%; border-collapse: collapse; margin: 12px 0">'
        f"<tbody>{''.join(row_htmls)}</tbody></table>"
    )


def convert_docx_to_styled_html(file_path: Path) -> str:
    """Converts a .docx file to high-fidelity sanitized HTML directly from OOXML XML.

    Preserves Word highlights, paragraph/cell shading, font colors, borders,
    merged cells, lists, images, and Arabic RTL / German LTR BiDi direction.
    """
    try:
        with zipfile.ZipFile(file_path, "r") as zf:
            doc_xml = zf.read("word/document.xml")
            doc_root = ET.fromstring(doc_xml)
            resolver = _DocxThemeAndStyles(zf)
    except Exception as exc:
        logger.warning("OOXML read failed for %s: %s", file_path.name, exc)
        raise ValueError("تعذر قراءة ملف Word (.docx). تأكد من أن الملف سليم وغير تالف.") from exc

    body = doc_root.find(_w("body"))
    if body is None:
        return ""

    sect_pr = body.find(_w("sectPr"))
    sect_bidi = bool(sect_pr is not None and sect_pr.find(_w("bidi")) is not None and _bool_prop(sect_pr.find(_w("bidi"))) is not False)

    out_blocks: List[str] = []
    open_list: Optional[Tuple[str, bool]] = None  # (num_id, is_ordered)

    def _close_list() -> None:
        nonlocal open_list
        if open_list is not None:
            out_blocks.append("</ol>" if open_list[1] else "</ul>")
            open_list = None

    def _walk_body(container: ET.Element) -> None:
        nonlocal open_list
        for ch in list(container):
            local = ch.tag.split("}")[-1]
            if local == "p":
                p_html, num_info = _render_paragraph_el(ch, resolver, sect_bidi=sect_bidi)
                if not p_html:
                    continue
                if num_info is not None:
                    if open_list is None or open_list != num_info:
                        _close_list()
                        tag_list = "ol" if num_info[1] else "ul"
                        out_blocks.append(f"<{tag_list}>")
                        open_list = num_info
                    out_blocks.append(p_html)
                else:
                    _close_list()
                    out_blocks.append(p_html)
            elif local == "tbl":
                _close_list()
                t_html = _render_table_el(ch, resolver, sect_bidi=sect_bidi)
                if t_html:
                    out_blocks.append(t_html)
            elif local == "sdt":
                sdt_c = ch.find(_w("sdtContent"))
                if sdt_c is not None:
                    _walk_body(sdt_c)

    _walk_body(body)
    _close_list()

    raw_html = "".join(out_blocks)
    cleaned = sanitize_docx_html(raw_html, preserve_safe_styles=True)
    if not cleaned:
        return ""
    return f'<div class="docx-fidelity-doc" data-docx-render="v2">{cleaned}</div>'
