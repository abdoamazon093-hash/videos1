import json
import logging
import re
import time
from typing import Any, Dict, List, Optional
from google import genai
from google.genai import types
from app.config import GEMINI_API_KEY
from app.services.gemini_keys import (
    generate_with_key_rotation,
    parse_configured_keys,
)

logger = logging.getLogger("usage_analyzer")

USAGE_SCHEMA_VERSION = 7
VALID_FREQUENCIES = {"daily", "medium", "rare"}
VALID_CONTEXTS = {"street", "work", "news_politics", "literary", "technical"}
VALID_POS = {"noun", "verb", "adjective", "phrase"}
VALID_STREET_MODES = {"original_is_natural", "both_fine", "street_preferred"}
CANDIDATE_MODELS = ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite"]

_ARABIC_RE = re.compile(r"[\u0600-\u06FF]")
_FOREIGN_SCRIPT_RE = re.compile(r"[^\u0000-\u024F\u0600-\u06FF\u2000-\u206F\s]")

POS_AR: Dict[str, str] = {
    "noun": "اسم",
    "verb": "فعل",
    "adjective": "صفة",
    "phrase": "تعبير",
}

GRAMMAR_AR_MAP: Dict[str, str] = {
    "accusative": "مفعول به (+A)",
    "dative": "داتيف (+D)",
    "genitive": "مضاف إليه (+G)",
    "nominative": "مرفوع (+N)",
    "noun": "اسم",
    "verb": "فعل",
    "adjective": "صفة",
    "phrase": "تعبير",
}

WORK_LABEL_DEFAULT = "💼 العمل:"
STREET_LABEL_DEFAULT = "🗣️ الشارع:"

_CONJUGATED_PRONOUN_OR_VERB_RE = re.compile(
    r"(?:^|[\s/])(ich|du|er|sie|wir|ihr|mir|dir|ihm|uns|euch|sieht|steht|kriegt|kriege|meldet|macht|gehe|geht|habe|bist|ist|kann|muss|will|soll|mag)(?:$|[\s/.,!?])",
    re.IGNORECASE,
)
_ENGLISH_LEAK_RE = re.compile(
    r"\b(noun|verb|adjective|phrase|accusative|dative|genitive|nominative)\b",
    re.IGNORECASE,
)
_WARNING_PREFIX_RE = re.compile(
    r"^(?:⚠️\s*)?(?:تنبيه\s*المعنى|فرق\s*المعنى|تنبيه\s*هام|تنبيه|ملاحظة|تحذير)\s*[:：\-–—]\s*",
    re.IGNORECASE,
)

_BANNED_GENERIC_NOTES = {
    "مفردة شائعة في الحياة اليومية.",
    "مفردة شائعة في الحياة اليومية",
    "كلمة مستخدمة في اللغة الألمانية.",
    "كلمة مستخدمة في اللغة الألمانية",
    "تُستخدم بكثرة في العمل والمواقف الرسمية.",
    "تُستخدم بكثرة في العمل والمواقف الرسمية",
    "كلمة متداولة في الحياة اليومية والعمل.",
    "كلمة متداولة في الحياة اليومية والعمل",
    "تعبير عملي شائع في المحادثات اليومية.",
    "تعبير عملي شائع في المحادثات اليومية",
}

_BANNED_PREPOSITIONS = {"ohne", "none", "null", "بدون", "n/a", "-", "kein", "keine"}
_META_EXAMPLE_SIGNATURES = (
    "In aktuellen Diskussionen spielt der Ausdruck",
    "Im Berufsalltag und im Studium begegnet man",
    "Für die B2-Prüfung sollte man",
)


def has_arabic_chars(text: Any) -> bool:
    """Returns True if text contains any Arabic Unicode characters."""
    return bool(_ARABIC_RE.search(str(text or "")))


def has_foreign_script(text: Any) -> bool:
    """Returns True if text contains unexpected non-German/non-Arabic scripts (e.g. CJK, Thai, Georgian)."""
    return bool(_FOREIGN_SCRIPT_RE.search(str(text or "")))


def _localize_arabic_terms(text: Any) -> str:
    """Replaces accidental raw English POS/case words with clean Arabic/German-notation equivalents."""
    s = str(text or "").strip()
    if not s:
        return ""
    s = _ENGLISH_LEAK_RE.sub(lambda m: GRAMMAR_AR_MAP.get(m.group(1).lower(), m.group(1)), s)
    return re.sub(r"\s+", " ", s).strip()


def _strip_warning_prefix(text: Any) -> Optional[str]:
    """Strips repeated leading warning prefixes like 'تنبيه:' or 'تنبيه المعنى:'."""
    s = _localize_arabic_terms(text)
    if not s or s.lower() in ("null", "none", "-", "n/a"):
        return None
    while True:
        cleaned = _WARNING_PREFIX_RE.sub("", s).strip()
        if cleaned == s:
            break
        s = cleaned
    if not s or not has_arabic_chars(s) or has_foreign_script(s):
        return None
    words = s.split()
    if len(words) > 16:
        s = " ".join(words[:16])
    return s


def _has_embedded_german_sentence(text: Any) -> bool:
    """Detects full multi-word German sentences stuffed inside Arabic usage explanations."""
    s = str(text or "").strip()
    if not s:
        return False
    if re.search(r"(?:^|[:：]\s*)[A-ZÄÖÜ][a-zäöüß]+(?:\s+[A-Za-zÄÖÜäöüß]+){3,}[.!?]?", s):
        return True
    if re.search(r"[A-Za-zÄÖÜäöüß]+(?:\s+[A-Za-zÄÖÜäöüß]+){4,}", s):
        return True
    return False


def _is_banned_generic_note(note: Any) -> bool:
    s = str(note or "").strip()
    if not s or not has_arabic_chars(s) or has_foreign_script(s):
        return True
    normalized = s.rstrip(".!؟، ").strip()
    return s in _BANNED_GENERIC_NOTES or normalized in {x.rstrip(".!؟، ").strip() for x in _BANNED_GENERIC_NOTES}


def infer_headword_pos(word: Any) -> str:
    """Infers coarse POS (noun|verb|adjective|phrase) from a German headword."""
    clean = re.sub(r"\+\s*(?:AKK|DAT|GEN|A|D|G)\b", "", str(word or ""), flags=re.IGNORECASE).strip()
    clean = re.split(r"[,;(]", clean)[0].strip()
    if not clean:
        return "phrase"
    low = clean.lower()
    if low.startswith(("der ", "die ", "das ", "ein ", "eine ")):
        return "noun"
    tokens = [t for t in clean.replace("/", "").split() if t]
    if not tokens:
        return "phrase"
    if len(tokens) == 1:
        tok = tokens[0]
        if re.match(r"^[A-ZÄÖÜ]", tok):
            return "noun"
        if tok.lower().endswith(("en", "ern", "eln", "sein", "tun")):
            return "verb"
        return "adjective"
    if len(tokens) == 2 and tokens[0].lower() == "sich" and tokens[1].lower().endswith(("en", "ern", "eln")):
        return "verb"
    return "phrase"


def _norm_headword_token(raw: Any) -> str:
    """Normalizes a German headword or candidate alternative for self-repetition comparison."""
    s = str(raw or "").strip()
    if not s:
        return ""
    s = re.sub(r"\([^)]*\)", " ", s)
    s = re.sub(r"\+\s*(?:AKK|DAT|GEN|A|D|G)\b", " ", s, flags=re.IGNORECASE)
    s = s.replace("/", "")
    s = re.sub(r"[,;!?.\"'«»]", " ", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    s = re.sub(r"^(?:der|die|das|ein|eine|sich|etwas|jemanden|jemandem|jemand)\s+", "", s)
    return s.strip()


def _token_looks_like_noun(tok: str) -> bool:
    clean = tok.strip()
    if not clean:
        return False
    low = clean.lower()
    if low.startswith(("der ", "die ", "das ", "ein ", "eine ")):
        return True
    words = clean.split()
    if len(words) == 1 and re.match(r"^[A-ZÄÖÜ][a-zäöüß]+$", words[0]) and words[0].lower() not in ("k.o.",):
        return True
    return False


def _token_looks_like_verb_infinitive(tok: str) -> bool:
    clean = re.sub(r"\([^)]*\)", "", tok or "").strip()
    if not clean or "..." in clean or "…" in clean:
        return False
    words = [w for w in clean.lower().split() if w]
    if not words or _CONJUGATED_PRONOUN_OR_VERB_RE.search(clean):
        return False
    if len(words) >= 3 and words[0] == words[-1]:
        return False
    last = words[-1]
    return last.endswith(("en", "ern", "eln")) or last in ("sein", "tun")


def _token_looks_like_verb_or_clause(tok: str) -> bool:
    clean = tok.strip()
    if not clean:
        return False
    low = clean.lower()
    if low.startswith("sich ") or "..." in low or "…" in low:
        return True
    words = low.split()
    if len(words) == 1 and words[0].endswith(("en", "ern", "eln", "sein", "tun")) and re.match(r"^[a-zäöüß]", clean):
        return True
    if len(words) >= 2 and re.match(r"^[a-zäöüß]", clean):
        if any(w.endswith(("en", "ern", "eln", "t", "st")) for w in words):
            return True
    return False


_SWAP_GRAMMAR_IGNORE = {
    "der", "die", "das", "den", "dem", "des",
    "ein", "eine", "einen", "einem", "einer", "eines",
    "kein", "keine", "keinen", "keinem", "keiner",
    "ist", "sind", "war", "hat", "haben", "wird", "werden",
    "zu", "zum", "zur", "im", "am", "ans", "ins", "vom", "beim", "für", "auf", "mit", "von",
}


def is_clean_same_sentence_swap(
    quick_ex: Any,
    swapped_ex: Any,
    headword: str = "",
    alt_word: str = "",
) -> bool:
    """
    Verifies that `swapped_ex` keeps the exact same German sentence structure & non-target
    content words as `quick_ex`, swapping ONLY the target word into `alt_word`.
    """
    q_s = str(quick_ex or "").strip()
    s_s = str(swapped_ex or "").strip()
    if not _looks_like_conjugated_sentence(q_s) or not _looks_like_conjugated_sentence(s_s):
        return False
    if q_s.lower() == s_s.lower():
        return False

    q_tokens = re.findall(r"[A-Za-zÄÖÜäöüß]+", q_s.lower())
    s_tokens = re.findall(r"[A-Za-zÄÖÜäöüß]+", s_s.lower())
    if not q_tokens or not s_tokens:
        return False

    if abs(len(s_tokens) - len(q_tokens)) > 5:
        return False

    head_clean = re.sub(r"\([^)]*\)", " ", str(headword or ""))
    head_clean = re.sub(r"\+\s*(?:AKK|DAT|GEN|A|D|G)\b", " ", head_clean, flags=re.IGNORECASE)
    head_parts = [
        p.lower() for p in re.findall(r"[A-Za-zÄÖÜäöüß]+", head_clean.replace("/", " "))
        if p.lower() not in _SWAP_GRAMMAR_IGNORE and len(p) >= 3
    ]
    # Also include compound suffix / separable verb stem (e.g. aus/helfen -> helfen / hilf)
    head_stems = set()
    for hp in head_parts:
        head_stems.add(hp)
        if len(hp) >= 5:
            head_stems.add(hp[:4])
        for prefix in ("aus", "ab", "an", "auf", "ein", "mit", "nach", "vor", "zu", "be", "ver", "er", "ent"):
            if hp.startswith(prefix) and len(hp) - len(prefix) >= 3:
                head_stems.add(hp[len(prefix):][:4])

    context_words = [
        tok for tok in q_tokens
        if len(tok) >= 4
        and tok not in _SWAP_GRAMMAR_IGNORE
        and not any(tok == hs or (len(hs) >= 4 and hs in tok) or tok.startswith(hs) for hs in head_stems)
    ]

    if context_words:
        missing = 0
        s_set = set(s_tokens)
        for cw in context_words:
            cw_stem = cw[:4]
            found = (cw in s_set) or any(
                st.startswith(cw_stem) or cw.startswith(st[:4])
                for st in s_tokens if len(st) >= 4
            )
            if not found:
                missing += 1
        max_allowed_missing = 0 if len(context_words) <= 5 else 1
        if missing > max_allowed_missing:
            return False

    if _has_broken_v2_swap(q_tokens, s_tokens, alt_word):
        return False

    return True


_VORFELD_PREP_OR_ADV = {
    "im", "am", "an", "auf", "in", "bei", "nach", "vor", "seit", "mit", "für", "um", "zu", "zum", "zur",
    "heute", "gestern", "morgen", "hier", "dort", "jetzt", "dann", "deshalb", "trotzdem", "leider", "manchmal",
    "oft", "eigentlich", "zwar", "vielleicht", "manchmal",
}
_FINITE_V2_VERBS = {
    "ist", "sind", "war", "waren", "hat", "haben", "hatte", "wird", "werden", "wurde",
    "kann", "muss", "soll", "will", "darf", "mag", "bleibt", "kommt", "liegt", "geht",
    "steht", "gibt", "besteht", "gilt", "lässt", "scheint", "heißt", "zeigt", "braucht",
}
_NON_VERB_SUBJ_STARTERS = {
    "jede", "jeder", "jedes", "jedem", "jeden", "alle", "alles", "keine", "kein", "keinen",
    "ein", "eine", "einen", "viel", "viele", "manche", "einige", "dieser", "diese", "dieses",
}
_CLAUSE_SPLIT_CONJ_RE = re.compile(
    r"[,;:]|\b(?:und|oder|aber|denn|sondern|dass|weil|obwohl|wenn|als|während|ob|damit|falls)\b",
    re.IGNORECASE,
)
_DUPLICATE_CONSECUTIVE_WORD_RE = re.compile(r"\b([A-Za-zÄÖÜäöüß]{2,})\s+\1\b", re.IGNORECASE)
_FINITE_AUX_COPULA_WORDS = (
    "ist", "sind", "war", "waren", "bin", "bist", "seid",
    "hat", "haben", "hatte", "hatten", "wird", "werden", "wurde", "wurden",
)


def _has_broken_v2_swap(q_tokens: List[str], s_tokens: List[str], alt_word: str = "") -> bool:
    """Rejects ungrammatical German V2 drops where an adverbial Vorfeld is followed by Subject+Verb (e.g. 'Im heutigen Spiel jede Chance besteht')."""
    if not q_tokens or not s_tokens or q_tokens[0] not in _VORFELD_PREP_OR_ADV:
        return False
    alt_tokens = re.findall(r"[A-Za-zÄÖÜäöüß]+", str(alt_word or "").lower())
    if len(alt_tokens) < 2:
        return False
    # Check first index where tokens diverge while prefix matches
    prefix_len = 0
    while prefix_len < len(q_tokens) and prefix_len < len(s_tokens) and q_tokens[prefix_len] == s_tokens[prefix_len]:
        prefix_len += 1
    if prefix_len == 0 or prefix_len >= len(q_tokens) or prefix_len >= len(s_tokens):
        return False
    if (
        q_tokens[prefix_len] in _FINITE_V2_VERBS
        and s_tokens[prefix_len] == alt_tokens[0]
        and alt_tokens[0] in _NON_VERB_SUBJ_STARTERS
        and any(tok in _FINITE_V2_VERBS for tok in alt_tokens[1:])
    ):
        return True
    return False


_SEP_PREFIXES = (
    "zusammen", "zurück", "weiter", "hinein", "herein", "heraus", "hinaus",
    "vorbei", "voran", "fest", "nach", "auf", "aus", "bei", "ein", "her",
    "hin", "los", "mit", "vor", "weg", "ab", "an", "zu",
)
_MODAL_AUX_TRIGGERS = {
    "kann", "kannst", "können", "könnt", "konnte", "konnten", "könnte", "könntest", "könnten", "könntet",
    "muss", "musst", "müssen", "müsst", "musste", "mussten", "müsste", "müsstest", "müssten", "müsstet",
    "will", "willst", "wollen", "wollt", "wollte", "wollten",
    "soll", "sollst", "sollen", "sollt", "sollte", "solltest", "sollten", "solltet",
    "darf", "darfst", "dürfen", "dürft", "durfte", "durften", "dürfte", "dürftest", "dürften", "dürftet",
    "mag", "magst", "mögen", "mögt", "möchte", "möchtest", "möchten", "möchtet",
    "wird", "werde", "wirst", "werden", "werdet", "würde", "würdest", "würden", "würdet",
    "lasst", "lässt", "lasse", "lassen", "ließ", "ließen",
    "bleibt", "bleiben", "geht", "gehen", "hilft", "helfen", "braucht", "brauchen", "scheint", "scheinen",
}
_PERFECT_TRIGGERS = {
    "habe", "hast", "hat", "haben", "habt", "hatte", "hatten", "hätte", "hätten",
    "bin", "bist", "ist", "sind", "seid", "war", "waren", "wäre", "wären",
    "wird", "werden", "wurde", "wurden", "worden", "sein",
}
_NON_VERB_SEP_FALSE_POSITIVES = {
    "zufrieden", "zusammen", "zuweilen", "zusehends", "einzeln", "einigen", "einzigen", "eigenen",
    "beiden", "mitten", "vorhanden", "abhanden", "vorigen", "weiteren", "weiterhin", "außen",
    "angeln", "ankern", "ahnen", "arbeiten", "antworten", "atmen", "altern", "vorbehalten",
}
_SUBORD_CONJUNCTIONS = {
    "dass", "weil", "obwohl", "ob", "wenn", "als", "während", "bevor",
    "nachdem", "sobald", "damit", "falls", "wo", "wie", "weshalb", "warum",
}


def has_unsplit_separable_verb_error(sentence: Any) -> bool:
    """
    Deterministic validator: rejects German main-clause sentences containing an unsplit
    separable verb infinitive at position 2 without a modal/future/causative/zu trigger
    (e.g. rejects 'Die dunklen Wände aufnehmen viel Licht.' and 'Die Preise absacken heute stark.').
    """
    s = str(sentence or "").strip()
    if not s:
        return False
    clauses = re.split(r"[,;]+|\b(?:und|oder|aber|denn|sondern)\b", s)
    for cl in clauses:
        raw_words = [w for w in cl.strip().split() if w]
        if not raw_words:
            continue
        toks = [re.sub(r"^[^A-Za-zÄÖÜäöüß]+|[^A-Za-zÄÖÜäöüß]+$", "", w) for w in raw_words]
        toks = [t for t in toks if t]
        if len(toks) < 3:
            continue
        lows = [t.lower() for t in toks]
        is_sub = lows[0] in _SUBORD_CONJUNCTIONS
        has_modal = any(l in _MODAL_AUX_TRIGGERS for l in lows)
        has_perf = any(l in _PERFECT_TRIGGERS for l in lows)
        for idx, raw_t in enumerate(toks):
            if not raw_t[0].islower():
                continue
            lt = raw_t.lower()
            if (
                lt in _NON_VERB_SEP_FALSE_POSITIVES
                or lt.endswith("ieren")
                or re.search(r"(?:igen|ischen|lichen|baren|haften|losen|samen|vollen|mäßigen|wertigen|enden)$", lt)
            ):
                continue
            if idx > 0 and lows[idx - 1] == "zu":
                continue
            for p in _SEP_PREFIXES:
                if lt.startswith(p) and len(lt) - len(p) >= 5:
                    rest = lt[len(p):]
                    if re.match(r"^[a-zäöüß]+(?:en|ern|eln)$", rest) and not rest.startswith("zu"):
                        if rest.startswith("ge") and (has_perf or rest not in {"gehen", "gehören", "gelten", "geschehen"}):
                            break
                        is_last = idx == len(toks) - 1
                        if is_last and (is_sub or has_modal):
                            break
                        return True
                    break
    return False


def _looks_like_conjugated_sentence(sentence: Any) -> bool:
    s = str(sentence or "").strip()
    if not s or len(s) < 8 or has_arabic_chars(s) or "..." in s or "…" in s:
        return False
    # Ban dictionary separable-verb slashes (e.g. "ab/weichen", "ab/ weichen") inside example sentences
    if re.search(r"[A-Za-zÄÖÜäöüß]+\s*/\s*[A-Za-zÄÖÜäöüß]*", s):
        return False
    # Reject accidental duplicated consecutive words (e.g. "ist ist")
    if _DUPLICATE_CONSECUTIVE_WORD_RE.search(s):
        return False
    # Reject unsplit separable verb infinitives dropped into main-clause position 2
    if has_unsplit_separable_verb_error(s):
        return False
    if any(sig in s for sig in _META_EXAMPLE_SIGNATURES):
        return False
    words = [w for w in s.split() if w]
    if len(words) < 3 or s[-1] not in ".!?":
        return False
    # Reject duplicated finite copula/auxiliary inside a simple single clause (e.g. "Im heutigen Spiel ist alles ist drin für uns.")
    if not _CLAUSE_SPLIT_CONJ_RE.search(s):
        bare_toks = [re.sub(r"^[^A-Za-zÄÖÜäöüß]+|[^A-Za-zÄÖÜäöüß]+$", "", w).lower() for w in words]
        for aux in _FINITE_AUX_COPULA_WORDS:
            if bare_toks.count(aux) >= 2:
                return False
    return True


_FORMAL_NON_STREET_ALTS = {
    "differieren",
    "divergieren",
    "artikulieren",
    "partizipieren",
}


def sanitize_street_alternative(
    raw_alt: Any,
    headword: str = "",
    headword_pos: Optional[str] = None,
    alt_pos: Optional[str] = None,
) -> Optional[str]:
    """
    Strictly validates `street_alternative` for v6:
    - Pure German base dictionary / infinitive form ONLY (NEVER '...' ellipsis splits or conjugated pronouns/verbs).
    - Allows infinitive idioms like 'es kurz machen'.
    - Never repeats normalized headword or mixes noun/verb across '/'.
    """
    if raw_alt is None:
        return None
    alt_str = str(raw_alt).strip()
    if not alt_str or alt_str.lower() in ("null", "none", "-", "n/a", "لا يوجد"):
        return None
    if has_arabic_chars(alt_str) or has_foreign_script(alt_str):
        return None
    if "..." in alt_str or "…" in alt_str:
        return None

    head_norm = _norm_headword_token(headword)
    head_base_first = head_norm.split()[0] if head_norm else ""

    parts = [p.strip() for p in re.split(r"\s*/\s*", alt_str) if p.strip()]
    kept: List[str] = []
    seen_norms = set()

    for p in parts:
        if has_arabic_chars(p) or has_foreign_script(p) or "not allowed" in p.lower():
            continue
        if "..." in p or "…" in p or _CONJUGATED_PRONOUN_OR_VERB_RE.search(p):
            continue
        toks_low = [w.lower() for w in p.split() if w]
        if toks_low and toks_low[0] == "es" and not (toks_low[-1].endswith(("en", "ern", "eln")) or toks_low[-1] in ("sein", "tun")):
            continue
        if len(toks_low) >= 3 and toks_low[0] == toks_low[-1] and toks_low[0].endswith(("en", "ern", "eln")):
            continue

        p_norm = _norm_headword_token(p)
        if not p_norm or p_norm in _FORMAL_NON_STREET_ALTS:
            continue
        if head_norm and (p_norm == head_norm or (len(parts) == 1 and p_norm == head_base_first)):
            continue
        if p_norm in seen_norms:
            continue
        seen_norms.add(p_norm)
        kept.append(p)
        if len(kept) >= 2:
            break

    if not kept:
        return None

    if len(kept) == 2:
        k0_noun = _token_looks_like_noun(kept[0])
        k1_noun = _token_looks_like_noun(kept[1])
        k0_verb = _token_looks_like_verb_or_clause(kept[0])
        k1_verb = _token_looks_like_verb_or_clause(kept[1])
        if (k0_noun and k1_verb) or (k1_noun and k0_verb):
            target_pos = (alt_pos or headword_pos or "").lower()
            if target_pos == "noun":
                kept = [kept[0]] if k0_noun else [kept[1]]
            elif target_pos == "verb":
                kept = [kept[0]] if k0_verb else [kept[1]]
            else:
                kept = [kept[0]]

    if (alt_pos or "").lower() == "verb" and not all(_token_looks_like_verb_infinitive(k) for k in kept):
        inf_kept = [k for k in kept if _token_looks_like_verb_infinitive(k)]
        if not inf_kept:
            return None
        kept = inf_kept

    return " / ".join(kept)


def _normalize_headword_usage_pct(raw_val: Any) -> Optional[int]:
    if raw_val is None or isinstance(raw_val, bool):
        return None
    try:
        val = int(round(float(raw_val)))
    except Exception:
        return None
    return max(5, min(98, val))


def _original_natural_meta(
    frequency: str,
    context: str,
    spoken_note: str,
    headword_pos: str,
    quick_example: str,
    quick_example_ar: str,
    schema_version: int = USAGE_SCHEMA_VERSION,
    headword_usage_pct: Optional[int] = None,
) -> Dict[str, Any]:
    return {
        "usage_schema_version": schema_version,
        "frequency": frequency,
        "context": context,
        "headword_usage_pct": headword_usage_pct,
        "spoken_note": _localize_arabic_terms(spoken_note),
        "quick_example": quick_example,
        "quick_example_ar": _localize_arabic_terms(quick_example_ar),
        "headword_pos": headword_pos,
        "street_mode": "original_is_natural",
        "street_alternative": None,
        "street_alt_pos": None,
        "street_alt_meaning_ar": None,
        "street_alt_grammar": None,
        "street_alt_preposition": None,
        "street_usage_pct": None,
        "work_vs_street": None,
        "meaning_scope_warning_ar": None,
        "pos_shift_note_ar": None,
        "street_example": None,
        "street_example_ar": None,
    }


def _clean_alt_preposition(raw_prep: Any) -> Optional[str]:
    if raw_prep is None:
        return None
    s = str(raw_prep).strip()
    if not s or s.lower() in _BANNED_PREPOSITIONS:
        return None
    if has_arabic_chars(s) or has_foreign_script(s):
        return None
    first_tok = re.split(r"[\s(+/]", s.lower())[0].strip()
    if first_tok in _BANNED_PREPOSITIONS:
        return None
    return s


def is_usage_meta_valid_v6(meta: Any, word: str = "") -> bool:
    """Strict v6 DB & cache guard: compact Work-vs-Street, mandatory quick_example, zero English grammar leaks or duplicated warnings."""
    if not isinstance(meta, dict):
        return False
    if meta.get("usage_schema_version") != USAGE_SCHEMA_VERSION:
        return False

    note = str(meta.get("spoken_note") or "").strip()
    if _is_banned_generic_note(note) or _ENGLISH_LEAK_RE.search(note):
        return False

    q_de = str(meta.get("quick_example") or "").strip()
    q_ar = str(meta.get("quick_example_ar") or "").strip()
    if not _looks_like_conjugated_sentence(q_de) or has_foreign_script(q_de):
        return False
    if not q_ar or not has_arabic_chars(q_ar) or has_foreign_script(q_ar) or _ENGLISH_LEAK_RE.search(q_ar):
        return False

    mode = str(meta.get("street_mode") or "").strip()
    if mode not in VALID_STREET_MODES:
        return False

    hpos = str(meta.get("headword_pos") or "").strip()
    if hpos not in VALID_POS:
        return False

    hpct = meta.get("headword_usage_pct")
    if hpct is not None and (not isinstance(hpct, int) or isinstance(hpct, bool) or hpct < 5 or hpct > 98):
        return False

    alt = meta.get("street_alternative")
    if mode == "original_is_natural":
        return not (alt is not None and str(alt).strip())

    if not alt or not str(alt).strip():
        return False
    alt_s = str(alt).strip()
    if "..." in alt_s or "…" in alt_s or _CONJUGATED_PRONOUN_OR_VERB_RE.search(alt_s):
        return False
    if has_arabic_chars(alt_s) or has_foreign_script(alt_s):
        return False

    apos = str(meta.get("street_alt_pos") or "").strip()
    if apos not in VALID_POS or apos != hpos:
        return False
    if apos == "verb" and not all(_token_looks_like_verb_infinitive(p) for p in re.split(r"\s*/\s*", alt_s) if p.strip()):
        return False

    if word and not sanitize_street_alternative(alt_s, word, hpos, apos):
        return False

    parts = [p.strip() for p in re.split(r"\s*/\s*", alt_s) if p.strip()]
    if len(parts) >= 2:
        if (_token_looks_like_noun(parts[0]) and _token_looks_like_verb_or_clause(parts[1])) or (
            _token_looks_like_noun(parts[1]) and _token_looks_like_verb_or_clause(parts[0])
        ):
            return False

    meaning_ar = str(meta.get("street_alt_meaning_ar") or "").strip()
    grammar_ar = str(meta.get("street_alt_grammar") or "").strip()
    if not meaning_ar or not has_arabic_chars(meaning_ar) or has_foreign_script(meaning_ar):
        return False
    if not grammar_ar or not has_arabic_chars(grammar_ar) or has_foreign_script(grammar_ar) or _ENGLISH_LEAK_RE.search(grammar_ar):
        return False

    prep_val = meta.get("street_alt_preposition")
    if prep_val is not None and _clean_alt_preposition(prep_val) is None:
        return False

    pct = meta.get("street_usage_pct")
    if not isinstance(pct, int) or pct < 1 or pct > 100:
        return False
    if mode == "street_preferred" and pct < 70:
        return False

    wvs = meta.get("work_vs_street")
    if not isinstance(wvs, dict):
        return False
    work_use = str(wvs.get("work_use_ar") or "").strip()
    street_use = str(wvs.get("street_use_ar") or "").strip()
    if (
        not work_use or not has_arabic_chars(work_use) or has_foreign_script(work_use)
        or len(work_use.split()) < 3 or _ENGLISH_LEAK_RE.search(work_use)
        or _has_embedded_german_sentence(work_use)
    ):
        return False
    if (
        not street_use or not has_arabic_chars(street_use) or has_foreign_script(street_use)
        or len(street_use.split()) < 3 or _ENGLISH_LEAK_RE.search(street_use)
        or _has_embedded_german_sentence(street_use)
    ):
        return False

    warn_ar = meta.get("meaning_scope_warning_ar")
    if warn_ar is not None:
        w_s = str(warn_ar).strip()
        if w_s:
            if not has_arabic_chars(w_s) or has_foreign_script(w_s) or _ENGLISH_LEAK_RE.search(w_s) or _WARNING_PREFIX_RE.match(w_s):
                return False

    ex_de = str(meta.get("street_example") or "").strip()
    if not _looks_like_conjugated_sentence(ex_de) or has_foreign_script(ex_de):
        return False
    if not is_clean_same_sentence_swap(q_de, ex_de, word, alt_s):
        return False
    ex_ar = str(meta.get("street_example_ar") or "").strip()
    if not ex_ar or not has_arabic_chars(ex_ar) or has_foreign_script(ex_ar) or _ENGLISH_LEAK_RE.search(ex_ar):
        return False

    shift_note = str(meta.get("pos_shift_note_ar") or "").strip()
    if _ENGLISH_LEAK_RE.search(shift_note):
        return False

    return True


def is_usage_meta_valid_v7(meta: Any, word: str = "") -> bool:
    """Strict v7 DB & cache guard: enforces 1-to-1 POS lock and exact same-sentence drop-in swap."""
    return is_usage_meta_valid_v6(meta, word)


def is_usage_meta_valid_v5(meta: Any, word: str = "") -> bool:
    """Compatibility alias routing older callers to strict v7 check."""
    return is_usage_meta_valid_v6(meta, word)


def is_usage_meta_valid_v4(meta: Any, word: str = "") -> bool:
    """Compatibility alias routing older callers to strict v6 check."""
    return is_usage_meta_valid_v6(meta, word)


def is_usage_meta_valid_v3(meta: Any, word: str = "") -> bool:
    """Compatibility alias routing older callers to strict v6 check."""
    return is_usage_meta_valid_v6(meta, word)


def normalize_usage_meta(raw: Any, word: str = "", arabic: str = "") -> Optional[Dict[str, Any]]:
    """
    Validates and normalizes AI-returned usage_meta into strict usage_schema_version == 6.
    NEVER injects dummy fallback notes — returns None if spoken_note or quick_example is missing/invalid.
    """
    if not isinstance(raw, dict):
        return None

    freq = str(raw.get("frequency", "medium")).strip().lower()
    if freq not in VALID_FREQUENCIES:
        freq = "medium"

    ctx = str(raw.get("context", "work")).strip().lower()
    if ctx not in VALID_CONTEXTS:
        ctx = "work"

    note = _localize_arabic_terms(raw.get("spoken_note"))
    if _is_banned_generic_note(note):
        return None
    note_words = note.split()
    if len(note_words) > 10:
        note = " ".join(note_words[:10])

    q_de = str(raw.get("quick_example") or "").strip()
    q_ar = _localize_arabic_terms(raw.get("quick_example_ar"))
    if not _looks_like_conjugated_sentence(q_de) or has_foreign_script(q_de):
        return None
    if not q_ar or not has_arabic_chars(q_ar) or has_foreign_script(q_ar):
        return None

    raw_hpos = str(raw.get("headword_pos") or "").strip().lower()
    if raw_hpos == "adverb":
        raw_hpos = "adjective"
    hpos = raw_hpos if raw_hpos in VALID_POS else infer_headword_pos(word)

    raw_apos = str(raw.get("street_alt_pos") or "").strip().lower()
    if raw_apos == "adverb":
        raw_apos = "adjective"
    raw_alt_preview = str(raw.get("street_alternative") or "").strip()
    if raw_apos == "verb" and raw_alt_preview:
        prev_parts = [p.strip() for p in re.split(r"\s*/\s*", raw_alt_preview) if p.strip()]
        if prev_parts and all(
            (len(p.split()) == 1 and re.match(r"^[a-zäöüß-]+$", p) and not p.endswith(("en", "ern", "eln", "t", "st")))
            or p.lower() in ("erledigt", "fertig", "kaputt", "abgemacht", "bekannt", "bewusst", "vertraut")
            for p in prev_parts
        ):
            raw_apos = "adjective"

    alt = sanitize_street_alternative(raw.get("street_alternative"), word, hpos, raw_apos)
    head_pct = _normalize_headword_usage_pct(raw.get("headword_usage_pct"))

    def _maybe_original() -> Optional[Dict[str, Any]]:
        return _original_natural_meta(freq, ctx, note, hpos, q_de, q_ar, headword_usage_pct=head_pct)

    raw_mode = str(raw.get("street_mode") or "").strip().lower()
    if raw_mode not in VALID_STREET_MODES:
        raw_mode = "street_preferred" if alt else "original_is_natural"

    if raw_mode == "original_is_natural" or not alt:
        return _maybe_original()

    if raw_apos in VALID_POS:
        apos = raw_apos
        if apos == "noun":
            first_alt = alt.split("/")[0].strip()
            if not _token_looks_like_noun(first_alt) and re.match(r"^[a-zäöüß]", first_alt):
                apos = "phrase"
    elif _token_looks_like_noun(alt):
        apos = "noun"
    elif _token_looks_like_verb_infinitive(alt):
        apos = "verb" if len(alt.split()) <= 3 else "phrase"
    else:
        apos = hpos

    # Strict 1-to-1 POS Lock: reject cross-POS swaps cleanly
    if apos != hpos:
        return _maybe_original()

    if apos == "verb" and not all(_token_looks_like_verb_infinitive(p) for p in re.split(r"\s*/\s*", alt) if p.strip()):
        return _maybe_original()

    pct_val = raw.get("street_usage_pct")
    try:
        pct = int(round(float(pct_val))) if pct_val is not None else None
    except Exception:
        pct = None

    if raw_mode == "street_preferred":
        if pct is None or pct < 70:
            raw_mode = "both_fine"
            pct = 55 if pct is None else max(35, min(69, pct))
        else:
            pct = max(70, min(98, pct))
    else:
        pct = 50 if pct is None else max(35, min(69, pct))

    meaning_ar = _localize_arabic_terms(raw.get("street_alt_meaning_ar"))
    grammar_ar = _localize_arabic_terms(raw.get("street_alt_grammar"))
    if not meaning_ar or not has_arabic_chars(meaning_ar) or has_foreign_script(meaning_ar):
        return _maybe_original()
    if not grammar_ar or not has_arabic_chars(grammar_ar) or has_foreign_script(grammar_ar):
        grammar_ar = "بدون حرف جر — مباشر"

    alt_prep = _clean_alt_preposition(raw.get("street_alt_preposition"))

    raw_wvs = raw.get("work_vs_street")
    if not isinstance(raw_wvs, dict):
        return _maybe_original()
    work_use = _localize_arabic_terms(raw_wvs.get("work_use_ar"))
    street_use = _localize_arabic_terms(raw_wvs.get("street_use_ar"))
    if (
        not work_use or not has_arabic_chars(work_use) or has_foreign_script(work_use)
        or len(work_use.split()) < 3 or _has_embedded_german_sentence(work_use)
        or not street_use or not has_arabic_chars(street_use) or has_foreign_script(street_use)
        or len(street_use.split()) < 3 or _has_embedded_german_sentence(street_use)
    ):
        return _maybe_original()

    if len(work_use.split()) > 15:
        work_use = " ".join(work_use.split()[:15])
    if len(street_use.split()) > 15:
        street_use = " ".join(street_use.split()[:15])

    warn_ar = _strip_warning_prefix(raw.get("meaning_scope_warning_ar"))

    ex_de = str(raw.get("street_example") or "").strip()
    ex_ar = _localize_arabic_terms(raw.get("street_example_ar"))
    if (
        not _looks_like_conjugated_sentence(ex_de)
        or not is_clean_same_sentence_swap(q_de, ex_de, word, alt)
        or not ex_ar
        or not has_arabic_chars(ex_ar)
        or has_foreign_script(ex_de)
        or has_foreign_script(ex_ar)
    ):
        return _maybe_original()

    shift_note: Optional[str] = None

    return {
        "usage_schema_version": USAGE_SCHEMA_VERSION,
        "frequency": freq,
        "context": ctx,
        "headword_usage_pct": head_pct,
        "spoken_note": note,
        "quick_example": q_de,
        "quick_example_ar": q_ar,
        "headword_pos": hpos,
        "street_mode": raw_mode,
        "street_alternative": alt,
        "street_alt_pos": apos,
        "street_alt_meaning_ar": meaning_ar,
        "street_alt_grammar": grammar_ar,
        "street_alt_preposition": alt_prep,
        "street_usage_pct": pct,
        "work_vs_street": {
            "work_label": WORK_LABEL_DEFAULT,
            "work_use_ar": work_use,
            "street_label": STREET_LABEL_DEFAULT,
            "street_use_ar": street_use,
        },
        "meaning_scope_warning_ar": warn_ar,
        "pos_shift_note_ar": shift_note,
        "street_example": ex_de,
        "street_example_ar": ex_ar,
    }


def _strip_json_fences(raw_text: str) -> str:
    cleaned = re.sub(r"^```(?:json)?\s*", "", (raw_text or "").strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def enrich_usage_batch_ai(items: List[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
    """
    Analyzes Real-Life Native Usage, Starter Example, & Compact Work-vs-Street comparison (Schema v6).
    NEVER returns or persists dummy fallbacks on API errors.
    """
    if not items:
        return {}

    if not parse_configured_keys(GEMINI_API_KEY):
        logger.warning("GEMINI_API_KEY missing; skipping usage_meta batch without overwriting DB.")
        return {}

    compact_input = [
        {"id": int(it["id"]), "word": str(it.get("word", "")).strip(), "arabic": str(it.get("arabic", "")).strip()}
        for it in items
    ]

    prompt = f"""Du bist ein hochpräziser DACH-Deutsch-Muttersprachler und didaktischer Linguist für arabischsprachige Lernende.
Analysiere jedes Wort aus der Liste im **Schema v7** — KOMPAKT, PRÄZISE, 1-ZU-1 WORTART & IDENTISCHER SATZ-TAUSCH!

STRENGE REGELN (GLOBAL FÜR ALLE WÖRTER):
1. `quick_example` + `quick_example_ar` (PFLICHT FÜR JEDES WORT!):
   - Gib für JEDES Wort einen kurzen, natürlichen konjugierten Starter-Satz (6-12 Wörter) mit dem **Ausgangswort selbst** + knappe arabische Übersetzung.
   - **TRENNBARE VERBEN (SEHR WICHTIG!):** Bei ALLEN trennbaren Verben (mit oder ohne `/`, z.B. `ab/weichen`, `ab/sacken`, `an/regen`, `anbauen`, `aufnehmen`, `absinken`) NIEMALS `/` schreiben und NIEMALS den ungetrennten Infinitiv an Position 2 lassen! Immer im Präsens konjugieren und das Präfix ans Satzende setzen:
     * `"Die Ergebnisse weichen stark von der Norm ab."` (NICHT `"ab/weichen"`!)
     * `"Die Preise auf dem Markt sacken heute stark ab."` (NIEMALS `"Die Preise auf dem Markt absacken heute stark."`!)
     * `"Die dunklen Wände nehmen viel Licht auf."` (NIEMALS `"Die dunklen Wände aufnehmen viel Licht."`!)
2. STRIKTE 1-ZU-1 WORTART-SPERRE (`street_alt_pos == headword_pos`!):
   - Nomen -> NUR Nomen (mit Artikel falls passend, z.B. `der Auslauf` -> `die Bewegung`).
   - Verb -> NUR Verb (ungetrennter Infinitiv, z.B. `aus/helfen` -> `helfen`, `ab/kürzen` -> `es kurz machen`, `ab/weichen` -> `anders sein` / `sich unterscheiden`). NIEMALS formelle lateinische Verben wie `differieren` als Alltagssprache ausgeben!
   - Adjektiv/Adverb -> NUR Adjektiv/Adverb (z.B. `ausgiebig` -> `lange`, `abgeschlossen` -> `erledigt / fertig`).
   - Ausdruck/Phrase -> NUR Ausdruck/Phrase.
   - NIEMALS die Wortart wechseln! Wenn es keinen echten Ersatz derselben Wortart gibt: `"street_mode": "original_is_natural"`, `"street_alternative": null`, `"work_vs_street": null`.
3. IDENTISCHER SATZ-TAUSCH-TEST (`quick_example` -> `street_example`, PFLICHT!):
   - `street_example` MUSS **EXAKT DERSELBE SATZ** wie `quick_example` sein — tausche **NUR** das Zielwort gegen `street_alternative` aus (nur minimale Grammatik-Anpassung wie Artikel/Endung/Präfix, KEIN einziges Kontextwort weglassen oder den Satz neu schreiben!):
     * `"Wir haben das Thema ausgiebig diskutiert."` -> **`"Wir haben das Thema lange diskutiert."`** (NICHT: `"Wir haben lange darüber gesprochen."`!)
     * `"Kannst du mir heute im Büro kurz aushelfen?"` -> **`"Kannst du mir heute im Büro kurz helfen?"`** (`heute im Büro` bleibt!)
     * `"Der Hund braucht täglich viel Auslauf."` -> **`"Der Hund braucht täglich viel Bewegung."`** (`täglich` bleibt!)
   - **Anti-Zwang-Regel:** Passt eine Alltags-Alternative NICHT natürlich 1:1 in `quick_example`, NICHT hineinzwängen — wähle eine andere echte Drop-In-Alternative derselben Wortart ODER setze `"street_mode": "original_is_natural"`, `"street_alternative": null`.
4. IMMER SAUBERE GRUND- / INFINITIVFORM IN `"street_alternative"`:
   - Nur Grundform (`"lange"`, `"helfen"`, `"die Bewegung"`, `"erledigt / fertig"`). VERBOTEN: `"..."` oder konjugierte Formen!
5. ULTRA-KOMPAKTE BESCHREIBUNG (KEIN WORTREICHER BALLAST!):
   - `"spoken_note"`: Max 6-8 arabische Wörter (KEINE Platzhalter wie `"مفردة شائعة في الحياة اليومية."`).
   - `"work_vs_street"`: `{{"work_use_ar": "max 8-10 arabische Wörter ohne deutsche Sätze", "street_use_ar": "max 8-10 arabische Wörter ohne deutsche Sätze"}}` oder `null`.
   - `"meaning_scope_warning_ar"`: Optional, **MAX 10 Wörter**, OHNE `"تنبيه:"` / `"ملاحظة:"`, sonst `null`.
   - `"street_example_ar"`: Präzise arabische Übersetzung von `street_example` inklusive jeder leichten Nuance durch das getauschte Wort.
6. NULL ENGLISCHE GRAMMATIK- ODER POS-WÖRTER:
   - NIEMALS `accusative`, `dative`, `genitive`, `nominative`, `noun`, `verb`, `adjective`, `phrase` auf Englisch in arabischen Feldern! Nutze nur: `+A` / `مفعول به (+A)`, `+D` / `داتيف (+D)`, اسم / فعل / صفة / تعبير.
7. REALISTISCHE NUTZUNGSHÄUFIGKEIT DES AUSGANGSWORTS (`"headword_usage_pct"`, Ganzzahl `5-98`):
   - Schätze ehrlich, wie häufig Muttersprachler das **Ausgangswort selbst** im Alltag verwenden (`daily`: `85-98`, `medium`: `50-80`, `rare`: `10-40`).

JSON-Felder pro Item:
`"id"`, `"frequency"` (`"daily"|"medium"|"rare"`), `"context"` (`"street"|"work"|"news_politics"|"literary"|"technical"`), `"headword_usage_pct"` (5-98), `"spoken_note"`, `"quick_example"`, `"quick_example_ar"`, `"headword_pos"`, `"street_mode"`, `"street_alternative"`, `"street_alt_pos"`, `"street_alt_meaning_ar"`, `"street_alt_grammar"`, `"street_alt_preposition"`, `"street_usage_pct"`, `"work_vs_street"` (`{{"work_use_ar": "...", "street_use_ar": "..."}}`), `"meaning_scope_warning_ar"`, `"street_example"`, `"street_example_ar"`.

Input:
{json.dumps(compact_input, ensure_ascii=False)}

Antworte ausschließlich als JSON-Objekt: {{"items": [...]}}"""

    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        temperature=0.05,
    )

    result: Dict[int, Dict[str, Any]] = {}
    src_by_id = {int(it["id"]): it for it in items}
    raw_text, _err = generate_with_key_rotation(
        GEMINI_API_KEY,
        CANDIDATE_MODELS,
        lambda api_key: genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=18000)),
        contents=prompt,
        config=config,
        logger_obj=logger,
    )
    if raw_text:
        try:
            parsed = json.loads(_strip_json_fences(raw_text))
            arr = parsed.get("items") if isinstance(parsed, dict) else parsed
            if isinstance(arr, list):
                for entry in arr:
                    if not isinstance(entry, dict) or "id" not in entry:
                        continue
                    wid = int(entry["id"])
                    src = src_by_id.get(wid, {})
                    normed = normalize_usage_meta(entry, src.get("word", ""), src.get("arabic", ""))
                    if normed and is_usage_meta_valid_v6(normed, src.get("word", "")):
                        result[wid] = normed
        except Exception as parse_err:
            logger.warning(f"Usage analyzer JSON parse failed: {parse_err}")

    return result
