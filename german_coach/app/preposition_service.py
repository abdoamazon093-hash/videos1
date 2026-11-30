import json
import logging
import re
from typing import Any, Dict, List, Optional
from google import genai
from google.genai import types
from app.config import GEMINI_API_KEY

logger = logging.getLogger("preposition_analyzer")

CANDIDATE_MODELS = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]
SCHEMA_VERSION = 3
VALID_POS = {"verb", "adjective", "noun", "phrase"}
VALID_MODES = {"direct_only", "direct_plus_common_prep", "required_prep"}

# Forbidden pseudo-prepositions (AI sometimes writes 'ohne' meaning 'without preposition')
FORBIDDEN_PSEUDO_PREPS = {"", "ohne", "none", "null", "n/a", "-", "kein", "keine", "بدون", "لا يوجد"}

# Strict deterministic case validation for non-Wechsel prepositions (note: 'ohne' intentionally excluded)
FIXED_PREPOSITION_CASES = {
    "für": ("Akkusativ", "+A"),
    "gegen": ("Akkusativ", "+A"),
    "um": ("Akkusativ", "+A"),
    "durch": ("Akkusativ", "+A"),
    "mit": ("Dativ", "+D"),
    "von": ("Dativ", "+D"),
    "zu": ("Dativ", "+D"),
    "bei": ("Dativ", "+D"),
    "nach": ("Dativ", "+D"),
    "aus": ("Dativ", "+D"),
    "seit": ("Dativ", "+D"),
    "gegenüber": ("Dativ", "+D"),
    "wegen": ("Genitiv", "+G"),
    "trotz": ("Genitiv", "+G"),
    "während": ("Genitiv", "+G"),
    "statt": ("Genitiv", "+G"),
    "aufgrund": ("Genitiv", "+G"),
}

WECHSEL_PREPOSITIONS = {"an", "auf", "in", "über", "unter", "vor", "hinter", "neben", "zwischen"}


def _item(
    prep: str,
    case: str,
    case_short: str,
    when_ar: str,
    mini_example: str,
    pattern_key: str,
    strength: str = "required",
    formula: str = "",
    mini_example_ar: str = "",
) -> Dict[str, str]:
    return {
        "preposition": prep,
        "case": case,
        "case_short": case_short,
        "strength": "common" if strength == "common" else "required",
        "formula": formula or f"{prep} ({case_short})",
        "when_ar": when_ar,
        "mini_example": mini_example,
        "mini_example_ar": mini_example_ar,
        "pattern_key": pattern_key,
    }


def _meta(
    pos: str,
    usage_mode: str,
    direct_pattern: Optional[str],
    direct_note_ar: Optional[str],
    items: List[Dict[str, str]],
    tip: Optional[str],
    *,
    is_reflexive: bool = False,
    direct_example: Optional[str] = None,
    direct_example_ar: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "pos": pos,
        "is_reflexive": bool(is_reflexive),
        "usage_mode": usage_mode,
        "direct_pattern": direct_pattern,
        "direct_note_ar": direct_note_ar,
        "direct_example": direct_example,
        "direct_example_ar": direct_example_ar,
        "has_preposition": len(items) > 0,
        "items": items,
        "pattern_tip_ar": tip,
    }


def detect_reflexive(raw_word: str) -> bool:
    low = (raw_word or "").strip().lower()
    return low.startswith("sich ") or ", sich" in low or " sich " in low


def infer_pos(raw_word: str) -> str:
    clean = (raw_word or "").strip()
    if not clean:
        return "verb"
    base = re.split(r"[,;(]", clean)[0].strip()
    low = base.lower()
    if low.startswith(("der ", "die ", "das ", "ein ", "eine ")):
        return "noun"
    tokens = [t for t in base.replace("/", "").split() if t.lower() != "sich"]
    if len(tokens) >= 3:
        return "phrase"
    if len(tokens) == 1 and re.match(r"^[A-ZÄÖÜ]", tokens[0]):
        return "noun"
    if any(t.lower().endswith(("en", "ern", "eln")) for t in tokens):
        return "verb"
    if len(tokens) == 1:
        return "adjective"
    return "phrase"


def _strip_leading_sich_and_slashes(raw_word: str) -> str:
    base = re.split(r"[,;(]", (raw_word or "").strip())[0].strip().replace("/", "")
    return re.sub(r"^(?:sich\s+)+", "", base, flags=re.IGNORECASE).strip()


def _conjugate_3rd_sg_present(verb_infinitive: str) -> Optional[str]:
    """Produces simple 3rd-person singular present form for basic German fallback examples."""
    v = (verb_infinitive or "").strip().lower()
    if not v or " " in v or not v.endswith("en"):
        return None
    # Handle common separable prefixes (ab, an, auf, aus, bei, ein, mit, nach, vor, zu)
    sep_prefixes = ("zurück", "zusammen", "weiter", "wieder", "unter", "durch", "über", "aus", "auf", "ein", "mit", "vor", "nach", "bei", "ab", "an", "zu")
    prefix = ""
    stem_inf = v
    for p in sep_prefixes:
        if v.startswith(p) and len(v) > len(p) + 3:
            prefix = p
            stem_inf = v[len(p):]
            break

    if stem_inf.endswith("ieren"):
        conj = stem_inf[:-2] + "t"
    elif stem_inf.endswith("en"):
        root = stem_inf[:-2]
        if root.endswith(("t", "d")):
            conj = root + "et"
        elif root.endswith(("s", "ß", "z", "x")):
            conj = root + "t"
        else:
            conj = root + "t"
    else:
        return None
    return (conj, prefix)


def build_direct_only_meta(
    word: str = "",
    arabic: str = "",
    pos: Optional[str] = None,
    direct_pattern: Optional[str] = None,
    direct_note_ar: Optional[str] = None,
    direct_example: Optional[str] = None,
    direct_example_ar: Optional[str] = None,
    is_reflexive: Optional[bool] = None,
) -> Dict[str, Any]:
    detected_pos = pos if pos in VALID_POS else infer_pos(word)
    refl = detect_reflexive(word) if is_reflexive is None else bool(is_reflexive)
    clean_base = _strip_leading_sich_and_slashes(word)
    ar_short = (arabic or "").strip()

    # Reject broken reflexive patterns if passed from old cache
    if direct_pattern and re.search(r"(etwas|jemanden|jemandem)\s*/\s*(jemanden|jemandem|etwas)\s+sich\b", direct_pattern, re.IGNORECASE):
        direct_pattern = None
    if direct_note_ar and ("حرف جر انعكاسي" in direct_note_ar or "يأتي مفعولاً به" in direct_note_ar):
        direct_note_ar = None

    if not direct_pattern:
        if detected_pos == "verb":
            if refl:
                direct_pattern = f"sich (+A/+D) {clean_base}" if clean_base else "sich (+A/+D)"
            else:
                direct_pattern = f"etwas / jemanden {clean_base}" if clean_base else "etwas (+A)"
        elif detected_pos == "noun":
            direct_pattern = clean_base or "Nomen direkt im Satz"
        elif detected_pos == "adjective":
            direct_pattern = f"etwas / jemand ist {clean_base}" if clean_base else "Adjektiv direkt"
        else:
            direct_pattern = re.split(r"[,;(]", (word or "").strip())[0].strip().replace("/", "") or None

    if not direct_note_ar:
        if detected_pos == "verb":
            if refl:
                direct_note_ar = "فعل انعكاسي (sich) يأخذ مفعولاً مباشراً بدون حرف جر ثابت."
            else:
                direct_note_ar = "يأخذ مفعولاً به مباشراً في الجملة بدون حرف جر ثابت."
        elif detected_pos == "noun":
            direct_note_ar = "اسم يُستخدم مباشرة في الجملة بدون حرف جر ثابت."
        elif detected_pos == "adjective":
            direct_note_ar = "صفة تُستخدم مباشرة لوصف الاسم بدون حرف جر ثابت."
        else:
            direct_note_ar = "تعبير يُستخدم مباشرة في الجملة بدون حرف جر ثابت."

    if not direct_example and clean_base:
        if detected_pos == "adjective":
            direct_example = f"Die Situation ist heute {clean_base}."
            direct_example_ar = f"الوضع اليوم ({ar_short})." if ar_short else "جملة توضيحية مباشرة بالصفة."
        elif detected_pos == "noun":
            direct_example = f"Wir sprechen heute über {clean_base}." if clean_base.lower().startswith(("der ", "die ", "das ")) else f"Das Wort «{clean_base}» ist sehr nützlich."
            direct_example_ar = f"مثال لاستخدام الاسم ({clean_base}) مباشرة."
        elif detected_pos == "verb":
            parts = _conjugate_3rd_sg_present(clean_base)
            if parts:
                conj, pref = parts
                if refl:
                    direct_example = f"Er {conj} sich heute ruhig{' ' + pref if pref else ''}."
                    direct_example_ar = f"مثال متصرف للفعل الانعكاسي ({clean_base})."
                else:
                    direct_example = f"Sie {conj} die Aufgabe sorgfältig{' ' + pref if pref else ''}."
                    direct_example_ar = f"هي تنفذ المهمة بدقة ({ar_short})." if ar_short else "مثال متصرف للفعل مع مفعول به مباشر."

    return {
        "schema_version": SCHEMA_VERSION,
        "pos": detected_pos,
        "is_reflexive": refl,
        "usage_mode": "direct_only",
        "direct_pattern": direct_pattern,
        "direct_note_ar": direct_note_ar,
        "direct_example": direct_example,
        "direct_example_ar": direct_example_ar,
        "has_preposition": False,
        "items": [],
        "pattern_tip_ar": None,
    }


# Authoritative Schema v3 reference dictionary
KNOWN_USAGE_PATTERNS: Dict[str, Dict[str, Any]] = {
    # --- Reported exact cases: aussetzen & sich aussetzen ---
    "aussetzen": _meta(
        "verb",
        "direct_plus_common_prep",
        "etwas (+A) aussetzen",
        "لإيقاف شيء مؤقتاً: تستخدمه مباشرة مع المفعول به (+A) بدون حرف جر.",
        [
            _item(
                "an",
                "Dativ",
                "+D",
                "لانتقاد شيء أو إبداء ملاحظات عليه (غالباً مع haben + zu).",
                "Ich habe an seiner Arbeit nichts auszusetzen.",
                "mental_connection_an",
                "common",
                formula="etwas an (+D) auszusetzen haben",
                mini_example_ar="ليس لدي أي انتقاد على عمله.",
            )
        ],
        "💡 قاعدة سريعة: بدون حرف جر تعني (إيقاف مؤقت)، ومع (an + D) تعني (انتقاد شيء). أما بصيغة (sich aussetzen + D) فتعني يعرّض نفسه للخطر بدون حرف جر.",
        is_reflexive=False,
        direct_example="Die Bank setzt die Zahlung für einen Monat aus.",
        direct_example_ar="البنك يوقف الدفع مؤقتاً لمدة شهر.",
    ),
    "sich aussetzen": _meta(
        "verb",
        "direct_only",
        "sich (+A) einer Gefahr (+D) aussetzen",
        "فعل انعكاسي (sich) يأخذ المفعول المجرور (Dativ) مباشرةً بدون حرف جر.",
        [],
        None,
        is_reflexive=True,
        direct_example="Er setzt sich einer großen Gefahr aus.",
        direct_example_ar="هو يعرّض نفسه لخطر كبير.",
    ),

    # --- Direct + Common Preposition (Hybrid) ---
    "abschließen": _meta(
        "verb",
        "direct_plus_common_prep",
        "etwas (+A) abschließen",
        "تُستخدم مباشرة مع المفعول به (+A) بمعنى «يُنهي/يُبرم» بدون حرف جر.",
        [
            _item("mit", "Dativ", "+D", "عند القول: انتهى من شيء ما / أغلق موضوعاً", "Ich habe mit diesem Thema abgeschlossen.", "interaction_start_end_mit", "common", formula="mit (+D) abschließen", mini_example_ar="لقد أنهيت هذا الموضوع تماماً."),
        ],
        "💡 قاعدة سريعة: مباشرة (+A) لإبرام عقد أو إنهاء دراسة، ومع (mit + D) للطيّ النهائي لموضوع.",
        direct_example="Sie schließt ihr Studium in diesem Jahr ab.",
        direct_example_ar="هي تنهي دراستها الجامعية هذا العام.",
    ),
    "anfangen": _meta(
        "verb",
        "direct_plus_common_prep",
        "etwas (+A) anfangen",
        "تُستخدم مباشرة مع المفعول به (+A) أو مع (mit + D) لبدء نشاط.",
        [_item("mit", "Dativ", "+D", "البدء في نشاط أو دورة أو عمل", "Wir fangen morgen mit dem Kurs an.", "cooperation_with_mit", "common", formula="mit (+D) anfangen", mini_example_ar="سنبدأ الدورة غداً.")],
        "💡 قاعدة سريعة: أفعال البدء والتوقف (anfangen / beginnen / aufhören) تأخذ غالباً (mit + D) مع الأسماء.",
        direct_example="Ich fange heute eine neue Arbeit an.",
        direct_example_ar="أبدأ اليوم عملاً جديداً.",
    ),
    "beginnen": _meta(
        "verb",
        "direct_plus_common_prep",
        "etwas (+A) beginnen",
        "تُستخدم مباشرة مع المفعول به (+A) أو مع (mit + D) لبدء مرحلة.",
        [_item("mit", "Dativ", "+D", "البدء بمهمة أو مرحلة", "Er beginnt heute mit der Arbeit.", "cooperation_with_mit", "common", formula="mit (+D) beginnen", mini_example_ar="هو يبدأ العمل اليوم.")],
        "💡 قاعدة سريعة: أفعال البدء والتوقف تأخذ (mit + D) مع الأسماء.",
        direct_example="Der Film beginnt pünktlich um acht Uhr.",
        direct_example_ar="يبدأ الفيلم في الثامنة تماماً.",
    ),
    "aufhören": _meta(
        "verb",
        "direct_plus_common_prep",
        "aufhören + zu + Infinitiv",
        "تُستخدم مع (mit + D) للأسماء، أو مباشرةً مع جملة (zu + مصدر).",
        [_item("mit", "Dativ", "+D", "التوقف عن عادة أو عمل", "Er hat mit dem Rauchen aufgehört.", "cooperation_with_mit", "common", formula="mit (+D) aufhören", mini_example_ar="لقد توقف عن التدخين.")],
        "💡 قاعدة سريعة: التوقف عن نشاط مع اسم يأخذ دائماً (mit + D).",
        direct_example="Der Regen hört endlich auf.",
        direct_example_ar="المطر يتوقف أخيراً.",
    ),
    "arbeiten": _meta(
        "verb",
        "direct_plus_common_prep",
        "viel / hart arbeiten",
        "يُستخدم الفعل مباشرة، ومع (an + D) عند تطوير مشروع محدد.",
        [_item("an", "Dativ", "+D", "العمل على تطوير مشروع أو ملف", "Wir arbeiten an einem neuen Projekt.", "participation_an", "common", formula="an (+D) arbeiten", mini_example_ar="نحن نعمل على مشروع جديد.")],
        "💡 قاعدة سريعة: العمل المستمر على مشروع قائم يأخذ (an + D).",
        direct_example="Meine Schwester arbeitet täglich acht Stunden.",
        direct_example_ar="تعمل أختي ثماني ساعات يومياً.",
    ),
    "danken": _meta(
        "verb",
        "direct_plus_common_prep",
        "jemandem (+D) danken",
        "تُستخدم مباشرة مع Dativ للشخص، ومع (für + A) لذكر سبب الشكر.",
        [_item("für", "Akkusativ", "+A", "تقديم الشكر على معروف أو هدية", "Ich danke dir für deine Unterstützung.", "purpose_for_fuer", "common", formula="jemandem (+D) für (+A) danken", mini_example_ar="أشكرك على دعمك.")],
        "💡 قاعدة سريعة: الشخص يأخذ Dativ (+D) مباشرة، وسبب الشكر يأخذ (für + A).",
        direct_example="Wir danken Ihnen herzlich!",
        direct_example_ar="نشكركم من القلب!",
    ),
    "einladen": _meta(
        "verb",
        "direct_plus_common_prep",
        "jemanden (+A) einladen",
        "تُستخدم مباشرة لدعوة الشخص (+A)، ومع (zu + D) لذكر المناسبة.",
        [_item("zu", "Dativ", "+D", "دعوة شخص إلى مناسبة أو طعام", "Ich lade dich zu meinem Geburtstag ein.", "target_recipient_zu", "common", formula="jemanden (+A) zu (+D) einladen", mini_example_ar="أدعوك إلى عيد ميلادي.")],
        "💡 قاعدة سريعة: الشخص المدعو (+A) والمناسبة تأخذ (zu + D).",
        direct_example="Wir laden unsere Nachbarn heute ein.",
        direct_example_ar="ندعو جيراننا اليوم.",
    ),
    "fragen": _meta(
        "verb",
        "direct_plus_common_prep",
        "jemanden (+A) etwas fragen",
        "تُستخدم مباشرة لسؤال شخص (+A)، أو مع (nach + D) للاستفسار عن معلومة.",
        [_item("nach", "Dativ", "+D", "السؤال أو الاستفسار عن معلومة أو حال", "Sie fragt nach dem Weg.", "inquiry_nach", "common", formula="nach (+D) fragen", mini_example_ar="هي تسأل عن الطريق.")],
        "💡 قاعدة سريعة: الاستفسار عن شيء محدد يأخذ غالباً (nach + D).",
        direct_example="Ich frage meinen Lehrer nach der Prüfung.",
        direct_example_ar="أسأل معلمي عن الامتحان.",
    ),
    "sprechen": _meta(
        "verb",
        "direct_plus_common_prep",
        "eine Sprache (+A) sprechen",
        "تُستخدم مباشرة مع اللغات (+A)، ومع حروف الجر للموضوع والشخص.",
        [
            _item("über", "Akkusativ", "+A", "التحدث بالتفصيل حول موضوع", "Wir sprechen über das neue Projekt.", "topic_about_ueber", "common", formula="über (+A) sprechen", mini_example_ar="نتحدث عن المشروع الجديد."),
            _item("mit", "Dativ", "+D", "التحدث مع شخص", "Ich spreche mit meinem Arzt.", "cooperation_with_mit", "common", formula="mit (+D) sprechen", mini_example_ar="أتحدث مع طبيبي."),
            _item("von", "Dativ", "+D", "ذكر شيء أو الإشارة إليه عابراً", "Er spricht oft von seiner Heimat.", "origin_topic_von", "common", formula="von (+D) sprechen", mini_example_ar="يتحدث كثيراً عن وطنه."),
        ],
        "💡 قاعدة سريعة: الحديث عن «موضوع» يأخذ (über + A) أو (von + D)، ومع «شخص» يأخذ (mit + D).",
        direct_example="Er spricht fließend Deutsch.",
        direct_example_ar="هو يتحدث الألمانية بطلاقة.",
    ),
    "suchen": _meta(
        "verb",
        "direct_plus_common_prep",
        "etwas / jemanden (+A) suchen",
        "تُستخدم مباشرة (+A) للأشياء الواضحة، وشائعاً مع (nach + D) للبحث العام.",
        [_item("nach", "Dativ", "+D", "البحث عن حل أو شخص أو غرض", "Wir suchen nach einer besseren Lösung.", "inquiry_nach", "common", formula="nach (+D) suchen", mini_example_ar="نحن نبحث عن حل أفضل.")],
        "💡 قاعدة سريعة: مباشرة (+A) للأشياء المحددة، ومع (nach + D) في البحث عن حلول أو أفكار.",
        direct_example="Ich suche meinen Schlüssel überall.",
        direct_example_ar="أبحث عن مفتاحي في كل مكان.",
    ),
    "träumen": _meta(
        "verb",
        "direct_plus_common_prep",
        "schlecht / ruhig träumen",
        "يُستخدم مباشرة للحلم، ومع (von + D) لتحديد موضوع الحلم.",
        [_item("von", "Dativ", "+D", "الحلم بأمر أو طموح جميل", "Ich träume von einer Weltreise.", "origin_topic_von", "common", formula="von (+D) träumen", mini_example_ar="أحلم برحلة حول العالم.")],
        "💡 قاعدة سريعة: حرف الجر (von) يأخذ دائماً Dativ (+D).",
        direct_example="Das Kind träumt tief und ruhig.",
        direct_example_ar="الطفل يحلم بعمق وهدوء.",
    ),
    "vergleichen": _meta(
        "verb",
        "direct_plus_common_prep",
        "zwei Dinge (+A) vergleichen",
        "تُستخدم مباشرة لمقارنة شيئين (+A)، أو مع (mit + D) للمقارنة بطرف.",
        [_item("mit", "Dativ", "+D", "المقارنة بين شيئين أو وضعين", "Man kann das heute nicht mit früher vergleichen.", "cooperation_with_mit", "common", formula="etwas mit (+D) vergleichen", mini_example_ar="لا يمكن مقارنة اليوم بالماضي.")],
        "💡 قاعدة سريعة: المقارنة مع طرف آخر تأخذ دائماً (mit + D).",
        direct_example="Wir vergleichen die beiden Angebote genau.",
        direct_example_ar="نقارن العرضين بدقة.",
    ),
    "sorgen": _meta(
        "verb",
        "direct_plus_common_prep",
        "sich um etwas sorgen",
        "بمعنى «يوفّر/يرعى» يأخذ (für + A)، وبصيغة القلق الانعكاسية يأخذ (sich um + A).",
        [
            _item("für", "Akkusativ", "+A", "تأمين أو رعاية أو توفير شيء", "Er sorgt für seine Familie.", "purpose_for_fuer", "required", formula="für (+A) sorgen", mini_example_ar="هو يعتني بعائلته."),
            _item("um", "Akkusativ", "+A", "القلق والاهتمام بشأن شخص (مع sich)", "Sie sorgt sich um ihre Gesundheit.", "request_um", "common", formula="sich um (+A) sorgen", mini_example_ar="هي تقلق بشأن صحتها."),
        ],
        "💡 قاعدة سريعة: «يرعى/يوفّر» (sorgen für + A)، و«يقلق على» (sich sorgen um + A).",
        direct_example="Gute Musik sorgt sofort für gute Laune.",
        direct_example_ar="الموسيقى الجيدة تصنع مزاجاً جيداً فوراً.",
    ),
    "schreiben": _meta(
        "verb",
        "direct_plus_common_prep",
        "einen Brief / Text (+A) schreiben",
        "تُستخدم مباشرة لما تكتبه (+A) ومع (über + A / an + A) للموضوع والمرسل إليه.",
        [
            _item("über", "Akkusativ", "+A", "الكتابة عن موضوع محدد", "Er schreibt einen Artikel über Bildung.", "topic_about_ueber", "common", formula="über (+A) schreiben", mini_example_ar="هو يكتب مقالاً عن التعليم."),
            _item("an", "Akkusativ", "+A", "مراسلة شخص أو جهة", "Ich schreibe eine E-Mail an meinen Chef.", "mental_target_an", "common", formula="an (+A) schreiben", mini_example_ar="أكتب بريداً إلكترونياً لمديري."),
        ],
        "💡 قاعدة سريعة: الكتابة عن موضوع (über + A)، ومراسلة شخص/جهة (an + A).",
        direct_example="Sie schreibt jeden Tag Notizen in ihr Heft.",
        direct_example_ar="تكتب ملاحظات في دفترها كل يوم.",
    ),
    "gratulieren": _meta(
        "verb",
        "direct_plus_common_prep",
        "jemandem (+D) gratulieren",
        "تُستخدم مباشرة مع الشخص (Dativ) ومع (zu + D) لذكر المناسبة.",
        [_item("zu", "Dativ", "+D", "التهنئة بمناسبة أو نجاح", "Ich gratuliere dir herzlich zum Geburtstag.", "target_recipient_zu", "required", formula="jemandem (+D) zu (+D) gratulieren", mini_example_ar="أهنئك بحرارة بعيد ميلادك.")],
        "💡 قاعدة سريعة: الشخص المهنّأ (+D)، والمناسبة تأخذ دائماً (zu + D) (zum / zur).",
        direct_example="Alle Kollegen gratulieren ihm.",
        direct_example_ar="كل الزملاء يهنئونه.",
    ),
    "angst": _meta(
        "noun",
        "direct_plus_common_prep",
        "Angst haben",
        "يُستخدم مباشرة كاسم (Angst haben)، ومع ذكر السبب يأخذ (vor + D).",
        [_item("vor", "Dativ", "+D", "الخوف أو القلق من خطر أو امتحان", "Er hat Angst vor der Prüfung.", "fear_warn_vor", "required", formula="Angst haben vor (+D)", mini_example_ar="هو خائف من الامتحان.")],
        "💡 قاعدة سريعة: كل كلمات الخوف والحماية والتحذير تأخذ دائماً (vor + D).",
        direct_example="Viele Menschen haben manchmal Angst.",
        direct_example_ar="كثير من الناس يشعرون بالخوف أحياناً.",
    ),
    "interesse": _meta(
        "noun",
        "direct_plus_common_prep",
        "Interesse haben / zeigen",
        "يُستخدم مباشرة كاسم، وعند تحديد المجال يأخذ (an + D).",
        [_item("an", "Dativ", "+D", "الاهتمام أو الشغف بمجال معين", "Ich habe großes Interesse an dieser Stelle.", "participation_an", "required", formula="Interesse haben an (+D)", mini_example_ar="لدي اهتمام كبير بهذه الوظيفة.")],
        "💡 قاعدة سريعة: الاسم (das Interesse) يأخذ (an + D)، عكس الفعل sich interessieren الذي يأخذ (für + A).",
        direct_example="Der Schüler zeigt großes Interesse.",
        direct_example_ar="يُظهر الطالب اهتماماً كبيراً.",
    ),
    "zufrieden": _meta(
        "adjective",
        "direct_plus_common_prep",
        "zufrieden sein / bleiben",
        "تُستخدم الصفة مباشرة لوصف الرضا، وعند ذكر الشيء تأخذ (mit + D).",
        [_item("mit", "Dativ", "+D", "راضٍ عن نتيجة أو عمل", "Bist du mit deiner Arbeit zufrieden?", "cooperation_with_mit", "common", formula="zufrieden sein mit (+D)", mini_example_ar="هل أنت راضٍ عن عملك؟")],
        "💡 قاعدة سريعة: حرف الجر (mit) يتبعه دائماً Dativ (+D).",
        direct_example="Der Kunde ist sehr zufrieden.",
        direct_example_ar="العميل راضٍ جداً.",
    ),
    "stolz": _meta(
        "adjective",
        "direct_plus_common_prep",
        "sehr stolz sein",
        "تُستخدم مباشرة لوصف الفخر، ومع ذكر سببه تأخذ (auf + A).",
        [_item("auf", "Akkusativ", "+A", "الفخر بشخص أو إنجاز", "Ich bin stolz auf dich.", "pride_emotion_auf", "required", formula="stolz sein auf (+A)", mini_example_ar="أنا فخور بك.")],
        "💡 قاعدة سريعة: الصفة stolz من الاستثناءات التي تأخذ (auf + A) مع المشاعر.",
        direct_example="Die Eltern lächeln stolz.",
        direct_example_ar="يبتسم الوالدان بفخر.",
    ),
    "bereit": _meta(
        "adjective",
        "direct_plus_common_prep",
        "bereit sein",
        "تُستخدم مباشرة بمعنى «جاهز»، ومع الخطوة القادمة تأخذ (zu + D) أو (für + A).",
        [_item("zu", "Dativ", "+D", "مستعد لخطوة أو تعاون", "Wir sind zu einem Kompromiss bereit.", "target_recipient_zu", "common", formula="bereit sein zu (+D)", mini_example_ar="نحن مستعدون لحل وسط.")],
        "💡 قاعدة سريعة: الاستعداد لموقف مع الاسم يأخذ غالباً (zu + D) أو (für + A).",
        direct_example="Wir sind jetzt bereit.",
        direct_example_ar="نحن مستعدون الآن.",
    ),
    "bekannt": _meta(
        "adjective",
        "direct_plus_common_prep",
        "weltweit bekannt sein",
        "تُستخدم مباشرة بمعنى «مشهور/معروف»، ومع السبب تأخذ (für + A).",
        [_item("für", "Akkusativ", "+A", "مشهور أو معروف بميزة معينة", "Berlin ist bekannt für seine Kultur.", "purpose_for_fuer", "common", formula="bekannt sein für (+A)", mini_example_ar="برلين مشهورة بثقافتها.")],
        "💡 قاعدة سريعة: الحرف (für) يأخذ دائماً Akkusativ (+A).",
        direct_example="Dieses Restaurant ist in der ganzen Stadt bekannt.",
        direct_example_ar="هذا المطعم معروف في المدينة كلها.",
    ),

    # --- Direct-Only Known Words ---
    "abarbeiten": build_direct_only_meta("abarbeiten", "ينجز عملاً متراكماً", "verb", "Aufgaben / Schulden (+A) abarbeiten", "يأخذ مفعولاً به مباشراً (+A) بدون حرف جر ثابت.", "Ich arbeite heute alle alten E-Mails ab.", "أنجز اليوم كل رسائل البريد المتراكمة."),
    "abkürzen": build_direct_only_meta("abkürzen", "يختصر", "verb", "etwas (+A) abkürzen", "يأخذ مفعولاً به مباشراً (+A) بدون حرف جر ثابت.", "Wir kürzen die lange Besprechung ab.", "نختصر الاجتماع الطويل."),
    "abbrennen": build_direct_only_meta("abbrennen", "يحترق بالكامل", "verb", "etwas (+A) abbrennen", "فعل يُستخدم مباشرة بدون حرف جر ثابت.", "Das alte Holzhaus brennt leider ab.", "يحترق المنزل الخشبي القديم للأسف."),
    "ausgleichen": build_direct_only_meta("ausgleichen", "يعوّض / يوازن", "verb", "einen Verlust / Nachteil (+A) ausgleichen", "يأخذ مفعولاً به مباشراً (+A) بدون حرف جر ثابت.", "Die Firma gleicht den Verlust schnell aus.", "تعوّض الشركة الخسارة بسرعة."),
    "eingestehen": build_direct_only_meta("eingestehen", "يعترف بـ", "verb", "einen Fehler (+A) eingestehen", "يأخذ مفعولاً به مباشراً (+A) بدون حرف جر ثابت.", "Er gesteht seinen Fehler ehrlich ein.", "هو يعترف بخطئه بصدق."),
    "helfen": build_direct_only_meta("helfen", "يساعد", "verb", "jemandem (+D) helfen", "يأخذ المجرور (Dativ) مباشرة للشخص بدون حرف جر ثابت.", "Ich helfe meinem Freund beim Umzug.", "أساعد صديقي في الانتقال."),
    "insolvent": build_direct_only_meta("insolvent", "مفلس / معسر", "adjective", "insolvent sein / werden", "صفة تُستخدم مباشرة في الجملة بدون حرف جر ثابت.", "Das Unternehmen ist leider insolvent.", "الشركة مفلسة للأسف."),
    "verlegen": build_direct_only_meta("verlegen", "مرتبك / يؤجل", "adjective", "verlegen sein / einen Termin (+A) verlegen", "تُستخدم مباشرة كصفة أو فعل متعدٍ (+A) بدون حرف جر ثابت.", "Wir verlegen das Treffen auf morgen.", "نؤجل الاجتماع إلى الغد."),

    # --- Required Fixed Prepositions ---
    "freuen": _meta(
        "verb",
        "required_prep",
        None,
        "فعل انعكاسي (sich) يعتمد معناه الزمني على حرف الجر الثابت.",
        [
            _item("auf", "Akkusativ", "+A", "عند التطلع لشيء قادم في المستقبل", "Ich freue mich auf den Urlaub.", "future_focus_auf", "required", formula="sich freuen auf (+A)", mini_example_ar="أتطلع بشوق إلى الإجازة."),
            _item("über", "Akkusativ", "+A", "عند الفرح بشيء حدث بالفعل أو يحدث الآن", "Ich freue mich über das Geschenk.", "emotion_reaction_ueber", "required", formula="sich freuen über (+A)", mini_example_ar="أنا سعيد جداً بالهدية."),
        ],
        "💡 قاعدة سريعة: المشاعر تجاه حدث وقع تأخذ (über + A)، بينما التطلع للمستقبل يأخذ (auf + A).",
        is_reflexive=True,
    ),
    "warten": _meta(
        "verb",
        "required_prep",
        None,
        "يتطلب حرف الجر الثابت (auf + A) لتحديد المنتظَر.",
        [_item("auf", "Akkusativ", "+A", "انتظار شخص أو موعد أو نتيجة قادمة", "Ich warte schon zehn Minuten auf den Bus.", "future_focus_auf", "required", formula="warten auf (+A)", mini_example_ar="أنتظر الحافلة منذ عشر دقائق.")],
        "💡 قاعدة سريعة: أفعال التطلع والترقب للمستقبل مثل warten و hoffen تأخذ غالباً (auf + A).",
    ),
    "hoffen": _meta(
        "verb",
        "required_prep",
        None,
        "يأخذ حرف الجر الثابت (auf + A) لتحديد ما تأمله.",
        [_item("auf", "Akkusativ", "+A", "الأمل في تحقق شيء مستقبلاً", "Wir hoffen auf gutes Wetter am Wochenende.", "future_focus_auf", "required", formula="hoffen auf (+A)", mini_example_ar="نأمل في طقس جيد في نهاية الأسبوع.")],
        "💡 قاعدة سريعة: التوقع والأمل في أمر قادم يأخذ دائماً (auf + A).",
    ),
    "verlassen": _meta(
        "verb",
        "required_prep",
        None,
        "بصيغة «يعتمد على» (sich) يتطلب حرف الجر الثابت (auf + A).",
        [_item("auf", "Akkusativ", "+A", "الاعتماد أو الوثوق بشخص/شيء", "Du kannst dich voll auf mich verlassen.", "future_focus_auf", "required", formula="sich verlassen auf (+A)", mini_example_ar="يمكنك الاعتماد عليّ تماماً.")],
        "💡 قاعدة سريعة: الاعتماد على طرف آخر في هدف يأخذ (auf + A).",
        is_reflexive=True,
    ),
    "vorbereiten": _meta(
        "verb",
        "direct_plus_common_prep",
        "etwas (+A) vorbereiten",
        "تُستخدم مباشرة للتحضير (+A) ومع (auf + A) للاستعداد لحدث.",
        [_item("auf", "Akkusativ", "+A", "الاستعداد أو التحضير لحدث أو امتحان قادم", "Ich bereite mich intensiv auf die Prüfung vor.", "future_focus_auf", "required", formula="sich vorbereiten auf (+A)", mini_example_ar="أستعد بجدية للامتحان.")],
        "💡 قاعدة سريعة: كل أفعال التحضير والتركيز على هدف قادم تأخذ (auf + A).",
        direct_example="Sie bereitet das Abendessen pünktlich vor.",
        direct_example_ar="هي تحضّر العشاء في الموعد.",
    ),
    "konzentrieren": _meta(
        "verb",
        "required_prep",
        None,
        "بصيغته الانعكاسية (sich) يتطلب حرف الجر الثابت (auf + A).",
        [_item("auf", "Akkusativ", "+A", "التركيز على موضوع أو مهمة محددة", "Bitte konzentriere dich auf deine Aufgabe.", "future_focus_auf", "required", formula="sich konzentrieren auf (+A)", mini_example_ar="من فضلك ركّز على مهمتك.")],
        "💡 قاعدة سريعة: توجيه الانتباه نحو هدف محدد يأخذ (auf + A).",
        is_reflexive=True,
    ),
    "achten": _meta(
        "verb",
        "required_prep",
        None,
        "بمعنى «ينتبه إلى» يتطلب حرف الجر الثابت (auf + A).",
        [_item("auf", "Akkusativ", "+A", "الانتباه أو مراعاة تفاصيل معينة", "Bitte achten Sie auf die richtige Aussprache.", "future_focus_auf", "required", formula="achten auf (+A)", mini_example_ar="يرجى الانتباه إلى النطق الصحيح.")],
        "💡 قاعدة سريعة: توجيه الانتباه نحو شيء يأخذ (auf + A).",
    ),
    "reagieren": _meta(
        "verb",
        "required_prep",
        None,
        "عند ذكر المؤثّر يتطلب حرف الجر الثابت (auf + A).",
        [_item("auf", "Akkusativ", "+A", "الاستجابة أو الرد على موقف أو رسالة", "Wie hat er auf die Nachricht reagiert?", "future_focus_auf", "required", formula="reagieren auf (+A)", mini_example_ar="كيف استجاب للرسالة؟")],
        "💡 قاعدة سريعة: الاستجابة لمؤثر أو موقف تأخذ (auf + A).",
    ),
    "verzichten": _meta(
        "verb",
        "required_prep",
        None,
        "يتطلب دائماً حرف الجر الثابت (auf + A).",
        [_item("auf", "Akkusativ", "+A", "التخلي أو الاستغناء عن شيء", "Heute verzichte ich auf Zucker im Kaffee.", "future_focus_auf", "required", formula="verzichten auf (+A)", mini_example_ar="اليوم أستغني عن السكر في القهوة.")],
        "💡 قاعدة سريعة: فعل verzichten يرتبط دائماً بـ (auf + A).",
    ),
    "hinweisen": _meta(
        "verb",
        "required_prep",
        None,
        "يتطلب حرف الجر الثابت (auf + A).",
        [_item("auf", "Akkusativ", "+A", "الإشارة أو لفت الانتباه إلى نقطة", "Der Lehrer weist auf einen wichtigen Fehler hin.", "future_focus_auf", "required", formula="hinweisen auf (+A)", mini_example_ar="يشير المعلم إلى خطأ مهم.")],
        "💡 قاعدة سريعة: توجيه الإشارة نحو نقطة يأخذ (auf + A).",
    ),
    "beziehen": _meta(
        "verb",
        "required_prep",
        None,
        "بصيغة «يستند إلى» (sich) يتطلب حرف الجر الثابت (auf + A).",
        [_item("auf", "Akkusativ", "+A", "الاستناد أو الإحالة إلى موضوع", "Meine Frage bezieht sich auf Ihren Bericht.", "future_focus_auf", "required", formula="sich beziehen auf (+A)", mini_example_ar="سؤالي يستند إلى تقريركم.")],
        "💡 قاعدة سريعة: الإشارة أو الارتباط بنقطة مرجعية يأخذ (auf + A).",
        is_reflexive=True,
    ),
    "ärgern": _meta(
        "verb",
        "required_prep",
        None,
        "فعل المشاعر الانعكاسي يأخذ حرف الجر الثابت (über + A).",
        [_item("über", "Akkusativ", "+A", "الانزعاج أو الضيق من أمر أو تصرف", "Ich ärgere mich oft über den Verkehr.", "emotion_reaction_ueber", "required", formula="sich ärgern über (+A)", mini_example_ar="كثيراً ما أنزعج من الازدحام.")],
        "💡 قاعدة سريعة: أفعال المشاعر وردود الفعل (freuen / ärgern / wundern) تأخذ (über + A).",
        is_reflexive=True,
    ),
    "wundern": _meta(
        "verb",
        "required_prep",
        None,
        "يتطلب حرف الجر الثابت (über + A).",
        [_item("über", "Akkusativ", "+A", "التعجب أو الاستغراب من شيء", "Ich wundere mich über seine schnelle Antwort.", "emotion_reaction_ueber", "required", formula="sich wundern über (+A)", mini_example_ar="أتعجب من رده السريع.")],
        "💡 قاعدة سريعة: أفعال التعجب والدهشة تأخذ (über + A).",
        is_reflexive=True,
    ),
    "beschweren": _meta(
        "verb",
        "required_prep",
        None,
        "بصيغة الشكوى (sich) يتطلب (über + A) للسبب و(bei + D) للجهة.",
        [
            _item("über", "Akkusativ", "+A", "الشكوى من مشكلة أو خدمة", "Er beschwert sich über den lauten Lärm.", "emotion_reaction_ueber", "required", formula="sich beschweren über (+A)", mini_example_ar="يشتكي من الضوضاء العالية."),
            _item("bei", "Dativ", "+D", "تقديم الشكوى لدى شخص أو جهة", "Ich beschwere mich direkt beim Chef.", "authority_bei", "required", formula="sich beschweren bei (+D)", mini_example_ar="أقدم شكوى مباشرة عند المدير."),
        ],
        "💡 قاعدة سريعة: الشكوى «من شيء» تأخذ (über + A)، و«عند شخص/جهة» تأخذ دائماً (bei + D).",
        is_reflexive=True,
    ),
    "entschuldigen": _meta(
        "verb",
        "required_prep",
        None,
        "يتطلب (für + A) للسبب أو (bei + D) للشخص.",
        [
            _item("für", "Akkusativ", "+A", "الاعتذار عن خطأ أو تصرف", "Ich entschuldige mich für die späte Antwort.", "purpose_for_fuer", "required", formula="sich entschuldigen für (+A)", mini_example_ar="أعتذر عن الرد المتأخر."),
            _item("bei", "Dativ", "+D", "الاعتذار لشخص معين", "Er entschuldigt sich bei seiner Lehrerin.", "authority_bei", "required", formula="sich entschuldigen bei (+D)", mini_example_ar="يعتذر لمعلمته."),
        ],
        "💡 قاعدة سريعة: الاعتذار «عن السبب» يأخذ (für + A)، و«أمام الشخص» يأخذ (bei + D).",
        is_reflexive=True,
    ),
    "bedanken": _meta(
        "verb",
        "required_prep",
        None,
        "يتطلب (für + A) للسبب أو (bei + D) للشخص.",
        [
            _item("für", "Akkusativ", "+A", "الشكر على مساعدة أو هدية", "Ich bedanke mich herzlich für Ihre Hilfe.", "purpose_for_fuer", "required", formula="sich bedanken für (+A)", mini_example_ar="أشكركم بحرارة على مساعدتكم."),
            _item("bei", "Dativ", "+D", "توجيه الشكر لشخص معين", "Sie bedankt sich bei ihren Freunden.", "authority_bei", "required", formula="sich bedanken bei (+D)", mini_example_ar="تشكر أصدقاءها."),
        ],
        "💡 قاعدة سريعة: الشكر «على شيء» يأخذ (für + A)، و«عند/لشخص» يأخذ (bei + D).",
        is_reflexive=True,
    ),
    "nachdenken": _meta(
        "verb",
        "required_prep",
        None,
        "يتطلب حرف الجر الثابت (über + A) لتحديد ما تفكر فيه.",
        [_item("über", "Akkusativ", "+A", "التفكير العميق في موضوع أو قرار", "Ich denke lange über deinen Vorschlag nach.", "topic_about_ueber", "required", formula="nachdenken über (+A)", mini_example_ar="أفكر طويلاً في اقتراحك.")],
        "💡 قاعدة سريعة: أفعال التفكير والحديث عن موضوع تأخذ غالباً (über + A).",
    ),
    "berichten": _meta(
        "verb",
        "required_prep",
        None,
        "يتطلب (über + A) لتحديد موضوع التقرير.",
        [_item("über", "Akkusativ", "+A", "تقديم تقرير أو خبر عن حدث", "Die Zeitung berichtet über die neuen Regeln.", "topic_about_ueber", "required", formula="berichten über (+A)", mini_example_ar="الصحيفة تنقل خبراً عن القواعد الجديدة.")],
        "💡 قاعدة سريعة: أفعال الإعلام والحديث عن الموضوعات تأخذ (über + A).",
    ),
    "verfügen": _meta(
        "verb",
        "required_prep",
        None,
        "بمعنى «يمتلك» يتطلب دائماً حرف الجر الثابت (über + A).",
        [_item("über", "Akkusativ", "+A", "امتلاك أو توفر مورد/مهارة", "Die Firma verfügt über viel Erfahrung.", "topic_about_ueber", "required", formula="verfügen über (+A)", mini_example_ar="الشركة تمتلك خبرة كبيرة.")],
        "💡 قاعدة سريعة: فعل verfügen بمعنى «يمتلك/يتوفر لديه» يأخذ دائماً (über + A).",
    ),
    "denken": _meta(
        "verb",
        "required_prep",
        None,
        "يتطلب (an + A) للتذكر أو (über + A) لإبداء الرأي.",
        [
            _item("an", "Akkusativ", "+A", "توجيه الذهن أو تذكّر شخص/شيء", "Ich denke jeden Tag an meine Familie.", "mental_target_an", "required", formula="denken an (+A)", mini_example_ar="أفكر كل يوم في عائلتي."),
            _item("über", "Akkusativ", "+A", "تقييم أو تكوين رأي حول موضوع", "Was denkst du über diesen Plan?", "topic_about_ueber", "required", formula="denken über (+A)", mini_example_ar="ما رأيك في هذه الخطة؟"),
        ],
        "💡 قاعدة سريعة: «أفكر في/أتذكر» يأخذ (an + A)، بينما «رأيي حول موضوع» يأخذ (über + A).",
    ),
    "erinnern": _meta(
        "verb",
        "required_prep",
        None,
        "يتطلب حرف الجر الثابت (an + A).",
        [_item("an", "Akkusativ", "+A", "تذكّر شخص أو موقف من الماضي", "Ich erinnere mich gern an unseren Urlaub.", "mental_target_an", "required", formula="sich erinnern an (+A)", mini_example_ar="أتذكر بسعادة إجازتنا.")],
        "💡 قاعدة سريعة: التفكير في شيء وتذكّره يأخذان (an + A) لأن الانتباه يتجه إليه.",
        is_reflexive=True,
    ),
    "teilnehmen": _meta(
        "verb",
        "required_prep",
        None,
        "يتطلب دائماً حرف الجر الثابت (an + D).",
        [_item("an", "Dativ", "+D", "المشاركة الفعلية في فعالية أو دورة", "Ich nehme aktiv an dem Sprachkurs teil.", "participation_an", "required", formula="teilnehmen an (+D)", mini_example_ar="أشارك بنشاط في دورة اللغة.")],
        "💡 قاعدة سريعة: التواجد أو المشاركة داخل إطار حدث يأخذ دائماً (an + D).",
    ),
    "zweifeln": _meta(
        "verb",
        "required_prep",
        None,
        "يتطلب حرف الجر الثابت (an + D).",
        [_item("an", "Dativ", "+D", "الشك في صحة أو جدوى شيء", "Niemand zweifelt an deiner Ehrlichkeit.", "participation_an", "required", formula="zweifeln an (+D)", mini_example_ar="لا أحد يشك في صدقك.")],
        "💡 قاعدة سريعة: الشك في أمر قائم يأخذ (an + D).",
    ),
    "leiden": _meta(
        "verb",
        "required_prep",
        None,
        "يتطلب (an + D) للأمراض أو (unter + D) للضغوط.",
        [
            _item("an", "Dativ", "+D", "المعاناة من مرض أو مشكلة صحية", "Er leidet an einer starken Allergie.", "participation_an", "required", formula="leiden an (+D)", mini_example_ar="يعاني من حساسية شديدة."),
            _item("unter", "Dativ", "+D", "المعاناة تحت ضغط أو ظروف خارجية", "Viele Menschen leiden unter dem Stress.", "pressure_unter", "required", formula="leiden unter (+D)", mini_example_ar="كثيرون يعانون تحت وطأة التوتر."),
        ],
        "💡 قاعدة سريعة: للأمراض يأخذ (an + D)، وللضغوط والظروف السيئة يأخذ (unter + D).",
    ),
    "interessiert": _meta(
        "adjective",
        "direct_plus_common_prep",
        "sehr interessiert sein",
        "صفة تُستخدم مباشرة، ومع المجال تأخذ (an + D).",
        [_item("an", "Dativ", "+D", "مهتم بمجال أو موضوع معين", "Ich bin an deutscher Literatur interessiert.", "participation_an", "required", formula="interessiert sein an (+D)", mini_example_ar="أنا مهتم بالأدب الألماني.")],
        "💡 قاعدة سريعة: الصفة/الاسم (interessiert / Interesse) يأخذان (an + D)، بينما الفعل يأخذ (für + A)!",
        direct_example="Die Studierenden hören interessiert zu.",
        direct_example_ar="يستمع الطلاب باهتمام.",
    ),
    "interessieren": _meta(
        "verb",
        "required_prep",
        None,
        "مع sich يتطلب دائماً حرف الجر الثابت (für + A).",
        [_item("für", "Akkusativ", "+A", "الاهتمام والميل لموضوع", "Ich interessiere mich sehr für Musik.", "purpose_for_fuer", "required", formula="sich interessieren für (+A)", mini_example_ar="أهتم كثيراً بالموسيقى.")],
        "💡 قاعدة سريعة: الفعل sich interessieren يأخذ (für + A)، بينما الاسم Interesse يأخذ (an + D).",
        is_reflexive=True,
    ),
    "bitten": _meta(
        "verb",
        "required_prep",
        None,
        "يتطلب الشخص (+A) وحرف الجر الثابت (um + A) للطلب.",
        [_item("um", "Akkusativ", "+A", "طلب مساعدة أو معلومة بأدب", "Ich bitte Sie um eine kurze Antwort.", "request_um", "required", formula="jemanden (+A) um (+A) bitten", mini_example_ar="أرجو منكم رداً قصيراً.")],
        "💡 قاعدة سريعة: حرف الجر (um) يأخذ دائماً Akkusativ (+A) ويُستخدم مع أفعال الطلب.",
    ),
    "bewerben": _meta(
        "verb",
        "required_prep",
        None,
        "يتطلب (um + A) للوظيفة و(bei + D) للجهة.",
        [
            _item("um", "Akkusativ", "+A", "التقدم لوظيفة أو منحة", "Ich bewerbe mich um diese neue Stelle.", "request_um", "required", formula="sich bewerben um (+A)", mini_example_ar="أتقدم لهذه الوظيفة الجديدة."),
            _item("bei", "Dativ", "+D", "التقدم لدى شركة أو مؤسسة", "Sie bewirbt sich bei einer großen Bank.", "authority_bei", "required", formula="sich bewerben bei (+D)", mini_example_ar="تتقدم للعمل لدى بنك كبير."),
        ],
        "💡 قاعدة سريعة: التقديم «على الوظيفة» يأخذ (um + A)، و«لدى الشركة» يأخذ (bei + D).",
        is_reflexive=True,
    ),
    "kümmern": _meta(
        "verb",
        "required_prep",
        None,
        "بصيغة الرعاية (sich) يتطلب دائماً حرف الجر الثابت (um + A).",
        [_item("um", "Akkusativ", "+A", "الاهتمام والاعتناء بشخص أو مهمة", "Ich kümmere mich am Nachmittag um die Kinder.", "request_um", "required", formula="sich kümmern um (+A)", mini_example_ar="أعتني بالأطفال بعد الظهر.")],
        "💡 قاعدة سريعة: حرف الجر (um) يتبعه دائماً Akkusativ (+A).",
        is_reflexive=True,
    ),
    "abhängen": _meta(
        "verb",
        "required_prep",
        None,
        "بمعنى «يعتمد على» يتطلب دائماً (von + D).",
        [_item("von", "Dativ", "+D", "التوقف أو الاعتماد على عامل آخر", "Der Ausflug hängt vom Wetter ab.", "origin_topic_von", "required", formula="abhängen von (+D)", mini_example_ar="تعتمد الرحلة على حالة الطقس.")],
        "💡 قاعدة سريعة: حرف الجر (von) يأخذ دائماً Dativ (+D) (غالباً vom).",
    ),
    "abhängig": _meta(
        "adjective",
        "direct_plus_common_prep",
        "abhängig sein",
        "تُستخدم مباشرة، وعند ذكر العامل المؤثّر تأخذ (von + D).",
        [_item("von", "Dativ", "+D", "معتمد على أو خاضع لتأثير شيء", "Der Preis ist von der Saison abhängig.", "origin_topic_von", "required", formula="abhängig sein von (+D)", mini_example_ar="السعر يعتمد على الموسم.")],
        "💡 قاعدة سريعة: حرف الجر (von) يتبعه دائماً Dativ (+D).",
        direct_example="Niemand möchte finanziell abhängig sein.",
        direct_example_ar="لا أحد يريد أن يكون معتمداً مالياً على غيره.",
    ),
    "warnen": _meta(
        "verb",
        "direct_plus_common_prep",
        "jemanden (+A) warnen",
        "تُستخدم مباشرة لتحذير شخص (+A) ومع (vor + D) لتحديد الخطر.",
        [_item("vor", "Dativ", "+D", "التحذير من خطر أو خطأ محتمل", "Der Arzt warnt den Patienten vor dem Rauchen.", "fear_warn_vor", "required", formula="jemanden (+A) vor (+D) warnen", mini_example_ar="يحذر الطبيب المريض من التدخين.")],
        "💡 قاعدة سريعة: أفعال التحذير والخوف والحماية تأخذ دائماً (vor + D).",
        direct_example="Ich warne dich zum letzten Mal!",
        direct_example_ar="أحذرك للمرة الأخيرة!",
    ),
    "beitragen": _meta(
        "verb",
        "required_prep",
        None,
        "يتطلب دائماً حرف الجر الثابت (zu + D).",
        [_item("zu", "Dativ", "+D", "المساهمة في تحقيق نتيجة", "Regelmäßiger Sport trägt zur Gesundheit bei.", "target_recipient_zu", "required", formula="beitragen zu (+D)", mini_example_ar="الرياضة المنتظمة تساهم في الصحة.")],
        "💡 قاعدة سريعة: المساهمة أو التأدية لنتيجة تأخذ (zu + D).",
    ),
    "bestehen": _meta(
        "verb",
        "direct_plus_common_prep",
        "eine Prüfung (+A) bestehen",
        "تُستخدم مباشرة بمعنى «ينجح في امتحان» (+A)، ومع حروف الجر يتغير المعنى.",
        [
            _item("aus", "Dativ", "+D", "يتكوّن من عناصر أو أجزاء", "Die Prüfung besteht aus vier Teilen.", "material_aus", "required", formula="bestehen aus (+D)", mini_example_ar="يتكوّن الامتحان من أربعة أجزاء."),
            _item("auf", "Dativ", "+D", "الإصرار بحزم على مطلب أو حق", "Er besteht auf seiner Meinung.", "insist_auf_dat", "required", formula="bestehen auf (+D)", mini_example_ar="هو يُصر على رأيه."),
            _item("in", "Dativ", "+D", "يكمن في / يتمثل في", "Das Problem besteht in den hohen Kosten.", "location_abstract_in", "required", formula="bestehen in (+D)", mini_example_ar="تكمن المشكلة في التكاليف العالية."),
        ],
        "💡 قاعدة سريعة: «ينجح في» (+A مباشر)، «يتكوّن من» (aus + D)، و«يُصر على» (auf + D).",
        direct_example="Sie besteht die B2-Prüfung mit Erfolg.",
        direct_example_ar="هي تجتاز امتحان B2 بنجاح.",
    ),
}

KNOWN_FIXED_PREPOSITIONS = KNOWN_USAGE_PATTERNS
NO_PREPOSITION_DEFAULT = build_direct_only_meta("")


def _extract_lookup_candidates(raw_word: str) -> List[str]:
    """Produces ordered lookup keys preserving reflexive 'sich <verb>' before base verb."""
    clean = (raw_word or "").strip()
    if not clean:
        return []
    base = re.split(r"[,;(]", clean)[0].strip()
    no_slash = base.replace("/", "").strip()
    low = no_slash.lower()

    candidates: List[str] = []
    # Check exact reflexive compound first (e.g., 'sich aussetzen')
    if low.startswith("sich "):
        candidates.append(re.sub(r"\s+", " ", low))
    elif ", sich" in clean.lower():
        verb_part = low.split(",")[0].strip()
        if verb_part:
            candidates.append(f"sich {verb_part}")

    words = [w for w in low.split() if w not in {"der", "die", "das", "ein", "eine", "sich", "etwas", "jemanden", "jemandem", "sein", "haben"}]
    if words:
        candidates.append(words[0])
        if len(words) > 1:
            candidates.append(words[-1])
    return [c for c in candidates if c]


def lookup_known_preposition(word: str = "") -> Optional[Dict[str, Any]]:
    """Checks authoritative fixed/pattern dictionary before falling back to AI."""
    for cand in _extract_lookup_candidates(word):
        hit = KNOWN_USAGE_PATTERNS.get(cand)
        if hit:
            return {
                "schema_version": SCHEMA_VERSION,
                "pos": hit["pos"],
                "is_reflexive": bool(hit.get("is_reflexive", False)),
                "usage_mode": hit["usage_mode"],
                "direct_pattern": hit["direct_pattern"],
                "direct_note_ar": hit["direct_note_ar"],
                "direct_example": hit.get("direct_example"),
                "direct_example_ar": hit.get("direct_example_ar"),
                "has_preposition": bool(hit["has_preposition"]),
                "items": [dict(x) for x in hit["items"]],
                "pattern_tip_ar": hit["pattern_tip_ar"],
            }
    return None


def _normalize_case(prep: str, raw_case: str, raw_short: str) -> tuple[str, str]:
    p_low = prep.lower().strip()
    if p_low in FIXED_PREPOSITION_CASES:
        return FIXED_PREPOSITION_CASES[p_low]

    combined = f"{raw_case} {raw_short}".upper()
    if "+G" in combined or "GEN" in combined:
        return ("Genitiv", "+G")
    if "+D" in combined or "DAT" in combined:
        return ("Dativ", "+D")
    return ("Akkusativ", "+A")


def _clean_tip(raw_tip: Any, normalized_items: List[Dict[str, str]]) -> str:
    tip = str(raw_tip or "").strip()
    bad_phrases = ("حرف جر انعكاسي", "يأتي مفعولاً به", "ohne (+A)", "بدون حرف جر (+A)")
    if not tip or any(bp in tip for bp in bad_phrases):
        first = normalized_items[0]
        return f"💡 قاعدة سريعة: ترتبط الكلمة في هذا المعنى بحرف الجر ({first['preposition']} {first['case_short']})."
    return tip if tip.startswith("💡") else f"💡 {tip}"


def normalize_preposition_meta(raw: Any, word: str = "", arabic: str = "") -> Dict[str, Any]:
    """Validates and normalizes AI-returned or v1/v2 preposition_meta into strict schema_version=3."""
    known = lookup_known_preposition(word)
    if known:
        return known

    if not isinstance(raw, dict):
        return build_direct_only_meta(word, arabic=arabic)

    raw_pos = str(raw.get("pos") or "").strip().lower()
    pos = raw_pos if raw_pos in VALID_POS else infer_pos(word)
    refl = bool(raw.get("is_reflexive")) or detect_reflexive(word)

    raw_items = raw.get("items")
    normalized_items: List[Dict[str, str]] = []
    seen_pairs = set()

    if isinstance(raw_items, list):
        for entry in raw_items[:4]:
            if not isinstance(entry, dict):
                continue
            prep_raw = str(entry.get("preposition") or "").strip().lower()
            prep = re.split(r"[\s(+/]", prep_raw)[0].strip()
            # Strictly block fake 'ohne' / 'none' / 'بدون' pseudo-prepositions!
            if not prep or prep in FORBIDDEN_PSEUDO_PREPS or prep not in (set(FIXED_PREPOSITION_CASES) | WECHSEL_PREPOSITIONS):
                continue

            case_name, case_short = _normalize_case(
                prep,
                str(entry.get("case") or ""),
                str(entry.get("case_short") or ""),
            )
            pair_key = f"{prep}:{case_short}"
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)

            strength_raw = str(entry.get("strength") or "required").strip().lower()
            strength = "common" if strength_raw == "common" else "required"
            formula = str(entry.get("formula") or "").strip() or f"{prep} ({case_short})"
            when_ar = str(entry.get("when_ar") or "").strip() or f"استخدام حرف الجر ({prep}) مع الكلمة"
            mini_example = str(entry.get("mini_example") or "").strip()
            mini_example_ar = str(entry.get("mini_example_ar") or "").strip()
            pattern_key = str(entry.get("pattern_key") or f"prep_{prep}").strip()

            normalized_items.append({
                "preposition": prep,
                "case": case_name,
                "case_short": case_short,
                "strength": strength,
                "formula": formula,
                "when_ar": when_ar,
                "mini_example": mini_example,
                "mini_example_ar": mini_example_ar,
                "pattern_key": pattern_key,
            })

    raw_dp = raw.get("direct_pattern")
    dp = str(raw_dp).strip() if raw_dp and str(raw_dp).strip().lower() not in ("null", "none", "-") else None
    raw_dn = raw.get("direct_note_ar")
    dn = str(raw_dn).strip() if raw_dn and str(raw_dn).strip().lower() not in ("null", "none", "-") else None
    raw_de = raw.get("direct_example")
    de = str(raw_de).strip() if raw_de and str(raw_de).strip().lower() not in ("null", "none", "-") else None
    raw_dea = raw.get("direct_example_ar")
    dea = str(raw_dea).strip() if raw_dea and str(raw_dea).strip().lower() not in ("null", "none", "-") else None

    if not normalized_items:
        return build_direct_only_meta(
            word,
            arabic=arabic,
            pos=pos,
            direct_pattern=dp,
            direct_note_ar=dn,
            direct_example=de,
            direct_example_ar=dea,
            is_reflexive=refl,
        )

    raw_mode = str(raw.get("usage_mode") or "").strip().lower()
    if raw_mode in ("direct_plus_common_prep", "required_prep"):
        usage_mode = raw_mode
    elif dp or de or any(it["strength"] == "common" for it in normalized_items):
        usage_mode = "direct_plus_common_prep"
    else:
        usage_mode = "required_prep"

    if usage_mode == "required_prep":
        dp = None
        de = None
        dea = None
        if not dn or "حرف جر انعكاسي" in dn:
            first = normalized_items[0]
            dn = f"تتطلب حرف الجر الثابت ({first['preposition']} {first['case_short']})."
    else:
        clean_base = _strip_leading_sich_and_slashes(word)
        if not dp or re.search(r"(etwas|jemanden)\s*/\s*(jemanden|etwas)\s+sich\b", dp, re.IGNORECASE):
            dp = f"etwas (+A) {clean_base}" if pos == "verb" else clean_base
        if not dn or "حرف جر انعكاسي" in dn or "يأتي مفعولاً به" in dn:
            dn = "تُستخدم مباشرة في الجملة، وتأخذ أيضاً حرف الجر الشائع حسب المعنى."
        if not de:
            fb = build_direct_only_meta(word, arabic=arabic, pos=pos, is_reflexive=refl)
            de = fb.get("direct_example")
            dea = dea or fb.get("direct_example_ar")

    return {
        "schema_version": SCHEMA_VERSION,
        "pos": pos,
        "is_reflexive": refl,
        "usage_mode": usage_mode,
        "direct_pattern": dp,
        "direct_note_ar": dn,
        "direct_example": de,
        "direct_example_ar": dea,
        "has_preposition": True,
        "items": normalized_items,
        "pattern_tip_ar": _clean_tip(raw.get("pattern_tip_ar"), normalized_items),
    }


def _strip_json_fences(raw_text: str) -> str:
    cleaned = re.sub(r"^```(?:json)?\s*", "", (raw_text or "").strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def enrich_preposition_batch_ai(items: List[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
    """
    Analyzes Schema v3 preposition & direct-usage metadata for a batch of vocab items:
    [{"id": 1, "word": "...", "arabic": "..."}].
    Ensures zero fake 'ohne' prepositions, conjugated full sentences, and Arabic translations.
    """
    if not items:
        return {}

    result: Dict[int, Dict[str, Any]] = {}
    ai_needed: List[Dict[str, Any]] = []

    for it in items:
        wid = int(it["id"])
        word = str(it.get("word") or "").strip()
        arabic = str(it.get("arabic") or "").strip()
        known = lookup_known_preposition(word)
        if known:
            result[wid] = known
        else:
            ai_needed.append({"id": wid, "word": word, "arabic": arabic})

    if not ai_needed or not GEMINI_API_KEY:
        for it in ai_needed:
            result[int(it["id"])] = build_direct_only_meta(it.get("word", ""), arabic=it.get("arabic", ""))
        return result

    prompt = f"""Du bist ein hochpräziser deutscher Grammatik-Experte für DaF (Goethe/Duden B1-C2) mit perfektem Hocharabisch.
Klassifiziere jedes deutsche Wort/Ausdruck exakt im Schema v3:

STRENGE VERBOTE & REGELN:
1. NIEMALS "ohne", "none", "null" oder "بدون" als Präposition in "items" angeben! Wenn das Wort ohne Präposition verwendet wird, gehört das in "direct_pattern" + "direct_example" (und "has_preposition": false / "items": [] bei direct_only).
2. Reflexivpronomen "sich" ist KEINE Präposition ("ضمير انعكاسي", NIEMALS "حرف جر انعكاسي")! Bei reflexiven Verben ohne feste Präposition wie "sich aussetzen": "usage_mode": "direct_only", "is_reflexive": true, "direct_pattern": "sich (+A/D) ... aussetzen".
3. JEDES Beispiel ("direct_example" und "items[].mini_example") MUSS ein vollständiger, konjugierter deutscher Aussagesatz mit Subjekt und konjugiertem Verb sein (z.B. "Die Bank setzt die Zahlung aus."), NIEMALS ein Infinitiv-Fragment wie "Die Zahlung aussetzen."!
4. JEDES Beispiel braucht eine präzise arabische Übersetzung ("direct_example_ar", "mini_example_ar").
5. Für direkte Verben auf Arabisch richtig formulieren: "يأخذ مفعولاً به مباشراً" (NICHT "الفعل يأتي مفعولاً به").

Felder pro Item:
- "id": exakt Input-ID
- "pos": "verb" | "adjective" | "noun" | "phrase"
- "is_reflexive": boolean
- "usage_mode": "direct_only" | "direct_plus_common_prep" | "required_prep"
- "direct_pattern": deutsches Muster (z.B. "etwas (+A) abarbeiten"), oder null wenn NUR required_prep
- "direct_note_ar": klare kurze arabische Erklärung (max 12 Wörter)
- "direct_example": vollständiger konjugierter deutscher Satz (oder null bei required_prep)
- "direct_example_ar": arabische Übersetzung von direct_example (oder null)
- "has_preposition": boolean (false bei direct_only)
- "items": bei direct_only [], sonst Liste von {{"preposition": "...", "case": "Akkusativ|Dativ|Genitiv", "case_short": "+A|+D|+G", "strength": "required|common", "formula": "...", "when_ar": "...", "mini_example": "...", "mini_example_ar": "...", "pattern_key": "..."}}
- "pattern_tip_ar": null bei direct_only, sonst "💡 قاعدة سريعة: ..." (max 24 Wörter)

Input:
{json.dumps(ai_needed, ensure_ascii=False)}

Antworte ausschließlich als JSON: {{"items": [...]}}"""

    client = genai.Client(
        api_key=GEMINI_API_KEY,
        http_options=types.HttpOptions(timeout=20000),
    )
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        temperature=0.0,
    )

    src_by_id = {int(it["id"]): it for it in ai_needed}
    for model_name in CANDIDATE_MODELS:
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=config,
            )
            if resp and resp.text:
                parsed = json.loads(_strip_json_fences(resp.text))
                arr = parsed.get("items") if isinstance(parsed, dict) else parsed
                if isinstance(arr, list):
                    for entry in arr:
                        if not isinstance(entry, dict) or "id" not in entry:
                            continue
                        wid = int(entry["id"])
                        src = src_by_id.get(wid, {})
                        result[wid] = normalize_preposition_meta(entry, src.get("word", ""), src.get("arabic", ""))
                    break
        except Exception as err:
            logger.warning(f"Preposition analyzer model '{model_name}' failed: {err}. Trying fallback...")
            continue

    for it in ai_needed:
        wid = int(it["id"])
        if wid not in result:
            result[wid] = build_direct_only_meta(it.get("word", ""), arabic=it.get("arabic", ""))
    return result


def fallback_deep_explain(word: str, arabic: str = "", preposition_meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Deterministic fallback explanation if Gemini is temporarily unavailable."""
    meta = preposition_meta or lookup_known_preposition(word) or build_direct_only_meta(word, arabic=arabic)
    clean_w = (word or "").replace("/", "").strip()
    meanings: List[Dict[str, str]] = []

    if meta.get("direct_pattern"):
        meanings.append({
            "title_ar": "الاستخدام المباشر (بدون حرف جر)",
            "pattern": meta["direct_pattern"],
            "example_de": meta.get("direct_example") or clean_w,
            "example_ar": meta.get("direct_example_ar") or (arabic or "استخدام مباشر في الجملة."),
        })
    for it in (meta.get("items") or []):
        meanings.append({
            "title_ar": f"مع حرف الجر ({it.get('preposition')} {it.get('case_short')})",
            "pattern": it.get("formula") or f"{it.get('preposition')} ({it.get('case_short')})",
            "example_de": it.get("mini_example") or "",
            "example_ar": it.get("mini_example_ar") or it.get("when_ar") or "",
        })

    refl_note = None
    if meta.get("is_reflexive") or detect_reflexive(word):
        refl_note = "تنبيه: «sich» هنا ضمير انعكاسي وليس حرف جر؛ يتغير تصريفه مع الفاعل (mich / dich / sich / uns / euch)."

    return {
        "summary_ar": meta.get("pattern_tip_ar") or meta.get("direct_note_ar") or f"شرح استخدام «{clean_w}» ({arabic}).",
        "meanings": meanings,
        "reflexive_note_ar": refl_note,
        "common_mistake_ar": "تأكّد من تصريف الفعل مع الفاعل ومن حالة الاسم بعد حرف الجر (Akkusativ أم Dativ) أو المفعول المباشر.",
    }


def generate_deep_explain(word: str, arabic: str = "", preposition_meta: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Generates a deep, crystal-clear learner-friendly Arabic breakdown with examples and mistakes."""
    clean_w = (word or "").strip()
    if not clean_w:
        return fallback_deep_explain(word, arabic, preposition_meta)

    if not GEMINI_API_KEY:
        return fallback_deep_explain(word, arabic, preposition_meta)

    prompt = f"""اشرح للمتعلم العربي بأسلوب مبسط وعملي جداً كلمة/تعبير: "{clean_w}" (المعنى: "{arabic or ''}").
أريد شرحاً أعمق من البطاقة العادية بدون إطالة مملة:
- "summary_ar": ملخص ذكي وواضح بالعربية السهلة يوضح الفكرة الأساسية والفرق بين معانيها إن تعددت (2-3 جمل قصيرة).
- "meanings": مصفوفة (1 إلى 3 عناصر) توضح كل استخدام أو حرف جر:
  - "title_ar": اسم المعنى/الاستخدام بالعربية
  - "pattern": التركيب الألماني مثل "etwas (+A) aussetzen" أو "etwas an (+D) auszusetzen haben"
  - "example_de": جملة ألمانية كاملة متصرفة وطبيعية
  - "example_ar": ترجمة عربية دقيقة للجملة
- "reflexive_note_ar": ملاحظة مختصرة إن كان للفعل صيغة انعكاسية مع sich والفرق في المعنى، وإلا null.
- "common_mistake_ar": خطأ شائع يقع فيه متعلمو الألمانية مع هذه الكلمة وكيف تتجنبه في جملة واحدة.

أجب حصراً بصيغة JSON مطابقة:
{{"summary_ar": "...", "meanings": [{{"title_ar": "...", "pattern": "...", "example_de": "...", "example_ar": "..."}}], "reflexive_note_ar": null, "common_mistake_ar": "..."}}"""

    client = genai.Client(
        api_key=GEMINI_API_KEY,
        http_options=types.HttpOptions(timeout=20000),
    )
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        temperature=0.15,
    )

    for model_name in CANDIDATE_MODELS:
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=config,
            )
            if resp and resp.text:
                parsed = json.loads(_strip_json_fences(resp.text))
                if isinstance(parsed, dict) and parsed.get("summary_ar"):
                    meanings = []
                    for m in (parsed.get("meanings") or [])[:4]:
                        if isinstance(m, dict) and (m.get("example_de") or m.get("pattern")):
                            meanings.append({
                                "title_ar": str(m.get("title_ar") or "").strip(),
                                "pattern": str(m.get("pattern") or "").strip(),
                                "example_de": str(m.get("example_de") or "").strip(),
                                "example_ar": str(m.get("example_ar") or "").strip(),
                            })
                    refl = parsed.get("reflexive_note_ar")
                    if refl and str(refl).strip().lower() in ("null", "none", "-"):
                        refl = None
                    return {
                        "summary_ar": str(parsed.get("summary_ar") or "").strip(),
                        "meanings": meanings,
                        "reflexive_note_ar": str(refl).strip() if refl else None,
                        "common_mistake_ar": str(parsed.get("common_mistake_ar") or "").strip(),
                    }
        except Exception as err:
            logger.warning(f"Deep explain model '{model_name}' failed: {err}. Trying fallback...")
            continue

    return fallback_deep_explain(word, arabic, preposition_meta)


def analyze_prepositions_batch(texts: List[str]) -> Dict[str, Dict[str, Any]]:
    """
    Batch-analyzes Schema v3 preposition & direct-usage metadata for a list of German clip strings.
    Returns {original_text: preposition_meta}.
    """
    clean_texts = [t.strip() for t in texts if t and t.strip()]
    if not clean_texts:
        return {}

    payload_items = [{"id": idx, "word": txt, "arabic": ""} for idx, txt in enumerate(clean_texts)]
    by_id = enrich_preposition_batch_ai(payload_items)
    return {txt: by_id.get(idx, build_direct_only_meta(txt)) for idx, txt in enumerate(clean_texts)}
