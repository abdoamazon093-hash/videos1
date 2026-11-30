import json
import logging
import re
from typing import Any, Dict, List, Optional
from google import genai
from google.genai import types
from app.config import GEMINI_API_KEY

logger = logging.getLogger("preposition_analyzer")

CANDIDATE_MODELS = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]
SCHEMA_VERSION = 2
VALID_POS = {"verb", "adjective", "noun", "phrase"}
VALID_MODES = {"direct_only", "direct_plus_common_prep", "required_prep"}

# Strict deterministic case validation for non-Wechsel prepositions
FIXED_PREPOSITION_CASES = {
    "für": ("Akkusativ", "+A"),
    "gegen": ("Akkusativ", "+A"),
    "um": ("Akkusativ", "+A"),
    "durch": ("Akkusativ", "+A"),
    "ohne": ("Akkusativ", "+A"),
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
) -> Dict[str, str]:
    return {
        "preposition": prep,
        "case": case,
        "case_short": case_short,
        "strength": "common" if strength == "common" else "required",
        "when_ar": when_ar,
        "mini_example": mini_example,
        "pattern_key": pattern_key,
    }


def _meta(
    pos: str,
    usage_mode: str,
    direct_pattern: Optional[str],
    direct_note_ar: Optional[str],
    items: List[Dict[str, str]],
    tip: Optional[str],
) -> Dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "pos": pos,
        "usage_mode": usage_mode,
        "direct_pattern": direct_pattern,
        "direct_note_ar": direct_note_ar,
        "has_preposition": len(items) > 0,
        "items": items,
        "pattern_tip_ar": tip,
    }


def infer_pos(raw_word: str) -> str:
    clean = (raw_word or "").strip()
    if not clean:
        return "verb"
    base = re.split(r"[,;(]", clean)[0].strip()
    low = base.lower()
    if low.startswith(("der ", "die ", "das ", "ein ", "eine ")):
        return "noun"
    tokens = base.replace("/", "").split()
    if len(tokens) >= 3:
        return "phrase"
    if len(tokens) == 1 and re.match(r"^[A-ZÄÖÜ]", base):
        return "noun"
    if any(t.lower().endswith(("en", "ern", "eln")) for t in tokens):
        return "verb"
    if len(tokens) == 1:
        return "adjective"
    return "phrase"


def build_direct_only_meta(word: str = "", pos: Optional[str] = None, direct_pattern: Optional[str] = None, direct_note_ar: Optional[str] = None) -> Dict[str, Any]:
    detected_pos = pos if pos in VALID_POS else infer_pos(word)
    clean_base = re.split(r"[,;(]", (word or "").strip())[0].strip().replace("/", "")
    if not direct_pattern:
        if detected_pos == "verb":
            direct_pattern = f"etwas / jemanden {clean_base}" if clean_base else "etwas (+A)"
        elif detected_pos == "noun":
            direct_pattern = clean_base or "Nomen direkt im Satz"
        elif detected_pos == "adjective":
            direct_pattern = f"etwas / jemand ist {clean_base}" if clean_base else "Adjektiv direkt"
        else:
            direct_pattern = clean_base or None
    if not direct_note_ar:
        if detected_pos == "verb":
            direct_note_ar = "تُستخدم مباشرة مع المفعول به بدون حرف جر ثابت"
        elif detected_pos == "noun":
            direct_note_ar = "اسم يُستخدم مباشرة في الجملة بدون حرف جر ثابت"
        elif detected_pos == "adjective":
            direct_note_ar = "صفة تُستخدم مباشرة لوصف الاسم بدون حرف جر ثابت"
        else:
            direct_note_ar = "تعبير يُستخدم مباشرة بدون حرف جر ثابت"

    return {
        "schema_version": SCHEMA_VERSION,
        "pos": detected_pos,
        "usage_mode": "direct_only",
        "direct_pattern": direct_pattern,
        "direct_note_ar": direct_note_ar,
        "has_preposition": False,
        "items": [],
        "pattern_tip_ar": None,
    }


# Authoritative schema_version=2 reference dictionary (required_prep, direct_plus_common_prep, direct_only)
KNOWN_USAGE_PATTERNS: Dict[str, Dict[str, Any]] = {
    # --- Direct + Common Preposition (Hybrid) ---
    "abschließen": _meta(
        "verb",
        "direct_plus_common_prep",
        "etwas (+A) abschließen / abgeschlossen",
        "تُستخدم مباشرة بمعنى «يُنهي/يُغلق» وتأخذ (mit + D) عند إنهاء موضوع.",
        [_item("mit", "Dativ", "+D", "عند القول: انتهى من شيء ما / أغلق موضوعاً", "Ich habe mit diesem Thema abgeschlossen.", "interaction_start_end_mit", "common")],
        "💡 قاعدة سريعة: معظم أفعال البدء والإنهاء تأخذ مباشرة المفعول به (+A) أو حرف الجر (mit + D).",
    ),
    "anfangen": _meta(
        "verb",
        "direct_plus_common_prep",
        "etwas (+A) anfangen",
        "تُستخدم مباشرة (+A) أو شائعاً مع (mit + D) لبدء نشاط.",
        [_item("mit", "Dativ", "+D", "البدء في نشاط أو دورة أو عمل", "Wir fangen morgen mit dem Kurs an.", "cooperation_with_mit", "common")],
        "💡 قاعدة سريعة: أفعال البدء والتوقف (anfangen / beginnen / aufhören) تأخذ غالباً (mit + D).",
    ),
    "beginnen": _meta(
        "verb",
        "direct_plus_common_prep",
        "etwas (+A) beginnen",
        "تُستخدم مباشرة (+A) أو شائعاً مع (mit + D) لبدء مرحلة.",
        [_item("mit", "Dativ", "+D", "البدء بمهمة أو مرحلة", "Er beginnt heute mit der Arbeit.", "cooperation_with_mit", "common")],
        "💡 قاعدة سريعة: أفعال البدء والتوقف تأخذ (mit + D) مع الأسماء.",
    ),
    "aufhören": _meta(
        "verb",
        "direct_plus_common_prep",
        "etwas zu tun aufhören",
        "تُستخدم مع (mit + D) عند التوقف عن اسم/عادة.",
        [_item("mit", "Dativ", "+D", "التوقف عن عادة أو عمل", "Er hat mit dem Rauchen aufgehört.", "cooperation_with_mit", "common")],
        "💡 قاعدة سريعة: التوقف عن نشاط يأخذ دائماً (mit + D).",
    ),
    "arbeiten": _meta(
        "verb",
        "direct_plus_common_prep",
        "viel / hart arbeiten",
        "تُستخدم مباشرة بدون حرف جر أو مع (an + D) لمشروع محدد.",
        [_item("an", "Dativ", "+D", "العمل على تطوير مشروع أو ملف", "Wir arbeiten an einem neuen Projekt.", "participation_an", "common")],
        "💡 قاعدة سريعة: العمل المستمر على مشروع قائم يأخذ (an + D).",
    ),
    "danken": _meta(
        "verb",
        "direct_plus_common_prep",
        "jemandem (+D) danken",
        "تُستخدم مباشرة مع Dativ للشخص، ومع (für + A) لذكر سبب الشكر.",
        [_item("für", "Akkusativ", "+A", "تقديم الشكر على معروف أو هدية", "Ich danke dir für deine Unterstützung.", "purpose_for_fuer", "common")],
        "💡 قاعدة سريعة: الشخص يأخذ Dativ (+D) مباشرة، وسبب الشكر يأخذ (für + A).",
    ),
    "einladen": _meta(
        "verb",
        "direct_plus_common_prep",
        "jemanden (+A) einladen",
        "تُستخدم مباشرة للشخص (+A) ومع (zu + D) لذكر المناسبة.",
        [_item("zu", "Dativ", "+D", "دعوة شخص إلى مناسبة أو طعام", "Ich lade dich zu meinem Geburtstag ein.", "target_recipient_zu", "common")],
        "💡 قاعدة سريعة: الشخص المدعو (+A) والمناسبة تأخذ (zu + D).",
    ),
    "fragen": _meta(
        "verb",
        "direct_plus_common_prep",
        "jemanden (+A) etwas fragen",
        "تُستخدم مباشرة للسؤال عن شخص/شيء، أو مع (nach + D) للاستفسار.",
        [_item("nach", "Dativ", "+D", "السؤال أو الاستفسار عن معلومة أو حال", "Sie fragt nach dem Weg.", "inquiry_nach", "common")],
        "💡 قاعدة سريعة: الاستفسار عن شيء محدد يأخذ غالباً (nach + D).",
    ),
    "sprechen": _meta(
        "verb",
        "direct_plus_common_prep",
        "eine Sprache (+A) sprechen",
        "تُستخدم مباشرة مع اللغات (+A)، ومع حروف الجر لتحديد الموضوع أو الشخص.",
        [
            _item("über", "Akkusativ", "+A", "التحدث بالتفصيل حول موضوع", "Wir sprechen über das neue Projekt.", "topic_about_ueber", "common"),
            _item("mit", "Dativ", "+D", "التحدث مع شخص", "Ich spreche mit meinem Arzt.", "cooperation_with_mit", "common"),
            _item("von", "Dativ", "+D", "ذكر شيء أو الإشارة إليه عابراً", "Er spricht oft von seiner Heimat.", "origin_topic_von", "common"),
        ],
        "💡 قاعدة سريعة: الحديث عن «موضوع» يأخذ (über + A) أو (von + D)، ومع «شخص» يأخذ (mit + D).",
    ),
    "suchen": _meta(
        "verb",
        "direct_plus_common_prep",
        "etwas / jemanden (+A) suchen",
        "تُستخدم مباشرة (+A) للأشياء الواضحة، وشائعاً مع (nach + D) في البحث العام.",
        [_item("nach", "Dativ", "+D", "البحث عن حل أو شخص أو غرض", "Wir suchen nach einer besseren Lösung.", "inquiry_nach", "common")],
        "💡 قاعدة سريعة: يمكن استخدامها مباشرة (+A) أو مع (nach + D) للبحث والاستكشاف.",
    ),
    "träumen": _meta(
        "verb",
        "direct_plus_common_prep",
        "schlecht / schön träumen",
        "تُستخدم مباشرة كفعل للحلم أو مع (von + D) لتحديد موضوع الحلم.",
        [_item("von", "Dativ", "+D", "الحلم بأمر أو طموح جميل", "Ich träume von einer Weltreise.", "origin_topic_von", "common")],
        "💡 قاعدة سريعة: حرف الجر (von) يأخذ دائماً Dativ (+D).",
    ),
    "vergleichen": _meta(
        "verb",
        "direct_plus_common_prep",
        "zwei Dinge (+A) vergleichen",
        "تُستخدم مباشرة لمقارنة شيئين (+A)، أو مع (mit + D) للمقارنة بطرف.",
        [_item("mit", "Dativ", "+D", "المقارنة بين شيئين أو وضعين", "Man kann das nicht mit früher vergleichen.", "cooperation_with_mit", "common")],
        "💡 قاعدة سريعة: المقارنة مع طرف آخر تأخذ دائماً (mit + D).",
    ),
    "sorgen": _meta(
        "verb",
        "direct_plus_common_prep",
        "sich um etwas sorgen",
        "مع المعنى الشائع «يوفّر/يرعى/يسبب» تأخذ (für + A) أو (sich um + A).",
        [
            _item("für", "Akkusativ", "+A", "تأمين أو رعاية أو توفير شيء", "Er sorgt für seine Familie.", "purpose_for_fuer", "required"),
            _item("um", "Akkusativ", "+A", "القلق والاهتمام بشأن شخص (مع sich)", "Sie sorgt sich um ihre Gesundheit.", "request_um", "common"),
        ],
        "💡 قاعدة سريعة: «يرعى/يوفّر» (sorgen für + A)، و«يقلق على» (sich sorgen um + A).",
    ),
    "schreiben": _meta(
        "verb",
        "direct_plus_common_prep",
        "einen Brief / Text (+A) schreiben",
        "تُستخدم مباشرة لما تكتبه (+A) ومع (an + A / über + A) للجهة أو الموضوع.",
        [
            _item("über", "Akkusativ", "+A", "الكتابة عن موضوع محدد", "Er schreibt einen Artikel über Bildung.", "topic_about_ueber", "common"),
            _item("an", "Akkusativ", "+A", "مراسلة شخص أو جهة", "Ich schreibe eine E-Mail an meinen Chef.", "mental_target_an", "common"),
        ],
        "💡 قاعدة سريعة: الكتابة عن موضوع (über + A)، ومراسلة شخص/جهة (an + A).",
    ),
    "lesen": _meta(
        "verb",
        "direct_plus_common_prep",
        "ein Buch / eine Zeitung (+A) lesen",
        "تُستخدم مباشرة مع المفعول به (+A)، وشائعاً مع (über + A) لقراءة موضوع.",
        [_item("über", "Akkusativ", "+A", "القراءة حول موضوع أو حدث", "Ich habe viel über diese Stadt gelesen.", "topic_about_ueber", "common")],
        "💡 قاعدة سريعة: في الأصل فعل متعدٍ مباشرة (+A)، ومع الموضوعات يأخذ (über + A).",
    ),
    "gratulieren": _meta(
        "verb",
        "direct_plus_common_prep",
        "jemandem (+D) gratulieren",
        "تُستخدم مباشرة مع الشخص (Dativ) ومع (zu + D) لذكر المناسبة.",
        [_item("zu", "Dativ", "+D", "التهنئة بمناسبة أو نجاح", "Ich gratuliere dir zum Geburtstag.", "target_recipient_zu", "required")],
        "💡 قاعدة سريعة: الشخص المهنّأ (+D)، والمناسبة تأخذ دائماً (zu + D) (zum / zur).",
    ),
    "angst": _meta(
        "noun",
        "direct_plus_common_prep",
        "Angst haben",
        "يُستخدم مباشرة كاسم (Angst haben)، ومع ذكر السبب يأخذ (vor + D).",
        [_item("vor", "Dativ", "+D", "الخوف أو القلق من خطر أو امتحان", "Er hat Angst vor der Prüfung.", "fear_warn_vor", "required")],
        "💡 قاعدة سريعة: كل كلمات الخوف والحماية والتحذير تأخذ دائماً (vor + D).",
    ),
    "interesse": _meta(
        "noun",
        "direct_plus_common_prep",
        "Interesse haben / zeigen",
        "يُستخدم مباشرة كاسم، وعند تحديد المجال يأخذ (an + D).",
        [_item("an", "Dativ", "+D", "الاهتمام أو الشغف بمجال معين", "Ich habe großes Interesse an dieser Stelle.", "participation_an", "required")],
        "💡 قاعدة سريعة: الاسم (das Interesse) يأخذ (an + D)، عكس الفعل sich interessieren الذي يأخذ (für + A).",
    ),
    "zufrieden": _meta(
        "adjective",
        "direct_plus_common_prep",
        "zufrieden sein / bleiben",
        "تُستخدم الصفة مباشرة لوصف الرضا، وعند ذكر الشيء تأخذ (mit + D).",
        [_item("mit", "Dativ", "+D", "راضٍ عن نتيجة أو عمل", "Bist du mit deiner Arbeit zufrieden?", "cooperation_with_mit", "common")],
        "💡 قاعدة سريعة: حرف الجر (mit) يتبعه دائماً Dativ (+D).",
    ),
    "stolz": _meta(
        "adjective",
        "direct_plus_common_prep",
        "sehr stolz sein",
        "تُستخدم مباشرة لوصف الفخر، ومع ذكر سببه تأخذ (auf + A).",
        [_item("auf", "Akkusativ", "+A", "الفخر بشخص أو إنجاز", "Ich bin stolz auf dich.", "pride_emotion_auf", "required")],
        "💡 قاعدة سريعة: الصفة stolz من الاستثناءات التي تأخذ (auf + A) مع المشاعر.",
    ),
    "bereit": _meta(
        "adjective",
        "direct_plus_common_prep",
        "ich bin bereit",
        "تُستخدم مباشرة بمعنى «جاهز»، ومع الخطوة القادمة تأخذ (zu + D) أو (für + A).",
        [_item("zu", "Dativ", "+D", "مستعد لخطوة أو تعاون", "Wir sind zu einem Kompromiss bereit.", "target_recipient_zu", "common")],
        "💡 قاعدة سريعة: الاستعداد لموقف مع الاسم يأخذ غالباً (zu + D) أو (für + A).",
    ),
    "bekannt": _meta(
        "adjective",
        "direct_plus_common_prep",
        "weltweit bekannt sein",
        "تُستخدم مباشرة بمعنى «مشهور/معروف»، ومع السبب تأخذ (für + A).",
        [_item("für", "Akkusativ", "+A", "مشهور أو معروف بميزة معينة", "Berlin ist bekannt für seine Kultur.", "purpose_for_fuer", "common")],
        "💡 قاعدة سريعة: الحرف (für) يأخذ دائماً Akkusativ (+A).",
    ),

    # --- Direct-Only Known Verbs (Zero False Positives) ---
    "abarbeiten": build_direct_only_meta("abarbeiten", "verb", "Aufgaben / Schulden (+A) abarbeiten", "تُستخدم مباشرة مع المفعول به (+A) بدون حرف جر ثابت"),
    "abkürzen": build_direct_only_meta("abkürzen", "verb", "etwas (+A) abkürzen", "تُستخدم مباشرة مع المفعول به (+A) بدون حرف جر ثابت"),
    "abbrennen": build_direct_only_meta("abbrennen", "verb", "etwas (+A) abbrennen", "فعل يُستخدم مباشرة بدون حرف جر ثابت"),
    "ausgleichen": build_direct_only_meta("ausgleichen", "verb", "einen Verlust / Unterschied (+A) ausgleichen", "تُستخدم مباشرة مع المفعول به (+A) بدون حرف جر ثابت"),
    "eingestehen": build_direct_only_meta("eingestehen", "verb", "einen Fehler (+A) eingestehen", "تُستخدم مباشرة مع المفعول به (+A) بدون حرف جر ثابت"),
    "helfen": build_direct_only_meta("helfen", "verb", "jemandem (+D) helfen", "فعل يأخذ Dativ مباشرة للشخص بدون حرف جر ثابت"),
    "insolvent": build_direct_only_meta("insolvent", "adjective", "insolvent sein / werden", "صفة تُستخدم مباشرة في الجملة بدون حرف جر ثابت"),
    "verlegen": build_direct_only_meta("verlegen", "adjective", "verlegen sein / etwas verlegen", "تُستخدم مباشرة كصفة أو فعل متعدٍ (+A) بدون حرف جر ثابت"),

    # --- Required Fixed Prepositions ---
    "freuen": _meta(
        "verb",
        "required_prep",
        None,
        "فعل انعكاسي يعتمد معناه الدقيق على حرف الجر الثابت.",
        [
            _item("auf", "Akkusativ", "+A", "عند التطلع لشيء قادم في المستقبل", "Ich freue mich auf den Urlaub.", "future_focus_auf", "required"),
            _item("über", "Akkusativ", "+A", "عند الفرح بشيء حدث بالفعل أو يحدث الآن", "Ich freue mich über das Geschenk.", "emotion_reaction_ueber", "required"),
        ],
        "💡 قاعدة سريعة: معظم أفعال وصفات المشاعر وردود الفعل تجاه حدث وقع تأخذ (über + A)، بينما التطلع للمستقبل يأخذ (auf + A).",
    ),
    "warten": _meta(
        "verb",
        "required_prep",
        None,
        "يتطلب (auf + A) عند تحديد الشيء أو الشخص المنتظَر.",
        [_item("auf", "Akkusativ", "+A", "انتظار شخص أو موعد أو نتيجة قادمة", "Ich warte auf den Bus.", "future_focus_auf", "required")],
        "💡 قاعدة سريعة: أفعال التطلع والترقب للمستقبل مثل warten و hoffen تأخذ غالباً (auf + A).",
    ),
    "hoffen": _meta(
        "verb",
        "required_prep",
        None,
        "يأخذ حرف الجر الثابت (auf + A) لتحديد ما تأمله.",
        [_item("auf", "Akkusativ", "+A", "الأمل في تحقق شيء مستقبلاً", "Wir hoffen auf gutes Wetter.", "future_focus_auf", "required")],
        "💡 قاعدة سريعة: التوقع والأمل في أمر قادم يأخذ دائماً (auf + A).",
    ),
    "verlassen": _meta(
        "verb",
        "required_prep",
        None,
        "بمعنى «يعتمد على» (مع sich) يتطلب (auf + A).",
        [_item("auf", "Akkusativ", "+A", "الاعتماد أو الوثوق بشخص/شيء (مع sich)", "Du kannst dich auf mich verlassen.", "future_focus_auf", "required")],
        "💡 قاعدة سريعة: التركيز أو الاعتماد على طرف آخر في هدف قادم يأخذ (auf + A).",
    ),
    "vorbereiten": _meta(
        "verb",
        "direct_plus_common_prep",
        "etwas (+A) vorbereiten",
        "تُستخدم مباشرة للتحضير (+A) ومع (auf + A) للاستعداد لحدث.",
        [_item("auf", "Akkusativ", "+A", "الاستعداد أو التحضير لحدث أو امتحان قادم", "Ich bereite mich auf die Prüfung vor.", "future_focus_auf", "required")],
        "💡 قاعدة سريعة: كل أفعال التحضير والتركيز على هدف قادم تأخذ (auf + A).",
    ),
    "konzentrieren": _meta(
        "verb",
        "required_prep",
        None,
        "مع sich يتطلب حرف الجر الثابت (auf + A).",
        [_item("auf", "Akkusativ", "+A", "التركيز على موضوع أو مهمة محددة", "Bitte konzentriere dich auf die Aufgabe.", "future_focus_auf", "required")],
        "💡 قاعدة سريعة: توجيه الانتباه نحو هدف محدد يأخذ (auf + A).",
    ),
    "achten": _meta(
        "verb",
        "required_prep",
        None,
        "بمعنى «ينتبه إلى» يتطلب حرف الجر (auf + A).",
        [_item("auf", "Akkusativ", "+A", "الانتباه أو مراعاة تفاصيل معينة", "Bitte achten Sie auf die Aussprache.", "future_focus_auf", "required")],
        "💡 قاعدة سريعة: توجيه الانتباه نحو شيء يأخذ (auf + A).",
    ),
    "achtgeben": _meta(
        "verb",
        "required_prep",
        None,
        "يتطلب حرف الجر الثابت (auf + A).",
        [_item("auf", "Akkusativ", "+A", "الانتباه والحذر تجاه شيء أو شخص", "Gib bitte auf deine Tasche acht!", "future_focus_auf", "required")],
        "💡 قاعدة سريعة: أفعال الانتباه والتركيز تأخذ (auf + A).",
    ),
    "reagieren": _meta(
        "verb",
        "required_prep",
        None,
        "عند ذكر المؤثّر يتطلب حرف الجر الثابت (auf + A).",
        [_item("auf", "Akkusativ", "+A", "الاستجابة أو الرد على موقف أو رسالة", "Wie hat er auf die Nachricht reagiert?", "future_focus_auf", "required")],
        "💡 قاعدة سريعة: الاستجابة لمؤثر أو موقف تأخذ (auf + A).",
    ),
    "verzichten": _meta(
        "verb",
        "required_prep",
        None,
        "يتطلب دائماً حرف الجر الثابت (auf + A).",
        [_item("auf", "Akkusativ", "+A", "التخلي أو الاستغناء عن شيء", "Heute verzichte ich auf Kaffee.", "future_focus_auf", "required")],
        "💡 قاعدة سريعة: فعل verzichten يرتبط دائماً بـ (auf + A).",
    ),
    "hinweisen": _meta(
        "verb",
        "required_prep",
        None,
        "يتطلب حرف الجر الثابت (auf + A).",
        [_item("auf", "Akkusativ", "+A", "الإشارة أو لفت الانتباه إلى نقطة", "Ich möchte auf ein Problem hinweisen.", "future_focus_auf", "required")],
        "💡 قاعدة سريعة: توجيه الإشارة نحو نقطة يأخذ (auf + A).",
    ),
    "beziehen": _meta(
        "verb",
        "required_prep",
        None,
        "مع sich بمعنى «يستند إلى» يتطلب (auf + A).",
        [_item("auf", "Akkusativ", "+A", "الاستناد أو الإحالة إلى موضوع (مع sich)", "Meine Frage bezieht sich auf Ihren Text.", "future_focus_auf", "required")],
        "💡 قاعدة سريعة: الإشارة أو الارتباط بنقطة مرجعية يأخذ (auf + A).",
    ),
    "wütend": _meta(
        "adjective",
        "direct_plus_common_prep",
        "wütend sein",
        "صفة تُستخدم مباشرة، ومع السبب أو الشخص تأخذ (auf + A) أو (über + A).",
        [
            _item("auf", "Akkusativ", "+A", "غاضب من شخص أو جهة", "Er ist wütend auf seinen Kollegen.", "person_anger_auf", "required"),
            _item("über", "Akkusativ", "+A", "غاضب بسبب حدث أو موقف", "Sie ist wütend über den Fehler.", "emotion_reaction_ueber", "required"),
        ],
        "💡 قاعدة سريعة: الغضب تجاه «شخص» يأخذ غالباً (auf + A)، وتجاه «حدث» يأخذ (über + A).",
    ),
    "eifersüchtig": _meta(
        "adjective",
        "required_prep",
        None,
        "تتطلب حرف الجر الثابت (auf + A) لتحديد الشخص.",
        [_item("auf", "Akkusativ", "+A", "الغيرة العاطفية تجاه شخص", "Er ist eifersüchtig auf seinen Bruder.", "person_emotion_auf", "required")],
        "💡 قاعدة سريعة: صفات الغيرة والحسد تجاه الأشخاص تأخذ (auf + A).",
    ),
    "neidisch": _meta(
        "adjective",
        "required_prep",
        None,
        "تتطلب حرف الجر الثابت (auf + A).",
        [_item("auf", "Akkusativ", "+A", "الحسد أو التمني لما لدى الآخر", "Sie ist neidisch auf meinen Erfolg.", "person_emotion_auf", "required")],
        "💡 قاعدة سريعة: صفات الغيرة والحسد تأخذ دائماً (auf + A).",
    ),
    "ärgern": _meta(
        "verb",
        "required_prep",
        None,
        "فعل المشاعر ورد الفعل يأخذ حرف الجر (über + A).",
        [_item("über", "Akkusativ", "+A", "الانزعاج أو الضيق من أمر أو تصرف", "Ich ärgere mich über das schlechte Wetter.", "emotion_reaction_ueber", "required")],
        "💡 قاعدة سريعة: أفعال المشاعر وردود الفعل (freuen / ärgern / wundern) تأخذ (über + A).",
    ),
    "wundern": _meta(
        "verb",
        "required_prep",
        None,
        "يتطلب حرف الجر الثابت (über + A).",
        [_item("über", "Akkusativ", "+A", "التعجب أو الاستغراب من شيء", "Ich wundere mich über seine Antwort.", "emotion_reaction_ueber", "required")],
        "💡 قاعدة سريعة: أفعال التعجب والدهشة تأخذ (über + A).",
    ),
    "lachen": _meta(
        "verb",
        "direct_plus_common_prep",
        "laut lachen",
        "يُستخدم مباشرة كفعل للضحك، ومع ذكر السبب يأخذ (über + A).",
        [_item("über", "Akkusativ", "+A", "الضحك على نكتة أو موقف", "Alle lachen über den guten Witz.", "emotion_reaction_ueber", "common")],
        "💡 قاعدة سريعة: الضحك أو السخرية من موقف يأخذ (über + A).",
    ),
    "beschweren": _meta(
        "verb",
        "required_prep",
        None,
        "مع sich يتطلب (über + A) للسبب و(bei + D) للجهة.",
        [
            _item("über", "Akkusativ", "+A", "الشكوى من مشكلة أو خدمة", "Er beschwert sich über den Lärm.", "emotion_reaction_ueber", "required"),
            _item("bei", "Dativ", "+D", "تقديم الشكوى لدى شخص أو جهة", "Ich beschwere mich beim Chef.", "authority_bei", "required"),
        ],
        "💡 قاعدة سريعة: الشكوى «من شيء» تأخذ (über + A)، و«عند شخص/جهة» تأخذ دائماً (bei + D).",
    ),
    "entschuldigen": _meta(
        "verb",
        "required_prep",
        None,
        "يتطلب (für + A) للسبب أو (bei + D) للشخص.",
        [
            _item("für", "Akkusativ", "+A", "الاعتذار عن خطأ أو تصرف", "Ich entschuldige mich für die Verspätung.", "purpose_for_fuer", "required"),
            _item("bei", "Dativ", "+D", "الاعتذار لشخص معين", "Er entschuldigt sich bei seiner Lehrerin.", "authority_bei", "required"),
        ],
        "💡 قاعدة سريعة: الاعتذار «عن السبب» يأخذ (für + A)، و«أمام الشخص» يأخذ (bei + D).",
    ),
    "bedanken": _meta(
        "verb",
        "required_prep",
        None,
        "يتطلب (für + A) للسبب أو (bei + D) للشخص.",
        [
            _item("für", "Akkusativ", "+A", "الشكر على مساعدة أو هدية", "Ich bedanke mich für Ihre Hilfe.", "purpose_for_fuer", "required"),
            _item("bei", "Dativ", "+D", "توجيه الشكر لشخص معين", "Sie bedankt sich bei ihren Freunden.", "authority_bei", "required"),
        ],
        "💡 قاعدة سريعة: الشكر «على شيء» يأخذ (für + A)، و«عند/لشخص» يأخذ (bei + D).",
    ),
    "reden": _meta(
        "verb",
        "direct_plus_common_prep",
        "viel / schnell reden",
        "يُستخدم مباشرة للحديث، ومع الموضوع أو الشخص يأخذ (über + A / mit + D).",
        [
            _item("über", "Akkusativ", "+A", "الحديث حول موضوع أو حدث", "Sie reden über Politik.", "topic_about_ueber", "common"),
            _item("mit", "Dativ", "+D", "التحاور مع شخص", "Ich muss mit dir reden.", "cooperation_with_mit", "common"),
        ],
        "💡 قاعدة سريعة: الحديث «عن موضوع» يأخذ (über + A) و«مع شخص» يأخذ (mit + D).",
    ),
    "diskutieren": _meta(
        "verb",
        "direct_plus_common_prep",
        "etwas (+A) diskutieren",
        "يُستخدم مباشرة للقضية (+A)، وشائعاً مع (über + A) و(mit + D).",
        [
            _item("über", "Akkusativ", "+A", "مناقشة قضية أو فكرة", "Wir diskutieren über die Lösung.", "topic_about_ueber", "common"),
            _item("mit", "Dativ", "+D", "النقاش مع طرف آخر", "Er diskutiert mit dem Team.", "cooperation_with_mit", "common"),
        ],
        "💡 قاعدة سريعة: أفعال النقاش والتفكير تأخذ (über + A) للموضوع و(mit + D) للشخص.",
    ),
    "nachdenken": _meta(
        "verb",
        "required_prep",
        None,
        "يتطلب (über + A) عند تحديد ما تفكر فيه.",
        [_item("über", "Akkusativ", "+A", "التفكير العميق في موضوع أو قرار", "Ich denke über deinen Vorschlag nach.", "topic_about_ueber", "required")],
        "💡 قاعدة سريعة: أفعال التفكير والحديث عن موضوع تأخذ غالباً (über + A).",
    ),
    "berichten": _meta(
        "verb",
        "required_prep",
        None,
        "يتطلب (über + A) لتحديد موضوع التقرير.",
        [_item("über", "Akkusativ", "+A", "تقديم تقرير أو خبر عن حدث", "Die Zeitung berichtet über die Wahlen.", "topic_about_ueber", "required")],
        "💡 قاعدة سريعة: أفعال الإعلام والحديث عن الموضوعات تأخذ (über + A).",
    ),
    "informieren": _meta(
        "verb",
        "direct_plus_common_prep",
        "jemanden (+A) informieren",
        "يُستخدم مباشرة للشخص (+A)، ومع الموضوع يأخذ (über + A).",
        [_item("über", "Akkusativ", "+A", "الاستعلام أو الإبلاغ حول موضوع", "Ich informiere mich über den Kurs.", "topic_about_ueber", "required")],
        "💡 قاعدة سريعة: أفعال المعرفة والحديث حول موضوع تأخذ (über + A).",
    ),
    "verfügen": _meta(
        "verb",
        "required_prep",
        None,
        "بمعنى «يمتلك» يتطلب دائماً حرف الجر الثابت (über + A).",
        [_item("über", "Akkusativ", "+A", "امتلاك أو توفر مورد/مهارة", "Die Firma verfügt über viel Erfahrung.", "topic_about_ueber", "required")],
        "💡 قاعدة سريعة: فعل verfügen بمعنى «يمتلك/يتوفر لديه» يأخذ دائماً (über + A).",
    ),
    "denken": _meta(
        "verb",
        "required_prep",
        None,
        "يتطلب (an + A) للتذكر أو (über + A) لإبداء الرأي.",
        [
            _item("an", "Akkusativ", "+A", "توجيه الذهن أو تذكّر شخص/شيء", "Ich denke oft an dich.", "mental_target_an", "required"),
            _item("über", "Akkusativ", "+A", "تقييم أو تكوين رأي حول موضوع", "Was denkst du über diesen Film?", "topic_about_ueber", "required"),
        ],
        "💡 قاعدة سريعة: «أفكر في/أتذكر» يأخذ (an + A)، بينما «رأيي حول موضوع» يأخذ (über + A).",
    ),
    "erinnern": _meta(
        "verb",
        "required_prep",
        None,
        "يتطلب حرف الجر الثابت (an + A).",
        [_item("an", "Akkusativ", "+A", "تذكّر شخص أو موقف من الماضي", "Ich erinnere mich an unseren Urlaub.", "mental_target_an", "required")],
        "💡 قاعدة سريعة: التفكير في شيء وتذكّره يأخذان (an + A) لأن الانتباه يتجه إليه.",
    ),
    "glauben": _meta(
        "verb",
        "direct_plus_common_prep",
        "jemandem (+D) / etwas (+A) glauben",
        "تُستخدم مباشرة لتصديق شخص (+D)، ومع الإيمان بفكرة تأخذ (an + A).",
        [_item("an", "Akkusativ", "+A", "الإيمان أو الثقة في فكرة/قدرة", "Ich glaube an deinen Erfolg.", "mental_target_an", "required")],
        "💡 قاعدة سريعة: التصديق المباشر لشخص (Dativ)، أما الإيمان بفكرة فيأخذ (an + A).",
    ),
    "gewöhnen": _meta(
        "verb",
        "required_prep",
        None,
        "يتطلب حرف الجر الثابت (an + A).",
        [_item("an", "Akkusativ", "+A", "التعوّد تدريجياً على وضع جديد", "Man gewöhnt sich schnell an das Klima.", "mental_target_an", "required")],
        "💡 قاعدة سريعة: التحول والتعوّد على وضع معين يأخذ دائماً (an + A).",
    ),
    "teilnehmen": _meta(
        "verb",
        "required_prep",
        None,
        "يتطلب دائماً حرف الجر الثابت (an + D).",
        [_item("an", "Dativ", "+D", "المشاركة الفعلية في فعالية أو دورة", "Ich nehme an dem Sprachkurs teil.", "participation_an", "required")],
        "💡 قاعدة سريعة: التواجد أو المشاركة داخل إطار حدث يأخذ دائماً (an + D).",
    ),
    "zweifeln": _meta(
        "verb",
        "required_prep",
        None,
        "يتطلب حرف الجر الثابت (an + D).",
        [_item("an", "Dativ", "+D", "الشك في صحة أو جدوى شيء", "Niemand zweifelt an deiner Ehrlichkeit.", "participation_an", "required")],
        "💡 قاعدة سريعة: الشك في أمر قائم يأخذ (an + D).",
    ),
    "leiden": _meta(
        "verb",
        "required_prep",
        None,
        "يتطلب (an + D) للأمراض أو (unter + D) للضغوط.",
        [
            _item("an", "Dativ", "+D", "المعاناة من مرض أو مشكلة صحية", "Er leidet an einer Allergie.", "participation_an", "required"),
            _item("unter", "Dativ", "+D", "المعاناة تحت ضغط أو ظروف خارجية", "Viele leiden unter dem Stress.", "pressure_unter", "required"),
        ],
        "💡 قاعدة سريعة: للأمراض يأخذ (an + D)، وللضغوط والظروف السيئة يأخذ (unter + D).",
    ),
    "erkennen": _meta(
        "verb",
        "direct_plus_common_prep",
        "jemanden / etwas (+A) erkennen",
        "تُستخدم مباشرة للتعرف (+A)، ومع العلامة الدالة تأخذ (an + D).",
        [_item("an", "Dativ", "+D", "التعرف على شيء من علامة مميزة", "Man erkennt ihn an seiner Stimme.", "participation_an", "common")],
        "💡 قاعدة سريعة: الاستدلال بعلامة محددة يأخذ (an + D).",
    ),
    "interessiert": _meta(
        "adjective",
        "direct_plus_common_prep",
        "sehr interessiert sein",
        "صفة تُستخدم مباشرة، ومع المجال تأخذ (an + D).",
        [_item("an", "Dativ", "+D", "مهتم بمجال أو موضوع معين", "Ich bin an deutscher Literatur interessiert.", "participation_an", "required")],
        "💡 قاعدة سريعة: الصفة/الاسم (interessiert / Interesse) يأخذان (an + D)، بينما الفعل يأخذ (für + A)!",
    ),
    "interessieren": _meta(
        "verb",
        "required_prep",
        None,
        "مع sich يتطلب دائماً حرف الجر الثابت (für + A).",
        [_item("für", "Akkusativ", "+A", "الاهتمام والميل لموضوع (مع sich)", "Ich interessiere mich für Musik.", "purpose_for_fuer", "required")],
        "💡 قاعدة سريعة: الفعل sich interessieren يأخذ (für + A)، بينما الاسم Interesse يأخذ (an + D).",
    ),
    "bitten": _meta(
        "verb",
        "required_prep",
        None,
        "يتطلب الشخص (+A) وحرف الجر الثابت (um + A) للطلب.",
        [_item("um", "Akkusativ", "+A", "طلب مساعدة أو معلومة بأدب", "Ich bitte Sie um eine kurze Antwort.", "request_um", "required")],
        "💡 قاعدة سريعة: حرف الجر (um) يأخذ دائماً Akkusativ (+A) ويُستخدم مع أفعال الطلب.",
    ),
    "bewerben": _meta(
        "verb",
        "required_prep",
        None,
        "يتطلب (um + A) للوظيفة و(bei + D) للجهة.",
        [
            _item("um", "Akkusativ", "+A", "التقدم لوظيفة أو منحة", "Ich bewerbe mich um diese Stelle.", "request_um", "required"),
            _item("bei", "Dativ", "+D", "التقدم لدى شركة أو مؤسسة", "Sie bewirbt sich bei einer Bank.", "authority_bei", "required"),
        ],
        "💡 قاعدة سريعة: التقديم «على الوظيفة» يأخذ (um + A)، و«لدى الشركة» يأخذ (bei + D).",
    ),
    "bewerbung": _meta(
        "noun",
        "direct_plus_common_prep",
        "eine Bewerbung schreiben / schicken",
        "اسم يُستخدم مباشرة، ومع الوظيفة المطلوبة يأخذ (um + A).",
        [_item("um", "Akkusativ", "+A", "طلب التقديم لوظيفة أو مقعد", "Meine Bewerbung um das Stipendium war erfolgreich.", "request_um", "required")],
        "💡 قاعدة سريعة: التقدم والطلب على شيء يأخذ دائماً (um + A).",
    ),
    "kümmern": _meta(
        "verb",
        "required_prep",
        None,
        "مع sich يتطلب دائماً حرف الجر الثابت (um + A).",
        [_item("um", "Akkusativ", "+A", "الاهتمام والاعتناء بشخص أو مهمة (مع sich)", "Ich kümmere mich um die Kinder.", "request_um", "required")],
        "💡 قاعدة سريعة: حرف الجر (um) يتبعه دائماً Akkusativ (+A).",
    ),
    "streiten": _meta(
        "verb",
        "required_prep",
        None,
        "يتطلب (über + A) للرأي أو (um + A) للمكسب أو (mit + D) للشخص.",
        [
            _item("über", "Akkusativ", "+A", "الجدال حول رأي أو موضوع", "Sie streiten über Politik.", "topic_about_ueber", "required"),
            _item("um", "Akkusativ", "+A", "التنازع على شيء مادي/مصلحة", "Die Kinder streiten um das Spielzeug.", "request_um", "required"),
            _item("mit", "Dativ", "+D", "الشجار أو الجدال مع شخص", "Er streitet oft mit seinem Nachbarn.", "cooperation_with_mit", "required"),
        ],
        "💡 قاعدة سريعة: الجدال حول رأي (über + A)، التنازع على مكسب (um + A)، ومع شخص (mit + D).",
    ),
    "kämpfen": _meta(
        "verb",
        "required_prep",
        None,
        "يتطلب (für + A) أو (gegen + A) حسب الاتجاه.",
        [
            _item("für", "Akkusativ", "+A", "النضال من أجل هدف أو حق", "Sie kämpfen für ihre Rechte.", "purpose_for_fuer", "required"),
            _item("gegen", "Akkusativ", "+A", "المقاومة أو الكفاح ضد شيء", "Wir kämpfen gegen die Zeit.", "against_gegen", "required"),
        ],
        "💡 قاعدة سريعة: حروف الجر (für / gegen / um) تأخذ دائماً Akkusativ (+A).",
    ),
    "verantwortlich": _meta(
        "adjective",
        "direct_plus_common_prep",
        "verantwortlich sein",
        "تُستخدم مباشرة، وعند تحديد المسؤولية تأخذ (für + A).",
        [_item("für", "Akkusativ", "+A", "المسؤولية عن قسم أو نتيجة", "Wer ist für dieses Projekt verantwortlich?", "purpose_for_fuer", "required")],
        "💡 قاعدة سريعة: المسؤولية أو الصلاحية لغرض معين تأخذ دائماً (für + A).",
    ),
    "geeignet": _meta(
        "adjective",
        "direct_plus_common_prep",
        "sehr geeignet sein",
        "تُستخدم مباشرة، ومع الغرض تأخذ (für + A).",
        [_item("für", "Akkusativ", "+A", "مناسب أو ملائم لغرض أو وظيفة", "Dieser Kurs ist für Anfänger geeignet.", "purpose_for_fuer", "required")],
        "💡 قاعدة سريعة: الملاءمة والغرض تأخذ دائماً (für + A).",
    ),
    "typisch": _meta(
        "adjective",
        "direct_plus_common_prep",
        "das ist typisch",
        "تُستخدم مباشرة، ومع الموصوف تأخذ (für + A).",
        [_item("für", "Akkusativ", "+A", "صفة مميزة أو معتادة لشيء/شخص", "Das ist typisch für ihn.", "purpose_for_fuer", "required")],
        "💡 قاعدة سريعة: الحرف (für) يأخذ دائماً Akkusativ (+A).",
    ),
    "halten": _meta(
        "verb",
        "direct_plus_common_prep",
        "etwas (+A) halten",
        "تُستخدم مباشرة بمعنى «يمسك/يلتزم»، ومع (für + A / von + D) للتقييم.",
        [
            _item("für", "Akkusativ", "+A", "الاعتقاد أو التقييم (يعتبره كذا)", "Ich halte das für eine gute Idee.", "purpose_for_fuer", "required"),
            _item("von", "Dativ", "+D", "السؤال أو التعبير عن الرأي في شيء", "Was hältst du von diesem Plan?", "origin_topic_von", "required"),
        ],
        "💡 قاعدة سريعة: «أعتبره جيداً» يأخذ (für + A)، بينما «ما رأيك في...» يأخذ (von + D).",
    ),
    "abhängen": _meta(
        "verb",
        "required_prep",
        None,
        "بمعنى «يعتمد على» يتطلب دائماً (von + D).",
        [_item("von", "Dativ", "+D", "التوقف أو الاعتماد على عامل آخر", "Das hängt vom Wetter ab.", "origin_topic_von", "required")],
        "💡 قاعدة سريعة: حرف الجر (von) يأخذ دائماً Dativ (+D) (غالباً vom).",
    ),
    "abhängig": _meta(
        "adjective",
        "direct_plus_common_prep",
        "abhängig sein",
        "تُستخدم مباشرة، وعند ذكر العامل المؤثّر تأخذ (von + D).",
        [_item("von", "Dativ", "+D", "معتمد على أو خاضع لتأثير شيء", "Der Preis ist von der Saison abhängig.", "origin_topic_von", "required")],
        "💡 قاعدة سريعة: حرف الجر (von) يتبعه دائماً Dativ (+D).",
    ),
    "überzeugt": _meta(
        "adjective",
        "direct_plus_common_prep",
        "überzeugt sein",
        "تُستخدم مباشرة بمعنى «مقتنع»، ومع الفكرة تأخذ (von + D).",
        [_item("von", "Dativ", "+D", "مقتنع تماماً بفكرة أو خطة", "Ich bin von dieser Lösung überzeugt.", "origin_topic_von", "required")],
        "💡 قاعدة سريعة: صفات القناعة والإعجاب بالشيء تأخذ غالباً (von + D).",
    ),
    "begeistert": _meta(
        "adjective",
        "direct_plus_common_prep",
        "begeistert sein",
        "تُستخدم مباشرة بمعنى «متحمس/منبهر»، ومع السبب تأخذ (von + D).",
        [_item("von", "Dativ", "+D", "منبهر أو متحمس جداً لشيء", "Alle waren von dem Konzert begeistert.", "origin_topic_von", "required")],
        "💡 قاعدة سريعة: الانبهار والحماس لشيء يأخذ (von + D).",
    ),
    "enttäuscht": _meta(
        "adjective",
        "direct_plus_common_prep",
        "enttäuscht sein",
        "تُستخدم مباشرة بمعنى «خائب الأمل»، ومع السبب تأخذ (von + D).",
        [_item("von", "Dativ", "+D", "خائب الأمل من شخص أو أداء", "Ich bin von dem Ergebnis enttäuscht.", "origin_topic_von", "required")],
        "💡 قاعدة سريعة: حرف الجر (von) يتبعه دائماً Dativ (+D).",
    ),
    "warnen": _meta(
        "verb",
        "direct_plus_common_prep",
        "jemanden (+A) warnen",
        "تُستخدم مباشرة للشخص (+A) ومع (vor + D) لتحديد الخطر.",
        [_item("vor", "Dativ", "+D", "التحذير من خطر أو خطأ محتمل", "Der Arzt warnt vor dem Rauchen.", "fear_warn_vor", "required")],
        "💡 قاعدة سريعة: أفعال التحذير والخوف والحماية تأخذ دائماً (vor + D).",
    ),
    "schützen": _meta(
        "verb",
        "direct_plus_common_prep",
        "jemanden / etwas (+A) schützen",
        "تُستخدم مباشرة للحماية (+A)، ومع الخطر تأخذ (vor + D).",
        [_item("vor", "Dativ", "+D", "الحماية والوقاية من ضرر", "Diese Creme schützt vor der Sonne.", "fear_warn_vor", "required")],
        "💡 قاعدة سريعة: الحماية والوقاية من شيء تأخذ دائماً (vor + D).",
    ),
    "fliehen": _meta(
        "verb",
        "direct_plus_common_prep",
        "schnell fliehen",
        "يُستخدم مباشرة للهرب، ومع مصدر الخطر يأخذ (vor + D).",
        [_item("vor", "Dativ", "+D", "الهروب من خطر أو مطاردة", "Die Tiere fliehen vor dem Feuer.", "fear_warn_vor", "required")],
        "💡 قاعدة سريعة: أفعال الهرب والخوف والحماية تأخذ (vor + D).",
    ),
    "rechnen": _meta(
        "verb",
        "direct_plus_common_prep",
        "Zahlen / Aufgaben (+A) rechnen",
        "تُستخدم مباشرة للحساب، وبمعنى «يتوقّع» تأخذ (mit + D).",
        [_item("mit", "Dativ", "+D", "توقّع حدوث شيء أو الاعتماد عليه", "Wir rechnen mit vielen Gästen.", "cooperation_with_mit", "required")],
        "💡 قاعدة سريعة: حرف الجر (mit) يأخذ دائماً Dativ (+D).",
    ),
    "telefonieren": _meta(
        "verb",
        "direct_plus_common_prep",
        "lange telefonieren",
        "تُستخدم مباشرة للمكالمة، ومع الطرف الآخر تأخذ (mit + D).",
        [_item("mit", "Dativ", "+D", "الاتصال هاتفياً بشخص", "Ich telefoniere gerade mit meiner Mutter.", "cooperation_with_mit", "common")],
        "💡 قاعدة سريعة: التواصل المباشر مع شخص يأخذ (mit + D).",
    ),
    "gehören": _meta(
        "verb",
        "direct_plus_common_prep",
        "jemandem (+D) gehören",
        "بمعنى «يمتلكه شخص» يأخذ Dativ مباشرة، وبمعنى «ينتمي إلى» يأخذ (zu + D).",
        [_item("zu", "Dativ", "+D", "الانتماء لمجموعة أو جزء من كل", "Das gehört zu meinen Aufgaben.", "target_recipient_zu", "required")],
        "💡 قاعدة سريعة: «يخص شخصاً» (+D مباشر)، أما «ينتمي لمجموعة» فيأخذ (zu + D).",
    ),
    "beitragen": _meta(
        "verb",
        "required_prep",
        None,
        "يتطلب دائماً حرف الجر الثابت (zu + D).",
        [_item("zu", "Dativ", "+D", "المساهمة في تحقيق نتيجة", "Sport trägt zur Gesundheit bei.", "target_recipient_zu", "required")],
        "💡 قاعدة سريعة: المساهمة أو التأدية لنتيجة تأخذ (zu + D).",
    ),
    "führen": _meta(
        "verb",
        "direct_plus_common_prep",
        "eine Firma / ein Gespräch (+A) führen",
        "تُستخدم مباشرة للإدارة/القيادة (+A)، وبمعنى «يؤدي إلى» تأخذ (zu + D).",
        [_item("zu", "Dativ", "+D", "التسبب أو الإيصال إلى نتيجة", "Stress kann zu Problemen führen.", "target_recipient_zu", "required")],
        "💡 قاعدة سريعة: الوصول أو الإيصال لنتيجة يأخذ (zu + D).",
    ),
    "passen": _meta(
        "verb",
        "direct_plus_common_prep",
        "die Größe / Zeit passt (+D)",
        "تُستخدم مباشرة للمقاس/الوقت، وبمعنى «يتناسق مع» تأخذ (zu + D).",
        [_item("zu", "Dativ", "+D", "التناسب والتناغم مع شيء آخر", "Die Schuhe passen perfekt zu der Jacke.", "target_recipient_zu", "common")],
        "💡 قاعدة سريعة: حرف الجر (zu) يأخذ دائماً Dativ (+D).",
    ),
    "fähig": _meta(
        "adjective",
        "required_prep",
        None,
        "يتطلب حرف الجر الثابت (zu + D).",
        [_item("zu", "Dativ", "+D", "قادر على فعل أو تحمّل شيء", "Er ist zu dieser Leistung fähig.", "target_recipient_zu", "required")],
        "💡 قاعدة سريعة: الاستعداد والقدرة غالباً تأخذ (zu + D).",
    ),
    "bestehen": _meta(
        "verb",
        "direct_plus_common_prep",
        "eine Prüfung (+A) bestehen",
        "تُستخدم مباشرة بمعنى «ينجح في امتحان» (+A)، ومع حروف الجر يتغير المعنى.",
        [
            _item("aus", "Dativ", "+D", "يتكوّن من عناصر أو أجزاء", "Die Prüfung besteht aus vier Teilen.", "material_aus", "required"),
            _item("auf", "Dativ", "+D", "الإصرار بحزم على مطلب أو حق", "Er besteht auf seiner Meinung.", "insist_auf_dat", "required"),
            _item("in", "Dativ", "+D", "يكمن في / يتمثل في", "Das Problem besteht in den hohen Kosten.", "location_abstract_in", "required"),
        ],
        "💡 قاعدة سريعة: «ينجح في» (+A مباشر)، «يتكوّن من» (aus + D)، و«يُصر على» (auf + D).",
    ),
    "riechen": _meta(
        "verb",
        "direct_plus_common_prep",
        "etwas (+A) / gut riechen",
        "تُستخدم مباشرة لوصف الرائحة، ومع تشبيه الرائحة تأخذ (nach + D).",
        [_item("nach", "Dativ", "+D", "تفوح منه رائحة كذا", "Hier riecht es nach frischem Kaffee.", "inquiry_nach", "common")],
        "💡 قاعدة سريعة: أفعال الحواس (riechen / schmecken) تأخذ (nach + D).",
    ),
    "schmecken": _meta(
        "verb",
        "direct_plus_common_prep",
        "gut / lecker schmecken",
        "تُستخدم مباشرة لوصف الطعم، ومع تشبيه النكهة تأخذ (nach + D).",
        [_item("nach", "Dativ", "+D", "طعمه يشبه كذا", "Die Suppe schmeckt nach Knoblauch.", "inquiry_nach", "common")],
        "💡 قاعدة سريعة: أفعال الطعم والرائحة تأخذ دائماً (nach + D).",
    ),
    "verliebt": _meta(
        "adjective",
        "direct_plus_common_prep",
        "verliebt sein",
        "تُستخدم مباشرة لوصف الحب، ومع ذكر الشخص تأخذ (in + A).",
        [_item("in", "Akkusativ", "+A", "واقع في حب شخص", "Er ist in sie verliebt.", "direction_in_akk", "required")],
        "💡 قاعدة سريعة: الوقوع في الحب يتجه نحو الشخص فيأخذ (in + A).",
    ),
    "verlieben": _meta(
        "verb",
        "required_prep",
        None,
        "مع sich يتطلب دائماً حرف الجر الثابت (in + A).",
        [_item("in", "Akkusativ", "+A", "الوقوع في حب شخص (مع sich)", "Sie hat sich in einen Kollegen verliebt.", "direction_in_akk", "required")],
        "💡 قاعدة سريعة: اتجاه المشاعر نحو شخص مع in يأخذ Akkusativ (+A).",
    ),
    "schuld": _meta(
        "adjective",
        "required_prep",
        None,
        "التعبير schuld sein يتطلب (an + D).",
        [_item("an", "Dativ", "+D", "مذنب أو مسؤول عن حدوث خطأ", "Das Wetter ist schuld an der Verspätung.", "participation_an", "required")],
        "💡 قاعدة سريعة: التعبير schuld sein يأخذ دائماً (an + D).",
    ),
}

# Preserve backward-compatible symbol name
KNOWN_FIXED_PREPOSITIONS = KNOWN_USAGE_PATTERNS
NO_PREPOSITION_DEFAULT = build_direct_only_meta("")


def _extract_lookup_candidates(raw_word: str) -> List[str]:
    """Produces normalized base-lemma candidates from raw German vocab entries."""
    clean = (raw_word or "").strip()
    if not clean:
        return []
    base = re.split(r"[,;(]", clean)[0].strip()
    words = base.replace("/", "").lower().split()
    filtered = [w for w in words if w not in {"der", "die", "das", "ein", "eine", "sich", "etwas", "jemanden", "jemandem", "sein", "haben"}]
    candidates: List[str] = []
    if filtered:
        candidates.append(filtered[0])
        if len(filtered) > 1:
            candidates.append(filtered[-1])
    if words:
        candidates.append(words[0])
    return [c for c in candidates if c]


def lookup_known_preposition(word: str = "") -> Optional[Dict[str, Any]]:
    """Checks authoritative fixed/pattern dictionary before falling back to AI."""
    for cand in _extract_lookup_candidates(word):
        hit = KNOWN_USAGE_PATTERNS.get(cand)
        if hit:
            return {
                "schema_version": SCHEMA_VERSION,
                "pos": hit["pos"],
                "usage_mode": hit["usage_mode"],
                "direct_pattern": hit["direct_pattern"],
                "direct_note_ar": hit["direct_note_ar"],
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


def normalize_preposition_meta(raw: Any, word: str = "") -> Dict[str, Any]:
    """Validates and normalizes AI-returned or v1 preposition_meta into the strict schema_version=2 structure."""
    known = lookup_known_preposition(word)
    if known and (not isinstance(raw, dict) or (not raw.get("items") and known["has_preposition"])):
        return known

    if not isinstance(raw, dict):
        return known if known else build_direct_only_meta(word)

    raw_pos = str(raw.get("pos") or "").strip().lower()
    pos = raw_pos if raw_pos in VALID_POS else infer_pos(word)

    raw_items = raw.get("items")
    normalized_items: List[Dict[str, str]] = []
    seen_pairs = set()

    if isinstance(raw_items, list):
        for entry in raw_items[:4]:
            if not isinstance(entry, dict):
                continue
            prep = str(entry.get("preposition") or "").strip().lower()
            prep = re.split(r"[\s(+/]", prep)[0].strip()
            if not prep or prep not in (set(FIXED_PREPOSITION_CASES) | WECHSEL_PREPOSITIONS):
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
            when_ar = str(entry.get("when_ar") or "").strip() or f"استخدام حرف الجر ({prep}) مع الكلمة"
            mini_example = str(entry.get("mini_example") or "").strip()
            pattern_key = str(entry.get("pattern_key") or f"prep_{prep}").strip()

            normalized_items.append({
                "preposition": prep,
                "case": case_name,
                "case_short": case_short,
                "strength": strength,
                "when_ar": when_ar,
                "mini_example": mini_example,
                "pattern_key": pattern_key,
            })

    if not normalized_items:
        if known:
            return known
        dp = raw.get("direct_pattern")
        dn = raw.get("direct_note_ar")
        return build_direct_only_meta(
            word,
            pos=pos,
            direct_pattern=str(dp).strip() if dp and str(dp).strip().lower() not in ("null", "none") else None,
            direct_note_ar=str(dn).strip() if dn and str(dn).strip().lower() not in ("null", "none") else None,
        )

    raw_mode = str(raw.get("usage_mode") or "").strip().lower()
    raw_dp = raw.get("direct_pattern")
    direct_pattern = str(raw_dp).strip() if raw_dp and str(raw_dp).strip().lower() not in ("null", "none", "-") else None
    raw_dn = raw.get("direct_note_ar")
    direct_note_ar = str(raw_dn).strip() if raw_dn and str(raw_dn).strip().lower() not in ("null", "none", "-") else None

    if raw_mode in ("direct_plus_common_prep", "required_prep"):
        usage_mode = raw_mode
    elif direct_pattern or any(it["strength"] == "common" for it in normalized_items):
        usage_mode = "direct_plus_common_prep"
    else:
        usage_mode = "required_prep"

    if usage_mode == "required_prep":
        direct_pattern = None
        if not direct_note_ar:
            first = normalized_items[0]
            direct_note_ar = f"يتطلب حرف الجر ({first['preposition']} {first['case_short']}) مع المفعول."
    else:
        if not direct_pattern:
            clean_base = re.split(r"[,;(]", (word or "").strip())[0].strip().replace("/", "")
            direct_pattern = f"etwas (+A) {clean_base}" if pos == "verb" else clean_base
        if not direct_note_ar:
            direct_note_ar = "تُستخدم مباشرةً، وتأخذ أيضاً حرف الجر الشائع حسب السياق."

    tip = str(raw.get("pattern_tip_ar") or "").strip()
    if not tip:
        first = normalized_items[0]
        tip = f"💡 قاعدة سريعة: هذه الكلمة ترتبط بحرف الجر ({first['preposition']} {first['case_short']})."
    elif not tip.startswith("💡"):
        tip = f"💡 {tip}"

    return {
        "schema_version": SCHEMA_VERSION,
        "pos": pos,
        "usage_mode": usage_mode,
        "direct_pattern": direct_pattern,
        "direct_note_ar": direct_note_ar,
        "has_preposition": True,
        "items": normalized_items,
        "pattern_tip_ar": tip,
    }


def _strip_json_fences(raw_text: str) -> str:
    cleaned = re.sub(r"^```(?:json)?\s*", "", (raw_text or "").strip(), flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def enrich_preposition_batch_ai(items: List[Dict[str, Any]]) -> Dict[int, Dict[str, Any]]:
    """
    Analyzes Schema v2 preposition & direct-usage mode for a batch of vocab items:
    [{"id": 1, "word": "...", "arabic": "..."}].
    Every item resolves cleanly to direct_only, direct_plus_common_prep, or required_prep.
    """
    if not items:
        return {}

    result: Dict[int, Dict[str, Any]] = {}
    ai_needed: List[Dict[str, Any]] = []

    for it in items:
        wid = int(it["id"])
        word = str(it.get("word") or "").strip()
        known = lookup_known_preposition(word)
        if known:
            result[wid] = known
        else:
            ai_needed.append({"id": wid, "word": word, "arabic": str(it.get("arabic") or "").strip()})

    if not ai_needed or not GEMINI_API_KEY:
        for it in ai_needed:
            result[int(it["id"])] = build_direct_only_meta(it.get("word", ""))
        return result

    prompt = f"""Du bist ein strenger, präziser deutscher Grammatik-Experte für DaF (Goethe/Duden B1-C2).
Klassifiziere jedes deutsche Wort/Ausdruck exakt in eines der 3 Verwendungs-Modi (Schema v2):

1. "direct_only": Das Wort wird DIREKT ohne feste Präposition verwendet (z.B. "abarbeiten" -> "etwas (+A) abarbeiten", "helfen" -> "jemandem (+D) helfen", "der Tisch", "insolvent", "malerisch", "verlegen"). Setze "has_preposition": false, "items": [], "pattern_tip_ar": null.
2. "direct_plus_common_prep": Das Wort kann DIREKT verwendet werden UND verbindet sich im Alltag häufig mit einer typischen Präposition (z.B. "abschließen": "etwas (+A) abschließen" UND "mit (+D) abschließen"; "sich bedanken" -> nein, das ist required_prep; "anfangen": "etwas (+A) anfangen" + "mit (+D)"; "zufrieden": "zufrieden sein" + "mit (+D)"; "schreiben": "etwas (+A) schreiben" + "über (+A) / an (+A)").
3. "required_prep": Das Wort/die Wendung verlangt zwingend eine feste Präposition (z.B. "sich freuen auf (+A)/über (+A)", "warten auf (+A)", "teilnehmen an (+D)", "abhängen von (+D)", "verzichten auf (+A)", "für etwas zu haben sein"). Setze "direct_pattern": null.

STRENGE REGELN (KEINE HALLUZINATIONEN):
- Erfinde NIEMALS Präpositionen für normale Adjektive/Nomen/Verben wie "insolvent", "verlegen", "malerisch", "unweigerlich", "ratlos", "abarbeiten", "ausgleichen" — diese sind STRIKT "direct_only"!
- Für jedes Feld:
  - "id": exakt die Input-ID
  - "pos": "verb" | "adjective" | "noun" | "phrase"
  - "usage_mode": "direct_only" | "direct_plus_common_prep" | "required_prep"
  - "direct_pattern": kurzes deutsches Muster wenn direkt möglich (z.B. "etwas (+A) abkürzen"), sonst null bei required_prep
  - "direct_note_ar": sehr kurze arabische Bestätigung (max 10 Wörter, z.B. "تُستخدم مباشرة مع المفعول به بدون حرف جر")
  - "has_preposition": boolean (false bei direct_only, true sonst)
  - "items": bei direct_only [], sonst Liste von {{"preposition", "case": "Akkusativ|Dativ|Genitiv", "case_short": "+A|+D|+G", "strength": "required|common", "when_ar": "...", "mini_example": "...", "pattern_key": "..."}}
  - "pattern_tip_ar": null bei direct_only, sonst "💡 قاعدة سريعة: ..." (max 22 Wörter)

Input:
{json.dumps(ai_needed, ensure_ascii=False)}

Antworte ausschließlich als JSON: {{"items": [...]}}"""

    client = genai.Client(
        api_key=GEMINI_API_KEY,
        http_options=types.HttpOptions(timeout=18000),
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
                        result[wid] = normalize_preposition_meta(entry, src.get("word", ""))
                    break
        except Exception as err:
            logger.warning(f"Preposition analyzer model '{model_name}' failed: {err}. Trying fallback...")
            continue

    for it in ai_needed:
        wid = int(it["id"])
        if wid not in result:
            result[wid] = build_direct_only_meta(it.get("word", ""))
    return result


def analyze_prepositions_batch(texts: List[str]) -> Dict[str, Dict[str, Any]]:
    """
    Batch-analyzes Schema v2 preposition & direct-usage mode for a list of German clip strings.
    Returns {original_text: preposition_meta}.
    """
    clean_texts = [t.strip() for t in texts if t and t.strip()]
    if not clean_texts:
        return {}

    payload_items = [{"id": idx, "word": txt, "arabic": ""} for idx, txt in enumerate(clean_texts)]
    by_id = enrich_preposition_batch_ai(payload_items)
    return {txt: by_id.get(idx, build_direct_only_meta(txt)) for idx, txt in enumerate(clean_texts)}
