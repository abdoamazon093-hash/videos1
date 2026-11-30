import json
import logging
import re
from typing import Any, Dict, List, Optional
from google import genai
from google.genai import types
from app.config import GEMINI_API_KEY

logger = logging.getLogger("preposition_analyzer")

CANDIDATE_MODELS = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]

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


def _item(prep: str, case: str, case_short: str, when_ar: str, mini_example: str, pattern_key: str) -> Dict[str, str]:
    return {
        "preposition": prep,
        "case": case,
        "case_short": case_short,
        "when_ar": when_ar,
        "mini_example": mini_example,
        "pattern_key": pattern_key,
    }


def _meta(items: List[Dict[str, str]], tip: str) -> Dict[str, Any]:
    return {
        "has_preposition": True,
        "items": items,
        "pattern_tip_ar": tip,
    }


# Authoritative German fixed-preposition dictionary (Verben / Adjektive / Nomen mit festen Präpositionen)
KNOWN_FIXED_PREPOSITIONS: Dict[str, Dict[str, Any]] = {
    "freuen": _meta(
        [
            _item("auf", "Akkusativ", "+A", "عند التطلع لشيء قادم في المستقبل", "Ich freue mich auf den Urlaub.", "future_focus_auf"),
            _item("über", "Akkusativ", "+A", "عند الفرح بشيء حدث بالفعل أو يحدث الآن", "Ich freue mich über das Geschenk.", "emotion_reaction_ueber"),
        ],
        "💡 قاعدة سريعة: معظم أفعال وصفات المشاعر وردود الفعل تجاه حدث وقع تأخذ (über + A)، بينما التطلع للمستقبل يأخذ (auf + A).",
    ),
    "warten": _meta(
        [_item("auf", "Akkusativ", "+A", "انتظار شخص أو موعد أو نتيجة قادمة", "Ich warte auf den Bus.", "future_focus_auf")],
        "💡 قاعدة سريعة: أفعال التطلع والترقب للمستقبل مثل warten و hoffen تأخذ غالباً (auf + A).",
    ),
    "hoffen": _meta(
        [_item("auf", "Akkusativ", "+A", "الأمل في تحقق شيء مستقبلاً", "Wir hoffen auf gutes Wetter.", "future_focus_auf")],
        "💡 قاعدة سريعة: التوقع والأمل في أمر قادم يأخذ دائماً (auf + A).",
    ),
    "verlassen": _meta(
        [_item("auf", "Akkusativ", "+A", "الاعتماد أو الوثوق بشخص/شيء (مع sich)", "Du kannst dich auf mich verlassen.", "future_focus_auf")],
        "💡 قاعدة سريعة: التركيز أو الاعتماد على طرف آخر في هدف قادم يأخذ (auf + A).",
    ),
    "vorbereiten": _meta(
        [_item("auf", "Akkusativ", "+A", "الاستعداد أو التحضير لحدث أو امتحان قادم", "Ich bereite mich auf die Prüfung vor.", "future_focus_auf")],
        "💡 قاعدة سريعة: كل أفعال التحضير والتركيز على هدف قادم تأخذ (auf + A).",
    ),
    "konzentrieren": _meta(
        [_item("auf", "Akkusativ", "+A", "التركيز على موضوع أو مهمة محددة", "Bitte konzentriere dich auf die Aufgabe.", "future_focus_auf")],
        "💡 قاعدة سريعة: توجيه الانتباه نحو هدف محدد يأخذ (auf + A).",
    ),
    "achten": _meta(
        [_item("auf", "Akkusativ", "+A", "الانتباه أو مراعاة تفاصيل معينة", "Bitte achten Sie auf die Aussprache.", "future_focus_auf")],
        "💡 قاعدة سريعة: توجيه الانتباه نحو شيء يأخذ (auf + A).",
    ),
    "achtgeben": _meta(
        [_item("auf", "Akkusativ", "+A", "الانتباه والحذر تجاه شيء أو شخص", "Gib bitte auf deine Tasche acht!", "future_focus_auf")],
        "💡 قاعدة سريعة: أفعال الانتباه والتركيز تأخذ (auf + A).",
    ),
    "reagieren": _meta(
        [_item("auf", "Akkusativ", "+A", "الاستجابة أو الرد على موقف أو رسالة", "Wie hat er auf die Nachricht reagiert?", "future_focus_auf")],
        "💡 قاعدة سريعة: الاستجابة لمؤثر أو موقف تأخذ (auf + A).",
    ),
    "verzichten": _meta(
        [_item("auf", "Akkusativ", "+A", "التخلي أو الاستغناء عن شيء", "Heute verzichte ich auf Kaffee.", "future_focus_auf")],
        "💡 قاعدة سريعة: فعل verzichten يرتبط دائماً بـ (auf + A).",
    ),
    "hinweisen": _meta(
        [_item("auf", "Akkusativ", "+A", "الإشارة أو لفت الانتباه إلى نقطة", "Ich möchte auf ein Problem hinweisen.", "future_focus_auf")],
        "💡 قاعدة سريعة: توجيه الإشارة نحو نقطة يأخذ (auf + A).",
    ),
    "beziehen": _meta(
        [_item("auf", "Akkusativ", "+A", "الاستناد أو الإحالة إلى موضوع (مع sich)", "Meine Frage bezieht sich auf Ihren Text.", "future_focus_auf")],
        "💡 قاعدة سريعة: الإشارة أو الارتباط بنقطة مرجعية يأخذ (auf + A).",
    ),
    "stolz": _meta(
        [_item("auf", "Akkusativ", "+A", "الفخر بشخص أو إنجاز", "Ich bin stolz auf dich.", "pride_emotion_auf")],
        "💡 قاعدة سريعة: الصفة stolz من الاستثناءات التي تأخذ (auf + A) مع المشاعر.",
    ),
    "wütend": _meta(
        [
            _item("auf", "Akkusativ", "+A", "غاضب من شخص أو جهة", "Er ist wütend auf seinen Kollegen.", "person_anger_auf"),
            _item("über", "Akkusativ", "+A", "غاضب بسبب حدث أو موقف", "Sie ist wütend über den Fehler.", "emotion_reaction_ueber"),
        ],
        "💡 قاعدة سريعة: الغضب تجاه «شخص» يأخذ غالباً (auf + A)، وتجاه «حدث» يأخذ (über + A).",
    ),
    "eifersüchtig": _meta(
        [_item("auf", "Akkusativ", "+A", "الغيرة العاطفية تجاه شخص", "Er ist eifersüchtig auf seinen Bruder.", "person_emotion_auf")],
        "💡 قاعدة سريعة: صفات الغيرة والحسد تجاه الأشخاص تأخذ (auf + A).",
    ),
    "neidisch": _meta(
        [_item("auf", "Akkusativ", "+A", "الحسد أو التمني لما لدى الآخر", "Sie ist neidisch auf meinen Erfolg.", "person_emotion_auf")],
        "💡 قاعدة سريعة: صفات الغيرة والحسد تأخذ دائماً (auf + A).",
    ),
    "ärgern": _meta(
        [_item("über", "Akkusativ", "+A", "الانزعاج أو الضيق من أمر أو تصرف", "Ich ärgere mich über das schlechte Wetter.", "emotion_reaction_ueber")],
        "💡 قاعدة سريعة: أفعال المشاعر وردود الفعل (freuen / ärgern / wundern) تأخذ (über + A).",
    ),
    "wundern": _meta(
        [_item("über", "Akkusativ", "+A", "التعجب أو الاستغراب من شيء", "Ich wundere mich über seine Antwort.", "emotion_reaction_ueber")],
        "💡 قاعدة سريعة: أفعال التعجب والدهشة تأخذ (über + A).",
    ),
    "lachen": _meta(
        [_item("über", "Akkusativ", "+A", "الضحك على نكتة أو موقف", "Alle lachen über den guten Witz.", "emotion_reaction_ueber")],
        "💡 قاعدة سريعة: الضحك أو السخرية من موقف يأخذ (über + A).",
    ),
    "beschweren": _meta(
        [
            _item("über", "Akkusativ", "+A", "الشكوى من مشكلة أو خدمة", "Er beschwert sich über den Lärm.", "emotion_reaction_ueber"),
            _item("bei", "Dativ", "+D", "تقديم الشكوى لدى شخص أو جهة", "Ich beschwere mich beim Chef.", "authority_bei"),
        ],
        "💡 قاعدة سريعة: الشكوى «من شيء» تأخذ (über + A)، و«عند شخص/جهة» تأخذ دائماً (bei + D).",
    ),
    "entschuldigen": _meta(
        [
            _item("für", "Akkusativ", "+A", "الاعتذار عن خطأ أو تصرف", "Ich entschuldige mich für die Verspätung.", "purpose_for_fuer"),
            _item("bei", "Dativ", "+D", "الاعتذار لشخص معين", "Er entschuldigt sich bei seiner Lehrerin.", "authority_bei"),
        ],
        "💡 قاعدة سريعة: الاعتذار «عن السبب» يأخذ (für + A)، و«أمام الشخص» يأخذ (bei + D).",
    ),
    "bedanken": _meta(
        [
            _item("für", "Akkusativ", "+A", "الشكر على مساعدة أو هدية", "Ich bedanke mich für Ihre Hilfe.", "purpose_for_fuer"),
            _item("bei", "Dativ", "+D", "توجيه الشكر لشخص معين", "Sie bedankt sich bei ihren Freunden.", "authority_bei"),
        ],
        "💡 قاعدة سريعة: الشكر «على شيء» يأخذ (für + A)، و«عند/لشخص» يأخذ (bei + D).",
    ),
    "danken": _meta(
        [_item("für", "Akkusativ", "+A", "تقديم الشكر على معروف أو هدية (+ Dativ للشخص)", "Ich danke dir für deine Unterstützung.", "purpose_for_fuer")],
        "💡 قاعدة سريعة: حرف الجر (für) يتبعه دائماً Akkusativ (+A) ويُعبر عن السبب أو المقابل.",
    ),
    "sprechen": _meta(
        [
            _item("über", "Akkusativ", "+A", "التحدث بالتفصيل حول موضوع", "Wir sprechen über das neue Projekt.", "topic_about_ueber"),
            _item("mit", "Dativ", "+D", "التحدث مع شخص", "Ich spreche mit meinem Arzt.", "cooperation_with_mit"),
            _item("von", "Dativ", "+D", "ذكر شيء أو الإشارة إليه عابراً", "Er spricht oft von seiner Heimat.", "origin_topic_von"),
        ],
        "💡 قاعدة سريعة: الحديث عن «موضوع» يأخذ (über + A) أو (von + D)، ومع «شخص» يأخذ دائماً (mit + D).",
    ),
    "reden": _meta(
        [
            _item("über", "Akkusativ", "+A", "الحديث حول موضوع أو حدث", "Sie reden über Politik.", "topic_about_ueber"),
            _item("mit", "Dativ", "+D", "التحاور مع شخص", "Ich muss mit dir reden.", "cooperation_with_mit"),
        ],
        "💡 قاعدة سريعة: الحديث «عن موضوع» يأخذ (über + A) و«مع شخص» يأخذ (mit + D).",
    ),
    "diskutieren": _meta(
        [
            _item("über", "Akkusativ", "+A", "مناقشة قضية أو فكرة", "Wir diskutieren über die Lösung.", "topic_about_ueber"),
            _item("mit", "Dativ", "+D", "النقاش مع طرف آخر", "Er diskutiert mit dem Team.", "cooperation_with_mit"),
        ],
        "💡 قاعدة سريعة: أفعال النقاش والتفكير تأخذ (über + A) للموضوع و(mit + D) للشخص.",
    ),
    "nachdenken": _meta(
        [_item("über", "Akkusativ", "+A", "التفكير العميق في موضوع أو قرار", "Ich denke über deinen Vorschlag nach.", "topic_about_ueber")],
        "💡 قاعدة سريعة: أفعال التفكير والحديث عن موضوع تأخذ غالباً (über + A).",
    ),
    "berichten": _meta(
        [_item("über", "Akkusativ", "+A", "تقديم تقرير أو خبر عن حدث", "Die Zeitung berichtet über die Wahlen.", "topic_about_ueber")],
        "💡 قاعدة سريعة: أفعال الإعلام والحديث عن الموضوعات تأخذ (über + A).",
    ),
    "informieren": _meta(
        [_item("über", "Akkusativ", "+A", "الاستعلام أو الإبلاغ حول موضوع", "Ich informiere mich über den Kurs.", "topic_about_ueber")],
        "💡 قاعدة سريعة: أفعال المعرفة والحديث حول موضوع تأخذ (über + A).",
    ),
    "verfügen": _meta(
        [_item("über", "Akkusativ", "+A", "امتلاك أو توفر مورد/مهارة", "Die Firma verfügt über viel Erfahrung.", "topic_about_ueber")],
        "💡 قاعدة سريعة: فعل verfügen بمعنى «يمتلك/يتوفر لديه» يأخذ دائماً (über + A).",
    ),
    "denken": _meta(
        [
            _item("an", "Akkusativ", "+A", "توجيه الذهن أو تذكّر شخص/شيء", "Ich denke oft an dich.", "mental_target_an"),
            _item("über", "Akkusativ", "+A", "تقييم أو تكوين رأي حول موضوع", "Was denkst du über diesen Film?", "topic_about_ueber"),
        ],
        "💡 قاعدة سريعة: «أفكر في/أتذكر» يأخذ (an + A)، بينما «رأيي حول موضوع» يأخذ (über + A).",
    ),
    "erinnern": _meta(
        [_item("an", "Akkusativ", "+A", "تذكّر شخص أو موقف من الماضي", "Ich erinnere mich an unseren Urlaub.", "mental_target_an")],
        "💡 قاعدة سريعة: التفكير في شيء وتذكّره يأخذان (an + A) لأن الانتباه يتجه إليه.",
    ),
    "glauben": _meta(
        [_item("an", "Akkusativ", "+A", "الإيمان أو الثقة في فكرة/قدرة", "Ich glaube an deinen Erfolg.", "mental_target_an")],
        "💡 قاعدة سريعة: الإيمان بفكرة أو الثقة بقدرة يأخذ (an + A).",
    ),
    "gewöhnen": _meta(
        [_item("an", "Akkusativ", "+A", "التعوّد تدريجياً على وضع جديد", "Man gewöhnt sich schnell an das Klima.", "mental_target_an")],
        "💡 قاعدة سريعة: التحول والتعوّد على وضع معين يأخذ دائماً (an + A).",
    ),
    "teilnehmen": _meta(
        [_item("an", "Dativ", "+D", "المشاركة الفعلية في فعالية أو دورة", "Ich nehme an dem Sprachkurs teil.", "participation_an")],
        "💡 قاعدة سريعة: التواجد أو المشاركة داخل إطار حدث يأخذ دائماً (an + D).",
    ),
    "arbeiten": _meta(
        [_item("an", "Dativ", "+D", "العمل على تطوير مشروع أو ملف", "Wir arbeiten an einem neuen Projekt.", "participation_an")],
        "💡 قاعدة سريعة: العمل المتواصل على مشروع قائم يأخذ (an + D).",
    ),
    "zweifeln": _meta(
        [_item("an", "Dativ", "+D", "الشك في صحة أو جدوى شيء", "Niemand zweifelt an deiner Ehrlichkeit.", "participation_an")],
        "💡 قاعدة سريعة: الشك في أمر قائم يأخذ (an + D).",
    ),
    "leiden": _meta(
        [
            _item("an", "Dativ", "+D", "المعاناة من مرض أو مشكلة صحية", "Er leidet an einer Allergie.", "participation_an"),
            _item("unter", "Dativ", "+D", "المعاناة تحت ضغط أو ظروف خارجية", "Viele leiden unter dem Stress.", "pressure_unter"),
        ],
        "💡 قاعدة سريعة: للأمراض يأخذ (an + D)، وللضغوط والظروف السيئة يأخذ (unter + D).",
    ),
    "erkennen": _meta(
        [_item("an", "Dativ", "+D", "التعرف على شيء من علامة مميزة", "Man erkennt ihn an seiner Stimme.", "participation_an")],
        "💡 قاعدة سريعة: الاستدلال بعلامة محددة يأخذ (an + D).",
    ),
    "interessiert": _meta(
        [_item("an", "Dativ", "+D", "مهتم بمجال أو موضوع معين", "Ich bin an deutscher Literatur interessiert.", "participation_an")],
        "💡 قاعدة سريعة: الاسم/الصفة (Interesse / interessiert) يأخذان (an + D)، بينما الفعل sich interessieren يأخذ (für + A)!",
    ),
    "interesse": _meta(
        [_item("an", "Dativ", "+D", "الاهتمام أو الشغف بمجال معين", "Ich habe großes Interesse an dieser Stelle.", "participation_an")],
        "💡 قاعدة سريعة: الاسم (das Interesse) يأخذ (an + D)، عكس الفعل sich interessieren الذي يأخذ (für + A).",
    ),
    "interessieren": _meta(
        [_item("für", "Akkusativ", "+A", "الاهتمام والميل لموضوع (مع sich)", "Ich interessiere mich für Musik.", "purpose_for_fuer")],
        "💡 قاعدة سريعة: الفعل sich interessieren يأخذ (für + A)، بينما الاسم Interesse يأخذ (an + D).",
    ),
    "bitten": _meta(
        [_item("um", "Akkusativ", "+A", "طلب مساعدة أو معلومة بأدب", "Ich bitte Sie um eine kurze Antwort.", "request_um")],
        "💡 قاعدة سريعة: حرف الجر (um) يأخذ دائماً Akkusativ (+A) ويُستخدم مع أفعال الطلب والسعي.",
    ),
    "bewerben": _meta(
        [
            _item("um", "Akkusativ", "+A", "التقدم لوظيفة أو منحة", "Ich bewerbe mich um diese Stelle.", "request_um"),
            _item("bei", "Dativ", "+D", "التقدم لدى شركة أو مؤسسة", "Sie bewirbt sich bei einer Bank.", "authority_bei"),
        ],
        "💡 قاعدة سريعة: التقديم «على الوظيفة» يأخذ (um + A)، و«لدى الشركة» يأخذ (bei + D).",
    ),
    "bewerbung": _meta(
        [_item("um", "Akkusativ", "+A", "طلب التقديم لوظيفة أو مقعد", "Meine Bewerbung um das Stipendium war erfolgreich.", "request_um")],
        "💡 قاعدة سريعة: التقدم والطلب على شيء يأخذ دائماً (um + A).",
    ),
    "kümmern": _meta(
        [_item("um", "Akkusativ", "+A", "الاهتمام والاعتناء بشخص أو مهمة (مع sich)", "Ich kümmere mich um die Kinder.", "request_um")],
        "💡 قاعدة سريعة: حرف الجر (um) يتبعه دائماً Akkusativ (+A).",
    ),
    "streiten": _meta(
        [
            _item("über", "Akkusativ", "+A", "الجدال حول رأي أو موضوع", "Sie streiten über Politik.", "topic_about_ueber"),
            _item("um", "Akkusativ", "+A", "التنازع على شيء مادي/مصلحة", "Die Kinder streiten um das Spielzeug.", "request_um"),
            _item("mit", "Dativ", "+D", "الشجار أو الجدال مع شخص", "Er streitet oft mit seinem Nachbarn.", "cooperation_with_mit"),
        ],
        "💡 قاعدة سريعة: الجدال حول رأي (über + A)، التنازع على مكسب (um + A)، ومع شخص (mit + D).",
    ),
    "kämpfen": _meta(
        [
            _item("für", "Akkusativ", "+A", "النضال من أجل هدف أو حق", "Sie kämpfen für ihre Rechte.", "purpose_for_fuer"),
            _item("gegen", "Akkusativ", "+A", "المقاومة أو الكفاح ضد شيء", "Wir kämpfen gegen die Zeit.", "against_gegen"),
        ],
        "💡 قاعدة سريعة: حروف الجر (für / gegen / um) تأخذ دائماً Akkusativ (+A).",
    ),
    "sorgen": _meta(
        [_item("für", "Akkusativ", "+A", "تأمين أو رعاية أو توفير شيء", "Er sorgt für seine Familie.", "purpose_for_fuer")],
        "💡 قاعدة سريعة: الحرف (für) يأخذ دائماً Akkusativ (+A) ويُعبر عن الرعاية أو الغرض.",
    ),
    "verantwortlich": _meta(
        [_item("für", "Akkusativ", "+A", "المسؤولية عن قسم أو نتيجة", "Wer ist für dieses Projekt verantwortlich?", "purpose_for_fuer")],
        "💡 قاعدة سريعة: المسؤولية أو الصلاحية لغرض معين تأخذ دائماً (für + A).",
    ),
    "geeignet": _meta(
        [_item("für", "Akkusativ", "+A", "مناسب أو ملائم لغرض أو وظيفة", "Dieser Kurs ist für Anfänger geeignet.", "purpose_for_fuer")],
        "💡 قاعدة سريعة: الملاءمة والغرض تأخذ دائماً (für + A).",
    ),
    "bekannt": _meta(
        [_item("für", "Akkusativ", "+A", "مشهور أو معروف بميزة معينة", "Berlin ist bekannt für seine Kultur.", "purpose_for_fuer")],
        "💡 قاعدة سريعة: الحرف (für) يأخذ دائماً Akkusativ (+A).",
    ),
    "typisch": _meta(
        [_item("für", "Akkusativ", "+A", "صفة مميزة أو معتادة لشيء/شخص", "Das ist typisch für ihn.", "purpose_for_fuer")],
        "💡 قاعدة سريعة: الحرف (für) يأخذ دائماً Akkusativ (+A).",
    ),
    "halten": _meta(
        [
            _item("für", "Akkusativ", "+A", "الاعتقاد أو التقييم (يعتبره كذا)", "Ich halte das für eine gute Idee.", "purpose_for_fuer"),
            _item("von", "Dativ", "+D", "السؤال أو التعبير عن الرأي في شيء", "Was hältst du von diesem Plan?", "origin_topic_von"),
        ],
        "💡 قاعدة سريعة: «أعتبره جيداً» يأخذ (für + A)، بينما «ما رأيك في...» يأخذ (von + D).",
    ),
    "abhängen": _meta(
        [_item("von", "Dativ", "+D", "التوقف أو الاعتماد على عامل آخر", "Das hängt vom Wetter ab.", "origin_topic_von")],
        "💡 قاعدة سريعة: حرف الجر (von) يأخذ دائماً Dativ (+D) (غالباً vom).",
    ),
    "abhängig": _meta(
        [_item("von", "Dativ", "+D", "معتمد على أو خاضع لتأثير شيء", "Der Preis ist von der Saison abhängig.", "origin_topic_von")],
        "💡 قاعدة سريعة: حرف الجر (von) يتبعه دائماً Dativ (+D).",
    ),
    "träumen": _meta(
        [_item("von", "Dativ", "+D", "الحلم بأمر أو طموح جميل", "Ich träume von einer Weltreise.", "origin_topic_von")],
        "💡 قاعدة سريعة: حرف الجر (von) يأخذ دائماً Dativ (+D).",
    ),
    "überzeugt": _meta(
        [_item("von", "Dativ", "+D", "مقتنع تماماً بفكرة أو خطة", "Ich bin von dieser Lösung überzeugt.", "origin_topic_von")],
        "💡 قاعدة سريعة: صفات القناعة والإعجاب بالشيء تأخذ غالباً (von + D).",
    ),
    "begeistert": _meta(
        [_item("von", "Dativ", "+D", "منبهر أو متحمس جداً لشيء", "Alle waren von dem Konzert begeistert.", "origin_topic_von")],
        "💡 قاعدة سريعة: الانبهار والحماس لشيء يأخذ (von + D).",
    ),
    "enttäuscht": _meta(
        [_item("von", "Dativ", "+D", "خائب الأمل من شخص أو أداء", "Ich bin von dem Ergebnis enttäuscht.", "origin_topic_von")],
        "💡 قاعدة سريعة: حرف الجر (von) يتبعه دائماً Dativ (+D).",
    ),
    "angst": _meta(
        [_item("vor", "Dativ", "+D", "الخوف أو القلق من خطر أو امتحان", "Er hat Angst vor der Prüfung.", "fear_warn_vor")],
        "💡 قاعدة سريعة: كل كلمات الخوف والحماية والتحذير تأخذ دائماً (vor + D).",
    ),
    "warnen": _meta(
        [_item("vor", "Dativ", "+D", "التحذير من خطر أو خطأ محتمل", "Der Arzt warnt vor dem Rauchen.", "fear_warn_vor")],
        "💡 قاعدة سريعة: أفعال التحذير والخوف والحماية تأخذ دائماً (vor + D).",
    ),
    "schützen": _meta(
        [_item("vor", "Dativ", "+D", "الحماية والوقاية من ضرر", "Diese Creme schützt vor der Sonne.", "fear_warn_vor")],
        "💡 قاعدة سريعة: الحماية والوقاية من شيء تأخذ دائماً (vor + D).",
    ),
    "fliehen": _meta(
        [_item("vor", "Dativ", "+D", "الهروب من خطر أو مطاردة", "Die Tiere fliehen vor dem Feuer.", "fear_warn_vor")],
        "💡 قاعدة سريعة: أفعال الهرب والخوف والحماية تأخذ (vor + D).",
    ),
    "zufrieden": _meta(
        [_item("mit", "Dativ", "+D", "راضٍ عن نتيجة أو عمل", "Bist du mit deiner Arbeit zufrieden?", "cooperation_with_mit")],
        "💡 قاعدة سريعة: حرف الجر (mit) يتبعه دائماً Dativ (+D).",
    ),
    "anfangen": _meta(
        [_item("mit", "Dativ", "+D", "البدء في نشاط أو دراسة", "Wir fangen morgen mit dem Kurs an.", "cooperation_with_mit")],
        "💡 قاعدة سريعة: أفعال البدء والانتهاء (anfangen / beginnen / aufhören) تأخذ (mit + D).",
    ),
    "beginnen": _meta(
        [_item("mit", "Dativ", "+D", "البدء بمهمة أو مرحلة", "Er beginnt heute mit der Arbeit.", "cooperation_with_mit")],
        "💡 قاعدة سريعة: أفعال البدء والتوقف تأخذ (mit + D).",
    ),
    "aufhören": _meta(
        [_item("mit", "Dativ", "+D", "التوقف عن عادة أو عمل", "Er hat mit dem Rauchen aufgehört.", "cooperation_with_mit")],
        "💡 قاعدة سريعة: التوقف عن نشاط يأخذ دائماً (mit + D).",
    ),
    "rechnen": _meta(
        [_item("mit", "Dativ", "+D", "توقّع حدوث شيء أو الاعتماد عليه", "Wir rechnen mit vielen Gästen.", "cooperation_with_mit")],
        "💡 قاعدة سريعة: حرف الجر (mit) يأخذ دائماً Dativ (+D).",
    ),
    "vergleichen": _meta(
        [_item("mit", "Dativ", "+D", "المقارنة بين شيئين أو وضعين", "Man kann das nicht mit früher vergleichen.", "cooperation_with_mit")],
        "💡 قاعدة سريعة: حرف الجر (mit) يأخذ دائماً Dativ (+D).",
    ),
    "telefonieren": _meta(
        [_item("mit", "Dativ", "+D", "الاتصال هاتفياً بشخص", "Ich telefoniere gerade mit meiner Mutter.", "cooperation_with_mit")],
        "💡 قاعدة سريعة: التواصل المباشر مع شخص يأخذ (mit + D).",
    ),
    "gehören": _meta(
        [_item("zu", "Dativ", "+D", "الانتماء لمجموعة أو جزء من كل", "Das gehört zu meinen Aufgaben.", "target_recipient_zu")],
        "💡 قاعدة سريعة: حرف الجر (zu) يأخذ دائماً Dativ (+D) (غالباً zum / zur).",
    ),
    "beitragen": _meta(
        [_item("zu", "Dativ", "+D", "المساهمة في تحقيق نتيجة", "Sport trägt zur Gesundheit bei.", "target_recipient_zu")],
        "💡 قاعدة سريعة: المساهمة أو التؤدية لنتيجة تأخذ (zu + D).",
    ),
    "führen": _meta(
        [_item("zu", "Dativ", "+D", "التسبب أو الإيصال إلى نتيجة", "Stress kann zu Problemen führen.", "target_recipient_zu")],
        "💡 قاعدة سريعة: الوصول أو التؤدية لنتيجة يأخذ (zu + D).",
    ),
    "einladen": _meta(
        [_item("zu", "Dativ", "+D", "دعوة شخص إلى مناسبة أو طعام", "Ich lade dich zu meinem Geburtstag ein.", "target_recipient_zu")],
        "💡 قاعدة سريعة: حرف الجر (zu) يأخذ دائماً Dativ (+D).",
    ),
    "passen": _meta(
        [_item("zu", "Dativ", "+D", "التناسب والتناغم مع شيء آخر", "Die Schuhe passen perfekt zu der Jacke.", "target_recipient_zu")],
        "💡 قاعدة سريعة: حرف الجر (zu) يأخذ دائماً Dativ (+D).",
    ),
    "gratulieren": _meta(
        [_item("zu", "Dativ", "+D", "التهنئة بمناسبة أو نجاح (+ Dativ للشخص)", "Ich gratuliere dir zum Geburtstag.", "target_recipient_zu")],
        "💡 قاعدة سريعة: التهنئة تأخذ (zu + D) دائماً (zum / zur).",
    ),
    "fähig": _meta(
        [_item("zu", "Dativ", "+D", "قادر على فعل أو تحمّل شيء", "Er ist zu dieser Leistung fähig.", "target_recipient_zu")],
        "💡 قاعدة سريعة: الاستعداد والقدرة غالباً تأخذ (zu + D).",
    ),
    "bereit": _meta(
        [_item("zu", "Dativ", "+D", "مستعد لخطوة أو تعاون", "Wir sind zu einem Kompromiss bereit.", "target_recipient_zu")],
        "💡 قاعدة سريعة: الاستعداد لموقف يأخذ (zu + D).",
    ),
    "bestehen": _meta(
        [
            _item("aus", "Dativ", "+D", "يتكوّن من عناصر أو أجزاء", "Die Prüfung besteht aus vier Teilen.", "material_aus"),
            _item("auf", "Dativ", "+D", "الإصرار بحزم على مطلب أو حق", "Er besteht auf seiner Meinung.", "insist_auf_dat"),
            _item("in", "Dativ", "+D", "يكمن في / يتمثل في", "Das Problem besteht in den hohen Kosten.", "location_abstract_in"),
        ],
        "💡 قاعدة سريعة: «يتكوّن من» (aus + D)، «يُصر على» (auf + D)، و«يكمن في» (in + D).",
    ),
    "fragen": _meta(
        [_item("nach", "Dativ", "+D", "السؤال أو الاستفسار عن معلومة أو حال", "Sie fragt nach dem Weg.", "inquiry_nach")],
        "💡 قاعدة سريعة: الاستفسار والبحث عن شيء يأخذان (nach + D).",
    ),
    "suchen": _meta(
        [_item("nach", "Dativ", "+D", "البحث عن حل أو شخص أو غرض", "Wir suchen nach einer besseren Lösung.", "inquiry_nach")],
        "💡 قاعدة سريعة: حرف الجر (nach) يتبعه دائماً Dativ (+D).",
    ),
    "riechen": _meta(
        [_item("nach", "Dativ", "+D", "تفوح منه رائحة كذا", "Hier riecht es nach frischem Kaffee.", "inquiry_nach")],
        "💡 قاعدة سريعة: أفعال الحواس (riechen / schmecken) تأخذ (nach + D).",
    ),
    "schmecken": _meta(
        [_item("nach", "Dativ", "+D", "طعمه يشبه كذا", "Die Suppe schmeckt nach Knoblauch.", "inquiry_nach")],
        "💡 قاعدة سريعة: أفعال الطعم والرائحة تأخذ دائماً (nach + D).",
    ),
    "verliebt": _meta(
        [_item("in", "Akkusativ", "+A", "واقع في حب شخص", "Er ist in sie verliebt.", "direction_in_akk")],
        "💡 قاعدة سريعة: الوقوع في الحب يتجه نحو الشخص فيأخذ (in + A).",
    ),
    "verlieben": _meta(
        [_item("in", "Akkusativ", "+A", "الوقوع في حب شخص (مع sich)", "Sie hat sich in einen Kollegen verliebt.", "direction_in_akk")],
        "💡 قاعدة سريعة: اتجاه المشاعر نحو شخص مع in يأخذ Akkusativ (+A).",
    ),
    "schuld": _meta(
        [_item("an", "Dativ", "+D", "مذنب أو مسؤول عن حدوث خطأ", "Das Wetter ist schuld an der Verspätung.", "participation_an")],
        "💡 قاعدة سريعة: التعبير schuld sein يأخذ دائماً (an + D).",
    ),
}

NO_PREPOSITION_DEFAULT: Dict[str, Any] = {
    "has_preposition": False,
    "items": [],
    "pattern_tip_ar": None,
}


def _extract_lookup_candidates(raw_word: str) -> List[str]:
    """Produces normalized base-lemma candidates from raw German vocab entries."""
    clean = (raw_word or "").strip()
    if not clean:
        return []
    # Strip trailing plural/grammar annotations like ', -e' or ', hat ...'
    base = re.split(r"[,;(]", clean)[0].strip()
    # Strip leading articles & reflexive pronoun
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
    """Checks authoritative fixed-preposition dictionary before falling back to AI."""
    for cand in _extract_lookup_candidates(word):
        hit = KNOWN_FIXED_PREPOSITIONS.get(cand)
        if hit:
            return {
                "has_preposition": True,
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
    """Validates and normalizes AI-returned preposition_meta into the strict schema."""
    known = lookup_known_preposition(word)
    if known and (not isinstance(raw, dict) or not raw.get("has_preposition")):
        # Use authoritative entry for known fixed-preposition words
        return known

    if not isinstance(raw, dict) or not raw.get("has_preposition"):
        return dict(NO_PREPOSITION_DEFAULT)

    raw_items = raw.get("items")
    if not isinstance(raw_items, list) or len(raw_items) == 0:
        return known if known else dict(NO_PREPOSITION_DEFAULT)

    normalized_items: List[Dict[str, str]] = []
    seen_pairs = set()
    for entry in raw_items[:4]:
        if not isinstance(entry, dict):
            continue
        prep = str(entry.get("preposition") or "").strip().lower()
        # Extract pure preposition word (ignore accidental '+A' inside preposition field)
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

        when_ar = str(entry.get("when_ar") or "").strip() or f"استخدام حرف الجر ({prep}) مع الكلمة"
        mini_example = str(entry.get("mini_example") or "").strip()
        pattern_key = str(entry.get("pattern_key") or f"prep_{prep}").strip()

        normalized_items.append({
            "preposition": prep,
            "case": case_name,
            "case_short": case_short,
            "when_ar": when_ar,
            "mini_example": mini_example,
            "pattern_key": pattern_key,
        })

    if not normalized_items:
        return known if known else dict(NO_PREPOSITION_DEFAULT)

    tip = str(raw.get("pattern_tip_ar") or "").strip()
    if not tip:
        first = normalized_items[0]
        tip = f"💡 قاعدة سريعة: هذه الكلمة ترتبط بحرف الجر الثابت ({first['preposition']} {first['case_short']})."
    elif not tip.startswith("💡"):
        tip = f"💡 {tip}"

    return {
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
    Analyzes fixed German prepositions (feste Präpositionen) for a batch of vocab items:
    [{"id": 1, "word": "...", "arabic": "..."}].
    Strictly excludes pure direct objects (Akkusativ/Dativ without a fixed preposition).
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
            result[int(it["id"])] = dict(NO_PREPOSITION_DEFAULT)
        return result

    prompt = f"""Du bist ein extrem strenger deutscher Grammatik-Prüfer für DaF (Goethe/Duden B1-C2).
Analysiere für jedes Wort, ob es im Standarddeutschen eine ECHTE OBLIGATORISCHE FESTE PRÄPOSITION besitzt ("Verben, Adjektive oder Nomen mit festen Präpositionen", wie "warten auf +A", "stolz auf +A", "sorgen für +A", "die Angst vor +D", "sich freuen auf +A / über +A", "für etwas zu haben sein").

STRENGE GENAUIGKEITSREGELN (ZERO FALSE POSITIVES — KEINE VERMUTUNGEN):
1. Markiere "has_preposition": false (mit "items": [], "pattern_tip_ar": null) für:
   - Normale Verben mit direktem Akkusativ- oder Dativobjekt OHNE feste Präposition (z.B. "abarbeiten", "auszugleichen", "eingestehen", "kaufen", "lesen", "helfen", "ab/brennen").
   - Adjektive/Verben/Nomen, die keine feste Präposition in Standard-DaF-Listen haben oder nur gelegentlich/frei im Kontext mit einer Präposition stehen (z.B. "insolvent", "verlegen", "ratlos", "malerisch", "unweigerlich", "Belegschaft", "das Badezimmer").
   - Wenn du unsicher bist oder die Präposition nur "manchmal / je nach Kontext / أحياناً" passt, MUSST du "has_preposition": false zurückgeben!
2. Markiere "has_preposition": true NUR bei zweifelsfrei festen Präpositionen aus DaF-Standardlisten!
3. Wenn ein Wort 2 wichtige feste Präpositionen hat (z.B. freuen auf/über, sprechen über/mit/von), gib beide im "items"-Array an!
4. Für jedes Item:
   - "preposition": reine Präposition (z.B. "auf", "über", "an", "vor", "mit", "von", "zu", "für", "um", "nach", "bei", "aus", "unter", "gegen", "in")
   - "case": genau "Akkusativ", "Dativ" oder "Genitiv"
   - "case_short": genau "+A", "+D" oder "+G"
   - "when_ar": kurze präzise arabische Erklärung wann diese Präposition verwendet wird (max 10 Wörter)
   - "mini_example": kurzer natürlicher deutscher Beispielsatz mit genau dieser Präposition (100% grammatisch korrekt)
   - "pattern_key": kurzes englisch-snake_case Muster (z.B. "future_focus_auf", "emotion_reaction_ueber", "fear_warn_vor")
5. "pattern_tip_ar": eine kurze einprägsame arabische Merkregel beginnend mit "💡 قاعدة سريعة: ..." (max 22 Wörter), sonst null wenn has_preposition=false.

Input:
{json.dumps(ai_needed, ensure_ascii=False)}

Antworte ausschließlich als JSON: {{"items": [{{"id": ..., "has_preposition": bool, "items": [...], "pattern_tip_ar": ...}}]}}"""

    client = genai.Client(
        api_key=GEMINI_API_KEY,
        http_options=types.HttpOptions(timeout=18000),
    )
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        temperature=0.0,
    )

    src_by_id = {int(it["id"]): it for it in ai_needed}
    ai_resolved = False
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
                    ai_resolved = True
                    break
        except Exception as err:
            logger.warning(f"Preposition analyzer model '{model_name}' failed: {err}. Trying fallback...")
            continue

    for it in ai_needed:
        wid = int(it["id"])
        if wid not in result:
            result[wid] = dict(NO_PREPOSITION_DEFAULT)
    if ai_needed and not ai_resolved:
        logger.info("Preposition batch used curated/no-prep safe fallback.")
    return result


def analyze_prepositions_batch(texts: List[str]) -> Dict[str, Dict[str, Any]]:
    """
    Batch-analyzes fixed German prepositions for a list of German clip strings.
    Returns {original_text: preposition_meta}.
    """
    clean_texts = [t.strip() for t in texts if t and t.strip()]
    if not clean_texts:
        return {}

    payload_items = [{"id": idx, "word": txt, "arabic": ""} for idx, txt in enumerate(clean_texts)]
    by_id = enrich_preposition_batch_ai(payload_items)
    return {txt: by_id.get(idx, dict(NO_PREPOSITION_DEFAULT)) for idx, txt in enumerate(clean_texts)}
