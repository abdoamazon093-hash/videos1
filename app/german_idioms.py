"""Deterministic 0ms German idiom, `vor sich hin + Verb`, and Funktionsverbgefüge recognizer.

Provides:
- Curated B1–C2 German idiomatic expressions with accurate Arabic meanings,
  multiple meanings, natural German examples, and idiomatic German synonyms.
- Spelling/spacing equivalence (`vor sich hinarbeiten` <-> `vor sich hin arbeiten`)
  and conjugated `vor sich hin` clause normalization (`arbeitet vor sich hin`).
- Poisoned literal translation detection (e.g., `'العمل تجاه نفسك'`, `'يعمل مقدمًا'`,
  or bogus `'vor|hinarbeiten'` splits) so stale caches and bad initial saves self-heal.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

_TRAIL_PUNCT_RE = re.compile(r"^[\s\"'„“‚‘«»()\[\]]+|[\s\"'„“‚‘«»()\[\].,!?;:…]+$")


def _clean_phrase(text: str) -> str:
    s = " ".join(str(text or "").split()).strip()
    if not s:
        return ""
    return _TRAIL_PUNCT_RE.sub("", s).strip()


def _idiom_lookup_key(text: str) -> str:
    """Normalizes spacing variations like 'vor sich hin arbeiten' vs 'vor sich hinarbeiten'."""
    low = _clean_phrase(text).lower()
    if not low:
        return ""
    low = low.replace("ß", "ß")
    # Collapse 'vor sich hin <verb>' -> 'vor sich hin<verb>' for matching both orthographic forms
    low = re.sub(r"\bvor\s+sich\s+hin\s+([a-zäöüß]{4,})\b", r"vor sich hin\1", low)
    return " ".join(low.split())


def _entry(
    variants: Tuple[str, ...],
    arabic: str,
    *,
    extra_meanings_ar: Optional[List[str]] = None,
    synonyms: Optional[List[str]] = None,
    grammar_note: str = "",
    example_de: str = "",
    example_ar: str = "",
    bad_literals: Optional[Tuple[str, ...]] = None,
    pos: str = "phrase",
) -> Dict[str, Any]:
    return {
        "canonical": variants[0],
        "variants": variants,
        "arabic": arabic,
        "extra_meanings_ar": list(extra_meanings_ar or []),
        "synonyms": list(synonyms or []),
        "grammar_note": grammar_note,
        "example_de": example_de,
        "example_ar": example_ar,
        "bad_literals": tuple(bad_literals or ()),
        "pos": pos,
    }


_IDIOM_SPECS: List[Dict[str, Any]] = [
    _entry(
        ("vor sich hinarbeiten", "vor sich hin arbeiten"),
        "يعمل في صمت بمفرده",
        extra_meanings_ar=["يعمل بشكل منفرد ورتيب", "ينهمك في عمله منعزلاً"],
        synonyms=["in Ruhe für sich arbeiten", "allein und still arbeiten", "abgeschottet vor sich hin werken"],
        grammar_note="تعبير اصطلاحي: vor sich hin + الفعل (يعمل بمفرده في صمت وبهدوء) — لا يُفصل عن vor sich",
        example_de="Kaum jemand möchte den ganzen Tag allein vor sich hinarbeiten.",
        example_ar="لا يكاد أحد يرغب في العمل بمفرده في صمت طوال اليوم.",
        bad_literals=("العمل تجاه نفسك", "تجاه نفسك", "يعمل مقدم", "أمام نفسك", "نحو نفسه"),
    ),
    _entry(
        ("vor sich hinbrummen", "vor sich hin brummen"),
        "يتمتم متذمراً مع نفسه",
        extra_meanings_ar=["يدمدم بصوت خافت بمفرده"],
        synonyms=["leise vor sich hin murren", "halblaut schimpfen"],
        grammar_note="تعبير اصطلاحي: vor sich hin + brummen (يدمدم أو يتذمر بصوت منخفض بينه وبين نفسه)",
        example_de="Er brummte unzufrieden vor sich hin, als er den Fehler sah.",
        example_ar="تذمر متمتماً مع نفسه عندما رأى الخطأ.",
        bad_literals=("تجاه نفسك", "أمام نفسك"),
    ),
    _entry(
        ("vor sich hinmurmeln", "vor sich hin murmeln"),
        "يتمتم بينه وبين نفسه",
        extra_meanings_ar=["يهمس لنفسه بكلمات غير واضحة"],
        synonyms=["leise vor sich hin sprechen", "halblaut flüstern"],
        grammar_note="تعبير اصطلاحي: vor sich hin + murmeln (يتمتم بصوت خافت لنفسه)",
        example_de="Sie murmelte ein paar Worte vor sich hin, während sie las.",
        example_ar="تمتمت ببضع كلمات بينها وبين نفسها أثناء القراءة.",
        bad_literals=("تجاه نفسك", "أمام نفسك"),
    ),
    _entry(
        ("vor sich hinträumen", "vor sich hin träumen"),
        "يسرح بأفكاره / يحلم يقظة",
        extra_meanings_ar=["يشرد بذهنه وحيداً"],
        synonyms=["in Gedanken versinken", "Tagträumen nachhängen"],
        grammar_note="تعبير اصطلاحي: vor sich hin + träumen (يشرد الذهن بأحلام اليقظة)",
        example_de="Am Fenster saß er da und träumte still vor sich hin.",
        example_ar="جلس بجانب النافذة وسرح بأفكاره بهدوء.",
        bad_literals=("تجاه نفسك", "أمام نفسك"),
    ),
    _entry(
        ("vor sich hinreden", "vor sich hin reden"),
        "يتحدث إلى نفسه",
        extra_meanings_ar=["يثرثر مع نفسه بصوت خافت"],
        synonyms=["Selbstgespräche führen", "vor sich hin sprechen"],
        grammar_note="تعبير اصطلاحي: vor sich hin + reden (يتكلم مع نفسه دون مخاطب)",
        example_de="Beim Kochen redet er oft leise vor sich hin.",
        example_ar="أثناء الطبخ يتحدث غالباً بصوت خافت إلى نفسه.",
        bad_literals=("تجاه نفسك", "أمام نفسك"),
    ),
    _entry(
        ("vor sich hinlächeln", "vor sich hin lächeln"),
        "يبتسم بينه وبين نفسه",
        extra_meanings_ar=["يبتسم في صمت مع نفسه"],
        synonyms=["still lächeln", "vergnügt schmunzeln"],
        grammar_note="تعبير اصطلاحي: vor sich hin + lächeln",
        example_de="Sie las die Nachricht und lächelte glücklich vor sich hin.",
        example_ar="قرأت الرسالة وابتسمت بسعادة بينها وبين نفسها.",
        bad_literals=("تجاه نفسك", "أمام نفسك"),
    ),
    _entry(
        ("vor sich hinleben", "vor sich hin leben"),
        "يعيش في رتابة وعزلة",
        extra_meanings_ar=["يمضي في حياته يوماً بيوم بلا تغيير"],
        synonyms=["in den Tag hineinleben", "zurückgezogen leben"],
        grammar_note="تعبير اصطلاحي: vor sich hin + leben",
        example_de="Seit dem Umzug lebt er ziemlich ruhig vor sich hin.",
        example_ar="منذ الانتقال يعيش في هدوء وعزلة إلى حد كبير.",
        bad_literals=("تجاه نفسك", "أمام نفسك"),
    ),
    _entry(
        ("vor sich hingrübeln", "vor sich hin grübeln"),
        "يغرق في التفكير مع نفسه",
        extra_meanings_ar=["يتأمل بعمق وقلق في صمت"],
        synonyms=["tief nachdenken", "in Gedanken versunken sein"],
        grammar_note="تعبير اصطلاحي: vor sich hin + grübeln",
        example_de="Nach dem Gespräch grübelte sie lange vor sich hin.",
        example_ar="بعد الحديث استغرقت في التفكير مع نفسها طويلاً.",
        bad_literals=("تجاه نفسك", "أمام نفسك"),
    ),
    _entry(
        ("vor sich hindösen", "vor sich hin dösen"),
        "يغفو بهدوء / يأخذه النعاس",
        extra_meanings_ar=["يستسلم لنعاس خفيف"],
        synonyms=["leicht einnicken", "halbschlafend ruhen"],
        grammar_note="تعبير اصطلاحي: vor sich hin + dösen",
        example_de="In der warmen Sonne döste die Katze vor sich hin.",
        example_ar="في الشمس الدافئة غفت القطة بهدوء.",
        bad_literals=("تجاه نفسك", "أمام نفسك"),
    ),
    _entry(
        ("vor sich hinpfeifen", "vor sich hin pfeifen"),
        "يصفر لنفسه بهدوء",
        extra_meanings_ar=["يدندن بالصفير مع نفسه"],
        synonyms=["leise eine Melodie pfeifen", "vor sich hin summen"],
        grammar_note="تعبير اصطلاحي: vor sich hin + pfeifen",
        example_de="Gut gelaunt pfiff er eine Melodie vor sich hin.",
        example_ar="بمزاج رائق راح يصفر لحناً لنفسه بهدوء.",
        bad_literals=("تجاه نفسك", "أمام نفسك"),
    ),
    _entry(
        ("vor sich hinweinen", "vor sich hin weinen"),
        "يبكي في صمت مع نفسه",
        extra_meanings_ar=["يذرف الدموع وحيداً بهدوء"],
        synonyms=["still weinen", "leise schluchzen"],
        grammar_note="تعبير اصطلاحي: vor sich hin + weinen",
        example_de="In ihrem Zimmer weinte sie leise vor sich hin.",
        example_ar="في غرفتها بكت بهدوء مع نفسها.",
        bad_literals=("تجاه نفسك", "أمام نفسك"),
    ),
    _entry(
        ("in Kauf nehmen",),
        "يتقبّل على مضض / يأخذ في الحسبان (عواقب سلبية)",
        extra_meanings_ar=["يتحمّل تبعات الأمر", "يرضى بالخسارة أو الإزعاج مقابل هدف"],
        synonyms=["akzeptieren", "billigend in Kauf nehmen", "sich abfinden mit"],
        grammar_note="Funktionsverbgefüge: etwas (+A) in Kauf nehmen • Perfekt: hat in Kauf genommen",
        example_de="Für diesen Job muss ich eine längere Fahrtzeit in Kauf nehmen.",
        example_ar="من أجل هذه الوظيفة يجب أن أتقبّل وقت سفر أطول.",
        bad_literals=("في الشراء", "يأخذ في الشراء", "الشراء أخذ"),
    ),
    _entry(
        ("auf der Hand liegen",),
        "واضح تماماً / بديهي",
        extra_meanings_ar=["جليّ لا يحتاج لإثبات", "من البديهي أن"],
        synonyms=["offensichtlich sein", "klar auf der Hand liegen", "einleuchtend sein"],
        grammar_note="تعبير اصطلاحي: auf der Hand liegen • Perfekt: hat auf der Hand gelegen",
        example_de="Es liegt auf der Hand, dass regelmäßiges Üben hilft.",
        example_ar="من البديهي تماماً أن التدريب المنتظم يساعد.",
        bad_literals=("على اليد", "تقع على اليد", "يكمن على اليد"),
    ),
    _entry(
        ("zur Verfügung stehen",),
        "يكون متاحاً / تحت التصرف",
        extra_meanings_ar=["جاهز للاستخدام أو المساعدة"],
        synonyms=["verfügbar sein", "bereitstehen", "vorhanden sein"],
        grammar_note="Funktionsverbgefüge: jemandem (+D) zur Verfügung stehen • Perfekt: hat/ist zur Verfügung gestanden",
        example_de="Bei Fragen stehe ich Ihnen jederzeit gern zur Verfügung.",
        example_ar="عند وجود أي أسئلة أكون تحت تصرفكم في أي وقت بكل سرور.",
        bad_literals=("تحت التخلص",),
    ),
    _entry(
        ("zur Verfügung stellen",),
        "يُتيح / يضع تحت التصرف",
        extra_meanings_ar=["يوفّر / يقدّم للاستخدام"],
        synonyms=["bereitstellen", "anbieten", "überlassen"],
        grammar_note="Funktionsverbgefüge: jemandem (+D) etwas (+A) zur Verfügung stellen",
        example_de="Die Firma stellt allen Mitarbeitern einen Laptop zur Verfügung.",
        example_ar="توفر الشركة لجميع الموظفين حاسوباً محمولاً.",
    ),
    _entry(
        ("eine Rolle spielen",),
        "يلعب دوراً / يكون مهماً",
        extra_meanings_ar=["له أهمية أو تأثير في الأمر"],
        synonyms=["wichtig sein", "von Bedeutung sein", "Einfluss haben"],
        grammar_note="Funktionsverbgefüge: eine (wichtige/große) Rolle spielen",
        example_de="Bei der Entscheidung spielt der Preis eine große Rolle.",
        example_ar="يلعب السعر دوراً كبيراً في اتخاذ القرار.",
    ),
    _entry(
        ("in Betracht ziehen",),
        "يأخذ بعين الاعتبار / يدرس خياراً",
        extra_meanings_ar=["يفكّر في احتمال ما"],
        synonyms=["erwägen", "berücksichtigen", "überlegen"],
        grammar_note="Funktionsverbgefüge: etwas (+A) in Betracht ziehen • Perfekt: hat in Betracht gezogen",
        example_de="Wir sollten auch andere Lösungen in Betracht ziehen.",
        example_ar="ينبغي أن نأخذ حلولاً أخرى أيضاً بعين الاعتبار.",
        bad_literals=("في النظر سحب",),
    ),
    _entry(
        ("in Frage kommen",),
        "يكون وارداً / مؤهلاً للاختيار",
        extra_meanings_ar=["مطروح ضمن الخيارات الممكنة"],
        synonyms=["möglich sein", "geeignet sein", "zur Wahl stehen"],
        grammar_note="تعبير اصطلاحي: für jemanden/etwas in Frage kommen",
        example_de="Für diese Stelle kommen nur erfahrene Bewerber in Frage.",
        example_ar="لا يُؤهَّل لهذه الوظيفة سوى المتقدمين ذوي الخبرة.",
        bad_literals=("يأتي في السؤال",),
    ),
    _entry(
        ("in Frage stellen",),
        "يشكّك في / يضع موضع تساؤل",
        extra_meanings_ar=["يعترض على صحة أمر ما"],
        synonyms=["anzweifeln", "bezweifeln", "hinterfragen"],
        grammar_note="تعبير اصطلاحي: etwas (+A) in Frage stellen",
        example_de="Niemand möchte seine fachliche Kompetenz in Frage stellen.",
        example_ar="لا أحد يريد التشكيك في كفاءته المهنية.",
        bad_literals=("يضع في السؤال",),
    ),
    _entry(
        ("auf dem Laufenden sein",),
        "يكون على اطلاع دائم بالمستجدات",
        extra_meanings_ar=["مواكب لآخر الأخبار والتطورات"],
        synonyms=["aktuell informiert sein", "Bescheid wissen"],
        grammar_note="تعبير اصطلاحي: über etwas (+A) auf dem Laufenden sein",
        example_de="Durch die täglichen Nachrichten bin ich immer auf dem Laufenden.",
        example_ar="بفضل الأخبار اليومية أكون دائماً على اطلاع بالمستجدات.",
        bad_literals=("على الجاري", "على الجري"),
    ),
    _entry(
        ("auf dem Laufenden halten",),
        "يُبقي (شخصاً) على اطلاع دائم",
        extra_meanings_ar=["يوافي شخصاً بآخر التطورات"],
        synonyms=["informieren", "benachrichtigen", "updaten"],
        grammar_note="تعبير اصطلاحي: jemanden (+A) auf dem Laufenden halten",
        example_de="Ich halte dich über alle Änderungen auf dem Laufenden.",
        example_ar="سأبقيك على اطلاع دائم بكل التغييرات.",
        bad_literals=("يمسك على الجاري",),
    ),
    _entry(
        ("vor Augen führen",),
        "يوضّح / يستحضر أمام العين",
        extra_meanings_ar=["يُذكّر بوضوح بحقيقة أو نتيجة"],
        synonyms=["verdeutlichen", "bewusst machen", "veranschaulichen"],
        grammar_note="تعبير اصطلاحي: jemandem (+D) etwas (+A) vor Augen führen",
        example_de="Diese Zahlen führen uns das Problem deutlich vor Augen.",
        example_ar="توضّح لنا هذه الأرقام المشكلة بجلاء.",
        bad_literals=("يقود أمام العيون",),
    ),
    _entry(
        ("vor Augen haben",),
        "يضع نصب عينيه",
        extra_meanings_ar=["يتخيل بوضوح / يتذكر دائماً"],
        synonyms=["im Blick behalten", "sich vorstellen"],
        grammar_note="تعبير اصطلاحي: etwas (+A) vor Augen haben",
        example_de="Wir müssen immer unser gemeinsames Ziel vor Augen haben.",
        example_ar="يجب أن نضع هدفنا المشترك دائماً نصب أعيننا.",
    ),
    _entry(
        ("sich im Klaren sein",),
        "يكون مدركاً تماماً لـ",
        extra_meanings_ar=["يعي بوضوح حقيقة الأمر"],
        synonyms=["sich bewusst sein", "genau wissen"],
        grammar_note="تعبير اصطلاحي: sich (+D) über etwas (+A) im Klaren sein",
        example_de="Er ist sich über die Folgen seiner Entscheidung im Klaren.",
        example_ar="هو مدرك تماماً لعواقب قراره.",
        bad_literals=("في الواضح",),
    ),
    _entry(
        ("unter die Lupe nehmen",),
        "يفحص بدقة متناهية",
        extra_meanings_ar=["يتحقق من التفاصيل عن كثب"],
        synonyms=["genau untersuchen", "gründlich prüfen"],
        grammar_note="تعبير اصطلاحي: etwas (+A) unter die Lupe nehmen",
        example_de="Der Prüfer nimmt jeden einzelnen Vertrag unter die Lupe.",
        example_ar="يفحص المدقق كل عقد بدقة متناهية.",
        bad_literals=("تحت العدسة المكبرة",),
    ),
    _entry(
        ("aufs Spiel setzen",),
        "يُخاطر بـ / يعرّض للخطر",
        extra_meanings_ar=["يقامر بضياع شيء ثمين"],
        synonyms=["riskieren", "gefährden"],
        grammar_note="تعبير اصطلاحي: etwas (+A) aufs Spiel setzen",
        example_de="Man sollte seine Gesundheit nicht leichtfertig aufs Spiel setzen.",
        example_ar="لا ينبغي للمرء أن يخاطر بصحته باستهتار.",
        bad_literals=("يضع على اللعبة",),
    ),
    _entry(
        ("auf die Beine stellen",),
        "ينظّم / ينجز مشروعاً بنجاح",
        extra_meanings_ar=["يؤسس أو يقيم عملاً من الصفر"],
        synonyms=["organisieren", "realisieren", "aufbauen"],
        grammar_note="تعبير اصطلاحي: etwas (+A) auf die Beine stellen",
        example_de="Das Team hat in kurzer Zeit ein tolles Fest auf die Beine gestellt.",
        example_ar="نظّم الفريق احتفالاً رائعاً في وقت قصير.",
        bad_literals=("يضع على الساقين",),
    ),
    _entry(
        ("ins Leben rufen",),
        "يُطلق / يؤسس مبادرة أو مشروعاً",
        extra_meanings_ar=["يُنشئ لأول مرة"],
        synonyms=["gründen", "initiieren", "starten"],
        grammar_note="تعبير اصطلاحي: etwas (+A) ins Leben rufen",
        example_de="Die Stadt hat ein neues Förderprogramm ins Leben gerufen.",
        example_ar="أطلقت المدينة برنامج دعم جديداً.",
        bad_literals=("ينادي في الحياة", "يدعو إلى الحياة"),
    ),
    _entry(
        ("aus dem Weg gehen",),
        "يتجنب / يتحاشى (شخصاً أو مشكلة)",
        extra_meanings_ar=["يبتعد عن المواجهة"],
        synonyms=["meiden", "vermeiden", "umgehen"],
        grammar_note="تعبير اصطلاحي: jemandem/etwas (+D) aus dem Weg gehen",
        example_de="Konflikten sollte man nicht immer aus dem Weg gehen.",
        example_ar="لا ينبغي دائماً تجنّب الخلافات.",
        bad_literals=("يذهب من الطريق",),
    ),
    _entry(
        ("auf den Punkt bringen",),
        "يلخّص الفكرة بدقة في الصميم",
        extra_meanings_ar=["يصيب جوهر الموضوع مباشرة"],
        synonyms=["präzise zusammenfassen", "treffend formulieren"],
        grammar_note="تعبير اصطلاحي: etwas (+A) auf den Punkt bringen",
        example_de="Mit diesem Satz hast du das Problem genau auf den Punkt gebracht.",
        example_ar="بهذه الجملة أصبتَ جوهر المشكلة بدقة.",
        bad_literals=("يجلب إلى النقطة",),
    ),
    _entry(
        ("in Gang setzen",),
        "يُطلق / يبدأ تشغيل أو تحريك أمر",
        extra_meanings_ar=["يحرّك عجلة العمل"],
        synonyms=["starten", "anstoßen", "auslösen"],
        grammar_note="تعبير اصطلاحي: etwas (+A) in Gang setzen",
        example_de="Der neue Chef hat wichtige Reformen in Gang gesetzt.",
        example_ar="أطلق المدير الجديد إصلاحات مهمة.",
    ),
    _entry(
        ("außer Frage stehen",),
        "لا شك فيه / أمر محسوم",
        extra_meanings_ar=["مؤكد تماماً ولا جدال فيه"],
        synonyms=["unbestritten sein", "zweifellos feststehen"],
        grammar_note="تعبير اصطلاحي: außer Frage stehen",
        example_de="Es steht außer Frage, dass wir die Frist einhalten müssen.",
        example_ar="لا شك في أننا يجب أن نلتزم بالموعد النهائي.",
    ),
    _entry(
        ("zum Ausdruck bringen",),
        "يعبّر عن / يُفصح عن",
        extra_meanings_ar=["يُظهر مشاعره أو رأيه بوضوح"],
        synonyms=["ausdrücken", "äußern", "mitteilen"],
        grammar_note="Funktionsverbgefüge: etwas (+A) zum Ausdruck bringen",
        example_de="In seinem Brief brachte er seine Dankbarkeit zum Ausdruck.",
        example_ar="عبّر في رسالته عن امتنانه.",
    ),
    _entry(
        ("zustande kommen",),
        "يتحقق / يتم إبرامه أو حدوثه",
        extra_meanings_ar=["ينعقد أو يخرج إلى حيز التنفيذ"],
        synonyms=["stattfinden", "gelingen", "abgeschlossen werden"],
        grammar_note="تعبير مركب: zustande kommen • Perfekt: ist zustande gekommen",
        example_de="Nach langen Gesprächen kam endlich eine Einigung zustande.",
        example_ar="بعد محادثات طويلة تم التوصل أخيراً إلى اتفاق.",
    ),
    _entry(
        ("Bescheid wissen",),
        "يكون على علم ودراية",
        extra_meanings_ar=["يعرف التفاصيل جيداً"],
        synonyms=["informiert sein", "sich auskennen"],
        grammar_note="تعبير اصطلاحي: über etwas (+A) Bescheid wissen",
        example_de="Frag Anna, sie weiß über alle Termine genau Bescheid.",
        example_ar="اسأل آنا، فهي على دراية تامة بكل المواعيد.",
    ),
    _entry(
        ("Bescheid geben", "Bescheid sagen"),
        "يُخبر / يبلّغ بالأمر",
        extra_meanings_ar=["يُعلم شخصاً بالقرار أو المستجدات"],
        synonyms=["informieren", "benachrichtigen"],
        grammar_note="تعبير اصطلاحي: jemandem (+D) Bescheid geben / sagen",
        example_de="Gib mir bitte rechtzeitig Bescheid, wann du ankommst.",
        example_ar="أخبرني من فضلك في الوقت المناسب متى ستصل.",
    ),
    _entry(
        ("Rücksicht nehmen",),
        "يراعي ظروف أو مشاعر الآخرين",
        extra_meanings_ar=["يأخذ في الاعتبار حال غيره"],
        synonyms=["berücksichtigen", "respektieren"],
        grammar_note="Funktionsverbgefüge: auf jemanden/etwas (+A) Rücksicht nehmen",
        example_de="Im Straßenverkehr muss man auf Schwächere Rücksicht nehmen.",
        example_ar="في حركة المرور يجب مراعاة الأضعف.",
    ),
    _entry(
        ("Stellung nehmen",),
        "يبدي رأيه / يتخذ موقفاً",
        extra_meanings_ar=["يعلّق رسمياً على موضوع"],
        synonyms=["sich äußern", "kommentieren"],
        grammar_note="Funktionsverbgefüge: zu etwas (+D) Stellung nehmen",
        example_de="Der Minister wollte zu den Vorwürfen noch nicht Stellung nehmen.",
        example_ar="لم يرغب الوزير بعد في إبداء موقفه من الاتهامات.",
    ),
    _entry(
        ("Einfluss nehmen",),
        "يؤثّر في / يتدخل للتأثير",
        extra_meanings_ar=["يمارس تأثيراً على قرار أو مسار"],
        synonyms=["beeinflussen", "einwirken auf"],
        grammar_note="Funktionsverbgefüge: auf jemanden/etwas (+A) Einfluss nehmen",
        example_de="Eltern nehmen oft Einfluss auf die Berufswahl ihrer Kinder.",
        example_ar="غالباً ما يؤثر الآباء في اختيار أبنائهم للمهنة.",
    ),
    _entry(
        ("Verantwortung übernehmen",),
        "يتحمّل المسؤولية",
        extra_meanings_ar=["يتولّى عاتق الأمر وتبعاته"],
        synonyms=["verantwortlich sein", "einstehen für"],
        grammar_note="Funktionsverbgefüge: die Verantwortung für etwas (+A) übernehmen",
        example_de="Wer einen Fehler macht, sollte auch Verantwortung übernehmen.",
        example_ar="من يرتكب خطأً ينبغي أن يتحمّل المسؤولية أيضاً.",
    ),
    _entry(
        ("Maßnahmen ergreifen",),
        "يتخذ إجراءات / تدابير",
        extra_meanings_ar=["يتحرك بخطوات عملية لمواجهة موقف"],
        synonyms=["handeln", "Schritte einleiten"],
        grammar_note="Funktionsverbgefüge: Maßnahmen gegen/für etwas ergreifen",
        example_de="Die Behörde muss sofort wirksame Maßnahmen ergreifen.",
        example_ar="يجب على الجهة المختصة اتخاذ إجراءات فعالة فوراً.",
    ),
    _entry(
        ("im Handumdrehen",),
        "في لمح البصر / بسرعة فائقة",
        extra_meanings_ar=["بكل سهولة وفي وقت قياسي"],
        synonyms=["blitzschnell", "sofort", "mühelos"],
        grammar_note="تعبير ظرفي اصطلاحي",
        example_de="Mit der neuen App lässt sich der Text im Handumdrehen übersetzen.",
        example_ar="باستخدام التطبيق الجديد يمكن ترجمة النص في لمح البصر.",
        bad_literals=("في إدارة اليد", "في لف اليد"),
    ),
    _entry(
        ("nach wie vor",),
        "لا يزال حتى الآن / كما كان دائماً",
        extra_meanings_ar=["ما زال قائماً دون تغيير"],
        synonyms=["immer noch", "weiterhin", "unverändert"],
        grammar_note="تعبير اصطلاحي شائع (B2/C1)",
        example_de="Das Interesse an diesem Thema ist nach wie vor sehr groß.",
        example_ar="الاهتمام بهذا الموضوع لا يزال كبيراً جداً حتى الآن.",
        bad_literals=("بعد مثل قبل",),
    ),
    _entry(
        ("im Grunde genommen",),
        "في جوهر الأمر / في الأساس",
        extra_meanings_ar=["في حقيقة الأمر"],
        synonyms=["eigentlich", "im Wesentlichen", "genau genommen"],
        grammar_note="تعبير اصطلاحي: im Grunde (genommen)",
        example_de="Im Grunde genommen sind wir uns bei dem Plan einig.",
        example_ar="في جوهر الأمر نحن متفقون على هذه الخطة.",
    ),
    _entry(
        ("im Großen und Ganzen",),
        "بوجه عام / إجمالاً",
        extra_meanings_ar=["على العموم وبشكل عام"],
        synonyms=["insgesamt", "alles in allem", "überwiegend"],
        grammar_note="تعبير اصطلاحي",
        example_de="Im Großen und Ganzen bin ich mit dem Ergebnis zufrieden.",
        example_ar="بوجه عام أنا راضٍ عن النتيجة.",
    ),
    _entry(
        ("von vornherein",),
        "منذ البداية / سلفاً",
        extra_meanings_ar=["من الأساس ودون تأخير"],
        synonyms=["von Anfang an", "prinzipiell"],
        grammar_note="تعبير ظرفي اصطلاحي",
        example_de="Das Projekt war von vornherein zum Scheitern verurteilt.",
        example_ar="كان المشروع محكوماً عليه بالفشل منذ البداية.",
    ),
    _entry(
        ("unter Umständen",),
        "في ظروف معينة / رُبما",
        extra_meanings_ar=["قد يحدث أحياناً حسب الموقف"],
        synonyms=["möglicherweise", "eventuell", "gegebenenfalls"],
        grammar_note="تعبير اصطلاحي",
        example_de="Unter Umständen müssen wir den Termin verschieben.",
        example_ar="في ظروف معينة قد نضطر لتأجيل الموعد.",
    ),
    _entry(
        ("vor sich gehen",),
        "يجري / يحدث / يدور",
        extra_meanings_ar=["يتم على أرض الواقع"],
        synonyms=["stattfinden", "ablaufen", "geschehen"],
        grammar_note="تعبير اصطلاحي: vor sich gehen • Perfekt: ist vor sich gegangen",
        example_de="Der Umbau geht schneller vor sich als erwartet.",
        example_ar="تجري أعمال التجديد أسرع مما كان متوقعاً.",
        bad_literals=("يذهب أمام نفسه", "الذهاب أمام نفسك"),
    ),
    _entry(
        ("sich auf den Weg machen",),
        "ينطلق في طريقه / يبدأ رحلته",
        extra_meanings_ar=["يتوجه نحو مكان ما"],
        synonyms=["losgehen", "aufbrechen", "losfahren"],
        grammar_note="تعبير انعكاسي اصطلاحي: sich (+A) auf den Weg machen",
        example_de="Es ist spät, wir sollten uns langsam auf den Weg machen.",
        example_ar="لقد تأخر الوقت، ينبغي أن ننطلق في طريقنا الآن.",
    ),
    _entry(
        ("ums Leben kommen",),
        "يلقى حتفه / يموت في حادث",
        extra_meanings_ar=["يفقد حياته"],
        synonyms=["sterben", "tödlich verunglücken"],
        grammar_note="تعبير اصطلاحي: ums Leben kommen • Perfekt: ist ums Leben gekommen",
        example_de="Bei dem schweren Unfall kam zum Glück niemand ums Leben.",
        example_ar="في الحادث المروع لم يلقَ أحد حتفه لحسن الحظ.",
    ),
]

_IDIOM_BY_KEY: Dict[str, Dict[str, Any]] = {}
for _spec in _IDIOM_SPECS:
    for _variant in _spec["variants"]:
        _IDIOM_BY_KEY[_idiom_lookup_key(_variant)] = _spec

_CONJ_TO_INF_VOR_SICH_HIN: Dict[str, str] = {
    "arbeite": "arbeiten", "arbeitest": "arbeiten", "arbeitet": "arbeiten", "arbeitete": "arbeiten", "gearbeitet": "arbeiten",
    "brumme": "brummen", "brummst": "brummen", "brummt": "brummen", "brummte": "brummen",
    "murmele": "murmeln", "murmelst": "murmeln", "murmelt": "murmeln", "murmelte": "murmeln",
    "träume": "träumen", "träumst": "träumen", "träumt": "träumen", "träumte": "träumen",
    "rede": "reden", "redest": "reden", "redet": "reden", "redete": "reden",
    "lächele": "lächeln", "lächelst": "lächeln", "lächelt": "lächeln", "lächelte": "lächeln",
    "lebe": "leben", "lebst": "leben", "lebt": "leben", "lebte": "leben",
    "grübele": "grübeln", "grübelst": "grübeln", "grübelt": "grübeln", "grübelte": "grübeln",
    "döse": "dösen", "döst": "dösen", "döste": "dösen",
    "pfeife": "pfeifen", "pfeifst": "pfeifen", "pfeift": "pfeifen", "pfiff": "pfeifen",
    "weine": "weinen", "weinst": "weinen", "weint": "weinen", "weinte": "weinen",
    "gehe": "gehen", "gehst": "gehen", "geht": "gehen", "ging": "gehen",
}

_RE_VOR_SICH_HIN_VERB = re.compile(
    r"^vor\s+sich\s+(?:hin\s+([a-zäöüß]{3,})|hin([a-zäöüß]{3,}))$",
    re.IGNORECASE,
)
_RE_VERB_VOR_SICH_HIN = re.compile(
    r"^([a-zäöüß]{3,})\s+(?:\S+\s+){0,2}?vor\s+sich\s+hin$",
    re.IGNORECASE,
)


def _inflect_to_infinitive_vor_sich_hin(verb_tok: str) -> str:
    low = verb_tok.lower().strip()
    if low in _CONJ_TO_INF_VOR_SICH_HIN:
        return _CONJ_TO_INF_VOR_SICH_HIN[low]
    if low.endswith(("en", "eln", "ern")):
        return low
    return low


def is_vor_sich_hin_expression(text: str) -> bool:
    """True when text is a German 'vor sich hin + Verb' idiom (e.g. 'vor sich hinarbeiten' or 'arbeitet vor sich hin')."""
    low = _clean_phrase(text).lower()
    if "vor sich" not in low:
        return False
    return bool(
        re.search(r"\bvor\s+sich\s+hin", low)
        or _RE_VOR_SICH_HIN_VERB.match(low)
        or _RE_VERB_VOR_SICH_HIN.match(low)
    )


def lookup_german_idiom(text: str) -> Optional[Dict[str, Any]]:
    """
    Matches known German idioms, Funktionsverbgefüge, and `vor sich hin + Verb` expressions in <1ms.
    Returns None if not a known curated/pattern idiom.
    """
    cleaned = _clean_phrase(text)
    if not cleaned:
        return None
    key = _idiom_lookup_key(cleaned)
    spec = _IDIOM_BY_KEY.get(key)
    if spec:
        # Preserve the user's valid orthographic form ('vor sich hinarbeiten' or 'vor sich hin arbeiten')
        low = cleaned.lower()
        display_form = cleaned if any(low == v.lower() for v in spec["variants"]) else spec["canonical"]
        return {
            **spec,
            "matched": True,
            "display_form": display_form,
            "surface_form": "" if display_form.lower() == cleaned.lower() else cleaned,
        }

    # Check conjugated `vor sich hin` patterns like "arbeitet vor sich hin" or "vor sich hin arbeitet"
    m_front = _RE_VOR_SICH_HIN_VERB.match(cleaned)
    if m_front:
        v_raw = (m_front.group(1) or m_front.group(2) or "").strip()
        v_inf = _inflect_to_infinitive_vor_sich_hin(v_raw)
        cand_key = _idiom_lookup_key(f"vor sich hin {v_inf}")
        spec2 = _IDIOM_BY_KEY.get(cand_key)
        if spec2:
            # Keep user's exact spelling if already infinitive; otherwise normalize cleanly
            is_already_inf = (v_raw.lower() == v_inf.lower())
            disp = cleaned if is_already_inf else f"vor sich hin{v_inf}" if (m_front.group(2) is not None) else f"vor sich hin {v_inf}"
            return {
                **spec2,
                "matched": True,
                "display_form": disp,
                "surface_form": "" if disp.lower() == cleaned.lower() else cleaned,
            }
        # Generic unknown 'vor sich hin + verb' -> still protect as idiomatic phrase (no arabic guessing)
        disp = cleaned if v_raw.lower() == v_inf.lower() else f"vor sich hin {v_inf}"
        return {
            "matched": True,
            "canonical": disp,
            "variants": (disp,),
            "display_form": disp,
            "surface_form": "" if disp.lower() == cleaned.lower() else cleaned,
            "arabic": "",
            "extra_meanings_ar": [],
            "synonyms": [],
            "grammar_note": "تعبير اصطلاحي: vor sich hin + الفعل (يعمل/يفعل الشيء وحده في صمت مع نفسه)",
            "example_de": "",
            "example_ar": "",
            "bad_literals": ("تجاه نفسك", "أمام نفسك", "يعمل مقدم", "مقدمًا", "مقدماً"),
            "pos": "phrase",
        }

    m_back = _RE_VERB_VOR_SICH_HIN.match(cleaned)
    if m_back:
        v_raw = m_back.group(1).strip()
        v_inf = _inflect_to_infinitive_vor_sich_hin(v_raw)
        cand_key = _idiom_lookup_key(f"vor sich hin {v_inf}")
        spec3 = _IDIOM_BY_KEY.get(cand_key)
        disp = (spec3["canonical"] if spec3 else f"vor sich hin {v_inf}")
        if spec3:
            return {
                **spec3,
                "matched": True,
                "display_form": disp,
                "surface_form": cleaned,
            }
        return {
            "matched": True,
            "canonical": disp,
            "variants": (disp,),
            "display_form": disp,
            "surface_form": cleaned,
            "arabic": "",
            "extra_meanings_ar": [],
            "synonyms": [],
            "grammar_note": "تعبير اصطلاحي: vor sich hin + الفعل (يعمل/يفعل الشيء وحده في صمت مع نفسه)",
            "example_de": "",
            "example_ar": "",
            "bad_literals": ("تجاه نفسك", "أمام نفسك", "يعمل مقدم", "مقدمًا", "مقدماً"),
            "pos": "phrase",
        }
    return None


def is_idiomatic_german_expression(text: str) -> bool:
    """True if `text` is a recognized German idiom, Funktionsverbgefüge, or vor-sich-hin phrase."""
    return bool(lookup_german_idiom(text) or is_vor_sich_hin_expression(text))


def is_poisoned_literal_translation(
    german_text: str,
    arabic_text: str,
    lemma_hint: str = "",
) -> bool:
    """
    Detects known word-by-word literal mistranslations or mangled lemmas
    (e.g. 'vor sich hinarbeiten' -> 'العمل تجاه نفسك' / 'يعمل مقدمًا' / 'vor|hinarbeiten',
    or 'verdanken' -> 'يعتمد على').
    """
    g_clean = _clean_phrase(german_text)
    g_low = g_clean.lower()
    a_clean = " ".join(str(arabic_text or "").split()).strip()
    l_clean = " ".join(str(lemma_hint or "").split()).strip().lower()

    if is_vor_sich_hin_expression(g_clean):
        if l_clean.startswith("vor|"):
            return True
        if any(bad in a_clean for bad in ("تجاه نفسك", "أمام نفسك", "يعمل مقدم", "مقدمًا", "مقدماً", "نحو نفسه")):
            return True

    if g_low == "verdanken" and any(bad in a_clean for bad in ("يعتمد على", "يُعْتَمَدُ على", "اعتمد على")):
        return True

    hit = lookup_german_idiom(g_clean)
    if hit and a_clean:
        for bad in hit.get("bad_literals") or ():
            if bad in a_clean:
                return True
    return False
