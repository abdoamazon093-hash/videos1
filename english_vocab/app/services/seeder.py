import json
import logging
from app.db import get_db
from app.services.extractor import clean_for_tts, clean_for_youglish

logger = logging.getLogger("english_seeder")

STARTER_ENGLISH_WORDS = [
    {
        "word": "postpone",
        "arabic": "يؤجّل / يُرجئ",
        "synonym": "delay, put off, defer",
        "is_verb": True,
        "praeteritum": "postponed",
        "perfekt": "postponed",
        "pos": "verb",
        "usage_meta": {
            "usage_schema_version": 6,
            "frequency": "medium",
            "context": "work",
            "spoken_note": "تأجيل موعد أو اجتماع أو قرار.",
            "quick_example": "We had to postpone the meeting until Monday.",
            "quick_example_ar": "اضطررنا لتأجيل الاجتماع حتى يوم الاثنين.",
            "headword_pos": "verb",
            "street_mode": "street_preferred",
            "street_alternative": "put off",
            "street_alt_pos": "phrasal",
            "street_alt_meaning_ar": "يؤجّل",
            "street_alt_grammar": "فعل مركب منفصل — يقبل المفعول بالمنتصف",
            "street_alt_preposition": None,
            "street_usage_pct": 80,
            "work_vs_street": {
                "work_label": "💼 العمل:",
                "work_use_ar": "في الإيميلات والاجتماعات الرسمية والجدولة.",
                "street_label": "🗣️ الشارع:",
                "street_use_ar": "الأكثر شيوعاً في المحادثة لتأجيل أي خطة."
            },
            "meaning_scope_warning_ar": "put off تعني أيضاً ينفر من شيء حسب السياق.",
            "pos_shift_note_ar": "فعل ← فعل مركب",
            "street_example": "Let's put it off until next week.",
            "street_example_ar": "خلّينا نأجلها للأسبوع الجاي."
        }
    },
    {
        "word": "put off",
        "arabic": "يؤجّل / يماطل / يُنفر",
        "synonym": "postpone, delay",
        "is_verb": True,
        "praeteritum": "put off",
        "perfekt": "put off",
        "pos": "phrasal",
        "usage_meta": {
            "usage_schema_version": 6,
            "frequency": "daily",
            "context": "street",
            "spoken_note": "فعل مركب يومي لتأجيل المهام أو إزعاج شخص.",
            "quick_example": "Don't put off your homework until tonight.",
            "quick_example_ar": "لا تؤجّل واجبك حتى الليل.",
            "headword_pos": "phrasal",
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
            "street_example_ar": None
        }
    },
    {
        "word": "look forward to",
        "arabic": "يتطلّع بشوق إلى / ينتظر بفارغ الصبر",
        "synonym": "anticipate, await eagerly",
        "is_verb": True,
        "praeteritum": "looked forward to",
        "perfekt": "looked forward to",
        "pos": "phrasal",
        "usage_meta": {
            "usage_schema_version": 6,
            "frequency": "daily",
            "context": "work",
            "spoken_note": "شوق وانتظار إيجابي لحدث قادم.",
            "quick_example": "I look forward to hearing from you soon.",
            "quick_example_ar": "أتطلع إلى سماع أخبارك قريباً.",
            "headword_pos": "phrasal",
            "street_mode": "both_fine",
            "street_alternative": "can't wait to",
            "street_alt_pos": "phrase",
            "street_alt_meaning_ar": "مش قادر أستنى",
            "street_alt_grammar": "يأتي بعدها فعل بالمصدر (to + V1)",
            "street_alt_preposition": None,
            "street_usage_pct": 65,
            "work_vs_street": {
                "work_label": "💼 العمل:",
                "work_use_ar": "خاتمة مثالية للإيميلات المهنية والرسائل.",
                "street_label": "🗣️ الشارع:",
                "street_use_ar": "للتعبير عن الحماس مع الأصدقاء."
            },
            "meaning_scope_warning_ar": "تذكّر أن to هنا حرف جر يتبعها V-ing.",
            "pos_shift_note_ar": "فعل مركب ← تعبير",
            "street_example": "I can't wait to see you on Friday!",
            "street_example_ar": "مش قادر أستنى أشوفك يوم الجمعة!"
        },
        "preposition_meta": {
            "schema_version": 3,
            "pos": "phrasal",
            "is_reflexive": False,
            "usage_mode": "required_prep",
            "direct_pattern": None,
            "direct_note_ar": None,
            "direct_example": None,
            "direct_example_ar": None,
            "has_preposition": True,
            "items": [
                {
                    "preposition": "to",
                    "case": "+ V-ing / Noun",
                    "case_short": "+ing/N",
                    "strength": "required",
                    "formula": "look forward to + V-ing / Noun",
                    "when_ar": "دائماً يأخذ حرف الجر to متبوعاً باسم أو فعل ينتهي بـ ing (وليس المصدر).",
                    "mini_example": "We are looking forward to meeting the new team.",
                    "mini_example_ar": "نتطلع إلى لقاء الفريق الجديد.",
                    "pattern_key": "to_+ing/N"
                }
            ],
            "pattern_tip_ar": "قاعدة ذهبية: بعد look forward to يأتي فعل + ing (مثل meeting) وليس meet."
        }
    },
    {
        "word": "rely on",
        "arabic": "يعتمد على / يثق بـ",
        "synonym": "depend on, count on",
        "is_verb": True,
        "praeteritum": "relied on",
        "perfekt": "relied on",
        "pos": "phrasal",
        "usage_meta": {
            "usage_schema_version": 6,
            "frequency": "daily",
            "context": "work",
            "spoken_note": "الاعتماد على شخص أو نظام أو بيانات.",
            "quick_example": "You can always rely on Sarah for honest advice.",
            "quick_example_ar": "يمكنك دائماً الاعتماد على سارة للنصيحة الصادقة.",
            "headword_pos": "phrasal",
            "street_mode": "both_fine",
            "street_alternative": "count on",
            "street_alt_pos": "phrasal",
            "street_alt_meaning_ar": "يعوّل على / يعتمد على",
            "street_alt_grammar": "فعل + حرف الجر on + المفعول",
            "street_alt_preposition": "on",
            "street_usage_pct": 60,
            "work_vs_street": {
                "work_label": "💼 العمل:",
                "work_use_ar": "للمصادر والبيانات الموثوقة والالتزام المهني.",
                "street_label": "🗣️ الشارع:",
                "street_use_ar": "عند طلب المساعدة أو الوثوق بصديق."
            },
            "meaning_scope_warning_ar": None,
            "pos_shift_note_ar": None,
            "street_example": "Don't worry, you can count on me.",
            "street_example_ar": "ما تقلقش، تقدر تعتمد عليا."
        },
        "preposition_meta": {
            "schema_version": 3,
            "pos": "verb",
            "is_reflexive": False,
            "usage_mode": "required_prep",
            "direct_pattern": None,
            "direct_note_ar": None,
            "direct_example": None,
            "direct_example_ar": None,
            "has_preposition": True,
            "items": [
                {
                    "preposition": "on",
                    "case": "+ Noun / V-ing",
                    "case_short": "+N/ing",
                    "strength": "required",
                    "formula": "rely on / upon + sb/sth",
                    "when_ar": "يلازمه دائماً حرف الجر on (أو upon في الرسمي).",
                    "mini_example": "Small businesses rely on loyal customers.",
                    "mini_example_ar": "تعتمد الشركات الصغيرة على العملاء المخلصين.",
                    "pattern_key": "on_+N/ing"
                }
            ],
            "pattern_tip_ar": "rely لا يأتي بدون حرف جر؛ نستخدم دائماً rely on."
        }
    },
    {
        "word": "undertake",
        "arabic": "يتولى / يتعهّد بمهمة أو مشروع",
        "synonym": "take on, carry out",
        "is_verb": True,
        "praeteritum": "undertook",
        "perfekt": "undertaken",
        "pos": "verb",
        "usage_meta": {
            "usage_schema_version": 6,
            "frequency": "medium",
            "context": "work",
            "spoken_note": "تولي مسؤولية أو مشروع كبير رسمياً.",
            "quick_example": "Our team will undertake a major market study.",
            "quick_example_ar": "سيتولى فريقنا دراسة سوق كبيرة.",
            "headword_pos": "verb",
            "street_mode": "street_preferred",
            "street_alternative": "take on",
            "street_alt_pos": "phrasal",
            "street_alt_meaning_ar": "يتولى / يأخذ على عاتقه",
            "street_alt_grammar": "فعل مركب + اسم المهمة",
            "street_alt_preposition": None,
            "street_usage_pct": 85,
            "work_vs_street": {
                "work_label": "💼 العمل:",
                "work_use_ar": "في العقود والتقارير والالتزامات القانونية.",
                "street_label": "🗣️ الشارع:",
                "street_use_ar": "في الحديث اليومي لقبول عمل إضافي."
            },
            "meaning_scope_warning_ar": None,
            "pos_shift_note_ar": "فعل ← فعل مركب",
            "street_example": "I can't take on another project right now.",
            "street_example_ar": "مش هقدر آخد مشروع تاني دلوقتي."
        }
    },
    {
        "word": "overcome",
        "arabic": "يتغلّب على / يتجاوز صعوبة",
        "synonym": "get over, conquer, defeat",
        "is_verb": True,
        "praeteritum": "overcame",
        "perfekt": "overcome",
        "pos": "verb",
        "usage_meta": {
            "usage_schema_version": 6,
            "frequency": "daily",
            "context": "work",
            "spoken_note": "النجاح في تخطي عقبة أو خوف.",
            "quick_example": "She worked hard to overcome her fear of flying.",
            "quick_example_ar": "عملت بجد للتغلب على خوفها من الطيران.",
            "headword_pos": "verb",
            "street_mode": "both_fine",
            "street_alternative": "get over",
            "street_alt_pos": "phrasal",
            "street_alt_meaning_ar": "يتخطى / يتعافى من",
            "street_alt_grammar": "فعل مركب غير منفصل + الاسم",
            "street_alt_preposition": None,
            "street_usage_pct": 65,
            "work_vs_street": {
                "work_label": "💼 العمل:",
                "work_use_ar": "لتحديات العمل والمشاكل التقنية والمالية.",
                "street_label": "🗣️ الشارع:",
                "street_use_ar": "للمشاعر والصدمات أو نزلة برد."
            },
            "meaning_scope_warning_ar": "overcome أكثر إيجابية؛ get over تركز على التعافي العاطفي.",
            "pos_shift_note_ar": "فعل ← فعل مركب",
            "street_example": "It took him months to get over the breakup.",
            "street_example_ar": "أخد شهور عشان يتخطى الانفصال."
        }
    },
    {
        "word": "figure out",
        "arabic": "يكتشف حلاً / يفهم شيئاً بعد تفكير",
        "synonym": "solve, understand, work out",
        "is_verb": True,
        "praeteritum": "figured out",
        "perfekt": "figured out",
        "pos": "phrasal",
        "usage_meta": {
            "usage_schema_version": 6,
            "frequency": "daily",
            "context": "street",
            "spoken_note": "الوصول لحل لغز أو مشكلة عملياً.",
            "quick_example": "We need to figure out how to reduce costs.",
            "quick_example_ar": "نحتاج أن نجد حلاً لكيفية تقليل التكاليف.",
            "headword_pos": "phrasal",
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
            "street_example_ar": None
        }
    },
    {
        "word": "commence",
        "arabic": "يبدأ / يشرع في (رسمي)",
        "synonym": "start, begin",
        "is_verb": True,
        "praeteritum": "commenced",
        "perfekt": "commenced",
        "pos": "verb",
        "usage_meta": {
            "usage_schema_version": 6,
            "frequency": "rare",
            "context": "work",
            "spoken_note": "صيغة رسمية لبدء حدث أو عمل.",
            "quick_example": "Construction will commence early next month.",
            "quick_example_ar": "ستبدأ أعمال البناء في مطلع الشهر القادم.",
            "headword_pos": "verb",
            "street_mode": "street_preferred",
            "street_alternative": "start",
            "street_alt_pos": "verb",
            "street_alt_meaning_ar": "يبدأ",
            "street_alt_grammar": "مباشر + اسم أو فعل + ing",
            "street_alt_preposition": None,
            "street_usage_pct": 95,
            "work_vs_street": {
                "work_label": "💼 العمل:",
                "work_use_ar": "في العقود والقوانين والخطابات الاحتفالية.",
                "street_label": "🗣️ الشارع:",
                "street_use_ar": "الكل يقول start أو kick off يومياً."
            },
            "meaning_scope_warning_ar": None,
            "pos_shift_note_ar": None,
            "street_example": "Let's start the workshop at nine sharp.",
            "street_example_ar": "خلّينا نبدأ الورشة الساعة تسعة بالضبط."
        }
    },
    {
        "word": "inquire",
        "arabic": "يستفسر / يسأل رسمياً",
        "synonym": "ask, find out",
        "is_verb": True,
        "praeteritum": "inquired",
        "perfekt": "inquired",
        "pos": "verb",
        "usage_meta": {
            "usage_schema_version": 6,
            "frequency": "medium",
            "context": "work",
            "spoken_note": "طلب معلومات بأسلوب مهني ومهذب.",
            "quick_example": "I am writing to inquire about the open position.",
            "quick_example_ar": "أكتب للاستفسار عن الوظيفة الشاغرة.",
            "headword_pos": "verb",
            "street_mode": "street_preferred",
            "street_alternative": "ask",
            "street_alt_pos": "verb",
            "street_alt_meaning_ar": "يسأل",
            "street_alt_grammar": "مباشر + شخص (ask about)",
            "street_alt_preposition": "about",
            "street_usage_pct": 90,
            "work_vs_street": {
                "work_label": "💼 العمل:",
                "work_use_ar": "في الإيميلات وخدمة العملاء والاستعلامات.",
                "street_label": "🗣️ الشارع:",
                "street_use_ar": "في الحديث العادي نستخدم ask دائماً."
            },
            "meaning_scope_warning_ar": None,
            "pos_shift_note_ar": None,
            "street_example": "Go ahead and ask about the price.",
            "street_example_ar": "اتفضل واسأل عن السعر."
        },
        "preposition_meta": {
            "schema_version": 3,
            "pos": "verb",
            "is_reflexive": False,
            "usage_mode": "direct_plus_common_prep",
            "direct_pattern": "inquire + clause (if/whether)",
            "direct_note_ar": "يمكن استخدامها مباشرة مع جملة استفهامية.",
            "direct_example": "He inquired whether the flight was on time.",
            "direct_example_ar": "استفسر عما إذا كانت الرحلة في موعدها.",
            "has_preposition": True,
            "items": [
                {
                    "preposition": "about",
                    "case": "+ Noun",
                    "case_short": "+N",
                    "strength": "common",
                    "formula": "inquire about + topic",
                    "when_ar": "للاستفسار عن موضوع أو خدمة محددة.",
                    "mini_example": "Several clients inquired about the new plan.",
                    "mini_example_ar": "استفسر عدة عملاء عن الخطة الجديدة.",
                    "pattern_key": "about_+N"
                }
            ],
            "pattern_tip_ar": "للحديث الشفهي اليومي الأفضل ask about بدل inquire about."
        }
    },
    {
        "word": "withdraw",
        "arabic": "يسحب (مالاً / عرضاً) / ينسحب",
        "synonym": "pull out, take out",
        "is_verb": True,
        "praeteritum": "withdrew",
        "perfekt": "withdrawn",
        "pos": "verb",
        "usage_meta": {
            "usage_schema_version": 6,
            "frequency": "medium",
            "context": "work",
            "spoken_note": "سحب أموال أو انسحاب رسمي.",
            "quick_example": "She decided to withdraw from the competition.",
            "quick_example_ar": "قررت الانسحاب من المسابقة.",
            "headword_pos": "verb",
            "street_mode": "both_fine",
            "street_alternative": "take out / pull out",
            "street_alt_pos": "phrasal",
            "street_alt_meaning_ar": "يسحب كاش / ينسحب",
            "street_alt_grammar": "take out للمال، pull out للانسحاب",
            "street_alt_preposition": None,
            "street_usage_pct": 65,
            "work_vs_street": {
                "work_label": "💼 العمل:",
                "work_use_ar": "في المعاملات البنكية والمستندات القانونية.",
                "street_label": "🗣️ الشارع:",
                "street_use_ar": "مع الصراف الآلي يقولون take out cash."
            },
            "meaning_scope_warning_ar": "take out للسحب المالي أو طلب الطعام، pull out للانسحاب.",
            "pos_shift_note_ar": "فعل ← فعل مركب",
            "street_example": "I need to take out some cash before we leave.",
            "street_example_ar": "محتاج أسحب شوية كاش قبل ما نمشي."
        }
    },
    {
        "word": "feasible",
        "arabic": "عملي / قابل للتنفيذ / ممكن",
        "synonym": "doable, practical, realistic",
        "is_verb": False,
        "praeteritum": "",
        "perfekt": "",
        "pos": "adjective",
        "usage_meta": {
            "usage_schema_version": 6,
            "frequency": "medium",
            "context": "work",
            "spoken_note": "وصف خطة يمكن تطبيقها واقعياً.",
            "quick_example": "Your timeline looks realistic and financially feasible.",
            "quick_example_ar": "جدولك الزمني يبدو واقعياً وممكناً مالياً.",
            "headword_pos": "adjective",
            "street_mode": "street_preferred",
            "street_alternative": "doable",
            "street_alt_pos": "adjective",
            "street_alt_meaning_ar": "ممكن يتعمل / عملي",
            "street_alt_grammar": "صفة قبل الاسم أو بعد be",
            "street_alt_preposition": None,
            "street_usage_pct": 85,
            "work_vs_street": {
                "work_label": "💼 العمل:",
                "work_use_ar": "في دراسات الجدوى وتخطيط المشاريع.",
                "street_label": "🗣️ الشارع:",
                "street_use_ar": "في المحادثة اليومية لوصف أي مهمة ممكنة."
            },
            "meaning_scope_warning_ar": None,
            "pos_shift_note_ar": None,
            "street_example": "Finishing this by Friday is totally doable.",
            "street_example_ar": "إنهاء ده قبل الجمعة ممكن جداً."
        }
    },
    {
        "word": "meticulous",
        "arabic": "دقيق جداً / حريص على التفاصيل",
        "synonym": "thorough, picky, detailed",
        "is_verb": False,
        "praeteritum": "",
        "perfekt": "",
        "pos": "adjective",
        "usage_meta": {
            "usage_schema_version": 6,
            "frequency": "medium",
            "context": "work",
            "spoken_note": "اهتمام فائق بأدق التفاصيل دون إهمال.",
            "quick_example": "She keeps meticulous notes on every client meeting.",
            "quick_example_ar": "تحتفظ بملاحظات دقيقة جداً عن كل اجتماع عميل.",
            "headword_pos": "adjective",
            "street_mode": "both_fine",
            "street_alternative": "super careful",
            "street_alt_pos": "phrase",
            "street_alt_meaning_ar": "حريص بزيادة / مدقّق",
            "street_alt_grammar": "صفة مركبة تستخدم مع about",
            "street_alt_preposition": "about",
            "street_usage_pct": 70,
            "work_vs_street": {
                "work_label": "💼 العمل:",
                "work_use_ar": "صفة مدح قوية في السير الذاتية والتقييمات.",
                "street_label": "🗣️ الشارع:",
                "street_use_ar": "أبسط بالمحادثة؛ ولاحظ picky تعني منتقد زيادة."
            },
            "meaning_scope_warning_ar": "meticulous صفة إيجابية؛ أما picky فقد تكون سلبية.",
            "pos_shift_note_ar": "صفة ← تعبير",
            "street_example": "He's super careful about double-checking numbers.",
            "street_example_ar": "هو حريص جداً على مراجعة الأرقام مرتين."
        }
    },
    {
        "word": "ubiquitous",
        "arabic": "منتشر في كل مكان / سائد",
        "synonym": "everywhere, widespread",
        "is_verb": False,
        "praeteritum": "",
        "perfekt": "",
        "pos": "adjective",
        "usage_meta": {
            "usage_schema_version": 6,
            "frequency": "rare",
            "context": "news_politics",
            "spoken_note": "كلمة متقدمة لشيء موجود بكل مكان.",
            "quick_example": "Smartphones have become ubiquitous in modern life.",
            "quick_example_ar": "أصبحت الهواتف الذكية منتشرة في كل مكان.",
            "headword_pos": "adjective",
            "street_mode": "street_preferred",
            "street_alternative": "everywhere",
            "street_alt_pos": "adverb",
            "street_alt_meaning_ar": "في كل حتة / بكل مكان",
            "street_alt_grammar": "تأتي بعد الفعل أو be",
            "street_alt_preposition": None,
            "street_usage_pct": 95,
            "work_vs_street": {
                "work_label": "💼 العمل:",
                "work_use_ar": "في المقالات الصحفية والأبحاث والاختبارات المتقدمة.",
                "street_label": "🗣️ الشارع:",
                "street_use_ar": "الكل يستخدم everywhere في الكلام العادي."
            },
            "meaning_scope_warning_ar": None,
            "pos_shift_note_ar": "صفة ← ظرف",
            "street_example": "Coffee shops are everywhere in this neighborhood.",
            "street_example_ar": "المقاهي موجودة في كل مكان بالحي ده."
        }
    },
    {
        "word": "eligible for",
        "arabic": "مؤهّل لـ / مستحق لـ",
        "synonym": "qualified for, entitled to",
        "is_verb": False,
        "praeteritum": "",
        "perfekt": "",
        "pos": "adjective",
        "usage_meta": {
            "usage_schema_version": 6,
            "frequency": "medium",
            "context": "work",
            "spoken_note": "استيفاء شروط منحة أو وظيفة أو خصم.",
            "quick_example": "Full-time staff are eligible for health insurance.",
            "quick_example_ar": "الموظفون بدوام كامل مؤهلون للتأمين الصحي.",
            "headword_pos": "adjective",
            "street_mode": "both_fine",
            "street_alternative": "qualify for",
            "street_alt_pos": "verb",
            "street_alt_meaning_ar": "يستحق / ينطبق عليه الشرط",
            "street_alt_grammar": "فعل + حرف الجر for + اسم",
            "street_alt_preposition": "for",
            "street_usage_pct": 60,
            "work_vs_street": {
                "work_label": "💼 العمل:",
                "work_use_ar": "في اللوائح القانونية والمنح وعروض العمل.",
                "street_label": "🗣️ الشارع:",
                "street_use_ar": "شائعة كذلك لكن qualify for أخف بالكلام."
            },
            "meaning_scope_warning_ar": None,
            "pos_shift_note_ar": "صفة ← فعل",
            "street_example": "Do I qualify for the student discount?",
            "street_example_ar": "هل ينطبق عليّا خصم الطلاب؟"
        },
        "preposition_meta": {
            "schema_version": 3,
            "pos": "adjective",
            "is_reflexive": False,
            "usage_mode": "required_prep",
            "direct_pattern": None,
            "direct_note_ar": None,
            "direct_example": None,
            "direct_example_ar": None,
            "has_preposition": True,
            "items": [
                {
                    "preposition": "for",
                    "case": "+ Noun (program / benefit)",
                    "case_short": "+N",
                    "strength": "required",
                    "formula": "eligible for + noun",
                    "when_ar": "نستخدم for قبل الاسم (مثل الدعم أو الخصم)، أو to + مصدر.",
                    "mini_example": "Students are eligible for a 20% discount.",
                    "mini_example_ar": "الطلاب مؤهلون للحصول على خصم ٢٠٪.",
                    "pattern_key": "for_+N"
                }
            ],
            "pattern_tip_ar": "مع الاسم استخدم eligible for، ومع الفعل استخدم eligible to + V1."
        }
    },
    {
        "word": "repercussion",
        "arabic": "تداعٍ / أثر جانبي غير مقصود",
        "synonym": "consequence, fallout, blowback",
        "is_verb": False,
        "praeteritum": "",
        "perfekt": "",
        "pos": "noun",
        "usage_meta": {
            "usage_schema_version": 6,
            "frequency": "rare",
            "context": "news_politics",
            "spoken_note": "نتائج سلبية لاحقة لقرار أو حدث.",
            "quick_example": "The policy change had serious financial repercussions.",
            "quick_example_ar": "كان لتغيير السياسة تداعيات مالية خطيرة.",
            "headword_pos": "noun",
            "street_mode": "street_preferred",
            "street_alternative": "consequences / fallout",
            "street_alt_pos": "noun",
            "street_alt_meaning_ar": "عواقب / توابع",
            "street_alt_grammar": "اسم جمع غالباً (مع face)",
            "street_alt_preposition": None,
            "street_usage_pct": 85,
            "work_vs_street": {
                "work_label": "💼 العمل:",
                "work_use_ar": "في الأخبار والاقتصاد والتحليلات الاستراتيجية.",
                "street_label": "🗣️ الشارع:",
                "street_use_ar": "نستخدم consequences أو payback غالباً."
            },
            "meaning_scope_warning_ar": None,
            "pos_shift_note_ar": None,
            "street_example": "You have to deal with the consequences.",
            "street_example_ar": "لازم تتحمل العواقب."
        }
    },
    {
        "word": "subsequently",
        "arabic": "لاحقاً / بعد ذلك مباشرة",
        "synonym": "afterward, later, then",
        "is_verb": False,
        "praeteritum": "",
        "perfekt": "",
        "pos": "adverb",
        "usage_meta": {
            "usage_schema_version": 6,
            "frequency": "medium",
            "context": "work",
            "spoken_note": "ظرف رسمي لترتيب الأحداث زمنياً.",
            "quick_example": "The company expanded and subsequently hired fifty people.",
            "quick_example_ar": "توسعت الشركة ووظفت لاحقاً خمسين شخصاً.",
            "headword_pos": "adverb",
            "street_mode": "street_preferred",
            "street_alternative": "later / after that",
            "street_alt_pos": "adverb",
            "street_alt_meaning_ar": "بعدها / بعدين",
            "street_alt_grammar": "ظرف زمني مرن بأول أو آخر الجملة",
            "street_alt_preposition": None,
            "street_usage_pct": 92,
            "work_vs_street": {
                "work_label": "💼 العمل:",
                "work_use_ar": "في التقارير والأبحاث والوثائق القانونية.",
                "street_label": "🗣️ الشارع:",
                "street_use_ar": "يقولون after that أو later ببساطة."
            },
            "meaning_scope_warning_ar": None,
            "pos_shift_note_ar": None,
            "street_example": "We grabbed lunch, and after that we went home.",
            "street_example_ar": "اتغدينا وبعدها روحنا البيت."
        }
    },
    {
        "word": "seldom",
        "arabic": "نادراً / قلّما",
        "synonym": "rarely, hardly ever",
        "is_verb": False,
        "praeteritum": "",
        "perfekt": "",
        "pos": "adverb",
        "usage_meta": {
            "usage_schema_version": 6,
            "frequency": "medium",
            "context": "literary",
            "spoken_note": "قلة حدوث الفعل بشكل ملحوظ.",
            "quick_example": "He seldom complains, even under heavy pressure.",
            "quick_example_ar": "نادراً ما يشتكي، حتى تحت ضغط شديد.",
            "headword_pos": "adverb",
            "street_mode": "street_preferred",
            "street_alternative": "hardly ever / rarely",
            "street_alt_pos": "adverb",
            "street_alt_meaning_ar": "نادراً جداً / تقريباً لأ",
            "street_alt_grammar": "يأتي قبل الفعل الأساسي وبعد be",
            "street_alt_preposition": None,
            "street_usage_pct": 88,
            "work_vs_street": {
                "work_label": "💼 العمل:",
                "work_use_ar": "في الكتابة الأكاديمية والرسمية.",
                "street_label": "🗣️ الشارع:",
                "street_use_ar": "في أمريكا وبريطانيا يقولون hardly ever أكثر."
            },
            "meaning_scope_warning_ar": None,
            "pos_shift_note_ar": None,
            "street_example": "I hardly ever watch TV these days.",
            "street_example_ar": "نادراً جداً ما أتفرج على التلفزيون الأيام دي."
        }
    },
    {
        "word": "cut corners",
        "arabic": "يختصر الطريق بإهمال الجودة / يستسهل على حساب الإتقان",
        "synonym": "take shortcuts, skimp on",
        "is_verb": False,
        "praeteritum": "",
        "perfekt": "",
        "pos": "idiom",
        "usage_meta": {
            "usage_schema_version": 6,
            "frequency": "daily",
            "context": "work",
            "spoken_note": "تعبير مجازي عن توفير الجهد على حساب الجودة.",
            "quick_example": "Never cut corners when safety is involved.",
            "quick_example_ar": "لا تساوم على الجودة أبداً عندما يتعلق الأمر بالسلامة.",
            "headword_pos": "idiom",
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
            "street_example_ar": None
        }
    },
    {
        "word": "on the same page",
        "arabic": "متفقون في الفهم / على نفس الموجة",
        "synonym": "aligned, in agreement",
        "is_verb": False,
        "praeteritum": "",
        "perfekt": "",
        "pos": "idiom",
        "usage_meta": {
            "usage_schema_version": 6,
            "frequency": "daily",
            "context": "work",
            "spoken_note": "تعبير عملي شائع للتأكد من الفهم المشترك.",
            "quick_example": "Let's review the plan so everyone is on the same page.",
            "quick_example_ar": "لنراجع الخطة حتى يكون الجميع متفقين على الفهم.",
            "headword_pos": "idiom",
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
            "street_example_ar": None
        }
    },
    {
        "word": "hit the nail on the head",
        "arabic": "أصاب كبد الحقيقة / جابها بالضبط",
        "synonym": "spot on, exactly right",
        "is_verb": False,
        "praeteritum": "",
        "perfekt": "",
        "pos": "idiom",
        "usage_meta": {
            "usage_schema_version": 6,
            "frequency": "daily",
            "context": "street",
            "spoken_note": "تعبير مجازي لوصف إصابة الحقيقة بدقة.",
            "quick_example": "With that remark, you really hit the nail on the head.",
            "quick_example_ar": "بهذه الملاحظة أصبت كبد الحقيقة تماماً.",
            "headword_pos": "idiom",
            "street_mode": "both_fine",
            "street_alternative": "spot on",
            "street_alt_pos": "adjective",
            "street_alt_meaning_ar": "مظبوط بالملي / تمام التمام",
            "street_alt_grammar": "تعبير وصفي مختصر بعد be",
            "street_alt_preposition": None,
            "street_usage_pct": 65,
            "work_vs_street": {
                "work_label": "💼 العمل:",
                "work_use_ar": "ممتاز في النقاشات والمديح الذكي بالاجتماعات.",
                "street_label": "🗣️ الشارع:",
                "street_use_ar": "يقولون كذلك spot on في بريطانيا وأمريكا."
            },
            "meaning_scope_warning_ar": None,
            "pos_shift_note_ar": "تعبير اصطلاحي ← صفة",
            "street_example": "Your diagnosis of the bug was spot on.",
            "street_example_ar": "تشخيصك للمشكلة كان مظبوط بالملي."
        }
    },
]


def seed_english_starter() -> int:
    """Seeds the English Core B1-C1 Starter Pack if database is empty. Runs cleanly once."""
    with get_db() as conn:
        count = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        if count > 0:
            return 0

        cursor = conn.execute(
            "INSERT INTO documents (title, filename, file_type, total_words) VALUES (?, ?, ?, ?)",
            ("English Core B1–C1 Starter Pack", "__english_starter__", "starter", len(STARTER_ENGLISH_WORDS)),
        )
        doc_id = cursor.lastrowid

        for item in STARTER_ENGLISH_WORDS:
            w = item["word"]
            spoken_w = clean_for_tts(w)
            yg_q = clean_for_youglish(spoken_w)
            syn = item.get("synonym", "")
            syn_list = [s.strip() for s in syn.split(",") if s.strip()]
            usage_json = json.dumps(item["usage_meta"], ensure_ascii=False)
            prep_json = json.dumps(item["preposition_meta"], ensure_ascii=False) if item.get("preposition_meta") else ""

            cur_w = conn.execute(
                """
                INSERT INTO vocabulary_words (
                    document_id, page_number, word, spoken_word, youglish_query,
                    arabic, synonym, synonym_list_json, is_verb, perfekt,
                    praeteritum, grammatical_case, usage_meta_json, preposition_meta_json
                ) VALUES (?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_id, w, spoken_w, yg_q,
                    item["arabic"], syn, json.dumps(syn_list, ensure_ascii=False),
                    1 if item.get("is_verb") else 0,
                    item.get("perfekt", ""),
                    item.get("praeteritum", ""),
                    item.get("pos", "noun"),
                    usage_json,
                    prep_json,
                ),
            )
            wid = cur_w.lastrowid
            qe = item["usage_meta"].get("quick_example")
            qar = item["usage_meta"].get("quick_example_ar")
            if qe:
                conn.execute(
                    "INSERT INTO word_examples (word_id, tag, de_sentence, ar_sentence, order_index) VALUES (?, ?, ?, ?, 0)",
                    (wid, "Core Usage", qe, qar or ""),
                )

        logger.info(f"Seeded {len(STARTER_ENGLISH_WORDS)} English starter words cleanly.")
        return len(STARTER_ENGLISH_WORDS)


def seed_werkstatt_b2() -> int:
    return seed_english_starter()
