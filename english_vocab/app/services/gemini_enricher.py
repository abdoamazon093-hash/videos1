import json
import logging
import re
from typing import List, Dict, Any
import httpx
from app.config import GEMINI_API_KEY
from app.services.extractor import clean_for_tts, clean_for_youglish

logger = logging.getLogger(__name__)

GEMINI_MODELS = [
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash-lite",
    "gemini-flash-latest",
]

# Offline English dictionary & irregular verb forms (praet = V2 Past Simple, perf = V3 Past Participle)
OFFLINE_ENGLISH_ARABIC_DICT: Dict[str, Dict[str, str]] = {
    "arise": {"ar": "ينشأ / يظهر / يبرز", "praet": "arose", "perf": "arisen"},
    "awake": {"ar": "يستيقظ / يوقظ", "praet": "awoke", "perf": "awoken"},
    "bear": {"ar": "يتحمّل / يلد / يحمل", "praet": "bore", "perf": "borne"},
    "beat": {"ar": "يهزم / يضرب / يتغلب على", "praet": "beat", "perf": "beaten"},
    "become": {"ar": "يصبح / يصير", "praet": "became", "perf": "become"},
    "begin": {"ar": "يبدأ / يشرع في", "praet": "began", "perf": "begun"},
    "bend": {"ar": "ينحني / يثني", "praet": "bent", "perf": "bent"},
    "bind": {"ar": "يربط / يُلزم", "praet": "bound", "perf": "bound"},
    "bite": {"ar": "يعضّ", "praet": "bit", "perf": "bitten"},
    "break": {"ar": "يكسر / يتعطل / يقاطع", "praet": "broke", "perf": "broken"},
    "bring": {"ar": "يجلب / يُحضر", "praet": "brought", "perf": "brought"},
    "build": {"ar": "يبني / يشيد", "praet": "built", "perf": "built"},
    "buy": {"ar": "يشتري", "praet": "bought", "perf": "bought"},
    "catch": {"ar": "يمسك بـ / يلحق بـ", "praet": "caught", "perf": "caught"},
    "choose": {"ar": "يختار / ينتقي", "praet": "chose", "perf": "chosen"},
    "come": {"ar": "يأتي / يحضر", "praet": "came", "perf": "come"},
    "cost": {"ar": "يكلّف", "praet": "cost", "perf": "cost"},
    "cut": {"ar": "يقطع / يقلّص", "praet": "cut", "perf": "cut"},
    "deal": {"ar": "يتعامل مع / يتاجر", "praet": "dealt", "perf": "dealt"},
    "do": {"ar": "يفعل / يؤدي", "praet": "did", "perf": "done"},
    "draw": {"ar": "يرسم / يسحب / يجذب", "praet": "drew", "perf": "drawn"},
    "drink": {"ar": "يشرب", "praet": "drank", "perf": "drunk"},
    "drive": {"ar": "يقود / يدفع", "praet": "drove", "perf": "driven"},
    "eat": {"ar": "يأكل", "praet": "ate", "perf": "eaten"},
    "fall": {"ar": "يسقط / ينخفض", "praet": "fell", "perf": "fallen"},
    "feel": {"ar": "يشعر / يحس", "praet": "felt", "perf": "felt"},
    "fight": {"ar": "يقاتل / يكافح", "praet": "fought", "perf": "fought"},
    "find": {"ar": "يجد / يكتشف", "praet": "found", "perf": "found"},
    "fly": {"ar": "يطير / يسافر بالطائرة", "praet": "flew", "perf": "flown"},
    "forbid": {"ar": "يمنع / يحظر", "praet": "forbade", "perf": "forbidden"},
    "forget": {"ar": "ينسى", "praet": "forgot", "perf": "forgotten"},
    "forgive": {"ar": "يسامح / يعفو", "praet": "forgave", "perf": "forgiven"},
    "freeze": {"ar": "يتجمّد / يجمّد", "praet": "froze", "perf": "frozen"},
    "get": {"ar": "يحصل على / يصبح", "praet": "got", "perf": "gotten/got"},
    "give": {"ar": "يعطي / يمنح", "praet": "gave", "perf": "given"},
    "go": {"ar": "يذهب", "praet": "went", "perf": "gone"},
    "grow": {"ar": "ينمو / يزداد / يزرع", "praet": "grew", "perf": "grown"},
    "have": {"ar": "يملك / لديه", "praet": "had", "perf": "had"},
    "hear": {"ar": "يسمع", "praet": "heard", "perf": "heard"},
    "hide": {"ar": "يخفي / يختبئ", "praet": "hid", "perf": "hidden"},
    "hold": {"ar": "يمسك / يعقد اجتماعاً", "praet": "held", "perf": "held"},
    "keep": {"ar": "يحتفظ بـ / يستمر", "praet": "kept", "perf": "kept"},
    "know": {"ar": "يعرف / يعلم", "praet": "knew", "perf": "known"},
    "lead": {"ar": "يقود / يؤدي إلى", "praet": "led", "perf": "led"},
    "leave": {"ar": "يغادر / يترك", "praet": "left", "perf": "left"},
    "lend": {"ar": "يُقرض / يُسلف", "praet": "lent", "perf": "lent"},
    "lose": {"ar": "يفقد / يخسر", "praet": "lost", "perf": "lost"},
    "make": {"ar": "يصنع / يجعل", "praet": "made", "perf": "made"},
    "mean": {"ar": "يعني / يقصد", "praet": "meant", "perf": "meant"},
    "meet": {"ar": "يقابل / يلتقي / يلبّي", "praet": "met", "perf": "met"},
    "overcome": {"ar": "يتغلّب على / يتجاوز", "praet": "overcame", "perf": "overcome"},
    "pay": {"ar": "يدفع مالاً", "praet": "paid", "perf": "paid"},
    "put": {"ar": "يضع", "praet": "put", "perf": "put"},
    "put off": {"ar": "يؤجّل / يُنفر", "praet": "put off", "perf": "put off"},
    "read": {"ar": "يقرأ", "praet": "read", "perf": "read"},
    "rise": {"ar": "يرتفع / ينهض", "praet": "rose", "perf": "risen"},
    "run": {"ar": "يركض / يدير مشروعاً", "praet": "ran", "perf": "run"},
    "say": {"ar": "يقول", "praet": "said", "perf": "said"},
    "see": {"ar": "يرى / يفهم", "praet": "saw", "perf": "seen"},
    "seek": {"ar": "يسعى إلى / يبحث عن", "praet": "sought", "perf": "sought"},
    "sell": {"ar": "يبيع", "praet": "sold", "perf": "sold"},
    "send": {"ar": "يرسل", "praet": "sent", "perf": "sent"},
    "set": {"ar": "يضبط / يحدد / يضع", "praet": "set", "perf": "set"},
    "show": {"ar": "يعرض / يوضح", "praet": "showed", "perf": "shown"},
    "speak": {"ar": "يتحدث / يتكلم", "praet": "spoke", "perf": "spoken"},
    "spend": {"ar": "ينفق / يقضي وقتاً", "praet": "spent", "perf": "spent"},
    "stand": {"ar": "يقف / يتحمل", "praet": "stood", "perf": "stood"},
    "strive": {"ar": "يكافح / يسعى بجد", "praet": "strove", "perf": "striven"},
    "take": {"ar": "يأخذ / يستغرق", "praet": "took", "perf": "taken"},
    "teach": {"ar": "يُعلّم / يدرّس", "praet": "taught", "perf": "taught"},
    "tell": {"ar": "يُخبر / يحكي", "praet": "told", "perf": "told"},
    "think": {"ar": "يفكر / يعتقد", "praet": "thought", "perf": "thought"},
    "throw": {"ar": "يرمي / يلقي", "praet": "threw", "perf": "thrown"},
    "understand": {"ar": "يفهم / يدرك", "praet": "understood", "perf": "understood"},
    "undertake": {"ar": "يتولى / يتعهّد بمشروع", "praet": "undertook", "perf": "undertaken"},
    "withdraw": {"ar": "ينسحب / يسحب مالاً", "praet": "withdrew", "perf": "withdrawn"},
    "write": {"ar": "يكتب / يؤلف", "praet": "wrote", "perf": "written"},
}


def build_fallback_examples(word: str, spoken_word: str, arabic: str, synonym: str) -> List[Dict[str, str]]:
    """Builds concise fallback English examples."""
    w = spoken_word or word
    ar = arabic.split("/")[0].strip() if arabic else w
    syn = synonym.split(",")[0].strip() if synonym else ""
    note_syn = f" (close to '{syn}')" if syn else ""
    return [
        {
            "tag": "Workplace / Daily",
            "de": f"We use {w}{note_syn} regularly in real conversations.",
            "ar": f"نستخدم «{w}» ({ar}) بشكل متكرر في المحادثات الفعلية.",
        }
    ]


def rule_based_full_check(raw_word: str) -> tuple[bool, str, str, str]:
    """
    Detects if English entry is a verb/phrasal verb and looks up V2/V3 if irregular.
    Returns: (is_verb, v3_perfekt, v2_praeteritum, arabic)
    """
    clean_v = clean_for_tts(raw_word).lower()
    if clean_v.startswith("to "):
        clean_v = clean_v[3:].strip()
    if clean_v in OFFLINE_ENGLISH_ARABIC_DICT:
        d = OFFLINE_ENGLISH_ARABIC_DICT[clean_v]
        return True, d.get("perf", ""), d.get("praet", ""), d.get("ar", "")

    from app.services.case_classifier import classify_case
    pos = classify_case("", raw_word, raw_word.lower().startswith("to "))
    is_v = pos in ("verb", "phrasal")
    return is_v, "", "", ""


def rule_based_verb_check(raw_word: str) -> tuple[bool, str]:
    is_v, v3, _, _ = rule_based_full_check(raw_word)
    return is_v, v3


async def enrich_vocabulary_batch(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Enriches a batch of English vocabulary items using Gemini API or offline irregular-verb dictionary.
    Populates arabic meaning, synonyms, is_verb, V2 (praeteritum), V3 (perfekt), and natural English examples.
    """
    if not items:
        return []

    if GEMINI_API_KEY:
        prompt = """You are an expert English-Arabic lexicographer (Oxford / Cambridge B1-C2 standard).
Analyze the following list of English vocabulary items.
For EACH item, return a JSON object with:
1. "word": original English word/phrase
2. "spoken_word": clean English phrase for natural US/UK TTS
3. "youglish_query": clean headword for YouGlish English search
4. "arabic": accurate natural Arabic translation (multiple meanings separated by ' / '). Never empty.
5. "synonyms": 2 to 4 useful English synonyms, comma-separated
6. "synonym_list": array of synonym strings
7. "is_verb": boolean (true if verb or phrasal verb)
8. "v2": past simple V2 form (e.g. "undertook", or regular "postponed") if verb, else ""
9. "v3": past participle V3 form (e.g. "undertaken", or regular "postponed") if verb, else ""
10. "pos": one of "noun" | "verb" | "adjective" | "adverb" | "phrasal" | "idiom"
11. "examples": array of 1-2 authentic English example sentences with {"tag": "Workplace/Daily", "en": "...", "ar": "..."}. If item already had an English example, preserve it and translate it to Arabic.

Input items:
""" + json.dumps([
            {
                "word": it.get("word", ""),
                "arabic": it.get("arabic", ""),
                "synonym": it.get("synonym", ""),
                "examples": it.get("examples", [])
            } for it in items
        ], ensure_ascii=False)

        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "temperature": 0.1
            }
        }

        for model_name in GEMINI_MODELS:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={GEMINI_API_KEY}"
            try:
                async with httpx.AsyncClient(timeout=35.0) as client:
                    resp = await client.post(url, json=payload)
                    if resp.status_code == 200:
                        data = resp.json()
                        raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
                        parsed = json.loads(raw_text)

                        results = []
                        for idx, res in enumerate(parsed):
                            orig_it = items[idx] if idx < len(items) else {}
                            orig_page = orig_it.get("page", 1)
                            raw_w = res.get("word") or orig_it.get("word", "")
                            spoken_w = res.get("spoken_word") or clean_for_tts(raw_w)
                            yg = res.get("youglish_query") or clean_for_youglish(spoken_w)

                            dict_info = OFFLINE_ENGLISH_ARABIC_DICT.get(spoken_w.lower(), {})
                            ar = res.get("arabic") or orig_it.get("arabic") or dict_info.get("ar", "") or spoken_w
                            syn = orig_it.get("synonym") or res.get("synonyms", "")
                            syn_list = res.get("synonym_list") or [s.strip() for s in re.split(r"[/,]", syn) if s.strip()]
                            is_v = bool(orig_it.get("is_verb") or res.get("is_verb") or res.get("pos") in ("verb", "phrasal") or dict_info)
                            v2 = orig_it.get("praeteritum") or res.get("v2") or res.get("praeteritum") or dict_info.get("praet", "")
                            v3 = orig_it.get("perfekt") or res.get("v3") or res.get("perfekt") or dict_info.get("perf", "")
                            raw_exs = res.get("examples") or orig_it.get("examples") or build_fallback_examples(raw_w, spoken_w, ar, syn)
                            norm_exs = [
                                {
                                    "tag": ex.get("tag", "Context"),
                                    "de": ex.get("en") or ex.get("de") or "",
                                    "ar": ex.get("ar", ""),
                                }
                                for ex in raw_exs if isinstance(ex, dict) and (ex.get("en") or ex.get("de"))
                            ]
                            pos = str(res.get("pos") or "").lower().strip()
                            if pos not in ("noun", "verb", "adjective", "adverb", "phrasal", "idiom"):
                                pos = ""

                            results.append({
                                "page": orig_page,
                                "word": raw_w,
                                "spoken_word": spoken_w,
                                "youglish_query": yg,
                                "arabic": ar,
                                "synonym": syn,
                                "synonym_list": syn_list,
                                "is_verb": is_v,
                                "perfekt": v3,
                                "praeteritum": v2,
                                "grammatical_case": pos,
                                "examples": norm_exs or build_fallback_examples(raw_w, spoken_w, ar, syn),
                            })
                        logger.info(f"Enriched {len(results)} English items via {model_name}.")
                        return results
            except Exception as e:
                logger.warning(f"English enrichment exception with {model_name}: {e}")

    fallback_results = []
    for it in items:
        raw_w = it.get("word", "")
        spoken_w = clean_for_tts(raw_w)
        yg_query = clean_for_youglish(spoken_w)
        dict_info = OFFLINE_ENGLISH_ARABIC_DICT.get(spoken_w.lower(), {})
        ar = it.get("arabic") or dict_info.get("ar", "")
        syn = it.get("synonym", "")
        syn_list = [s.strip() for s in re.split(r"[/,]", syn) if s.strip()]
        rule_is_v, rule_v3, rule_v2, rule_ar = rule_based_full_check(raw_w)
        is_verb = bool(it.get("is_verb") or rule_is_v or dict_info)
        v3 = it.get("perfekt") or dict_info.get("perf") or rule_v3
        v2 = it.get("praeteritum") or dict_info.get("praet") or rule_v2
        if not ar:
            ar = rule_ar or spoken_w
        examples = it.get("examples") or build_fallback_examples(raw_w, spoken_w, ar, syn)
        fallback_results.append({
            "page": it.get("page", 1),
            "word": raw_w,
            "spoken_word": spoken_w,
            "youglish_query": yg_query,
            "arabic": ar,
            "synonym": syn,
            "synonym_list": syn_list,
            "is_verb": is_verb,
            "perfekt": v3,
            "praeteritum": v2,
            "examples": examples,
        })
    return fallback_results
