"""German base-form (lemma) normalization and Groq rich-card enrichment (ZERO Gemini)."""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import re
import sqlite3
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx
from dotenv import dotenv_values

from app import config as app_config
from app.gemini_service import (
    VALID_POS,
    _ENGLISH_LEAK_RE,
    _localize_arabic_terms,
    has_arabic_chars,
    has_foreign_script,
    infer_headword_pos,
    normalize_usage_meta,
)
from app.preposition_service import lookup_known_preposition, normalize_preposition_meta
from app.synonym_service import is_synonym_meta_valid, normalize_synonym_meta_list

logger = logging.getLogger("clip_lemma_service")


def _load_shared_app_module(module_name: str):
    alias = f"_shared_coach_{module_name}"
    existing = sys.modules.get(alias)
    if existing is not None:
        return existing
    mod_path = Path(__file__).resolve().parents[2] / "app" / f"{module_name}.py"
    spec = importlib.util.spec_from_file_location(alias, str(mod_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load shared module {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    spec.loader.exec_module(mod)
    return mod


_IDIOMS_MOD = _load_shared_app_module("german_idioms")
_GROQ_MOD = _load_shared_app_module("groq_client")

lookup_german_idiom = _IDIOMS_MOD.lookup_german_idiom
is_idiomatic_german_expression = _IDIOMS_MOD.is_idiomatic_german_expression
is_vor_sich_hin_expression = _IDIOMS_MOD.is_vor_sich_hin_expression
is_poisoned_literal_translation = _IDIOMS_MOD.is_poisoned_literal_translation

DEFAULT_GROQ_RICH_MODELS = _GROQ_MOD.DEFAULT_GROQ_RICH_MODELS
GroqCallError = _GROQ_MOD.GroqCallError
post_groq_chat_json = _GROQ_MOD.post_groq_chat_json

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"


def _resolve_clip_models() -> List[str]:
    env_models = [
        m.strip()
        for m in str(os.getenv("GROQ_CLIP_MODELS", "") or "").split(",")
        if m.strip() and m.strip().lower() != "llama-3.3-70b-versatile"
    ]
    return env_models or list(DEFAULT_GROQ_RICH_MODELS)


GROQ_FALLBACK_MODELS = _resolve_clip_models()
GROQ_LEMMA_MODEL = GROQ_FALLBACK_MODELS[0]
VALID_CEFR_LEVELS = ("A1", "A2", "B1", "B2", "C1")

_LEXICON_LOCK = threading.Lock()
_LEXICON_CACHE: Optional[Dict[str, Any]] = None


class ClipEnrichError(RuntimeError):
    """Structured error raised by Groq rich-card enrichment with HTTP status code."""

    def __init__(
        self,
        message: str,
        status_code: int = 502,
        retry_after_sec: float = 0.0,
        limit_type: str = "error",
    ) -> None:
        super().__init__(message)
        self.status_code = int(status_code)
        self.retry_after_sec = max(0.0, float(retry_after_sec or 0.0))
        self.limit_type = str(limit_type or "error")


def resolve_groq_api_key() -> str:
    """Resolves GROQ_API_KEY from config, environment, or local .env files without logging."""
    key = (getattr(app_config, "GROQ_API_KEY", "") or os.getenv("GROQ_API_KEY", "")).strip()
    if key:
        return key
    base_dir = Path(app_config.BASE_DIR)
    for env_path in (
        base_dir / ".env",
        base_dir.parent / "sprechen1" / ".env",
        base_dir.parent / ".env",
    ):
        if env_path.is_file():
            try:
                val = str(dotenv_values(env_path).get("GROQ_API_KEY") or "").strip()
                if val:
                    return val
            except Exception:
                continue
    return ""


# ============================================================================
# Curated German Morphological / Irregular Lexicons (0ms Offline Lookup)
# ============================================================================

_PLURAL_ONLY_NOUNS: Dict[str, str] = {
    "eltern": "die Eltern",
    "ferien": "die Ferien",
    "leute": "die Leute",
    "kosten": "die Kosten",
    "geschwister": "die Geschwister",
    "möbel": "die Möbel",
    "lebensmittel": "die Lebensmittel",
    "finanzen": "die Finanzen",
    "daten": "die Daten",
    "zinsen": "die Zinsen",
    "trümmer": "die Trümmer",
    "jeans": "die Jeans",
    "masern": "die Masern",
}

_NOUN_PLURAL_TO_SINGULAR: Dict[str, Tuple[str, str]] = {
    # plural_lower: (singular_with_article, base_arabic_hint)
    "blätter": ("das Blatt", "ورقة شجر / ورقة"),
    "häuser": ("das Haus", "منزل / بيت"),
    "bücher": ("das Buch", "كتاب"),
    "wörter": ("das Wort", "كلمة"),
    "länder": ("das Land", "بلد / دولة"),
    "kinder": ("das Kind", "طفل"),
    "männer": ("der Mann", "رجل"),
    "frauen": ("die Frau", "امرأة"),
    "bäume": ("der Baum", "شجرة"),
    "städte": ("die Stadt", "مدينة"),
    "hände": ("die Hand", "يد"),
    "füße": ("der Fuß", "قدم"),
    "nächte": ("die Nacht", "ليلة"),
    "tage": ("der Tag", "يوم"),
    "jahre": ("das Jahr", "سنة / عام"),
    "monate": ("der Monat", "شهر"),
    "wochen": ("die Woche", "أسبوع"),
    "wolken": ("die Wolke", "سحابة"),
    "kräfte": ("die Kraft", "قوة"),
    "gäste": ("der Gast", "ضيف"),
    "ärzte": ("der Arzt", "طبيب"),
    "stühle": ("der Stuhl", "كرسي"),
    "tische": ("der Tisch", "طاولة"),
    "briefe": ("der Brief", "رسالة / خطاب"),
    "züge": ("der Zug", "قطار"),
    "wege": ("der Weg", "طريق"),
    "ziele": ("das Ziel", "هدف"),
    "dörfer": ("das Dorf", "قرية"),
    "gläser": ("das Glas", "كوب / زجاج"),
    "lichter": ("das Licht", "ضوء"),
    "gesichter": ("das Gesicht", "وجه"),
    "bilder": ("das Bild", "صورة"),
    "lieder": ("das Lied", "أغنية"),
    "felder": ("das Feld", "حقل"),
    "wälder": ("der Wald", "غابة"),
    "berge": ("der Berg", "جبل"),
    "flüsse": ("der Fluss", "نهر"),
    "straßen": ("die Straße", "شارع"),
    "blumen": ("die Blume", "زهرة"),
    "fragen": ("die Frage", "سؤال"),
    "antworten": ("die Antwort", "إجابة"),
    "aufgaben": ("die Aufgabe", "مهمة / واجب"),
    "ideen": ("die Idee", "فكرة"),
    "probleme": ("das Problem", "مشكلة"),
    "themen": ("das Thema", "موضوع"),
    "regeln": ("die Regel", "قاعدة"),
    "zahlen": ("die Zahl", "رقم / عدد"),
    "farben": ("die Farbe", "لون"),
    "stimmen": ("die Stimme", "صوت"),
    "gefühle": ("das Gefühl", "شعور"),
    "gedanken": ("der Gedanke", "فكرة"),
    "ergebnisse": ("das Ergebnis", "نتيجة"),
    "berichte": ("der Bericht", "تقرير"),
    "beiträge": ("der Beitrag", "مساهمة"),
    "vorschläge": ("der Vorschlag", "اقتراح"),
    "verträge": ("der Vertrag", "عقد"),
    "anträge": ("der Antrag", "طلب رسمي"),
    "gründe": ("der Grund", "سبب"),
    "pläne": ("der Plan", "خطة"),
    "träume": ("der Traum", "حلم"),
    "räume": ("der Raum", "غرفة / مساحة"),
    "sätze": ("der Satz", "جملة"),
    "plätze": ("der Platz", "مكان / ساحة"),
    "fälle": ("der Fall", "حالة"),
    "dächer": ("das Dach", "سقف"),
    "fächer": ("das Fach", "مادة دراسية / تخصص"),
    "tücher": ("das Tuch", "قطعة قماش / منديل"),
    "vögel": ("der Vogel", "طائر"),
    "äpfel": ("der Apfel", "تفاحة"),
    "brüder": ("der Bruder", "أخ"),
    "mütter": ("die Mutter", "أم"),
    "väter": ("der Vater", "أب"),
    "töchter": ("die Tochter", "ابنة"),
    "söhne": ("der Sohn", "ابن"),
    "freunde": ("der Freund", "صديق"),
    "kollegen": ("der Kollege", "زميل عمل"),
    "nachbarn": ("der Nachbar", "جار"),
    "kunden": ("der Kunde", "عميل / زبون"),
    "menschen": ("der Mensch", "إنسان"),
    "reformziele": ("das Reformziel", "هدف إصلاحي"),
    "schritte": ("der Schritt", "خطوة"),
    "fehler": ("der Fehler", "خطأ"),
    "beispiele": ("das Beispiel", "مثال"),
}

_IRREGULAR_VERB_FORMS: Dict[str, str] = {
    "ging": "gehen", "gingen": "gehen", "geht": "gehen", "gehst": "gehen", "gehe": "gehen",
    "sah": "sehen", "sahen": "sehen", "sieht": "sehen", "siehst": "sehen", "sehe": "sehen",
    "las": "lesen", "lasen": "lesen", "liest": "lesen", "lese": "lesen",
    "nahm": "nehmen", "nahmen": "nehmen", "nimmt": "nehmen", "nimmst": "nehmen", "nehme": "nehmen",
    "gab": "geben", "gaben": "geben", "gibt": "geben", "gibst": "geben", "gebe": "geben",
    "kam": "kommen", "kamen": "kommen", "kommt": "kommen", "kommst": "kommen", "komme": "kommen",
    "fand": "finden", "fanden": "finden", "findet": "finden", "findest": "finden", "finde": "finden",
    "trug": "tragen", "trugen": "tragen", "trägt": "tragen", "trägst": "tragen", "trage": "tragen",
    "schlug": "schlagen", "schlugen": "schlagen", "schlägt": "schlagen", "schlägst": "schlagen",
    "fiel": "fallen", "fielen": "fallen", "fällt": "fallen", "fällst": "fallen",
    "lief": "laufen", "liefen": "laufen", "läuft": "laufen", "läufst": "laufen",
    "blieb": "bleiben", "blieben": "bleiben", "bleibt": "bleiben", "bleibst": "bleiben",
    "schrieb": "schreiben", "schrieben": "schreiben", "schreibt": "schreiben",
    "sprach": "sprechen", "sprachen": "sprechen", "spricht": "sprechen", "sprichst": "sprechen",
    "half": "helfen", "halfen": "helfen", "hilft": "helfen", "hilfst": "helfen",
    "war": "sein", "waren": "sein", "ist": "sein", "bist": "sein", "sind": "sein", "seid": "sein",
    "hatte": "haben", "hatten": "haben", "hat": "haben", "hast": "haben", "habe": "haben",
    "wurde": "werden", "wurden": "werden", "wird": "werden", "wirst": "werden", "werde": "werden",
    "konnte": "können", "konnten": "können", "kann": "können", "kannst": "können",
    "musste": "müssen", "mussten": "müssen", "muss": "müssen", "musst": "müssen",
    "wusste": "wissen", "wussten": "wissen", "weiß": "wissen", "weißt": "wissen",
    "dachte": "denken", "dachten": "denken", "denkt": "denken", "denkst": "denken",
    "brachte": "bringen", "brachten": "bringen", "bringt": "bringen",
    "stand": "stehen", "standen": "stehen", "steht": "stehen",
    "verstand": "verstehen", "verstanden": "verstehen", "versteht": "verstehen",
    "lag": "liegen", "lagen": "liegen", "liegt": "liegen",
    "saß": "sitzen", "saßen": "sitzen", "sitzt": "sitzen",
    "zog": "ziehen", "zogen": "ziehen", "zieht": "ziehen",
    "flog": "fliegen", "flogen": "fliegen", "fliegt": "fliegen",
    "schloss": "schließen", "schlossen": "schließen", "schließt": "schließen",
    "bot": "bieten", "boten": "bieten", "bietet": "bieten",
    "bat": "bitten", "baten": "bitten", "bittet": "bitten",
    "hielt": "halten", "hielten": "halten", "hält": "halten", "hältst": "halten",
    "ließ": "lassen", "ließen": "lassen", "lässt": "lassen",
    "fuhr": "fahren", "fuhren": "fahren", "fährt": "fahren", "fährst": "fahren",
    "wuchs": "wachsen", "wuchsen": "wachsen", "wächst": "wachsen",
    "aß": "essen", "aßen": "essen", "isst": "essen",
    "trank": "trinken", "tranken": "trinken", "trinkt": "trinken",
    "sank": "sinken", "sanken": "sinken", "sinkt": "sinken",
    "stieg": "steigen", "stiegen": "steigen", "steigt": "steigen",
    "begann": "beginnen", "begannen": "beginnen", "beginnt": "beginnen",
    "gewann": "gewinnen", "gewannen": "gewinnen", "gewinnt": "gewinnen",
    "verlor": "verlieren", "verloren": "verlieren", "verliert": "verlieren",
    "verglich": "vergleichen", "verglichen": "vergleichen", "vergleicht": "vergleichen",
    "entschied": "entscheiden", "entschieden": "entscheiden", "entscheidet": "entscheiden",
    "empfahl": "empfehlen", "empfahlen": "empfehlen", "empfiehlt": "empfehlen",
    "verließ": "verlassen", "verließen": "verlassen", "verlässt": "verlassen",
    "vergaß": "vergessen", "vergaßen": "vergessen", "vergisst": "vergessen",
    "brach": "brechen", "brachen": "brechen", "bricht": "brechen",
    "starb": "sterben", "starben": "sterben", "stirbt": "sterben",
    "warf": "werfen", "warfen": "werfen", "wirft": "werfen",
    "rief": "rufen", "riefen": "rufen", "ruft": "rufen",
    "schien": "scheinen", "schienen": "scheinen", "scheint": "scheinen",
    "litt": "leiden", "litten": "leiden", "leidet": "leiden",
    "schnitt": "schneiden", "schnitten": "schneiden", "schneidet": "schneiden",
    "stritt": "streiten", "stritten": "streiten", "streitet": "streiten",
    "griff": "greifen", "griffen": "greifen", "greift": "greifen",
    "gelang": "gelingen", "gelangen": "gelingen", "gelingt": "gelingen",
    "erschien": "erscheinen", "erschienen": "erscheinen", "erscheint": "erscheinen",
    "erfuhr": "erfahren", "erfuhren": "erfahren", "erfährt": "erfahren",
    "übernahm": "übernehmen", "übernahmen": "übernehmen", "übernimmt": "übernehmen",
    "sorgt": "sorgen", "sorgte": "sorgen", "sorgten": "sorgen", "gesorgt": "sorgen",
    "genehmigt": "genehmigen", "genehmigte": "genehmigen",
    "handelt": "handeln", "handelte": "handeln",
    "kuschelt": "kuscheln", "kuschelst": "kuscheln", "kuschelte": "kuscheln", "gekuschelt": "kuscheln",
    "hinkriege": "hinkriegen", "kriegt hin": "hinkriegen",
}

_SPLIT_SEPARABLE_PHRASE_MAP: Dict[str, str] = {
    "schlägt aus": "ausschlagen",
    "schlug aus": "ausschlagen",
    "schlagen aus": "ausschlagen",
    "fängt an": "anfangen",
    "fing an": "anfangen",
    "ruft an": "anrufen",
    "rief an": "anrufen",
    "steht auf": "aufstehen",
    "stand auf": "aufstehen",
    "macht auf": "aufmachen",
    "machte auf": "aufmachen",
    "geht aus": "ausgehen",
    "ging aus": "ausgehen",
    "sieht aus": "aussehen",
    "sah aus": "aussehen",
    "kauft ein": "einkaufen",
    "kaufte ein": "einkaufen",
    "lädt ein": "einladen",
    "lud ein": "einladen",
    "fällt ein": "einfallen",
    "fiel ein": "einfallen",
    "stellt fest": "feststellen",
    "stellte fest": "feststellen",
    "bringt mit": "mitbringen",
    "brachte mit": "mitbringen",
    "nimmt teil": "teilnehmen",
    "nahm teil": "teilnehmen",
    "bereitet vor": "vorbereiten",
    "bereitete vor": "vorbereiten",
    "liest vor": "vorlesen",
    "las vor": "vorlesen",
    "schlägt vor": "vorschlagen",
    "schlug vor": "vorschlagen",
    "stellt vor": "vorstellen",
    "stellte vor": "vorstellen",
    "hört zu": "zuhören",
    "hörte zu": "zuhören",
    "macht zu": "zumachen",
    "machte zu": "zumachen",
    "kommt an": "ankommen",
    "kam an": "ankommen",
    "fährt ab": "abfahren",
    "fuhr ab": "abfahren",
    "hängt ab": "abhängen",
    "hing ab": "abhängen",
    "gibt auf": "aufgeben",
    "gab auf": "aufgeben",
    "nimmt auf": "aufnehmen",
    "nahm auf": "aufnehmen",
    "gibt aus": "ausgeben",
    "gab aus": "ausgeben",
    "weicht ab": "abweichen",
    "wich ab": "abweichen",
}

_IRREGULAR_ADJ_FORMS: Dict[str, Tuple[str, str]] = {
    # form_lower: (base_adj, base_arabic_hint)
    "zarter": ("zart", "رقيق / طري"),
    "zarte": ("zart", "رقيق / طري"),
    "zarten": ("zart", "رقيق / طري"),
    "zartes": ("zart", "رقيق / طري"),
    "zartem": ("zart", "رقيق / طري"),
    "zartere": ("zart", "رقيق / طري"),
    "zarteren": ("zart", "رقيق / طري"),
    "zarteste": ("zart", "رقيق / طري"),
    "zartesten": ("zart", "رقيق / طري"),
    "höher": ("hoch", "عالٍ / مرتفع"),
    "höhere": ("hoch", "عالٍ / مرتفع"),
    "höheren": ("hoch", "عالٍ / مرتفع"),
    "höheres": ("hoch", "عالٍ / مرتفع"),
    "höherer": ("hoch", "عالٍ / مرتفع"),
    "höherem": ("hoch", "عالٍ / مرتفع"),
    "höchste": ("hoch", "عالٍ / مرتفع"),
    "höchsten": ("hoch", "عالٍ / مرتفع"),
    "besser": ("gut", "جيد"),
    "bessere": ("gut", "جيد"),
    "besseren": ("gut", "جيد"),
    "besseres": ("gut", "جيد"),
    "beste": ("gut", "جيد"),
    "besten": ("gut", "جيد"),
    "mehr": ("viel", "كثير"),
    "meiste": ("viel", "كثير"),
    "meisten": ("viel", "كثير"),
    "größer": ("groß", "كبير"),
    "größere": ("groß", "كبير"),
    "größeren": ("groß", "كبير"),
    "größte": ("groß", "كبير"),
    "größten": ("groß", "كبير"),
    "älter": ("alt", "قديم / كبير السن"),
    "ältere": ("alt", "قديم / كبير السن"),
    "älteren": ("alt", "قديم / كبير السن"),
    "älteste": ("alt", "قديم / كبير السن"),
    "jünger": ("jung", "شاب / صغير السن"),
    "jüngere": ("jung", "شاب / صغير السن"),
    "jüngste": ("jung", "شاب / صغير السن"),
    "länger": ("lang", "طويل"),
    "längere": ("lang", "طويل"),
    "längste": ("lang", "طويل"),
    "kürzer": ("kurz", "قصير"),
    "kürzere": ("kurz", "قصير"),
    "kürzeste": ("kurz", "قصير"),
    "stärker": ("stark", "قوي"),
    "stärkere": ("stark", "قوي"),
    "stärkste": ("stark", "قوي"),
    "schwächer": ("schwach", "ضعيف"),
    "wärmer": ("warm", "دافئ"),
    "kälter": ("kalt", "بارد"),
    "näher": ("nah", "قريب"),
    "nächste": ("nah", "قريب"),
    "nächsten": ("nah", "قريب"),
    "teurer": ("teuer", "غالي الثمن"),
    "teurere": ("teuer", "غالي الثمن"),
    "dunkler": ("dunkel", "مظلم / داكن"),
    "dunklere": ("dunkel", "مظلم / داكن"),
}

_CURATED_BASE_VERBS = frozenset({
    "kuscheln", "lächeln", "handeln", "wandeln", "sammeln", "zweifeln", "klingeln", "basteln",
    "ändern", "wandern", "flüstern", "klettern", "zögern", "fordern", "fördern", "blättern",
    "sorgen", "genehmigen", "hinkriegen", "überstürzen", "ausgleichen", "ausschlagen", "schlagen",
    "gehen", "sehen", "lesen", "nehmen", "geben", "kommen", "finden", "tragen", "fallen",
    "laufen", "bleiben", "schreiben", "sprechen", "helfen", "sein", "haben", "werden",
    "können", "müssen", "dürfen", "sollen", "wollen", "mögen", "wissen", "denken",
    "bringen", "stehen", "verstehen", "liegen", "sitzen", "ziehen", "fliegen", "schließen",
    "bieten", "bitten", "halten", "lassen", "fahren", "wachsen", "essen", "trinken",
    "sinken", "steigen", "beginnen", "gewinnen", "verlieren", "vergleichen", "entscheiden",
    "empfehlen", "verlassen", "vergessen", "brechen", "sterben", "werfen", "rufen", "scheinen",
    "leiden", "schneiden", "streiten", "greifen", "gelingen", "erscheinen", "erfahren",
    "übernehmen", "machen", "lernen", "arbeiten", "spielen", "kaufen", "verkaufen", "fragen",
    "antworten", "warten", "suchen", "brauchen", "zeigen", "hören", "fühlen", "glauben",
    "hoffen", "lieben", "leben", "wohnen", "öffnen", "schaffen", "versuchen", "erklären",
    "erzählen", "bekommen", "erhalten", "erreichen", "verändern", "verbessern", "nutzen",
    "benutzen", "verwenden", "klicken", "anklicken", "freuen", "erinnern", "interessieren",
    "eingestehen", "verlegen", "auseinandernehmen", "festlegen", "zustehen", "vorliegen",
    "aushelfen", "abweichen", "absacken", "anregen", "aufnehmen", "absinken", "abbrennen",
    "aussetzen", "herrichten", "ausführen", "beitragen", "verallgemeinern", "existieren",
})

_CURATED_BASE_ADJECTIVES = frozenset({
    "zart", "schnell", "hoch", "gut", "viel", "groß", "alt", "jung", "kurz", "lang",
    "stark", "schwach", "warm", "kalt", "nah", "teuer", "dunkel", "neu", "malerisch",
    "schadhaft", "überstürzt", "ratlos", "insolvent", "ruhig", "wichtig", "richtig", "falsch",
    "einfach", "schwer", "leicht", "klar", "genau", "besonders", "klein", "schön",
    "freundlich", "möglich", "nötig", "glücklich", "traurig", "müde", "gesund", "krank",
    "frisch", "süß", "sauer", "bitter", "salzig", "scharf", "weich", "hart", "saftig",
    "lecker", "sauber", "sicher", "heiter", "finster", "tapfer", "mager", "munter",
    "locker", "clever", "doppelt", "einzeln", "offen", "eigen", "trocken", "zufrieden",
    "bescheiden", "entschieden", "leise", "böse", "lange", "gerade", "gerne", "heute",
    "morgen", "gestern", "selten", "immer", "wieder", "sehr", "da", "ohnehin",
    "womöglich", "nachher", "unweigerlich", "geradezu", "bloß", "bekannt", "berühmt",
    "beliebt", "verrückt", "interessiert", "begeistert", "komplett", "direkt", "korrekt",
    "perfekt", "exakt", "konsequent", "kompetent", "intelligent", "tolerant", "relevant",
    "elegant", "dominant", "konstant", "ernst", "fest", "echt", "recht", "schlecht",
    "feucht", "dicht", "schlicht", "sanft", "glatt", "satt", "matt", "bunt", "laut", "oft",
    "jetzt", "sofort", "bereits", "etwa", "beinahe", "alleine", "ausgiebig", "wesentlich",
    "treffend", "weltoffen", "durchweg", "bekanntlich", "diesbezüglich",
})

_BASE_WORDS_ENDING_IN_T = frozenset({
    "zart", "hart", "kalt", "alt", "bunt", "sanft", "nett", "fett", "glatt", "platt",
    "satt", "matt", "echt", "recht", "schlecht", "leicht", "feucht", "dicht", "schlicht",
    "wüst", "fest", "ernst", "dreist", "laut", "oft", "jetzt", "nicht", "mit", "seit",
    "sofort", "spät", "breit", "weit", "wert", "tot", "rot", "gut", "mut", "blut",
    "insolvent", "konsequent", "kompetent", "intelligent", "tolerant", "relevant", "elegant",
    "brillant", "amüsant", "dominant", "konstant", "markant", "prägnant", "ignorant",
    "arrogant", "resistent", "existent", "komplett", "direkt", "korrekt", "perfekt",
    "exakt", "abstrakt", "gefasst", "bekannt", "berühmt", "beliebt", "verliebt",
    "verrückt", "interessiert", "begeistert", "entsetzt", "erschöpft", "verletzt",
    "doppelt", "ausgebildet", "geschult", "begabt", "vertraut", "bewusst", "verwandt",
    "gewohnt", "geeignet", "überzeugt", "verpflichtet", "berechtigt", "besorgt",
    "verliebt", "überrascht", "enttäuscht", "aufgeregt", "gestresst", "verärgert",
    "angestellt", "selbstständig", "privat", "separat", "akurat", "delikat",
    "verlegt", "überstürzt",
})

_BASE_WORDS_ENDING_IN_ER = frozenset({
    "immer", "wieder", "aber", "oder", "sehr", "mehr", "leider", "sicher", "sauber",
    "lecker", "locker", "munter", "tapfer", "heiter", "finster", "bitter", "schwer",
    "leer", "klar", "wahr", "gar", "zwar", "teuer", "saucer", "super", "clever",
    "hyper", "extra", "eher", "ferner", "weiter", "unter", "über", "hinter", "vorher",
    "nachher", "bisher", "daher", "woher", "hierher", "seither", "einander", "mager",
    "bieder", "nieder", "wacker", "trocken", "selber", "besonder",
})

_BASE_WORDS_ENDING_IN_E = frozenset({
    "leise", "müde", "böse", "gerade", "lange", "gerne", "heute", "bitte", "danke",
    "alleine", "beinahe", "ebenso", "ohne", "eine", "keine", "alle", "viele", "einige",
    "manche", "solche", "welche", "jedenfalls", "möglicherweise", "beziehungsweise",
    "üblicherweise", "normalerweise", "glücklicherweise", "leider", "circa",
})

_BASE_SINGULAR_NOUN_SUFFIXES = (
    "ung", "heit", "keit", "schaft", "tät", "tion", "sion", "ismus", "ment", "werk",
    "zeug", "haus", "buch", "land", "geld", "zeit", "welt", "kunst", "kraft", "macht",
    "stadt", "nacht", "hand", "wort", "bild", "lied", "kind", "mann", "frau",
)

_COMPARATIVE_OR_PLURAL_AR_MARKERS = ("أرق", "أعلى", "أكبر", "أصغر", "أطول", "أقصر", "أقوى", "أضعف", "أوراق", "أشجار")


def _load_local_lemma_lexicon() -> Dict[str, Any]:
    """Loads read-only German base forms from sprechen.db + curated lexicons once per process."""
    global _LEXICON_CACHE
    if _LEXICON_CACHE is not None:
        return _LEXICON_CACHE
    with _LEXICON_LOCK:
        if _LEXICON_CACHE is not None:
            return _LEXICON_CACHE
        verbs = set(_CURATED_BASE_VERBS)
        adjs = set(_CURATED_BASE_ADJECTIVES)
        nouns_by_lower: Dict[str, str] = {}
        for _, (sing_art, _) in _NOUN_PLURAL_TO_SINGULAR.items():
            bare = re.sub(r"^(?:der|die|das)\s+", "", sing_art, flags=re.IGNORECASE).strip()
            if bare:
                nouns_by_lower[bare.lower()] = sing_art
        for pl_low, pl_art in _PLURAL_ONLY_NOUNS.items():
            nouns_by_lower[pl_low] = pl_art

        # Read-only scan of sibling sprechen.db vocabulary_words if present
        sprechen_db = Path(app_config.BASE_DIR).parent / "sprechen1" / "sprechen.db"
        if sprechen_db.is_file():
            try:
                uri = f"file:{sprechen_db.as_posix()}?mode=ro"
                con = sqlite3.connect(uri, uri=True, timeout=2.0)
                try:
                    rows = con.execute(
                        "SELECT word, spoken_word, is_verb FROM vocabulary_words"
                    ).fetchall()
                    for raw_w, raw_spoken, is_v in rows:
                        cand = str(raw_spoken or raw_w or "").strip()
                        cand = re.split(r"[,;(]", cand)[0].strip()
                        if not cand or "..." in cand:
                            continue
                        low = cand.lower()
                        art_m = re.match(r"^(der|die|das)\s+([A-ZÄÖÜ][A-Za-zÄÖÜäöüß-]+)$", cand)
                        if art_m:
                            nouns_by_lower.setdefault(art_m.group(2).lower(), f"{art_m.group(1).lower()} {art_m.group(2)}")
                            continue
                        if " " in cand:
                            continue
                        if is_v or low.endswith(("en", "eln", "ern")):
                            if cand[:1].islower():
                                verbs.add(low)
                        elif cand[:1].islower():
                            adjs.add(low)
                finally:
                    con.close()
            except Exception as exc:
                logger.debug("Read-only sprechen.db lexicon preload skipped: %s", exc)

        _LEXICON_CACHE = {
            "verbs": frozenset(verbs),
            "adjs": frozenset(adjs),
            "nouns_by_lower": nouns_by_lower,
        }
        return _LEXICON_CACHE


def _strip_article(text: str) -> str:
    return re.sub(r"^(?:der|die|das)\s+", "", (text or "").strip(), flags=re.IGNORECASE).strip()


def _clean_resolved_lemma(raw: str) -> str:
    val = " ".join(str(raw or "").split()).strip()
    if not val:
        return ""
    val = re.sub(r"([A-Za-zÄÖÜäöüß])\|([A-Za-zÄÖÜäöüß])", r"\1\2", val)
    val = re.sub(r"\+\s*([ADG])\b", r"+ \1", val)
    return val


_PREP_VERB_TRAIL_PREPS = frozenset({
    "an", "auf", "aus", "bei", "durch", "für", "gegen", "in", "mit", "nach", "über", "um", "unter", "von", "vor", "zu",
})
_KNOWN_PREP_VERB_CASES: Dict[Tuple[str, str], str] = {
    ("leiden", "an"): "+ D",
    ("leiden", "unter"): "+ D",
    ("sprechen", "über"): "+ A",
    ("sprechen", "mit"): "+ D",
    ("sprechen", "von"): "+ D",
    ("denken", "an"): "+ A",
    ("denken", "über"): "+ A",
    ("interessieren", "für"): "+ A",
    ("beschäftigen", "mit"): "+ D",
    ("abhängen", "von"): "+ D",
    ("achten", "auf"): "+ A",
    ("warten", "auf"): "+ A",
    ("teilnehmen", "an"): "+ D",
    ("gehören", "zu"): "+ D",
    ("freuen", "auf"): "+ A",
    ("freuen", "über"): "+ A",
    ("träumen", "von"): "+ D",
    ("fragen", "nach"): "+ D",
    ("bitten", "um"): "+ A",
    ("handeln", "von"): "+ D",
    ("handeln", "um"): "+ A",
    ("erinnern", "an"): "+ A",
    ("zweifeln", "an"): "+ D",
    ("glauben", "an"): "+ A",
    ("hoffen", "auf"): "+ A",
    ("verlassen", "auf"): "+ A",
    ("vorbereiten", "auf"): "+ A",
    ("konzentrieren", "auf"): "+ A",
    ("ärgern", "über"): "+ A",
    ("wundern", "über"): "+ A",
    ("beschweren", "über"): "+ A",
    ("beschweren", "bei"): "+ D",
    ("entschuldigen", "für"): "+ A",
    ("entschuldigen", "bei"): "+ D",
    ("bedanken", "für"): "+ A",
    ("bedanken", "bei"): "+ D",
    ("bewerben", "um"): "+ A",
    ("bewerben", "bei"): "+ D",
    ("kümmern", "um"): "+ A",
    ("sorgen", "für"): "+ A",
    ("sorgen", "um"): "+ A",
    ("nachdenken", "über"): "+ A",
    ("berichten", "über"): "+ A",
    ("verfügen", "über"): "+ A",
    ("warnen", "vor"): "+ D",
    ("beitragen", "zu"): "+ D",
    ("bestehen", "aus"): "+ D",
    ("bestehen", "auf"): "+ D",
    ("bestehen", "in"): "+ D",
    ("richten", "auf"): "+ A",
    ("richten", "nach"): "+ D",
    ("richten", "an"): "+ A",
    ("hinweisen", "auf"): "+ A",
    ("reagieren", "auf"): "+ A",
    ("verzichten", "auf"): "+ A",
    ("beziehen", "auf"): "+ A",
    ("danken", "für"): "+ A",
    ("einladen", "zu"): "+ D",
    ("gratulieren", "zu"): "+ D",
    ("vergleichen", "mit"): "+ D",
    ("suchen", "nach"): "+ D",
    ("anfangen", "mit"): "+ D",
    ("beginnen", "mit"): "+ D",
    ("aufhören", "mit"): "+ D",
    ("arbeiten", "an"): "+ D",
    ("arbeiten", "mit"): "+ D",
    ("führen", "zu"): "+ D",
    ("rechnen", "mit"): "+ D",
    ("ankommen", "auf"): "+ A",
    ("ausgehen", "von"): "+ D",
    ("schützen", "vor"): "+ D",
    ("gewöhnen", "an"): "+ A",
    ("entscheiden", "für"): "+ A",
    ("entscheiden", "gegen"): "+ A",
    ("bemühen", "um"): "+ A",
    ("unterhalten", "über"): "+ A",
    ("unterhalten", "mit"): "+ D",
    ("erkundigen", "nach"): "+ D",
    ("fürchten", "vor"): "+ D",
    ("sehnen", "nach"): "+ D",
    ("erkranken", "an"): "+ D",
    ("sterben", "an"): "+ D",
    ("passen", "zu"): "+ D",
}


def strip_case_suffix_and_infer_case(raw_text: str, explicit_case: str = "") -> Tuple[str, str]:
    """Strips trailing '+ D' / '+ A' / '+ G' from a headword and infers case_tag if prepositional verb."""
    clean = _clean_resolved_lemma(raw_text)
    case_out = ""
    exp = " ".join(str(explicit_case or "").upper().split()).strip()
    if exp in ("+ D", "+D", "+ DAT", "DAT", "DATIV"):
        case_out = "+ D"
    elif exp in ("+ A", "+A", "+ AKK", "AKK", "AKKUSATIV"):
        case_out = "+ A"
    elif exp in ("+ G", "+G", "+ GEN", "GEN", "GENITIV"):
        case_out = "+ G"

    m = re.search(r"\s*\+\s*(AKK|DAT|GEN|A|D|G)\b\.?\s*$", clean, flags=re.IGNORECASE)
    if m:
        if not case_out:
            case_out = f"+ {m.group(1).upper()[0]}"
        clean = clean[:m.start()].strip()

    if not case_out and clean:
        toks = clean.lower().split()
        if len(toks) in (2, 3) and toks[-1] in _PREP_VERB_TRAIL_PREPS:
            verb_tok = toks[1] if (len(toks) == 3 and toks[0] == "sich") else toks[0]
            prep_tok = toks[-1]
            if (verb_tok, prep_tok) in _KNOWN_PREP_VERB_CASES:
                case_out = _KNOWN_PREP_VERB_CASES[(verb_tok, prep_tok)]
            else:
                known = lookup_known_preposition(verb_tok)
                if known and isinstance(known.get("items"), list):
                    for it in known["items"]:
                        if str(it.get("preposition") or "").strip().lower() == prep_tok:
                            cs = str(it.get("case_short") or "").strip().upper()
                            if cs.startswith("+") and len(cs) >= 2:
                                case_out = f"+ {cs.lstrip('+ ').strip()[0]}"
                            break
    return clean, case_out


def is_prepositional_verb_phrase(text: str) -> bool:
    """True when `text` is a canonical German prepositional verb like 'leiden an' or 'sich interessieren für'."""
    clean, _ = strip_case_suffix_and_infer_case(text)
    toks = clean.lower().split()
    if len(toks) == 2 and toks[0] != "sich" and toks[1] in _PREP_VERB_TRAIL_PREPS:
        return toks[0].endswith(("en", "eln", "ern")) or (toks[0], toks[1]) in _KNOWN_PREP_VERB_CASES
    if len(toks) == 3 and toks[0] == "sich" and toks[2] in _PREP_VERB_TRAIL_PREPS:
        return toks[1].endswith(("en", "eln", "ern")) or (toks[1], toks[2]) in _KNOWN_PREP_VERB_CASES
    return False


def _lookup_coach_local_sqlite(word: str) -> Tuple[str, str]:
    """Fast 0-1ms lookup in German Coach's own SQLite word_meanings_cache & context_word_translations."""
    clean = " ".join((word or "").split()).strip()
    if not clean:
        return "", ""
    low = clean.lower()
    try:
        from app.db import get_connection
        conn = get_connection()
        try:
            row = conn.execute(
                "SELECT german_word, arabic_meaning FROM word_meanings_cache WHERE word_lower = ? LIMIT 1",
                (low,),
            ).fetchone()
            if row:
                gw = str(row["german_word"] or "").strip()
                ar = str(row["arabic_meaning"] or "").strip()
                if gw and "..." not in gw:
                    return gw, ar
            row_ctx = conn.execute(
                """
                SELECT lemma, context_meaning_ar
                FROM context_word_translations
                WHERE lower(word) = ? AND lemma != ''
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (low,),
            ).fetchone()
            if row_ctx:
                lm = _clean_resolved_lemma(str(row_ctx["lemma"] or ""))
                ar = str(row_ctx["context_meaning_ar"] or "").strip()
                if lm and lm.lower() != low:
                    return lm, ar
        finally:
            conn.close()
    except Exception:
        pass
    return "", ""


def looks_inflected_german(text: str, usage_meta: Optional[Dict[str, Any]] = None) -> bool:
    """Fast deterministic local heuristic identifying clips likely in conjugated, declined, or plural form."""
    clean = " ".join(str(text or "").split()).strip()
    if not clean:
        return False
    # Ignore non-German / artifact-corrupted strings or pure multi-word sentences/idioms
    if "_" in clean or any(ch in clean for ch in ".!?"):
        return False
    if "..." in clean or "…" in clean:
        return True

    clean_no_slash = clean.replace("/", "")
    tokens = clean_no_slash.split()

    # Check explicit split separable verb patterns ("schlägt aus")
    if len(tokens) == 2 and clean_no_slash.lower() in _SPLIT_SEPARABLE_PHRASE_MAP:
        return True

    # "die schadhaften" (article + lowercase declined adj without noun)
    if len(tokens) == 2 and tokens[0].lower() in ("der", "die", "das") and tokens[1][:1].islower():
        return True

    # "der/die/das <Noun>" -> check if plural
    if len(tokens) == 2 and tokens[0].lower() in ("der", "die", "das"):
        noun_tok = tokens[1]
        nlow = noun_tok.lower()
        if nlow in _PLURAL_ONLY_NOUNS:
            return False
        if nlow in _NOUN_PLURAL_TO_SINGULAR:
            return True
        if tokens[0].lower() == "die" and nlow.endswith(("er", "en", "e")) and not any(nlow.endswith(s) for s in _BASE_SINGULAR_NOUN_SUFFIXES):
            if any(uml in nlow for uml in ("ä", "ö", "ü", "äu")):
                return True
        return False

    # "sich <verb>" -> check verb inflection
    if len(tokens) == 2 and tokens[0].lower() == "sich":
        vtok = tokens[1].lower()
        if vtok.endswith(("en", "eln", "ern")):
            return False
        return True

    # Curated idioms / vor-sich-hin patterns: inflected only when conjugated/surface form differs
    idiom_hit = lookup_german_idiom(clean)
    if idiom_hit:
        return bool(idiom_hit.get("surface_form"))

    # Multi-word idioms/expressions stay intact ("aus Versehen", "im Vorhinein", "in Verbindung bringen")
    if len(tokens) >= 2:
        return False

    tok = tokens[0]
    low = tok.lower()
    lex = _load_local_lemma_lexicon()

    if low in _PLURAL_ONLY_NOUNS:
        return True  # should have plural article "die ..."
    if low in _NOUN_PLURAL_TO_SINGULAR:
        return True
    if low in _IRREGULAR_VERB_FORMS or low in _IRREGULAR_ADJ_FORMS:
        return True

    # Capitalized single noun
    if tok[:1].isupper() and not tok.isupper():
        if any(low.endswith(s) for s in _BASE_SINGULAR_NOUN_SUFFIXES):
            return False
        if low in lex["nouns_by_lower"]:
            return False
        if any(uml in low for uml in ("ä", "ö", "ü")) and low.endswith(("er", "e")):
            return True
        if low.endswith(("ziele", "probleme", "themen", "fragen", "aufgaben", "fehler", "wolken")):
            return True
        return False

    # Lowercase single word (verb / adjective / adverb)
    hpos = str((usage_meta or {}).get("headword_pos") or "").strip().lower()
    if hpos == "adjective":
        if low in lex["adjs"] or low in _BASE_WORDS_ENDING_IN_ER or low in _BASE_WORDS_ENDING_IN_E or low in _BASE_WORDS_ENDING_IN_T:
            return False
        if low.endswith(("er", "e", "es", "en", "em", "ste", "sten", "stes", "stem", "ster")):
            return True
        return False

    if low in lex["verbs"] or low in lex["adjs"]:
        # Careful: declined adjectives like "neuen", "malerischen" end in -en!
        if low.endswith("en") and len(low) >= 5:
            stem = low[:-2]
            if stem in lex["adjs"] or re.search(r"(?:isch|lich|ig|haft|los|voll|bar|sam|er|st)$", stem):
                return True
        return False

    if low.endswith(("en", "ern", "eln")):
        if len(low) >= 5:
            stem = low[:-2]
            if stem in lex["adjs"] or re.search(r"(?:isch|lich|haft|los|voll|bar|sam)$", stem):
                return True
        return False

    if low.endswith("e") and low not in _BASE_WORDS_ENDING_IN_E and len(low) >= 4:
        return True
    if low.endswith("st") and not low.endswith(("ist", "ast", "ost", "ust", "est")) and len(low) >= 4:
        return True
    if low.endswith(("te", "ten", "test", "tet")) and low not in _BASE_WORDS_ENDING_IN_T and len(low) >= 5:
        return True
    if low.endswith("t") and low not in _BASE_WORDS_ENDING_IN_T and not low.endswith(("ent", "ant", "ekt", "akt", "ikt", "aft", "oft", "icht", "echt", "ast", "ist", "ost", "ust", "ort", "art", "ert")) and len(low) >= 4:
        return True
    if low.endswith("elt") and not low.startswith("ge") and low != "doppelt" and len(low) >= 5:
        return True
    if low.endswith(("er", "es", "em")) and low not in _BASE_WORDS_ENDING_IN_ER and len(low) >= 5:
        # Avoid flagging base -er/-es nouns/adverbs unless comparative/adjective suffix pattern
        if low.endswith(("erer", "eres", "erem", "ischer", "liches", "haftes", "tiges", "iger")):
            return True
    return False


def normalize_german_lemma_local(
    raw_text: str,
    *,
    resolved_word: str = "",
    lemma_hint: str = "",
    arabic_meaning: str = "",
) -> Dict[str, Any]:
    """
    Fast 0ms deterministic German lemma normalizer.
    Never guesses blindly; flags `looks_inflected=True` when unsure so non-blocking
    Groq background refinement can resolve ambiguous cases after HTTP 200.
    """
    clean, _ = strip_case_suffix_and_infer_case(raw_text)
    if not clean:
        return {
            "base_word": "",
            "surface_form": "",
            "base_arabic": arabic_meaning,
            "normalized": False,
            "looks_inflected": False,
            "reason": "empty",
        }

    # 1. Explicit lemma resolved by frontend (e.g., reader.html /api/translate/quick display_lemma)
    explicit, _ = strip_case_suffix_and_infer_case(resolved_word or lemma_hint)
    if explicit and "..." not in explicit and "…" not in explicit and not explicit.lower().startswith("vor|"):
        # Keep clean article if raw_text already had der/die/das + same singular noun
        if explicit.lower() != clean.lower():
            # If raw_text was "der/die/das X" and explicit stripped the article (just "X"), keep article
            if _strip_article(clean).lower() == explicit.lower() and re.match(r"^(?:der|die|das)\s+", clean, re.IGNORECASE):
                explicit = clean
            else:
                surf = "" if _strip_article(explicit).lower() == clean.lower() else clean
                canon_explicit = explicit
                # Protect vor-sich-hin phrase if surface clean already had it and explicit lost 'vor sich'
                if is_vor_sich_hin_expression(clean) and "vor sich" not in explicit.lower():
                    canon_explicit = clean
                    surf = ""
                next_ar_explicit = arabic_meaning
                idiom_ex_hit = lookup_german_idiom(canon_explicit)
                if idiom_ex_hit and (
                    not next_ar_explicit
                    or is_poisoned_literal_translation(canon_explicit, next_ar_explicit)
                    or is_poisoned_literal_translation(clean, next_ar_explicit)
                ):
                    if idiom_ex_hit.get("arabic"):
                        next_ar_explicit = str(idiom_ex_hit["arabic"])
                return {
                    "base_word": canon_explicit,
                    "surface_form": surf,
                    "base_arabic": next_ar_explicit,
                    "normalized": canon_explicit.lower() != clean.lower() or next_ar_explicit != arabic_meaning,
                    "looks_inflected": False,
                    "reason": "explicit_lemma",
                }

    clean_no_slash = clean.replace("/", "")
    tokens = clean_no_slash.split()

    # 2. Split separable verb notation: "schlägt ... aus" or "schlägt aus" -> "ausschlagen"
    if "..." in clean or "…" in clean:
        parts = [p for p in re.findall(r"[A-Za-zÄÖÜäöüß]+", clean) if p]
        if len(parts) == 2:
            joined_phrase = f"{parts[0].lower()} {parts[1].lower()}"
            if joined_phrase in _SPLIT_SEPARABLE_PHRASE_MAP:
                return {
                    "base_word": _SPLIT_SEPARABLE_PHRASE_MAP[joined_phrase],
                    "surface_form": clean,
                    "base_arabic": arabic_meaning,
                    "normalized": True,
                    "looks_inflected": False,
                    "reason": "split_separable",
                }
        return {
            "base_word": clean,
            "surface_form": "",
            "base_arabic": arabic_meaning,
            "normalized": False,
            "looks_inflected": True,
            "reason": "ellipsis_needs_ai",
        }

    if len(tokens) == 2 and clean_no_slash.lower() in _SPLIT_SEPARABLE_PHRASE_MAP:
        return {
            "base_word": _SPLIT_SEPARABLE_PHRASE_MAP[clean_no_slash.lower()],
            "surface_form": clean,
            "base_arabic": arabic_meaning,
            "normalized": True,
            "looks_inflected": False,
            "reason": "split_separable",
        }

    # 2b. Curated German idioms, Funktionsverbgefüge & vor-sich-hin phrases (0ms, heals poisoned literals)
    idiom_hit = lookup_german_idiom(clean)
    if idiom_hit:
        canon_form = str(idiom_hit.get("display_form") or clean).strip()
        surf_form = str(idiom_hit.get("surface_form") or "")
        curated_ar = str(idiom_hit.get("arabic") or "").strip()
        poisoned_ar = is_poisoned_literal_translation(clean, arabic_meaning) or is_poisoned_literal_translation(canon_form, arabic_meaning)
        if curated_ar and (not arabic_meaning or poisoned_ar):
            next_ar = curated_ar
        elif poisoned_ar:
            next_ar = ""
        else:
            next_ar = arabic_meaning
        return {
            "base_word": canon_form,
            "surface_form": surf_form,
            "base_arabic": next_ar,
            "normalized": (canon_form.lower() != clean.lower() or next_ar != arabic_meaning),
            "looks_inflected": False,
            "reason": "idiom_dict",
        }

    # 3. "die <PluralNoun>" -> singular with article (except plural-only)
    if len(tokens) == 2 and tokens[0].lower() in ("der", "die", "das"):
        nlow = tokens[1].lower()
        if nlow in _PLURAL_ONLY_NOUNS:
            pl_form = _PLURAL_ONLY_NOUNS[nlow]
            return {
                "base_word": pl_form,
                "surface_form": "",
                "base_arabic": arabic_meaning,
                "normalized": pl_form != clean,
                "looks_inflected": False,
                "reason": "plural_only",
            }
        if nlow in _NOUN_PLURAL_TO_SINGULAR:
            sing_art, base_ar_hint = _NOUN_PLURAL_TO_SINGULAR[nlow]
            next_ar = base_ar_hint if (not arabic_meaning or any(m in arabic_meaning for m in _COMPARATIVE_OR_PLURAL_AR_MARKERS)) else arabic_meaning
            return {
                "base_word": sing_art,
                "surface_form": clean,
                "base_arabic": next_ar,
                "normalized": True,
                "looks_inflected": False,
                "reason": "noun_plural_map",
            }
        return {
            "base_word": clean,
            "surface_form": "",
            "base_arabic": arabic_meaning,
            "normalized": False,
            "looks_inflected": looks_inflected_german(clean),
            "reason": "article_phrase",
        }

    # 4. "sich <verb>" -> "sich <infinitive>"
    if len(tokens) == 2 and tokens[0].lower() == "sich":
        v_norm = normalize_german_lemma_local(tokens[1])
        if v_norm["normalized"] and v_norm["base_word"]:
            base_v = _strip_article(v_norm["base_word"]).lower()
            return {
                "base_word": f"sich {base_v}",
                "surface_form": clean,
                "base_arabic": arabic_meaning,
                "normalized": True,
                "looks_inflected": False,
                "reason": "reflexive_verb",
            }
        return {
            "base_word": clean,
            "surface_form": "",
            "base_arabic": arabic_meaning,
            "normalized": False,
            "looks_inflected": looks_inflected_german(clean),
            "reason": "reflexive_intact",
        }

    # 5. Keep multi-word idioms, expressions, and sentences intact
    if len(tokens) >= 2 or any(ch in clean for ch in ".!?"):
        return {
            "base_word": clean,
            "surface_form": "",
            "base_arabic": arabic_meaning,
            "normalized": False,
            "looks_inflected": False,
            "reason": "multi_word_intact",
        }

    # Single word processing
    tok = tokens[0]
    low = tok.lower()
    lex = _load_local_lemma_lexicon()

    # 6. Plural-only nouns without article ("Eltern" -> "die Eltern")
    if low in _PLURAL_ONLY_NOUNS:
        pl_form = _PLURAL_ONLY_NOUNS[low]
        return {
            "base_word": pl_form,
            "surface_form": "",
            "base_arabic": arabic_meaning,
            "normalized": True,
            "looks_inflected": False,
            "reason": "plural_only",
        }

    # 7. Curated plural noun -> singular with article ("Blätter" -> "das Blatt")
    if low in _NOUN_PLURAL_TO_SINGULAR:
        sing_art, base_ar_hint = _NOUN_PLURAL_TO_SINGULAR[low]
        next_ar = base_ar_hint if (not arabic_meaning or any(m in arabic_meaning for m in _COMPARATIVE_OR_PLURAL_AR_MARKERS)) else arabic_meaning
        return {
            "base_word": sing_art,
            "surface_form": clean,
            "base_arabic": next_ar,
            "normalized": True,
            "looks_inflected": False,
            "reason": "noun_plural_map",
        }

    # 8. Curated irregular/comparative adjectives ("zarter" -> "zart", "höher" -> "hoch")
    if low in _IRREGULAR_ADJ_FORMS:
        base_adj, base_ar_hint = _IRREGULAR_ADJ_FORMS[low]
        next_ar = base_ar_hint if (not arabic_meaning or any(m in arabic_meaning for m in _COMPARATIVE_OR_PLURAL_AR_MARKERS)) else arabic_meaning
        return {
            "base_word": base_adj,
            "surface_form": clean if base_adj.lower() != low else "",
            "base_arabic": next_ar,
            "normalized": base_adj.lower() != low,
            "looks_inflected": False,
            "reason": "adj_irregular_map",
        }

    # 9. Curated irregular/common verb forms ("ging" -> "gehen", "kuschelt" -> "kuscheln")
    if low in _IRREGULAR_VERB_FORMS:
        base_v = _IRREGULAR_VERB_FORMS[low]
        return {
            "base_word": base_v,
            "surface_form": clean if base_v.lower() != low else "",
            "base_arabic": arabic_meaning,
            "normalized": base_v.lower() != low,
            "looks_inflected": False,
            "reason": "verb_irregular_map",
        }

    # 10. Local German Coach SQLite caches (word_meanings_cache / context_word_translations)
    cached_gw, cached_ar = _lookup_coach_local_sqlite(clean)
    if cached_gw and cached_gw.lower() != low:
        surf = "" if _strip_article(cached_gw).lower() == low else clean
        return {
            "base_word": cached_gw,
            "surface_form": surf,
            "base_arabic": arabic_meaning or cached_ar,
            "normalized": True,
            "looks_inflected": False,
            "reason": "coach_sqlite_cache",
        }

    # 11. Already a known base form (keep intact, or add known article for singular noun if in lexicon)
    if low in lex["verbs"]:
        # Guard against declined adjective matching -en verb (e.g. "neuen" -> "neu")
        if low.endswith("en") and low[:-2] in lex["adjs"]:
            return {
                "base_word": low[:-2],
                "surface_form": clean,
                "base_arabic": arabic_meaning,
                "normalized": True,
                "looks_inflected": False,
                "reason": "adj_inflection_rule",
            }
        return {
            "base_word": clean,
            "surface_form": "",
            "base_arabic": arabic_meaning,
            "normalized": False,
            "looks_inflected": False,
            "reason": "known_base_verb",
        }

    if low in lex["adjs"]:
        return {
            "base_word": clean,
            "surface_form": "",
            "base_arabic": arabic_meaning,
            "normalized": False,
            "looks_inflected": False,
            "reason": "known_base_adj",
        }

    # 12. Deterministic regular inflection rules validated against local dictionary
    if tok[:1].islower():
        # Regular -elt verb without ge- (e.g. kuschelt -> kuscheln)
        if low.endswith("elt") and not low.startswith("ge") and low != "doppelt" and len(low) >= 5:
            cand = f"{low[:-1]}n"
            return {
                "base_word": cand,
                "surface_form": clean,
                "base_arabic": arabic_meaning,
                "normalized": True,
                "looks_inflected": False,
                "reason": "verb_elt_rule",
            }

        # Verb conjugations validated against known infinitives
        verb_cands: List[str] = []
        for suf in ("test", "tet", "ten", "te", "est", "st", "et", "t", "e"):
            if low.endswith(suf) and len(low) - len(suf) >= 3:
                stem = low[:-len(suf)]
                verb_cands.extend([f"{stem}en", f"{stem}n"])
        for vc in verb_cands:
            if vc in lex["verbs"]:
                return {
                    "base_word": vc,
                    "surface_form": clean,
                    "base_arabic": arabic_meaning,
                    "normalized": True,
                    "looks_inflected": False,
                    "reason": "verb_lexicon_rule",
                }

        # Adjective inflections validated against known base adjectives
        adj_cands: List[str] = []
        for suf in ("erem", "eren", "eres", "erer", "ere", "sten", "stem", "stes", "ster", "ste", "em", "en", "er", "es", "e"):
            if low.endswith(suf) and len(low) - len(suf) >= 3:
                stem = low[:-len(suf)]
                adj_cands.append(stem)
                if stem.endswith("el"):
                    adj_cands.append(f"{stem[:-2]}le")
        for ac in adj_cands:
            if ac in lex["adjs"]:
                return {
                    "base_word": ac,
                    "surface_form": clean,
                    "base_arabic": arabic_meaning,
                    "normalized": True,
                    "looks_inflected": False,
                    "reason": "adj_lexicon_rule",
                }

    # If still unknown and looks inflected, return clean unchanged and flag for background Groq
    return {
        "base_word": clean,
        "surface_form": "",
        "base_arabic": arabic_meaning,
        "normalized": False,
        "looks_inflected": looks_inflected_german(clean),
        "reason": "unchanged",
    }


def _strip_json_fences(raw: str) -> str:
    txt = re.sub(r"<think>.*?</think>", "", str(raw or ""), flags=re.S | re.I).strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt, flags=re.I)
        txt = re.sub(r"\s*```$", "", txt)
    return txt.strip()


def _post_groq_json(messages: List[Dict[str, str]], *, temperature: float = 0.2, timeout_sec: float = 18.0) -> Dict[str, Any]:
    """Calls Groq OpenAI-compatible JSON endpoint with rate-limit header awareness & active model rotation (ZERO Gemini)."""
    api_key = resolve_groq_api_key()
    if not api_key:
        raise ClipEnrichError("مفتاح Groq غير مضبوط في ملف البيئة (.env).", status_code=503)

    models_order = _resolve_clip_models()
    # Keep module constant in sync for diagnostics
    if models_order != GROQ_FALLBACK_MODELS:
        GROQ_FALLBACK_MODELS[:] = models_order

    try:
        return post_groq_chat_json(
            api_key,
            messages,
            models=models_order,
            temperature=temperature,
            timeout_sec=timeout_sec,
            max_tokens=2800,
            min_tokens_headroom=1400,
            max_inline_wait_sec=16.0,
        )
    except GroqCallError as ge:
        raise ClipEnrichError(
            str(ge),
            status_code=ge.status_code,
            retry_after_sec=ge.retry_after_sec,
            limit_type=ge.limit_type,
        )


def call_groq_lemma_normalize(raw_text: str, current_arabic: str = "") -> Optional[Dict[str, str]]:
    """Lightweight Groq call to normalize an unknown inflected clip in background."""
    clean = " ".join(str(raw_text or "").split()).strip()
    if not clean:
        return None
    idiom_hit = lookup_german_idiom(clean)
    if idiom_hit:
        base_w = str(idiom_hit.get("display_form") or clean).strip()
        curated_ar = str(idiom_hit.get("arabic") or "").strip()
        poisoned = is_poisoned_literal_translation(clean, current_arabic)
        return {
            "base_word": base_w,
            "base_arabic": curated_ar or ("" if poisoned else current_arabic),
        }
    sys_prompt = (
        "You are a precise German-Arabic lexicographer. "
        "Convert a German word or expression to its standard German dictionary citation form (lemma) "
        "and return ONLY valid JSON."
    )
    user_prompt = (
        f'Input German text: "{clean}"\n'
        f'Current Arabic meaning: "{current_arabic}"\n\n'
        "Rules for base_word:\n"
        "- Verbs -> Infinitive (e.g. kuschelt -> kuscheln, schlägt ... aus -> ausschlagen, ging -> gehen).\n"
        "- Adjectives/Adverbs -> Base uninflected positive form (e.g. zarter -> zart, schnellen -> schnell, höher -> hoch).\n"
        "- Nouns -> Singular with definite article der/die/das (e.g. Blätter -> das Blatt), EXCEPT true plural-only nouns (die Eltern, die Ferien, die Leute, die Kosten).\n"
        "- Multi-word idioms & 'vor sich hin + Verb' -> translate IDIOMATICALLY (NOT literally!) and keep the full phrase intact (never split with '|').\n"
        'Return JSON: {"base_word": "...", "base_arabic": "concise Arabic matching base_word", "changed": true|false}'
    )
    try:
        parsed = _post_groq_json(
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
            timeout_sec=8.0,
        )
        base_w = _clean_resolved_lemma(str(parsed.get("base_word") or ""))
        if is_vor_sich_hin_expression(clean) and ("vor|" in base_w.lower() or "vor sich" not in base_w.lower()):
            base_w = clean
        base_ar = " ".join(str(parsed.get("base_arabic") or "").split()).strip()
        if not base_w or len(base_w) > 120:
            return None
        if base_ar and is_poisoned_literal_translation(clean, base_ar):
            base_ar = ""
        return {
            "base_word": base_w,
            "base_arabic": base_ar or ("" if is_poisoned_literal_translation(clean, current_arabic) else current_arabic),
        }
    except Exception as exc:
        logger.debug("Background Groq lemma normalize skipped for %r: %s", clean, exc)
        return None


def _normalize_register_to_code(raw_reg: Any) -> str:
    s = str(raw_reg or "").strip().lower()
    if "شارع" in s and "عمل" in s:
        return "both"
    if "شارع" in s or s in ("street", "casual", "daily", "colloquial"):
        return "street"
    if "عمل" in s or s in ("work", "formal", "business", "official", "literary", "technical"):
        return "work"
    return "both"


def _register_ar_label(code: str) -> str:
    if code == "street":
        return "شارع"
    if code == "work":
        return "عمل"
    return "شارع وعمل"


def _build_safe_usage_meta(
    raw_usage: Any,
    *,
    base_word: str,
    pos: str,
    example_de: str,
    example_ar: str,
) -> Optional[Dict[str, Any]]:
    """Builds strict Schema v7 usage_meta, falling back safely to original_is_natural if swap fails validation."""
    base_dict: Dict[str, Any] = dict(raw_usage) if isinstance(raw_usage, dict) else {}
    base_dict.setdefault("frequency", "medium")
    base_dict.setdefault("context", "street")
    if not str(base_dict.get("spoken_note") or "").strip():
        base_dict["spoken_note"] = "تعبير ألماني شائع في الاستخدام اليومي"
    base_dict["quick_example"] = example_de
    base_dict["quick_example_ar"] = example_ar
    base_dict["headword_pos"] = pos if pos in VALID_POS else infer_headword_pos(base_word)

    normed = normalize_usage_meta(base_dict, base_word)
    if normed:
        return normed

    # Retry stripped to original_is_natural with clean Arabic note
    fallback_dict = {
        "frequency": base_dict.get("frequency", "medium"),
        "context": base_dict.get("context", "street"),
        "headword_usage_pct": base_dict.get("headword_usage_pct") or 78,
        "spoken_note": "تعبير ألماني واضح ومفيد في المحادثة",
        "quick_example": example_de,
        "quick_example_ar": example_ar,
        "headword_pos": base_dict["headword_pos"],
        "street_mode": "original_is_natural",
    }
    return normalize_usage_meta(fallback_dict, base_word)


def _normalize_extra_meanings_ar(raw_extra: Any, base_arabic: str) -> List[str]:
    """Sanitizes 1-3 distinct extra Arabic meanings without duplicating base_arabic."""
    if isinstance(raw_extra, str):
        candidates = [p.strip() for p in re.split(r"[•،؛\n]+", raw_extra) if p.strip()]
    elif isinstance(raw_extra, list):
        candidates = [str(x or "").strip() for x in raw_extra]
    else:
        return []

    base_clean = " ".join(str(base_arabic or "").split()).strip()
    seen_norm = set()
    if base_clean:
        seen_norm.add(base_clean.lower())
        for seg in re.split(r"\s*/\s*", base_clean):
            seg_c = seg.strip().lower()
            if seg_c:
                seen_norm.add(seg_c)

    out: List[str] = []
    for raw_item in candidates:
        cleaned = _localize_arabic_terms(" ".join(raw_item.split()).strip())
        if not cleaned or cleaned.lower() in {"null", "none", "n/a", "-"}:
            continue
        if not has_arabic_chars(cleaned) or has_foreign_script(cleaned) or _ENGLISH_LEAK_RE.search(cleaned):
            continue
        words = cleaned.split()
        if len(words) > 8:
            cleaned = " ".join(words[:8])
        low = cleaned.lower()
        if low in seen_norm:
            continue
        seen_norm.add(low)
        out.append(cleaned)
        if len(out) >= 3:
            break
    return out


def _normalize_synonym_multi_arabic(raw_val: Any, fallback_ar: str) -> str:
    """Preserves up to 3 common Arabic meanings separated by ' / ' for a synonym."""
    s = _localize_arabic_terms(" ".join(str(raw_val or "").split()).strip())
    if not s or not has_arabic_chars(s) or has_foreign_script(s) or _ENGLISH_LEAK_RE.search(s):
        return fallback_ar
    parts = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\s*/\s*", s)]
    uniq: List[str] = []
    seen = set()
    for p in parts:
        if not p or not has_arabic_chars(p) or has_foreign_script(p):
            continue
        low = p.lower()
        if low in seen:
            continue
        seen.add(low)
        uniq.append(p)
        if len(uniq) >= 3:
            break
    joined = " / ".join(uniq) if uniq else s
    words = joined.split()
    if len(words) > 16:
        joined = " ".join(words[:16])
    return joined or fallback_ar


def _finalize_rich_clip_payload(
    parsed: Dict[str, Any],
    *,
    clean_input: str,
    inferred_case: str = "",
    current_arabic: str = "",
    surface_form: str = "",
    context_sentence: str = "",
    pronominal_note: str = "",
) -> Dict[str, Any]:
    """Normalizes and validates a parsed Groq rich-card dict with deterministic idiom & anti-poisoning guardrails."""
    clean_ctx = " ".join(str(context_sentence or "").split()).strip()[:800]
    clean_pnote = " ".join(str(pronominal_note or "").split()).strip()
    is_prep_verb = is_prepositional_verb_phrase(clean_input)
    idiom_hit = lookup_german_idiom(clean_input)
    local_info = normalize_german_lemma_local(clean_input)
    hint_base = clean_input if is_prep_verb else (local_info["base_word"] or clean_input)

    raw_base_word, parsed_case = strip_case_suffix_and_infer_case(
        str(parsed.get("base_word") or hint_base or clean_input),
        explicit_case=inferred_case,
    )
    base_word = raw_base_word or hint_base or clean_input
    effective_case_tag = inferred_case or parsed_case

    # Deterministic Guardrail 1: never strip preposition from a prepositional verb or revert to wo-/da- surface_form
    if is_prep_verb:
        clean_low = clean_input.lower()
        base_low = base_word.lower()
        surf_low = surface_form.strip().lower()
        input_verb_part = clean_low.rsplit(" ", 1)[0]
        if (
            base_low == surf_low
            or base_low == input_verb_part
            or base_low.startswith(("wor", "dar", "wom", "dam", "wof", "daf", "wov", "dav", "woz", "daz", "won", "dan", "wob", "dab"))
            or (len(base_word.split()) < len(clean_input.split()))
        ):
            base_word = clean_input
            base_word, effective_case_tag = strip_case_suffix_and_infer_case(base_word, explicit_case=effective_case_tag)

    # Deterministic Guardrail 2: keep German idioms / 'vor sich hin + Verb' intact (never split into 'vor|...')
    if idiom_hit or is_idiomatic_german_expression(clean_input):
        if "vor|" in base_word.lower() or (
            is_vor_sich_hin_expression(clean_input) and "vor sich" not in base_word.lower()
        ):
            base_word = str((idiom_hit or {}).get("display_form") or clean_input).strip()

    parsed_base_ar = _localize_arabic_terms(" ".join(str(parsed.get("base_arabic") or "").split()).strip())
    if parsed_base_ar and (
        is_poisoned_literal_translation(base_word, parsed_base_ar)
        or is_poisoned_literal_translation(clean_input, parsed_base_ar)
    ):
        parsed_base_ar = ""

    cur_ar_clean = " ".join(str(current_arabic or "").split()).strip()
    if cur_ar_clean and (
        is_poisoned_literal_translation(base_word, cur_ar_clean)
        or is_poisoned_literal_translation(clean_input, cur_ar_clean)
    ):
        cur_ar_clean = ""

    if parsed_base_ar and has_arabic_chars(parsed_base_ar):
        base_arabic = parsed_base_ar
    elif idiom_hit and idiom_hit.get("arabic"):
        base_arabic = str(idiom_hit["arabic"])
    elif cur_ar_clean:
        base_arabic = cur_ar_clean
    else:
        raise ClipEnrichError("النموذج أرجع ترجمة حرفية غير دقيقة، جاري إعادة التدقيق.", status_code=502)

    raw_extra_ar = parsed.get("extra_meanings_ar")
    extra_meanings_ar = _normalize_extra_meanings_ar(raw_extra_ar, base_arabic)
    if not extra_meanings_ar and idiom_hit and idiom_hit.get("extra_meanings_ar"):
        extra_meanings_ar = _normalize_extra_meanings_ar(idiom_hit["extra_meanings_ar"], base_arabic)

    pos = str(parsed.get("pos") or "").strip().lower()
    if pos == "adverb":
        pos = "adjective"
    if pos not in VALID_POS:
        pos = infer_headword_pos(base_word)

    grammar_note = " ".join(str(parsed.get("grammar_note") or "").split()).strip()
    if idiom_hit and (
        not grammar_note
        or is_poisoned_literal_translation(base_word, grammar_note)
        or is_poisoned_literal_translation(clean_input, grammar_note)
    ):
        grammar_note = str(idiom_hit.get("grammar_note") or grammar_note)
    if is_prep_verb and (effective_case_tag or clean_pnote):
        parts_note: List[str] = []
        if effective_case_tag and effective_case_tag.replace(" ", "") not in grammar_note.replace(" ", "") and (
            ("Dativ" not in grammar_note and effective_case_tag == "+ D")
            or ("Akkusativ" not in grammar_note and effective_case_tag == "+ A")
            or ("Genitiv" not in grammar_note and effective_case_tag == "+ G")
        ):
            case_name = {"+ D": "+ Dativ", "+ A": "+ Akkusativ", "+ G": "+ Genitiv"}.get(effective_case_tag, effective_case_tag)
            parts_note.append(case_name)
        if clean_pnote and clean_pnote.lower() not in grammar_note.lower():
            parts_note.append(clean_pnote)
        if parts_note:
            prefix_note = " • ".join(parts_note)
            grammar_note = f"{prefix_note} • {grammar_note}" if grammar_note else prefix_note

    example_de = " ".join(str(parsed.get("example_de") or "").split()).strip()
    example_ar = " ".join(str(parsed.get("example_ar") or "").split()).strip()
    if idiom_hit and idiom_hit.get("example_de") and idiom_hit.get("example_ar") and (
        not example_de
        or not example_ar
        or is_poisoned_literal_translation(base_word, example_ar)
        or is_poisoned_literal_translation(clean_input, example_ar)
    ):
        example_de = str(idiom_hit["example_de"])
        example_ar = str(idiom_hit["example_ar"])
    if not example_de or has_foreign_script(example_de):
        example_de = f"Wir verwenden {base_word} heute im Gespräch."
    if not example_ar or not has_arabic_chars(example_ar):
        example_ar = f"نستخدم التعبير {base_word} اليوم في المحادثة."

    # Normalize synonyms into both string list + Schema v3 synonym_meta + rich_card synonyms
    raw_syns = parsed.get("synonyms") if isinstance(parsed.get("synonyms"), list) else []
    syn_words: List[str] = []
    raw_meta_candidates: List[Dict[str, Any]] = []
    rich_synonyms: List[Dict[str, Any]] = []
    seen_syns = set()

    for entry in raw_syns:
        if isinstance(entry, str):
            w = _clean_resolved_lemma(entry)
            if not w or w.lower() in seen_syns or w.lower() == base_word.lower():
                continue
            seen_syns.add(w.lower())
            syn_words.append(w)
            rich_synonyms.append({
                "word": w,
                "arabic": "",
                "nuance_ar": "مرادف قريب في المعنى",
                "similarity_pct": 78,
                "fit": "other_context",
                "register": "شارع وعمل",
            })
            continue
        if not isinstance(entry, dict):
            continue
        w = _clean_resolved_lemma(str(entry.get("word") or entry.get("synonym") or ""))
        if not w or w.lower() in seen_syns or w.lower() == base_word.lower():
            continue
        seen_syns.add(w.lower())

        ar_s = _normalize_synonym_multi_arabic(
            entry.get("arabic") or entry.get("meaning_ar"),
            base_arabic or "مرادف",
        )
        nuance_s = " ".join(str(entry.get("nuance_ar") or entry.get("diff_ar") or "").split()).strip()
        if not nuance_s or not has_arabic_chars(nuance_s):
            nuance_s = "يُستخدم بمعنى مقارب حسب السياق"

        try:
            pct = int(round(float(entry.get("similarity_pct") or entry.get("match_pct") or 78)))
        except Exception:
            pct = 78
        pct = max(55, min(95, pct))

        reg_code = _normalize_register_to_code(entry.get("register"))
        reg_ar = _register_ar_label(reg_code)
        fit_raw = str(entry.get("fit") or "").strip().lower()
        fits_flag = fit_raw in ("fits_here", "true", "yes", "swap") or bool(entry.get("fits_main_sentence"))

        sw_de = " ".join(str(entry.get("swapped_example") or "").split()).strip()
        sw_ar = " ".join(str(entry.get("swapped_example_ar") or "").split()).strip()
        own_de = " ".join(str(entry.get("own_example") or "").split()).strip()
        own_ar = " ".join(str(entry.get("own_example_ar") or "").split()).strip()
        if not own_de and sw_de:
            own_de = sw_de
            own_ar = sw_ar
        if not own_de:
            own_de = f"Man kann hier auch {w} sagen."
            own_ar = f"يمكن هنا أيضاً قول {ar_s}."
        if not own_ar or not has_arabic_chars(own_ar):
            own_ar = example_ar

        syn_words.append(w)
        raw_meta_candidates.append({
            "word": w,
            "meaning_ar": ar_s,
            "when_short_ar": " ".join(nuance_s.split()[:6]),
            "pos": pos,
            "same_pos": True,
            "match_pct": pct,
            "register": reg_code,
            "fits_main_sentence": fits_flag,
            "swapped_example": sw_de if fits_flag else None,
            "swapped_example_ar": sw_ar if fits_flag else None,
            "own_example": own_de,
            "own_example_ar": own_ar,
            "diff_ar": nuance_s,
        })
        rich_synonyms.append({
            "word": w,
            "arabic": ar_s,
            "nuance_ar": nuance_s,
            "similarity_pct": pct,
            "fit": "fits_here" if fits_flag else "other_context",
            "register": reg_ar,
            "register_code": reg_code,
            "swapped_example": sw_de if fits_flag else None,
            "swapped_example_ar": sw_ar if fits_flag else None,
            "own_example": own_de,
            "own_example_ar": own_ar,
        })

    if not syn_words and idiom_hit and idiom_hit.get("synonyms"):
        for w_fb in idiom_hit["synonyms"][:3]:
            w_clean = _clean_resolved_lemma(str(w_fb))
            if not w_clean or w_clean.lower() in seen_syns or w_clean.lower() == base_word.lower():
                continue
            seen_syns.add(w_clean.lower())
            syn_words.append(w_clean)
            own_de = f"Man kann auch sagen: {w_clean}."
            own_ar = f"يمكن أيضاً قول: {base_arabic}."
            raw_meta_candidates.append({
                "word": w_clean,
                "meaning_ar": base_arabic,
                "when_short_ar": "مرادف اصطلاحي قريب",
                "pos": pos,
                "same_pos": True,
                "match_pct": 82,
                "register": "both",
                "fits_main_sentence": False,
                "swapped_example": None,
                "swapped_example_ar": None,
                "own_example": own_de,
                "own_example_ar": own_ar,
                "diff_ar": "مرادف اصطلاحي قريب في المعنى",
            })
            rich_synonyms.append({
                "word": w_clean,
                "arabic": base_arabic,
                "nuance_ar": "مرادف اصطلاحي قريب في المعنى",
                "similarity_pct": 82,
                "fit": "other_context",
                "register": "شارع وعمل",
                "register_code": "both",
                "swapped_example": None,
                "swapped_example_ar": None,
                "own_example": own_de,
                "own_example_ar": own_ar,
            })

    if not syn_words:
        raise ClipEnrichError("لم يتم إرجاع مرادفات صالحة من النموذج، حاول مجدداً.", status_code=502)

    syn_words = syn_words[:4]
    rich_synonyms = rich_synonyms[:4]
    raw_meta_candidates = raw_meta_candidates[:4]

    normed_syn_meta = normalize_synonym_meta_list(
        raw_meta_candidates,
        syn_words,
        headword=base_word,
        headword_pos=pos,
        quick_example=example_de,
    )
    if not normed_syn_meta:
        relaxed_candidates = []
        for c in raw_meta_candidates:
            rc = dict(c)
            rc["fits_main_sentence"] = False
            rc["swapped_example"] = None
            rc["swapped_example_ar"] = None
            relaxed_candidates.append(rc)
        normed_syn_meta = normalize_synonym_meta_list(
            relaxed_candidates,
            syn_words,
            headword=base_word,
            headword_pos=pos,
            quick_example=example_de,
        )

    if normed_syn_meta and is_synonym_meta_valid(
        normed_syn_meta,
        syn_words,
        headword=base_word,
        headword_pos=pos,
        quick_example=example_de,
    ):
        by_w = {m["word"].lower(): m for m in normed_syn_meta}
        for rs in rich_synonyms:
            m = by_w.get(rs["word"].lower())
            if m:
                if m.get("meaning_ar"):
                    rs["arabic"] = m["meaning_ar"]
                rs["fit"] = "fits_here" if m.get("fits_main_sentence") else "other_context"
                rs["swapped_example"] = m.get("swapped_example")
                rs["swapped_example_ar"] = m.get("swapped_example_ar")
                rs["own_example"] = m.get("own_example")
                rs["own_example_ar"] = m.get("own_example_ar")
    else:
        normed_syn_meta = None

    raw_usage = dict(parsed.get("usage_meta")) if isinstance(parsed.get("usage_meta"), dict) else {}
    if parsed.get("frequency_pct") is not None and "headword_usage_pct" not in raw_usage:
        try:
            raw_usage["headword_usage_pct"] = max(10, min(98, int(round(float(parsed.get("frequency_pct"))))))
        except Exception:
            pass
    if parsed.get("register") and "context" not in raw_usage:
        reg_c = _normalize_register_to_code(parsed.get("register"))
        raw_usage["context"] = "work" if reg_c == "work" else "street"

    usage_meta = _build_safe_usage_meta(
        raw_usage,
        base_word=base_word,
        pos=pos,
        example_de=example_de,
        example_ar=example_ar,
    )

    freq_label_default = {
        "daily": "🟢 يومي",
        "medium": "🔵 متداول",
        "rare": "🟣 نادر",
    }.get(str((usage_meta or {}).get("frequency") or "medium"), "🔵 متداول")
    frequency_label = " ".join(str(parsed.get("frequency_label") or freq_label_default).split()).strip()
    try:
        frequency_pct = int(round(float(parsed.get("frequency_pct") or (usage_meta or {}).get("headword_usage_pct") or 80)))
    except Exception:
        frequency_pct = 80
    frequency_pct = max(10, min(98, frequency_pct))
    register_label = _register_ar_label(
        _normalize_register_to_code(parsed.get("register") or (usage_meta or {}).get("context") or "both")
    )

    prep_meta = normalize_preposition_meta(parsed.get("preposition_meta"), base_word)
    if not prep_meta:
        prep_meta = lookup_known_preposition(base_word)

    # Extra graded A1-C1 examples
    extra_examples: List[Dict[str, str]] = []
    raw_extra = parsed.get("extra_examples") if isinstance(parsed.get("extra_examples"), list) else []
    seen_levels = set()
    for idx, ex in enumerate(raw_extra):
        if not isinstance(ex, dict):
            continue
        de = " ".join(str(ex.get("de") or ex.get("german") or "").split()).strip()
        ar = " ".join(str(ex.get("ar") or ex.get("arabic") or "").split()).strip()
        if not de:
            continue
        lvl = str(ex.get("level") or ex.get("tag") or VALID_CEFR_LEVELS[min(idx, 4)]).strip().upper()
        if lvl not in VALID_CEFR_LEVELS:
            lvl = VALID_CEFR_LEVELS[min(idx, 4)]
        if lvl in seen_levels:
            continue
        seen_levels.add(lvl)
        extra_examples.append({"level": lvl, "tag": lvl, "de": de, "ar": ar})

    examples_payload: List[Dict[str, str]] = [{"tag": "مثال أساسي", "de": example_de, "ar": example_ar}]
    for ex in extra_examples:
        if ex["de"].lower() != example_de.lower():
            examples_payload.append({"tag": ex["level"], "level": ex["level"], "de": ex["de"], "ar": ex["ar"]})

    # Compute surface_form cleanly: preserve original book form if different stem/inflection
    next_surface = surface_form.strip()
    if not next_surface and clean_input.lower() != base_word.lower():
        if _strip_article(base_word).lower() != clean_input.lower():
            next_surface = clean_input

    rich_card = {
        "schema_version": 2,
        "schema_v": 2,
        "multi_meaning_audited": True,
        "base_word": base_word,
        "base_arabic": base_arabic,
        "extra_meanings_ar": extra_meanings_ar,
        "surface_form": next_surface,
        "case_tag": effective_case_tag,
        "pronominal_note": clean_pnote,
        "context_sentence": clean_ctx,
        "pos": pos,
        "grammar_note": grammar_note,
        "frequency_label": frequency_label,
        "frequency_pct": frequency_pct,
        "register": register_label,
        "example_de": example_de,
        "example_ar": example_ar,
        "synonyms": rich_synonyms,
        "extra_examples": extra_examples,
    }

    return {
        "base_word": base_word,
        "base_arabic": base_arabic,
        "extra_meanings_ar": extra_meanings_ar,
        "surface_form": next_surface,
        "case_tag": effective_case_tag,
        "pronominal_note": clean_pnote,
        "context_sentence": clean_ctx,
        "grammar_explanation": grammar_note,
        "examples": examples_payload,
        "synonyms": syn_words,
        "synonym_meta": normed_syn_meta,
        "usage_meta": usage_meta,
        "preposition_meta": prep_meta,
        "rich_card": rich_card,
    }


def enrich_clip_rich_with_groq(
    clip_text: str,
    *,
    current_arabic: str = "",
    surface_form: str = "",
    context_sentence: str = "",
    case_tag: str = "",
    pronominal_note: str = "",
) -> Dict[str, Any]:
    """
    Normalizes a clip to its German dictionary base form and generates full rich-card data
    strictly via active Groq models (ZERO Gemini). Anti-poisoning: NEVER sends current_arabic.
    """
    clean_input, inferred_case = strip_case_suffix_and_infer_case(clip_text, explicit_case=case_tag)
    if not clean_input:
        raise ValueError("Clip text cannot be empty.")

    clean_ctx = " ".join(str(context_sentence or "").split()).strip()[:800]
    clean_pnote = " ".join(str(pronominal_note or "").split()).strip()
    is_prep_verb = is_prepositional_verb_phrase(clean_input)
    local_info = normalize_german_lemma_local(clean_input)
    hint_base = clean_input if is_prep_verb else (local_info["base_word"] or clean_input)

    system_prompt = (
        "Du bist ein hochpräziser DACH-Deutsch-Muttersprachler und arabisch-deutscher Lexikograf.\n"
        "Deine Aufgabe: Analysiere das deutsche Wort/den Ausdruck unabhängig und streng lexikografisch, "
        "normalisiere es auf seine exakte deutsche Grundform (Lemma), liefere die präzise arabische Hauptbedeutung "
        "PLUS genuine weitere arabische Bedeutungen (extra_meanings_ar), ein 100% natürliches Beispiel samt exakter "
        "arabischer Übersetzung, 2 bis 3 echte deutsche Synonyme jeweils mit mehrfachen arabischen Bedeutungen (' / '), "
        "Grammatiknotiz, Häufigkeits-Metadaten und 5 gestufte Beispiele (A1-C1).\n"
        "WICHTIG (Anti-Verfälschung): Rate niemals wörtlich oder ungenau ('verdanken' -> 'يدين بالفضل لـ', NIEMALS 'يعتمد على'!; "
        "'vor sich hinarbeiten' / 'vor sich hin arbeiten' -> 'يعمل في صمت بمفرده', NIEMALS 'العمل تجاه نفسك' oder 'يعمل مقدمًا'!).\n"
        "Antworte AUSSCHLIESSLICH mit validem JSON."
    )

    prep_verb_rule = (
        "   - PRÄPOSITIONALVERBEN (STRENG!): Wenn die Eingabe ein deutsches Präpositionalverb ist "
        "(z.B. 'leiden an', 'sprechen über', 'denken an', 'sich interessieren für', 'abhängen von', 'teilnehmen an'), "
        "BEHALTE base_word EXAKT als Verb + Präposition (z.B. 'leiden an' — NIEMALS die Präposition zu 'leiden' wegstreichen "
        "und NIEMALS zu 'woran'/'daran' zurückändern!). "
        "Schreibe Kasus + wo-/da-Form in grammar_note (z.B. '+ Dativ • السؤال: Woran? / الإشارة: daran • Perfekt: hat gelitten'), "
        "bilde example_de mit genau diesem Präpositionalverb ('leiden an') passend zum Kontextsatz, "
        "und liefere 2–3 deutsche Synonyme für GENAU DIESES Präpositionalverb (z.B. 'erkranken an', 'betroffen sein von', 'zu kämpfen haben mit') — NIEMALS Synonyme für 'woran'!\n"
    )
    idiom_rule = (
        "   - REDEWENDUNGEN & FUNKTIONSVERBGEFÜGE (STRENG!): Wenn die Eingabe eine Redewendung, ein 'vor sich hin + Verb'-Ausdruck "
        "(z.B. 'vor sich hinarbeiten', 'vor sich hin arbeiten', 'arbeitet vor sich hin', 'vor sich hinmurmeln') "
        "oder ein Funktionsverbgefüge (z.B. 'in Kauf nehmen', 'auf der Hand liegen', 'in Frage stellen', 'zur Verfügung stehen') ist: "
        "Übersetze IMMER idiomatisch (z.B. 'vor sich hinarbeiten' = 'يعمل في صمت بمفرده', 'auf der Hand liegen' = 'بديهي / واضح تماماً', "
        "'in Kauf nehmen' = 'يتقبّل أمراً سلبياً مضطراً'). Behalte die ganze Phrase als base_word (konjugiertes 'arbeitet vor sich hin' -> 'vor sich hin arbeiten'; "
        "NIEMALS in 'vor|hinarbeiten' zerlegen!) und liefere idiomatische Synonyme.\n"
    )

    user_prompt = (
        f'Gespeicherter deutscher Clip: "{clean_input}"\n'
        f'Lokaler Grundform-Hinweis: "{hint_base}"\n'
        f'Ursprüngliche Textform (falls vorhanden): "{surface_form}"\n'
        f'Kontextsatz aus dem Buch/Gespräch (falls vorhanden): "{clean_ctx}"\n'
        f'Kasus / wo-da-Hinweis (falls vorhanden): "{inferred_case} | {clean_pnote}"\n\n'
        "STRENGE REGELN:\n"
        "1) base_word (Grundform / Lemma):\n"
        + prep_verb_rule
        + idiom_rule
        + "   - Verben -> Infinitiv (z.B. kuschelt -> kuscheln, schlägt ... aus -> ausschlagen, ging -> gehen).\n"
        "   - Adjektive/Adverbien -> Unflektierte Grundform im Positiv (z.B. zarter -> zart, schnellen -> schnell, höher -> hoch).\n"
        "   - Nomen -> Singular mit bestimmtem Artikel der/die/das (z.B. Blätter -> das Blatt, Wolken -> die Wolke), "
        "AUSSER echte Pluralwörter wie die Eltern, die Ferien, die Leute, die Kosten.\n"
        "   - Tippfehler / abgeschnittene Formen sauber korrigieren (z.B. gefürchte -> gefürchtet / fürchten).\n"
        "2) base_arabic & extra_meanings_ar (MEHRFACH-BEDEUTUNGEN):\n"
        "   - base_arabic: Präzise, knappe arabische Hauptbedeutung (1–4 Wörter) streng aus korrekter deutsch-arabischer Lexikografie "
        "(z.B. verdanken -> 'يدين بالفضل لـ' NIEMALS 'يعتمد على'!; vor sich hinarbeiten -> 'يعمل في صمت بمفرده' NIEMALS 'العمل تجاه نفسك'!).\n"
        "   - extra_meanings_ar: Array mit 1 bis 3 wirklich geläufigen weiteren arabischen Bedeutungen/Entsprechungen für B2-Deutsch.\n"
        "3) grammar_note: Kurze hilfreiche Grammatiknotiz auf Deutsch/Arabisch.\n"
        "4) example_de & example_ar: Ein 100% grammatikalisch natürlicher deutscher Satz (6-14 Wörter) mit base_word + exakte arabische Übersetzung.\n"
        "5) synonyms: IMMER 2 bis 3 echte deutsche Synonyme in Grundform (oder passende Paraphrasen) — NIEMALS []!\n"
        "   Jedes Objekt: {word, arabic ('a / b'), nuance_ar, similarity_pct (60..95), fit ('fits_here'|'other_context'), "
        "register ('شارع'|'عمل'|'شارع وعمل'), swapped_example, swapped_example_ar, own_example, own_example_ar}.\n"
        "6) extra_examples: Genau 5 Sätze für A1, A2, B1, B2, C1 mit {level, de, ar}.\n"
        "7) frequency_label ('🟢 يومي'|'🔵 متداول'|'🟣 نادر'), frequency_pct (10..98), register, usage_meta, preposition_meta.\n\n"
        "Antworte mit genau diesem JSON-Schema:\n"
        "{\n"
        '  "base_word": "...",\n'
        '  "base_arabic": "...",\n'
        '  "extra_meanings_ar": ["...", "..."],\n'
        '  "pos": "noun|verb|adjective|phrase",\n'
        '  "grammar_note": "...",\n'
        '  "frequency_label": "🟢 يومي",\n'
        '  "frequency_pct": 85,\n'
        '  "register": "شارع وعمل",\n'
        '  "example_de": "...",\n'
        '  "example_ar": "...",\n'
        '  "synonyms": [\n'
        '    {"word": "...", "arabic": "المعنى الأول / المعنى الثاني", "nuance_ar": "...", "similarity_pct": 85, "fit": "fits_here", "register": "شارع وعمل", "swapped_example": "...", "swapped_example_ar": "...", "own_example": "...", "own_example_ar": "..."}\n'
        "  ],\n"
        '  "usage_meta": {"frequency": "daily", "context": "street", "headword_usage_pct": 85, "spoken_note": "...", "street_mode": "original_is_natural"},\n'
        '  "preposition_meta": {"has_preposition": false, "is_reflexive": false, "usage_mode": "direct_only", "items": [], "pattern_tip_ar": null},\n'
        '  "extra_examples": [\n'
        '    {"level": "A1", "de": "...", "ar": "..."},\n'
        '    {"level": "A2", "de": "...", "ar": "..."},\n'
        '    {"level": "B1", "de": "...", "ar": "..."},\n'
        '    {"level": "B2", "de": "...", "ar": "..."},\n'
        '    {"level": "C1", "de": "...", "ar": "..."}\n'
        "  ]\n"
        "}"
    )

    parsed = _post_groq_json(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.15,
        timeout_sec=22.0,
    )

    return _finalize_rich_clip_payload(
        parsed,
        clean_input=clean_input,
        inferred_case=inferred_case,
        current_arabic=current_arabic,
        surface_form=surface_form,
        context_sentence=clean_ctx,
        pronominal_note=clean_pnote,
    )


def enrich_clips_batch_with_groq(clips_batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Token-efficient bulk enrichment: audits and enriches up to ~4-5 clips in ONE Groq JSON call,
    cutting RPM/TPM usage ~4-5x while preserving per-card idiomatic & anti-poisoning guardrails.
    Anti-poisoning: NEVER sends stored Arabic meanings to Groq.
    """
    results_by_id: Dict[int, Dict[str, Any]] = {}
    errors_by_id: Dict[int, str] = {}
    prepared: List[Dict[str, Any]] = []
    seen_ids = set()

    for raw_clip in clips_batch or []:
        if not isinstance(raw_clip, dict):
            continue
        try:
            cid = int(raw_clip.get("id") or 0)
        except Exception:
            cid = 0
        if cid <= 0 or cid in seen_ids:
            continue
        seen_ids.add(cid)
        clean_input, inferred_case = strip_case_suffix_and_infer_case(
            str(raw_clip.get("text") or ""),
            explicit_case=str(raw_clip.get("case_tag") or "").strip(),
        )
        if not clean_input:
            errors_by_id[cid] = "Empty clip text"
            continue
        is_prep_verb = is_prepositional_verb_phrase(clean_input)
        local_info = normalize_german_lemma_local(clean_input)
        hint_base = clean_input if is_prep_verb else (local_info["base_word"] or clean_input)
        prepared.append({
            "id": cid,
            "clean_input": clean_input,
            "hint_base": hint_base,
            "inferred_case": inferred_case,
            "current_arabic": str(raw_clip.get("arabic_meaning") or "").strip(),
            "surface_form": " ".join(str(raw_clip.get("surface_form") or "").split()).strip(),
            "context_sentence": " ".join(str(raw_clip.get("context_sentence") or "").split()).strip()[:220],
            "pronominal_note": " ".join(str(raw_clip.get("pronominal_note") or "").split()).strip(),
        })

    if not prepared:
        return {"results": results_by_id, "errors": errors_by_id}

    prompt_items = []
    for p in prepared:
        item_obj: Dict[str, Any] = {
            "id": p["id"],
            "clip": p["clean_input"],
            "hint": p["hint_base"],
        }
        if p["surface_form"]:
            item_obj["surf"] = p["surface_form"]
        if p["context_sentence"]:
            item_obj["ctx"] = p["context_sentence"]
        if p["inferred_case"] or p["pronominal_note"]:
            item_obj["case"] = f"{p['inferred_case']} | {p['pronominal_note']}".strip(" |")
        prompt_items.append(item_obj)

    sys_prompt = (
        "Du bist ein hochpräziser DACH-Deutsch-Arabisch-Lexikograf.\n"
        "Auditiere ALLE gegebenen deutschen Einträge unabhängig als JSON {\"items\": [...]}.\n"
        "STRENGE REGELN:\n"
        "- Präpositionalverben ('leiden an') komplett mit Präposition als base_word behalten.\n"
        "- Redewendungen, 'vor sich hin + Verb' ('vor sich hinarbeiten' = 'يعمل في صمت بمفرده'), Funktionsverbgefüge ('in Kauf nehmen', 'auf der Hand liegen') NIEMALS wörtlich übersetzen oder mit '|' zerlegen!\n"
        "- Niemals falsch raten ('verdanken' = 'يدين بالفضل لـ', NIEMALS 'يعتمد على'!).\n"
        "- Nomen -> Singular mit der/die/das (ausser echte Pluralwörter); Verben -> Infinitiv; Adj -> Positiv.\n"
        "- Pro Item genau: id, base_word, base_arabic (1-4 Wörter), extra_meanings_ar (1-3 echte Bedeutungen), pos (noun|verb|adjective|phrase), grammar_note, frequency_pct (10..98), register ('شارع'|'عمل'|'شارع وعمل'), example_de, example_ar, synonyms (2-3 Objekte: {word, arabic ('a / b'), nuance_ar, similarity_pct, fit, register, swapped_example, swapped_example_ar, own_example, own_example_ar}), usage_meta, preposition_meta, extra_examples (A1,A2,B1,B2,C1 kurz mit {level,de,ar})."
    )
    user_prompt = "Auditiere diese Einträge als JSON {\"items\": [...]}:\n" + json.dumps(prompt_items, ensure_ascii=False)

    parsed = _post_groq_json(
        [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.15,
        timeout_sec=22.0,
    )

    raw_items = parsed.get("items") if isinstance(parsed.get("items"), list) else []
    by_id: Dict[int, Dict[str, Any]] = {}
    for entry in raw_items:
        if not isinstance(entry, dict):
            continue
        try:
            eid = int(entry.get("id") or 0)
        except Exception:
            eid = 0
        if eid > 0 and eid in seen_ids and eid not in by_id:
            by_id[eid] = entry

    # Positional fallback if model omitted ids cleanly while preserving item count
    if not by_id and len(raw_items) == len(prepared):
        for p, entry in zip(prepared, raw_items):
            if isinstance(entry, dict):
                by_id[p["id"]] = entry

    for p in prepared:
        cid = p["id"]
        entry = by_id.get(cid)
        if not entry:
            errors_by_id[cid] = "Missing item from batch response"
            continue
        try:
            results_by_id[cid] = _finalize_rich_clip_payload(
                entry,
                clean_input=p["clean_input"],
                inferred_case=p["inferred_case"],
                current_arabic=p["current_arabic"],
                surface_form=p["surface_form"],
                context_sentence=p["context_sentence"],
                pronominal_note=p["pronominal_note"],
            )
        except ClipEnrichError as ce:
            errors_by_id[cid] = str(ce)
        except Exception as exc:
            errors_by_id[cid] = str(exc)

    return {"results": results_by_id, "errors": errors_by_id}
