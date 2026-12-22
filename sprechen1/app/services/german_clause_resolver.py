"""Deterministic German clause-level resolver for prepositional verbs, wo-/da- compounds, and separable verbs."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any, Dict, List, Optional, Set, Tuple

from app.services.preposition_analyzer import KNOWN_USAGE_PATTERNS

PRONOMINAL_ADVERB_PREPS: Dict[str, Tuple[str, str]] = {
    "woran": ("an", "Woran? / daran"),
    "daran": ("an", "Woran? / daran"),
    "worüber": ("über", "Worüber? / darüber"),
    "darüber": ("über", "Worüber? / darüber"),
    "worauf": ("auf", "Worauf? / darauf"),
    "darauf": ("auf", "Worauf? / darauf"),
    "womit": ("mit", "Womit? / damit"),
    "damit": ("mit", "Womit? / damit"),
    "wofür": ("für", "Wofür? / dafür"),
    "dafür": ("für", "Wofür? / dafür"),
    "wovon": ("von", "Wovon? / davon"),
    "davon": ("von", "Wovon? / davon"),
    "wozu": ("zu", "Wozu? / dazu"),
    "dazu": ("zu", "Wozu? / dazu"),
    "wonach": ("nach", "Wonach? / danach"),
    "danach": ("nach", "Wonach? / danach"),
    "worum": ("um", "Worum? / darum"),
    "darum": ("um", "Worum? / darum"),
    "wobei": ("bei", "Wobei? / dabei"),
    "dabei": ("bei", "Wobei? / dabei"),
    "wovor": ("vor", "Wovor? / davor"),
    "davor": ("vor", "Wovor? / davor"),
    "woraus": ("aus", "Woraus? / daraus"),
    "daraus": ("aus", "Woraus? / daraus"),
    "worin": ("in", "Worin? / darin"),
    "darin": ("in", "Worin? / darin"),
    "wogegen": ("gegen", "Wogegen? / dagegen"),
    "dagegen": ("gegen", "Wogegen? / dagegen"),
    "worunter": ("unter", "Worunter? / darunter"),
    "darunter": ("unter", "Worunter? / darunter"),
}

_PREP_TO_PRONOMINAL_NOTE: Dict[str, str] = {
    prep: note for prep, note in PRONOMINAL_ADVERB_PREPS.values()
}

_CONTRACTION_TO_PREP: Dict[str, str] = {
    "am": "an",
    "ans": "an",
    "aufs": "auf",
    "beim": "bei",
    "durchs": "durch",
    "fürs": "für",
    "im": "in",
    "ins": "in",
    "ums": "um",
    "übers": "über",
    "unters": "unter",
    "vom": "von",
    "zum": "zu",
    "zur": "zu",
}

_TEMPORAL_NOUNS_AFTER_AM_IM = frozenset({
    "montag", "dienstag", "mittwoch", "donnerstag", "freitag", "samstag", "sonntag",
    "morgen", "vormittag", "mittag", "nachmittag", "abend", "nacht",
    "wochenende", "tag", "anfang", "ende", "sommer", "winter", "frühling", "herbst",
    "januar", "februar", "märz", "april", "mai", "juni", "juli", "august",
    "september", "oktober", "november", "dezember", "jahr", "monat", "beispiel",
})

_SEPARABLE_PREFIXES = (
    "zusammen", "zurück", "auseinander", "gegenüber", "weiter", "wieder",
    "fest", "fern", "fort", "hoch", "teil", "voll", "wach", "weg",
    "ab", "an", "auf", "aus", "bei", "ein", "her", "hin", "los", "mit", "nach", "vor", "zu",
)
_SEPARABLE_PREFIX_SET = frozenset(_SEPARABLE_PREFIXES)

_BASE_SEPARABLE_VERBS = frozenset({
    "abfahren", "abgeben", "abhängen", "abholen", "ablehnen", "abnehmen", "absagen",
    "abschließen", "abschneiden", "absehen", "absetzen", "abstellen", "abstimmen",
    "abweichen", "abwarten", "anbieten", "anfangen", "angeben", "angreifen", "anhören",
    "anklicken", "ankommen", "anmelden", "annehmen", "anregen", "anrufen", "anschauen",
    "ansehen", "ansprechen", "ansteigen", "anstellen", "antreten", "anwenden", "anziehen",
    "aufbauen", "auffallen", "aufgeben", "aufhören", "aufmachen", "aufnehmen", "aufpassen",
    "aufräumen", "aufregen", "aufstehen", "aufstellen", "auftreten", "aufwachen",
    "ausbilden", "ausdrücken", "ausfallen", "ausführen", "ausfüllen", "ausgeben",
    "ausgehen", "ausgleichen", "aushelfen", "ausmachen", "ausrichten", "aussagen",
    "ausschließen", "aussehen", "aussetzen", "aussprechen", "aussteigen", "ausstellen",
    "auswählen", "auswirken", "beitragen", "beitreten", "beibringen",
    "einfallen", "einführen", "eingeben", "eingehen", "eingestehen", "einhalten",
    "einkaufen", "einladen", "einnehmen", "einrichten", "einschalten", "einschlafen",
    "einschränken", "einsetzen", "einsteigen", "einstellen", "eintragen", "einverstanden",
    "einziehen", "fernsehen", "festlegen", "feststellen", "fortfahren", "fortsetzen",
    "herausfinden", "herstellen", "hinfallen", "hinkriegen", "hinsehen", "hinweisen",
    "hinzufügen", "losfahren", "losgehen", "mitbringen", "mithelfen", "mitkommen",
    "mitmachen", "mitnehmen", "mitteilen", "mitwirken", "nachdenken", "nachfragen",
    "nachgeben", "nachholen", "nachsehen", "teilhaben", "teilnehmen",
    "vorbereiten", "vorbeugen", "vorhaben", "vorkommen", "vorlesen", "vorliegen",
    "vornehmen", "vorschlagen", "vorsehen", "vorsorgen", "vorstellen", "vortragen",
    "wegfahren", "weggehen", "wegnehmen", "weiterbilden", "weiterführen", "weitergeben",
    "weitergehen", "weiterhelfen", "weitermachen", "wiederholen", "wiedersehen",
    "zubereiten", "zugeben", "zugehen", "zugreifen", "zuhören", "zukommen", "zulassen",
    "zumachen", "zunehmen", "zurückgeben", "zurückgehen", "zurückkehren", "zurückkommen",
    "zurücknehmen", "zusammenarbeiten", "zusammenfassen", "zusammenhängen",
    "zusammensetzen", "zusehen", "zustimmen", "zustehen", "zutreffen", "zuwenden",
})

_REFLEXIVE_PRONOUNS = frozenset({"sich", "mich", "dich", "uns", "euch"})

_DET_BEFORE_NOUN = frozenset({
    "der", "die", "das", "den", "dem", "des",
    "ein", "eine", "einen", "einem", "einer", "eines",
    "kein", "keine", "keinen", "keinem", "keiner", "keines",
    "mein", "meine", "dein", "deine", "sein", "seine", "ihr", "ihre",
    "unser", "unsere", "euer", "eure", "dieses", "dieser", "diesem", "diesen", "diese",
    "jedes", "jeder", "jedem", "jeden", "jede", "viel", "großes", "große",
})

_CASE_NORM = {"+D": "+ D", "+A": "+ A", "+G": "+ G", "+ D": "+ D", "+ A": "+ A", "+ G": "+ G"}

# Supplemental high-frequency B1-C1 prepositional verbs beyond KNOWN_USAGE_PATTERNS
_SUPPLEMENTAL_PREP_VERBS: Dict[Tuple[str, str], Tuple[str, bool, str]] = {
    ("beschäftigen", "mit"): ("+ D", True, "ينشغل بـ / يشتغل على"),
    ("gehören", "zu"): ("+ D", False, "ينتمي إلى / يعد من"),
    ("handeln", "von"): ("+ D", False, "يدور حول / يتناول"),
    ("handeln", "um"): ("+ A", True, "يتعلق بـ / يدور حول"),
    ("glauben", "an"): ("+ A", False, "يؤمن بـ / يصدق"),
    ("führen", "zu"): ("+ D", False, "يؤدي إلى"),
    ("rechnen", "mit"): ("+ D", False, "يتوقع / يحسب حساب"),
    ("richten", "auf"): ("+ A", True, "يتجه نحو / يتركز على"),
    ("richten", "an"): ("+ A", True, "يتوجه بالحديث/السؤال إلى"),
    ("richten", "nach"): ("+ D", True, "يتقيد بـ / يعتمد على"),
    ("gewöhnen", "an"): ("+ A", True, "يعتاد على"),
    ("entscheiden", "für"): ("+ A", True, "يقرر لصالح / يختار"),
    ("entscheiden", "gegen"): ("+ A", True, "يقرر ضد"),
    ("bemühen", "um"): ("+ A", True, "يسعى جاهدًا لـ"),
    ("unterhalten", "über"): ("+ A", True, "يتجاذب الحديث حول"),
    ("unterhalten", "mit"): ("+ D", True, "يتحدث مع"),
    ("informieren", "über"): ("+ A", True, "يستعلم / يطلع على"),
    ("informieren", "bei"): ("+ D", True, "يستعلم لدى"),
    ("erkundigen", "nach"): ("+ D", True, "يستفسر عن"),
    ("erkundigen", "bei"): ("+ D", True, "يستفسر لدى"),
    ("fürchten", "vor"): ("+ D", True, "يخاف من"),
    ("sehnen", "nach"): ("+ D", True, "يشتاق إلى"),
    ("diskutieren", "über"): ("+ A", False, "يناقش حول"),
    ("diskutieren", "mit"): ("+ D", False, "يناقش مع"),
    ("protestieren", "gegen"): ("+ A", False, "يحتج ضد"),
    ("kämpfen", "für"): ("+ A", False, "يناضل من أجل"),
    ("kämpfen", "gegen"): ("+ A", False, "يكافح ضد"),
    ("kämpfen", "um"): ("+ A", False, "يصارع من أجل"),
    ("schützen", "vor"): ("+ D", False, "يحمي من"),
    ("fliehen", "vor"): ("+ D", False, "يهرب من"),
    ("ausgehen", "von"): ("+ D", False, "يفترض / ينطلق من"),
    ("ankommen", "auf"): ("+ A", False, "يتوقف على / يعتمد على"),
    ("passen", "zu"): ("+ D", False, "يناسب / يتلاءم مع"),
    ("sterben", "an"): ("+ D", False, "يموت بسبب"),
    ("erkranken", "an"): ("+ D", False, "يصاب بمرض"),
    ("erkennen", "an"): ("+ D", False, "يميز من خلال"),
    ("teilhaben", "an"): ("+ D", False, "يشارك في"),
    ("mangeln", "an"): ("+ D", False, "ينقصه / يفتقر إلى"),
    ("fehlen", "an"): ("+ D", False, "ينقصه / يفتقر إلى"),
    ("gewinnen", "an"): ("+ D", False, "يكتسب من / يزداد"),
    ("zunehmen", "an"): ("+ D", False, "يزداد في"),
    ("verlieren", "an"): ("+ D", False, "يفقد من"),
    ("folgen", "aus"): ("+ D", False, "ينتج عن"),
    ("schmecken", "nach"): ("+ D", False, "طعمه مثل"),
    ("riechen", "nach"): ("+ D", False, "رائحته مثل"),
    ("streben", "nach"): ("+ D", False, "يسعى إلى"),
    ("schließen", "aus"): ("+ D", False, "يستنتج من"),
    ("entstehen", "aus"): ("+ D", False, "ينشأ من"),
    ("überzeugen", "von"): ("+ D", False, "يقنع بـ"),
    ("profitieren", "von"): ("+ D", False, "يستفيد من"),
    ("erzählen", "von"): ("+ D", False, "يحكي عن"),
    ("erzählen", "über"): ("+ A", False, "يروي عن"),
    ("berichten", "von"): ("+ D", False, "ينقل خبراً عن"),
    ("lachen", "über"): ("+ A", False, "يضحك على/من"),
    ("weinen", "über"): ("+ A", False, "يبكي على"),
    ("klagen", "über"): ("+ A", False, "يشكو من"),
    ("nachfragen", "nach"): ("+ D", False, "يستفسر عن"),
    ("stammen", "aus"): ("+ D", False, "ينحدر من"),
    ("stammen", "von"): ("+ D", False, "يرجع أصله إلى"),
    ("neigen", "zu"): ("+ D", False, "يميل إلى"),
    ("schämen", "für"): ("+ A", True, "يخجل من"),
    ("verlieben", "in"): ("+ A", True, "يقع في حب"),
    ("streiten", "über"): ("+ A", False, "يتجادل حول"),
    ("streiten", "mit"): ("+ D", False, "يتشاجر مع"),
    ("einigen", "auf"): ("+ A", True, "يتفق على"),
    ("beziehen", "auf"): ("+ A", True, "يرجع إلى / يستند إلى"),
    ("sorgen", "für"): ("+ A", False, "يوفر / يعتني بـ"),
    ("sorgen", "um"): ("+ A", True, "يقلق على"),
    ("arbeiten", "mit"): ("+ D", False, "يعمل بـ / مع"),
}

_IRREGULAR_VERB_FORMS: Dict[str, str] = {
    "bin": "sein", "bist": "sein", "ist": "sein", "sind": "sein", "seid": "sein",
    "war": "sein", "warst": "sein", "waren": "sein", "wart": "sein", "gewesen": "sein",
    "habe": "haben", "hast": "haben", "hat": "haben", "haben": "haben", "habt": "haben",
    "hatte": "haben", "hatten": "haben", "gehabt": "haben",
    "werde": "werden", "wirst": "werden", "wird": "werden", "wurde": "werden", "wurden": "werden", "geworden": "werden",
    "kann": "können", "kannst": "können", "könnt": "können", "konnte": "können", "konnten": "können",
    "muss": "müssen", "musst": "müssen", "müsst": "müssen", "musste": "müssen", "mussten": "müssen",
    "darf": "dürfen", "darfst": "dürfen", "dürft": "dürfen", "durfte": "dürfen", "durften": "dürfen",
    "soll": "sollen", "sollst": "sollen", "sollt": "sollen", "sollte": "sollen", "sollten": "sollen",
    "will": "wollen", "willst": "wollen", "wollt": "wollen", "wollte": "wollen", "wollten": "wollen",
    "mag": "mögen", "magst": "mögen", "mochte": "mögen", "möchte": "mögen", "möchten": "mögen",
    "weiß": "wissen", "weißt": "wissen", "wusste": "wissen", "wussten": "wissen", "gewusst": "wissen",
    "leide": "leiden", "leidest": "leiden", "leidet": "leiden", "litt": "leiden", "littst": "leiden", "litten": "leiden", "gelitten": "leiden",
    "spreche": "sprechen", "sprichst": "sprechen", "spricht": "sprechen", "sprach": "sprechen", "sprachen": "sprechen", "gesprochen": "sprechen",
    "denke": "denken", "denkst": "denken", "denkt": "denken", "dachte": "denken", "dachten": "denken", "gedacht": "denken",
    "hänge": "hängen", "hängst": "hängen", "hängt": "hängen", "hing": "hängen", "hingen": "hängen", "gehangen": "hängen",
    "nehme": "nehmen", "nimmst": "nehmen", "nimmt": "nehmen", "nahm": "nehmen", "nahmen": "nehmen", "genommen": "nehmen",
    "bitte": "bitten", "bittest": "bitten", "bittet": "bitten", "bat": "bitten", "baten": "bitten", "gebeten": "bitten",
    "lade": "laden", "lädst": "laden", "lädt": "laden", "lud": "laden", "luden": "laden", "geladen": "laden",
    "helfe": "helfen", "hilfst": "helfen", "hilft": "helfen", "half": "helfen", "halfen": "helfen", "geholfen": "helfen",
    "trage": "tragen", "trägst": "tragen", "trägt": "tragen", "trug": "tragen", "trugen": "tragen", "getragen": "tragen",
    "verlasse": "verlassen", "verlässt": "verlassen", "verließ": "verlassen", "verließen": "verlassen",
    "unterhalte": "unterhalten", "unterhältst": "unterhalten", "unterhält": "unterhalten", "unterhielt": "unterhalten", "unterhielten": "unterhalten",
    "bewerbe": "bewerben", "bewirbst": "bewerben", "bewirbt": "bewerben", "bewarb": "bewerben", "bewarben": "bewerben", "beworben": "bewerben",
    "sterbe": "sterben", "stirbst": "sterben", "stirbt": "sterben", "starb": "sterben", "starben": "sterben", "gestorben": "sterben",
    "vergleiche": "vergleichen", "verglich": "vergleichen", "verglichen": "vergleichen",
    "entscheide": "entscheiden", "entschied": "entscheiden", "entschieden": "entscheiden",
    "schreibe": "schreiben", "schreibst": "schreiben", "schreibt": "schreiben", "schrieb": "schreiben", "schrieben": "schreiben", "geschrieben": "schreiben",
    "schließe": "schließen", "schließt": "schließen", "schloss": "schließen", "schlossen": "schließen", "geschlossen": "schließen",
    "beziehe": "beziehen", "beziehst": "beziehen", "bezieht": "beziehen", "bezog": "beziehen", "bezogen": "beziehen",
    "weise": "weisen", "weist": "weisen", "wies": "weisen", "wiesen": "weisen", "gewiesen": "weisen",
    "bestehe": "bestehen", "bestehst": "bestehen", "besteht": "bestehen", "bestand": "bestehen", "bestanden": "bestehen",
    "entstehe": "entstehen", "entsteht": "entstehen", "entstand": "entstehen", "entstanden": "entstehen",
    "fliehe": "fliehen", "fliehst": "fliehen", "flieht": "fliehen", "floh": "fliehen", "flohen": "fliehen", "geflohen": "fliehen",
    "rieche": "riechen", "riecht": "riechen", "roch": "riechen", "rochen": "riechen", "gerochen": "riechen",
    "streite": "streiten", "streitest": "streiten", "streitet": "streiten", "stritt": "streiten", "stritten": "streiten", "gestritten": "streiten",
    "fange": "fangen", "fängst": "fangen", "fängt": "fangen", "fing": "fangen", "fingen": "fangen", "gefangen": "fangen",
    "schlage": "schlagen", "schlägst": "schlagen", "schlägt": "schlagen", "schlug": "schlagen", "schlugen": "schlagen", "geschlagen": "schlagen",
    "halte": "halten", "hältst": "halten", "hält": "halten", "hielt": "halten", "hielten": "halten", "gehalten": "halten",
    "fahre": "fahren", "fährst": "fahren", "fährt": "fahren", "fuhr": "fahren", "fuhren": "fahren", "gefahren": "fahren",
    "sehe": "sehen", "siehst": "sehen", "sieht": "sehen", "sah": "sehen", "sahen": "sehen", "gesehen": "sehen",
    "gebe": "geben", "gibst": "geben", "gibt": "geben", "gab": "geben", "gaben": "geben", "gegeben": "geben",
    "komme": "kommen", "kommst": "kommen", "kommt": "kommen", "kam": "kommen", "kamen": "kommen", "gekommen": "kommen",
    "gehe": "gehen", "gehst": "gehen", "geht": "gehen", "ging": "gehen", "gingen": "gehen", "gegangen": "gehen",
    "stehe": "stehen", "stehst": "stehen", "steht": "stehen", "stand": "stehen", "standen": "stehen", "gestanden": "stehen",
    "biete": "bieten", "bietest": "bieten", "bietet": "bieten", "bot": "bieten", "boten": "bieten", "geboten": "bieten",
    "finde": "finden", "findest": "finden", "findet": "finden", "fand": "finden", "fanden": "finden", "gefunden": "finden",
    "ziehe": "ziehen", "ziehst": "ziehen", "zieht": "ziehen", "zog": "ziehen", "zogen": "ziehen", "gezogen": "ziehen",
    "trete": "treten", "trittst": "treten", "tritt": "treten", "trat": "treten", "traten": "treten", "getreten": "treten",
    "falle": "fallen", "fällst": "fallen", "fällt": "fallen", "fiel": "fallen", "fielen": "fallen", "gefallen": "fallen",
    "lasse": "lassen", "lässt": "lassen", "ließ": "lassen", "ließen": "lassen", "gelassen": "lassen",
    "klicke": "klicken", "klickst": "klicken", "klickt": "klicken", "klickte": "klicken", "klickten": "klicken", "geklickt": "klicken",
}


def _short_ar_from_mini(mini_ar: str) -> str:
    txt = " ".join(str(mini_ar or "").split()).strip()
    if not txt:
        return ""
    return txt.rstrip(".!؟").strip()


@lru_cache(maxsize=1)
def _build_valency_tables() -> Tuple[Dict[Tuple[str, str], Dict[str, Any]], Set[str], Set[str]]:
    valency: Dict[Tuple[str, str], Dict[str, Any]] = {}
    all_verbs: Set[str] = set()

    for key, meta in KNOWN_USAGE_PATTERNS.items():
        if not isinstance(meta, dict):
            continue
        if meta.get("pos") != "verb":
            continue
        verb_inf = key.lower().strip()
        if verb_inf.startswith("sich "):
            verb_inf = verb_inf[5:].strip()
        if not verb_inf or " " in verb_inf:
            continue
        all_verbs.add(verb_inf)
        is_refl_meta = bool(meta.get("is_reflexive"))
        for it in meta.get("items") or []:
            if not isinstance(it, dict):
                continue
            prep = str(it.get("preposition") or "").strip().lower()
            raw_case = str(it.get("case_short") or "").strip()
            case_tag = _CASE_NORM.get(raw_case, "")
            if not prep or not case_tag:
                continue
            formula = str(it.get("formula") or "").lower()
            refl_for_item = is_refl_meta or formula.startswith("sich ")
            valency[(verb_inf, prep)] = {
                "case_tag": case_tag,
                "reflexive": refl_for_item,
                "always_reflexive": refl_for_item and (verb_inf not in {"vorbereiten", "sorgen", "handeln"}),
                "ar_hint": _short_ar_from_mini(str(it.get("when_ar") or "")),
            }

    for (verb_inf, prep), (case_tag, refl, ar_hint) in _SUPPLEMENTAL_PREP_VERBS.items():
        all_verbs.add(verb_inf)
        valency.setdefault(
            (verb_inf, prep),
            {
                "case_tag": case_tag,
                "reflexive": refl,
                "always_reflexive": refl and (verb_inf not in {"vorbereiten", "sorgen", "handeln", "richten"}),
                "ar_hint": ar_hint,
            },
        )

    separables = set(_BASE_SEPARABLE_VERBS) | {v for v in all_verbs if any(v.startswith(p) and len(v) > len(p) + 2 for p in _SEPARABLE_PREFIXES)}
    all_verbs |= separables
    return valency, all_verbs, separables


def _normalize_case_tag(raw_case: str) -> str:
    s = " ".join(str(raw_case or "").upper().split()).strip()
    if s in ("+ D", "+D", "+ DAT", "+DAT", "DAT", "DATIV"):
        return "+ D"
    if s in ("+ A", "+A", "+ AKK", "+AKK", "AKK", "AKKUSATIV"):
        return "+ A"
    if s in ("+ G", "+G", "+ GEN", "+GEN", "GEN", "GENITIV"):
        return "+ G"
    return ""


def _split_separable_verb_inf(verb_inf: str) -> Optional[Tuple[str, str]]:
    _, _, separables = _build_valency_tables()
    low = verb_inf.lower().strip()
    if low not in separables:
        return None
    for pref in sorted(_SEPARABLE_PREFIXES, key=len, reverse=True):
        if low.startswith(pref) and len(low) > len(pref) + 2:
            return pref, low[len(pref):]
    return None


def _lemmatize_verb_candidates(tok_low: str) -> List[str]:
    _, all_verbs, separables = _build_valency_tables()
    out: List[str] = []

    def _add(v: str) -> None:
        if v and v not in out:
            out.append(v)

    if tok_low in all_verbs:
        _add(tok_low)
    if tok_low in _IRREGULAR_VERB_FORMS:
        _add(_IRREGULAR_VERB_FORMS[tok_low])

    # Check prefix + ge + stem or prefix + zu + stem for separable verbs
    for pref in sorted(_SEPARABLE_PREFIXES, key=len, reverse=True):
        if tok_low.startswith(pref + "ge") and len(tok_low) > len(pref) + 5:
            inner = "ge" + tok_low[len(pref) + 2:]
            inner_plain = tok_low[len(pref) + 2:]
            if inner in _IRREGULAR_VERB_FORMS:
                cand = pref + _IRREGULAR_VERB_FORMS[inner]
                if cand in all_verbs:
                    _add(cand)
            for stem_cand in (inner_plain, inner_plain[:-1] + "en" if inner_plain.endswith("t") else "", inner_plain[:-2] + "en" if inner_plain.endswith("et") else ""):
                if stem_cand and (pref + stem_cand) in all_verbs:
                    _add(pref + stem_cand)
        if tok_low.startswith(pref + "zu") and len(tok_low) > len(pref) + 5:
            rest = tok_low[len(pref) + 2:]
            if (pref + rest) in all_verbs:
                _add(pref + rest)

    # Non-separable ge- past participle
    if tok_low.startswith("ge") and len(tok_low) >= 6:
        inner = tok_low[2:]
        for cand in (
            inner,
            (inner[:-1] + "en") if inner.endswith("t") else "",
            (inner[:-2] + "en") if inner.endswith("et") else "",
        ):
            if cand and cand in all_verbs:
                _add(cand)

    # Regular verb endings
    for suf in ("test", "tet", "ten", "est", "te", "st", "et", "t", "e"):
        if tok_low.endswith(suf) and len(tok_low) - len(suf) >= 3:
            stem = tok_low[:-len(suf)]
            for cand in (f"{stem}en", f"{stem}n"):
                if cand in all_verbs or cand in separables:
                    _add(cand)
    # -eln / -ern stems like "handelt" -> "handeln"
    if tok_low.endswith(("elt", "ert", "ele", "ere")) and len(tok_low) >= 5:
        cand = f"{tok_low[:-1]}n"
        if cand in all_verbs:
            _add(cand)
    if tok_low.endswith("iert") and len(tok_low) >= 6:
        cand = f"{tok_low[:-1]}en"
        if cand in all_verbs:
            _add(cand)

    return out


def _lemmatize_stem_for_prefix(tok_low: str, prefix: str) -> Optional[str]:
    """Resolves a conjugated stem token when paired with a detached separable prefix."""
    _, all_verbs, separables = _build_valency_tables()
    stem_cands: List[str] = []
    if tok_low in _IRREGULAR_VERB_FORMS:
        stem_cands.append(_IRREGULAR_VERB_FORMS[tok_low])
    if tok_low.endswith(("en", "eln", "ern")):
        stem_cands.append(tok_low)
    for suf in ("test", "tet", "ten", "est", "te", "st", "et", "t", "e"):
        if tok_low.endswith(suf) and len(tok_low) - len(suf) >= 2:
            st = tok_low[:-len(suf)]
            stem_cands.extend([f"{st}en", f"{st}n"])
    if tok_low.endswith(("elt", "ert")) and len(tok_low) >= 4:
        stem_cands.append(f"{tok_low[:-1]}n")
    for base_stem in stem_cands:
        combined = f"{prefix}{base_stem}"
        if combined in separables or combined in all_verbs:
            return combined
    return None


def _split_clauses(text: str) -> List[str]:
    cleaned = re.sub(r"([A-Za-zÄÖÜäöüß]{2,})-[ \t]*\r?\n[ \t]*([a-zäöüß]+)", r"\1\2", str(text or ""))
    cleaned = " ".join(cleaned.split()).strip()
    if not cleaned:
        return []
    parts = re.split(r"[,;.!?:—–()„“\"]+", cleaned)
    return [p.strip() for p in parts if p and p.strip()]


def _extract_clause_tokens(clause: str) -> List[Tuple[str, str]]:
    return [(tok, tok.lower()) for tok in re.findall(r"[A-Za-zÄÖÜäöüß]+", clause)]


def _is_likely_noun_token(tokens: List[Tuple[str, str]], idx: int) -> bool:
    raw, low = tokens[idx]
    if not raw or not raw[0].isupper():
        return False
    if low in PRONOMINAL_ADVERB_PREPS:
        return False
    if idx == 0:
        return False
    prev_low = tokens[idx - 1][1]
    if prev_low in _DET_BEFORE_NOUN:
        return True
    # Mid-clause capitalized word that isn't "Sie"
    if low != "sie":
        return True
    return False


def _is_particle_position(tokens: List[Tuple[str, str]], idx: int) -> bool:
    raw_low = tokens[idx][1]
    if raw_low not in _SEPARABLE_PREFIX_SET:
        return False
    # True end of clause
    if idx == len(tokens) - 1:
        return True
    # Before und / oder / als / wie / zu
    next_low = tokens[idx + 1][1]
    if next_low in {"und", "oder", "aber", "sondern", "als", "wie", "zu"}:
        return True
    return False


def _build_match_payload(
    *,
    verb_inf: str,
    prep: str,
    case_tag: str,
    clicked_word: str,
    pronominal_note: str = "",
    has_refl_pron: bool = False,
    always_refl: bool = False,
    ar_hint: str = "",
) -> Dict[str, Any]:
    use_refl = bool(always_refl or (has_refl_pron and _build_valency_tables()[0].get((verb_inf, prep), {}).get("reflexive")))
    prefix_split = _split_separable_verb_inf(verb_inf)
    disp_verb = f"{prefix_split[0]}|{prefix_split[1]}" if prefix_split else verb_inf
    refl_prefix = "sich " if use_refl else ""
    save_word = f"{refl_prefix}{verb_inf} {prep}".strip() if prep else f"{refl_prefix}{verb_inf}".strip()
    display_lemma = f"{refl_prefix}{disp_verb}"
    if prep:
        display_lemma = f"{display_lemma} {prep}"
    if case_tag:
        display_lemma = f"{display_lemma} {case_tag}"
    return {
        "matched": True,
        "save_word": save_word,
        "case_tag": case_tag,
        "pronominal_note": pronominal_note,
        "display_lemma": display_lemma.strip(),
        "surface_form": clicked_word,
        "ar_hint": ar_hint,
    }


def _is_temporal_prep_phrase(tokens: List[Tuple[str, str]], idx: int, prep: str) -> bool:
    """Detects ordinary temporal adjuncts like 'am Montag' or 'an diesem Tag'."""
    if prep not in ("an", "in"):
        return False
    low = tokens[idx][1]
    if low in ("am", "im") and idx + 1 < len(tokens) and tokens[idx + 1][1] in _TEMPORAL_NOUNS_AFTER_AM_IM:
        return True
    if idx + 1 < len(tokens) and tokens[idx + 1][1] in _TEMPORAL_NOUNS_AFTER_AM_IM:
        return True
    if (
        idx + 2 < len(tokens)
        and tokens[idx + 1][1] in ("dem", "diesem", "jenem", "jedem", "nächstem", "letztem")
        and tokens[idx + 2][1] in _TEMPORAL_NOUNS_AFTER_AM_IM
    ):
        return True
    return False


def _find_prep_in_clause(
    tokens: List[Tuple[str, str]],
    verb_inf: str,
    exclude_idx: int = -1,
) -> Optional[Tuple[str, str, str]]:
    """Finds (prep, case_tag, pronominal_note) governed by `verb_inf` in `tokens`."""
    valency, _, _ = _build_valency_tables()

    # 1. Check wo-/da- pronominal adverbs first (strongest grammatical signal)
    for idx, (_raw, low) in enumerate(tokens):
        if idx == exclude_idx:
            continue
        if low in PRONOMINAL_ADVERB_PREPS:
            prep, pnote = PRONOMINAL_ADVERB_PREPS[low]
            entry = valency.get((verb_inf, prep))
            if entry:
                return prep, entry["case_tag"], pnote

    # 2. Check explicit prepositions & contractions (not in clause-final particle position)
    for idx, (_raw, low) in enumerate(tokens):
        if idx == exclude_idx:
            continue
        prep = _CONTRACTION_TO_PREP.get(low, low)
        entry = valency.get((verb_inf, prep))
        if not entry:
            continue
        if _is_temporal_prep_phrase(tokens, idx, prep):
            continue
        # Avoid mistaking a clause-final separable prefix ("an.", "ab.") for a governed preposition
        if low in _SEPARABLE_PREFIX_SET and _is_particle_position(tokens, idx):
            continue
        return prep, entry["case_tag"], ""
    return None


def _resolve_in_single_clause(clicked_raw: str, clause: str) -> Optional[Dict[str, Any]]:
    valency, all_verbs, separables = _build_valency_tables()
    tokens = _extract_clause_tokens(clause)
    if not tokens:
        return None
    clicked_low = clicked_raw.lower()
    hit_indices = [i for i, (_r, low) in enumerate(tokens) if low == clicked_low]
    if not hit_indices:
        return None

    has_refl_pron = any(low in _REFLEXIVE_PRONOUNS for _r, low in tokens)

    # Collect detached separable prefixes in particle position across the clause
    particle_indices = [i for i in range(len(tokens)) if _is_particle_position(tokens, i)]

    # Collect candidate verbs in the clause (including separable prefix + verb combinations)
    def _collect_clause_verb_candidates(skip_idx: int = -1) -> List[Tuple[int, str]]:
        cands: List[Tuple[int, str]] = []
        for idx in range(len(tokens)):
            if idx == skip_idx:
                continue
            if _is_likely_noun_token(tokens, idx):
                continue
            t_low = tokens[idx][1]
            # Try combining with any detached particle in the clause first
            for p_idx in particle_indices:
                if p_idx == idx:
                    continue
                pref = tokens[p_idx][1]
                sep_v = _lemmatize_stem_for_prefix(t_low, pref)
                if sep_v:
                    cands.append((idx, sep_v))
            for v_inf in _lemmatize_verb_candidates(t_low):
                cands.append((idx, v_inf))
        return cands

    for hit_idx in hit_indices:
        # Case 1: Clicked token is a wo-/da- pronominal adverb (e.g., "woran", "daran")
        if clicked_low in PRONOMINAL_ADVERB_PREPS:
            prep, pnote = PRONOMINAL_ADVERB_PREPS[clicked_low]
            verb_cands = _collect_clause_verb_candidates(skip_idx=hit_idx)
            # Prefer a verb in valency[(verb_inf, prep)]
            for _vidx, v_inf in verb_cands:
                entry = valency.get((v_inf, prep))
                if entry:
                    return _build_match_payload(
                        verb_inf=v_inf,
                        prep=prep,
                        case_tag=entry["case_tag"],
                        clicked_word=clicked_raw,
                        pronominal_note=pnote,
                        has_refl_pron=has_refl_pron,
                        always_refl=entry["always_reflexive"],
                        ar_hint=entry["ar_hint"],
                    )
            continue

        # Case 2: Clicked token is a detached separable prefix (e.g., "an" in "klicken ... an." or "teil" in "nehme ... teil.")
        if _is_particle_position(tokens, hit_idx):
            pref = clicked_low
            for idx in range(len(tokens)):
                if idx == hit_idx or _is_likely_noun_token(tokens, idx):
                    continue
                sep_v = _lemmatize_stem_for_prefix(tokens[idx][1], pref)
                if sep_v:
                    prep_hit = _find_prep_in_clause(tokens, sep_v, exclude_idx=hit_idx)
                    if prep_hit:
                        prep, case_tag, pnote = prep_hit
                        entry = valency.get((sep_v, prep), {})
                        return _build_match_payload(
                            verb_inf=sep_v,
                            prep=prep,
                            case_tag=case_tag,
                            clicked_word=clicked_raw,
                            pronominal_note=pnote,
                            has_refl_pron=has_refl_pron,
                            always_refl=bool(entry.get("always_reflexive")),
                            ar_hint=str(entry.get("ar_hint") or ""),
                        )
                    return _build_match_payload(
                        verb_inf=sep_v,
                        prep="",
                        case_tag="",
                        clicked_word=clicked_raw,
                        pronominal_note="",
                        has_refl_pron=has_refl_pron,
                    )

        # Case 3: Clicked token is a verb (or participle / zu-infinitive)
        if not _is_likely_noun_token(tokens, hit_idx):
            # 3a) Check if verb combines with a detached separable prefix in this clause
            sep_v_hits: List[str] = []
            for p_idx in particle_indices:
                if p_idx == hit_idx:
                    continue
                sep_v = _lemmatize_stem_for_prefix(clicked_low, tokens[p_idx][1])
                if sep_v and sep_v not in sep_v_hits:
                    sep_v_hits.append(sep_v)

            verb_forms_to_check = sep_v_hits + _lemmatize_verb_candidates(clicked_low)
            for v_inf in verb_forms_to_check:
                prep_hit = _find_prep_in_clause(tokens, v_inf, exclude_idx=hit_idx)
                if prep_hit:
                    prep, case_tag, pnote = prep_hit
                    entry = valency.get((v_inf, prep), {})
                    return _build_match_payload(
                        verb_inf=v_inf,
                        prep=prep,
                        case_tag=case_tag,
                        clicked_word=clicked_raw,
                        pronominal_note=pnote,
                        has_refl_pron=has_refl_pron,
                        always_refl=bool(entry.get("always_reflexive")),
                        ar_hint=str(entry.get("ar_hint") or ""),
                    )

            # 3b) Separable verb without governed preposition (e.g. "klicken ... an")
            if sep_v_hits:
                return _build_match_payload(
                    verb_inf=sep_v_hits[0],
                    prep="",
                    case_tag="",
                    clicked_word=clicked_raw,
                    pronominal_note="",
                    has_refl_pron=has_refl_pron,
                )

            # 3c) Participial/zu-infinitive separable form clicked directly ("angeklickt" -> "anklicken")
            for v_inf in verb_forms_to_check:
                if v_inf in separables and v_inf != clicked_low:
                    return _build_match_payload(
                        verb_inf=v_inf,
                        prep="",
                        case_tag="",
                        clicked_word=clicked_raw,
                        pronominal_note="",
                        has_refl_pron=has_refl_pron,
                    )

        # Case 4: Clicked token is an explicit preposition or contraction governed by a verb in the clause
        prep = _CONTRACTION_TO_PREP.get(clicked_low, clicked_low)
        if not _is_temporal_prep_phrase(tokens, hit_idx, prep):
            verb_cands = _collect_clause_verb_candidates(skip_idx=hit_idx)
            for _vidx, v_inf in verb_cands:
                entry = valency.get((v_inf, prep))
                if entry:
                    return _build_match_payload(
                        verb_inf=v_inf,
                        prep=prep,
                        case_tag=entry["case_tag"],
                        clicked_word=clicked_raw,
                        pronominal_note="",
                        has_refl_pron=has_refl_pron,
                        always_refl=entry["always_reflexive"],
                        ar_hint=entry["ar_hint"],
                    )

    return None


def resolve_contextual_german_target(clicked_word: str, context_sentence: str = "") -> Dict[str, Any]:
    """
    Symmetrically resolves prepositional verbs (including wo-/da- pronominal adverbs)
    and separable verbs within the clicked word's clause.
    Returns structured canonical fields with strict false-positive guards.
    """
    clean_word = " ".join(str(clicked_word or "").split()).strip()
    if not clean_word:
        return {
            "matched": False,
            "save_word": "",
            "case_tag": "",
            "pronominal_note": "",
            "display_lemma": "",
            "surface_form": "",
            "ar_hint": "",
        }

    # Only operate on single-word lookups (multi-word selections stay untouched)
    if " " not in clean_word and context_sentence:
        clauses = _split_clauses(context_sentence)
        # Prefer clause(s) containing clicked_word
        word_re = re.compile(rf"\b{re.escape(clean_word)}\b", re.IGNORECASE)
        matching_clauses = [c for c in clauses if word_re.search(c)]
        for cl in matching_clauses:
            hit = _resolve_in_single_clause(clean_word, cl)
            if hit:
                return hit

    return {
        "matched": False,
        "save_word": clean_word,
        "case_tag": "",
        "pronominal_note": "",
        "display_lemma": "",
        "surface_form": clean_word,
        "ar_hint": "",
    }


def parse_canonical_lemma_fields(
    display_lemma: str,
    clicked_word: str,
    context_sentence: str = "",
) -> Dict[str, str]:
    """
    Extracts clean `save_word` (without +D/+A/+G or '|'), `case_tag`, `pronominal_note`,
    and `surface_form` from a resolved `display_lemma` + context.
    """
    clean_clicked = " ".join(str(clicked_word or "").split()).strip()
    raw_dl = " ".join(str(display_lemma or "").split()).strip()
    raw_dl = re.sub(r"\s*\|\s*", "|", raw_dl)

    case_tag = ""
    m_case = re.search(r"\s*\+\s*(AKK|DAT|GEN|A|D|G)\b\.?\s*$", raw_dl, flags=re.IGNORECASE)
    if m_case:
        case_tag = _normalize_case_tag("+" + m_case.group(1))
        save_base = raw_dl[:m_case.start()].strip()
    else:
        save_base = raw_dl

    save_word = re.sub(r"([A-Za-zÄÖÜäöüß])\|([A-Za-zÄÖÜäöüß])", r"\1\2", save_base).strip()
    if not save_word:
        save_word = clean_clicked

    # Guardrail: never mangle 'vor sich hin + Verb' idioms into 'vor|<verb>'
    low_clicked = clean_clicked.lower()
    low_raw_dl = raw_dl.lower()
    if "vor sich hin" in low_clicked and (low_raw_dl.startswith("vor|") or not save_word.lower().startswith("vor sich")):
        save_word = clean_clicked
        raw_dl = clean_clicked

    pronominal_note = ""
    clicked_low = clean_clicked.lower()
    if clicked_low in PRONOMINAL_ADVERB_PREPS:
        pronominal_note = PRONOMINAL_ADVERB_PREPS[clicked_low][1]
    elif case_tag and context_sentence:
        ctx_tokens = {t.lower() for t in re.findall(r"[A-Za-zÄÖÜäöüß]+", context_sentence)}
        last_tok = save_word.split()[-1].lower() if save_word.split() else ""
        for tok_low in ctx_tokens:
            if tok_low in PRONOMINAL_ADVERB_PREPS and PRONOMINAL_ADVERB_PREPS[tok_low][0] == last_tok:
                pronominal_note = PRONOMINAL_ADVERB_PREPS[tok_low][1]
                break

    return {
        "save_word": save_word,
        "case_tag": case_tag,
        "pronominal_note": pronominal_note,
        "surface_form": clean_clicked,
        "display_lemma": raw_dl,
    }
