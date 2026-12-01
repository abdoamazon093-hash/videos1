import re
from typing import Optional

PHRASAL_PARTICLES = {
    "up", "down", "out", "off", "on", "in", "into", "over", "away",
    "back", "through", "around", "about", "along", "across", "ahead",
    "apart", "aside", "by", "for", "after", "under",
}

COMMON_PHRASAL_VERBS = {
    "put off", "figure out", "look forward to", "turn down", "get over",
    "come up with", "run out of", "bring up", "break down", "call off",
    "carry out", "catch up", "check in", "check out", "come across",
    "cut down on", "deal with", "drop by", "end up", "fall behind",
    "fill out", "find out", "follow up", "get along", "get away with",
    "give up", "go ahead", "go through", "grow up", "hand in",
    "hang out", "hold on", "keep up with", "look after", "look up",
    "make up", "pass away", "pick up", "point out", "pull over",
    "put up with", "rely on", "depend on", "set up", "show up",
    "sort out", "stand out", "take off", "take over", "throw away",
    "turn up", "work out", "wrap up",
}

COMMON_ENGLISH_VERBS = {
    "alleviate", "commence", "inquire", "undertake", "overcome", "forbid",
    "withdraw", "seek", "strive", "achieve", "acquire", "adapt", "address",
    "adjust", "admit", "adopt", "advise", "affect", "afford", "agree",
    "allow", "analyze", "announce", "apologize", "appear", "apply",
    "appreciate", "approach", "approve", "argue", "arise", "arrange",
    "assess", "assign", "assist", "assume", "assure", "attach", "attempt",
    "attend", "attract", "avoid", "become", "begin", "behave", "believe",
    "belong", "benefit", "borrow", "break", "bring", "build", "buy",
    "calculate", "cancel", "capture", "care", "carry", "catch", "cause",
    "celebrate", "challenge", "change", "choose", "claim", "clarify",
    "collaborate", "collect", "combine", "commit", "communicate",
    "compare", "compel", "compensate", "compete", "complain", "complete",
    "comply", "comprise", "conceal", "concede", "conceive", "concentrate",
    "conclude", "conduct", "confirm", "confront", "confuse", "connect",
    "consent", "conserve", "consider", "consist", "constitute", "construct",
    "consult", "consume", "contain", "contend", "continue", "contribute",
    "control", "convert", "convey", "convince", "cope", "correct", "cost",
    "count", "create", "criticize", "cure", "cut", "damage", "deal",
    "debate", "decide", "declare", "decline", "decrease", "dedicate",
    "defeat", "defend", "define", "delay", "delegate", "delete", "deliver",
    "demand", "demonstrate", "deny", "depart", "depend", "depict",
    "derive", "describe", "deserve", "design", "desire", "destroy",
    "detect", "determine", "develop", "devise", "devote", "differ",
    "diminish", "direct", "disagree", "disappear", "disappoint", "discover",
    "discuss", "dismiss", "display", "dispute", "distinguish", "distribute",
    "divide", "dominate", "donate", "doubt", "draft", "drag", "draw",
    "dream", "drink", "drive", "drop", "earn", "eat", "edit", "educate",
    "elect", "eliminate", "emerge", "emphasize", "employ", "enable",
    "encourage", "endure", "enforce", "engage", "enhance", "enjoy",
    "ensure", "enter", "entertain", "envision", "equip", "escape",
    "establish", "estimate", "evaluate", "evolve", "examine", "exceed",
    "exchange", "exclude", "excuse", "execute", "exercise", "exhibit",
    "exist", "expand", "expect", "experience", "explain", "explore",
    "export", "expose", "express", "extend", "extract", "face",
    "facilitate", "fail", "fall", "fear", "feature", "feed", "feel",
    "fight", "file", "fill", "filter", "finance", "find", "finish", "fix",
    "flee", "flow", "focus", "follow", "force", "forget", "forgive",
    "form", "formulate", "foster", "found", "frame", "freeze", "fulfill",
    "function", "fund", "gain", "gather", "generate", "give", "glance",
    "go", "govern", "grab", "grant", "grasp", "grow", "guarantee", "guard",
    "guess", "guide", "handle", "hang", "happen", "harm", "hate", "have",
    "head", "heal", "hear", "help", "hesitate", "hide", "highlight", "hire",
    "hit", "hold", "honor", "hope", "host", "hurt", "identify", "ignore",
    "illustrate", "imagine", "imitate", "impact", "implement", "imply",
    "import", "impose", "impress", "improve", "include", "incorporate",
    "increase", "indicate", "induce", "influence", "inform", "inherit",
    "initiate", "injure", "innovate", "input", "insist", "inspect",
    "inspire", "install", "instruct", "insure", "integrate", "intend",
    "interact", "interest", "interfere", "interpret", "interrupt",
    "introduce", "invade", "invent", "invest", "investigate", "invite",
    "involve", "isolate", "issue", "join", "judge", "jump", "justify",
    "keep", "kick", "kill", "kiss", "know", "lack", "land", "last",
    "laugh", "launch", "lead", "lean", "learn", "leave", "lend", "let",
    "lie", "lift", "like", "limit", "link", "list", "listen", "live",
    "load", "locate", "lock", "look", "lose", "love", "lower", "maintain",
    "make", "manage", "manifest", "manipulate", "manufacture", "map",
    "march", "mark", "market", "marry", "master", "match", "matter",
    "mean", "measure", "meet", "melt", "mention", "merge", "mind",
    "minimize", "miss", "mix", "modify", "monitor", "motivate", "mount",
    "move", "multiply", "murder", "name", "navigate", "need", "neglect",
    "negotiate", "nod", "nominate", "note", "notice", "notify", "nurture",
    "obey", "object", "oblige", "observe", "obtain", "occupy", "occur",
    "offend", "offer", "omit", "open", "operate", "oppose", "opt",
    "order", "organize", "originate", "outline", "output", "own",
    "pack", "paint", "panic", "participate", "pass", "pause", "pay",
    "perceive", "perform", "permit", "persuade", "pick", "pioneer",
    "place", "plan", "plant", "play", "plead", "please", "pledge",
    "point", "polish", "pollute", "ponder", "portray", "pose", "possess",
    "postpone", "pour", "practice", "praise", "pray", "precede",
    "predict", "prefer", "prepare", "prescribe", "present", "preserve",
    "preside", "press", "presume", "pretend", "prevail", "prevent",
    "price", "print", "proceed", "process", "proclaim", "procure",
    "produce", "profile", "profit", "progress", "prohibit", "project",
    "promise", "promote", "prompt", "pronounce", "propose", "protect",
    "protest", "prove", "provide", "provoke", "publish", "pull", "punish",
    "purchase", "pursue", "push", "put", "qualify", "question", "quit",
    "quote", "race", "raise", "range", "rank", "rate", "reach", "react",
    "read", "realize", "reap", "reason", "recall", "receive", "recognize",
    "recommend", "reconcile", "record", "recover", "recruit", "reduce",
    "refer", "reflect", "reform", "refrain", "refuse", "regain", "regard",
    "register", "regret", "regulate", "reinforce", "reject", "relate",
    "relax", "release", "relieve", "rely", "remain", "remark", "remember",
    "remind", "remove", "render", "renew", "rent", "repair", "repeat",
    "replace", "reply", "report", "represent", "reproduce", "request",
    "require", "rescue", "research", "resemble", "reserve", "reside",
    "resign", "resist", "resolve", "respect", "respond", "rest",
    "restore", "restrain", "restrict", "result", "resume", "retain",
    "retire", "retreat", "retrieve", "return", "reveal", "revenge",
    "reverse", "review", "revise", "revive", "reward", "ride", "ring",
    "rise", "risk", "rob", "roll", "rotate", "ruin", "rule", "run",
    "rush", "sacrifice", "sail", "satisfy", "save", "say", "scan",
    "scare", "scatter", "schedule", "score", "scratch", "scream",
    "screen", "search", "secure", "see", "seem", "seize", "select",
    "sell", "send", "sense", "separate", "serve", "set", "settle",
    "shake", "shape", "share", "shatter", "shed", "shelter", "shift",
    "shine", "ship", "shock", "shoot", "shop", "shout", "show", "shrink",
    "shut", "sigh", "sign", "signal", "simplify", "sing", "sink", "sit",
    "skip", "sleep", "slide", "slip", "slow", "smash", "smell", "smile",
    "smoke", "snap", "solve", "sort", "sound", "spark", "speak",
    "specify", "speculate", "speed", "spell", "spend", "spill", "spin",
    "split", "spoil", "sponsor", "spot", "spread", "spring", "squeeze",
    "stabilize", "stand", "stare", "start", "state", "stay", "steal",
    "steer", "stem", "step", "stick", "stimulate", "stir", "stop", "store",
    "strain", "strengthen", "stress", "stretch", "strike", "strip",
    "struggle", "study", "stuff", "stumble", "submit", "subscribe",
    "substitute", "succeed", "suffer", "suggest", "suit", "summarize",
    "supervise", "supply", "support", "suppose", "suppress", "surge",
    "surpass", "surprise", "surrender", "surround", "survey", "survive",
    "suspect", "suspend", "sustain", "swallow", "swear", "sweep", "swell",
    "swim", "swing", "switch", "symbolize", "tackle", "take", "talk",
    "tap", "target", "taste", "teach", "tear", "tease", "tell", "tempt",
    "tend", "terminate", "test", "thank", "think", "threaten", "thrive",
    "throw", "tie", "tighten", "tolerate", "toss", "touch", "tour",
    "trace", "track", "trade", "train", "transfer", "transform",
    "translate", "transmit", "transport", "trap", "travel", "treat",
    "trigger", "trim", "trust", "try", "turn", "twist", "type",
    "understand", "undo", "unfold", "unify", "unite", "unlock", "update",
    "upgrade", "uphold", "upset", "urge", "use", "utilize", "validate",
    "value", "vanish", "vary", "verify", "view", "violate", "visit",
    "visualize", "voice", "volunteer", "vote", "wait", "wake", "walk",
    "wander", "want", "warn", "warrant", "wash", "waste", "watch", "water",
    "wave", "wear", "weave", "weep", "weigh", "welcome", "whisper", "win",
    "wind", "wipe", "wish", "witness", "wonder", "work", "worry", "wrap",
    "write", "yell", "yield",
}

COMMON_ENGLISH_ADVERBS = {
    "subsequently", "seldom", "frequently", "eventually", "apparently",
    "hardly", "barely", "scarcely", "nevertheless", "moreover", "furthermore",
    "meanwhile", "otherwise", "approximately", "virtually", "merely",
    "ultimately", "initially", "primarily", "particularly", "significantly",
    "abroad", "almost", "already", "always", "often", "rarely", "usually",
}

COMMON_ENGLISH_ADJECTIVES = {
    "ubiquitous", "meticulous", "feasible", "eligible", "sufficient",
    "inevitable", "ambiguous", "resilient", "lucrative", "prominent",
    "crucial", "vital", "essential", "reliable", "versatile", "adjacent",
    "coherent", "diligent", "plausible", "reluctant", "tentative", "vivid",
}


def clean_verb_stem(v: str) -> str:
    t = (v or "").lower().strip()
    t = re.sub(r"^[#•\-\*\s]+", "", t)
    t = re.sub(r"\([^)]*\)", "", t).strip()
    if t.startswith("to "):
        t = t[3:].strip()
    return t


def classify_case(synonym: str = "", word: str = "", is_verb: bool = False) -> str:
    """
    Classifies an English vocabulary entry into one of:
    'phrasal' | 'verb' | 'noun' | 'adjective' | 'adverb' | 'idiom' | 'none'
    (Stored in vocabulary_words.grammatical_case for full DB/API compatibility).
    """
    w_raw = (word or "").strip()
    s_raw = (synonym or "").strip()
    combined_low = f"{w_raw} {s_raw}".lower()

    # 1. Explicit POS markers in headword or metadata
    if re.search(r"\b(phrasal|phr\.?\s*v\.?)\b", combined_low):
        return "phrasal"
    if re.search(r"\b(idiom|proverb|slang)\b", combined_low):
        return "idiom"
    if re.search(r"\(\s*adv\.?\s*\)|\badverb\b", combined_low):
        return "adverb"
    if re.search(r"\(\s*adj\.?\s*\)|\badjective\b", combined_low):
        return "adjective"
    if re.search(r"\(\s*n\.?\s*\)|\bnoun\b", combined_low):
        return "noun"
    if re.search(r"\(\s*v\.?\s*\)|\bverb\b", combined_low):
        return "verb"

    w_clean = clean_verb_stem(w_raw)
    w_clean = re.sub(r"\+\s*(v-ing|noun|obj|sth|sb).*$", "", w_clean, flags=re.IGNORECASE).strip()
    tokens = [tok for tok in re.split(r"\s+", w_clean) if tok]

    # 2. Phrasal Verb detection (exact match or verb + particle)
    if w_clean in COMMON_PHRASAL_VERBS:
        return "phrasal"
    if len(tokens) in (2, 3) and (tokens[0] in COMMON_ENGLISH_VERBS or is_verb):
        if any(p in PHRASAL_PARTICLES for p in tokens[1:]):
            # Avoid noun phrases; require verb root
            if tokens[0] in COMMON_ENGLISH_VERBS or w_raw.lower().startswith("to "):
                return "phrasal"

    # 3. Multi-word idioms (3+ words and not starting with to+verb/phrasal)
    if len(tokens) >= 3:
        return "idiom"

    # 4. Single-word checks
    if len(tokens) == 1:
        tok = tokens[0]
        if tok in COMMON_ENGLISH_ADVERBS or (tok.endswith("ly") and tok not in {"friendly", "likely", "lovely", "lonely", "daily", "early", "rely", "apply", "reply", "supply"}):
            return "adverb"
        if tok in COMMON_ENGLISH_ADJECTIVES or tok.endswith(("ful", "less", "ous", "ive", "able", "ible")):
            return "adjective"
        if tok in COMMON_ENGLISH_VERBS or is_verb or w_raw.lower().startswith("to "):
            return "verb"
        if tok.endswith(("tion", "sion", "ment", "ness", "ity", "ance", "ence", "ship", "hood", "ology")):
            return "noun"

    if is_verb:
        return "verb"

    # Multi-word 2-token non-phrasal phrases or collocations
    if len(tokens) == 2:
        if tokens[0] in COMMON_ENGLISH_VERBS and tokens[1] in {"to", "on", "for", "with", "in", "of", "from", "at"}:
            return "verb"
        if tokens[0] in COMMON_ENGLISH_VERBS:
            return "idiom"
        return "noun"

    return "noun" if w_clean else "none"
