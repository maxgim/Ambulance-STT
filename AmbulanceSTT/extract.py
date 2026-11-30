"""
extract.py - rule-based extraction of patient details from a transcript.

    from extract import extract_info
    info = extract_info("Patient name is John Smith, age 45. Heart rate 72 ...")

Returns:
    {
      "name":     "John Smith" or None,
      "age":      "45" (or "6 months") or None,
      "vitals":   {"Heart rate": "72 bpm", "Blood pressure": "120/80 mmHg",
                   "SpO2": "98 %", "Resp. rate": "16 /min",
                   "Temperature": "37.0 °C"}     # only keys that were found
      "symptoms": ["Fever (2 days)", "Dry cough", ...]
    }
Nothing is guessed: anything not said (or outside a sane range) is left out.
"""
import re

# ------------------------------------------------------------------
# 1. Spoken numbers -> digits ("seventy two" -> 72, "one twenty" -> 120)
# ------------------------------------------------------------------
_UNITS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
          "six": 6, "seven": 7, "eight": 8, "nine": 9}
_TEENS = {"ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
          "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
          "eighteen": 18, "nineteen": 19}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
         "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_VALUES = {**_UNITS, **_TEENS, **_TENS}

_ALT = "|".join(sorted(list(_VALUES) + ["hundred", "point"],
                       key=len, reverse=True))
_RUN_RE = re.compile(r"\b(?:%s)(?:[\s-]+(?:%s))*\b" % (_ALT, _ALT), re.I)


def _simple(tokens):
    return sum(_VALUES[t] for t in tokens)


def _parse_int(tokens):
    if not tokens:
        return 0
    if "hundred" in tokens:
        i = tokens.index("hundred")
        return (_simple(tokens[:i]) or 1) * 100 + _simple(tokens[i + 1:])
    # Shorthand used for blood pressure: "one twenty" = 120, "one ten" = 110
    if (len(tokens) >= 2 and tokens[0] in _UNITS and 1 <= _UNITS[tokens[0]] <= 9
            and (tokens[1] in _TENS or tokens[1] in _TEENS)):
        return _UNITS[tokens[0]] * 100 + _simple(tokens[1:])
    return _simple(tokens)


def _convert_run(m):
    original = m.group(0)
    tokens = [t for t in re.split(r"[\s-]+", original.lower()) if t]
    try:
        if "point" in tokens:
            i = tokens.index("point")
            whole, frac = tokens[:i], tokens[i + 1:]
            if not frac or any(t not in _UNITS for t in frac):
                return original
            whole_val = _parse_int(whole) if whole else 0
            return "%d.%s" % (whole_val, "".join(str(_UNITS[t]) for t in frac))
        return str(_parse_int(tokens))
    except KeyError:
        return original


def normalize(text):
    text = text.replace("\u00a0", " ")
    text = re.sub(r"\bhundred\s+and\b", "hundred", text, flags=re.I)
    # "S.p.O. 2", "sp o2", "SPO two" -> spo2
    text = re.sub(r"\bs\.?\s?p\.?\s?[o0]\.?\s?(?:2|two)\b", "spo2", text,
                  flags=re.I)
    # "B.P." -> bp
    text = re.sub(r"\bb\.\s?p\b\.?", "bp", text, flags=re.I)
    return _RUN_RE.sub(_convert_run, text)


# ------------------------------------------------------------------
# 2. Name and age
# ------------------------------------------------------------------
_NAME_WORD = r"[A-Z][A-Za-z'’-]*"
_ANY_WORD = r"[A-Za-z][A-Za-z'’-]*"
_TITLE = r"(?:(?:Mr|Mrs|Ms|Miss|Mister|Master|Baby)\.?\s+)?"
_TITLE_I = r"(?:(?:mr|mrs|ms|miss|mister|master|baby)\.?\s+)?"
_CAP_NAME = r"(" + _NAME_WORD + r"(?:\s+" + _NAME_WORD + r"){0,2})"
_ANY_NAME = r"(" + _ANY_WORD + r"(?:\s+" + _ANY_WORD + r"){0,2})"

_NAME_PATTERNS = [
    # Explicit "name is ..." - works even if Whisper wrote the name in lowercase
    re.compile(r"\b(?:patient(?:'s|’s)?\s+name|my\s+name|name|naam)"
               r"(?:\s*(?:'s|’s))?\s*(?:(?:is|was|:|-|,)\s*)?"
               + _TITLE_I + _ANY_NAME, re.I),
    re.compile(r"\b(?:called|named|call\s+me)\s+" + _TITLE_I + _ANY_NAME,
               re.I),
    # Looser introductions - require a capitalised name
    re.compile(r"(?i:\b(?:i\s+am|i'm|i’m|this\s+is|patient\s+is|patient|"
               r"we\s+have))\s*[:,]?\s+" + _TITLE + _CAP_NAME),
]

_NAME_STOP = {
    "age", "aged", "is", "was", "are", "am", "and", "the", "a", "an", "has",
    "have", "had", "with", "years", "year", "old", "yrs", "complaining",
    "complains", "presenting", "presents", "suffering", "feeling", "having",
    "experiencing", "male", "female", "man", "woman", "boy", "girl", "heart",
    "pulse", "bp", "blood", "spo2", "oxygen", "temperature", "temp",
    "respiratory", "resp", "he", "she", "it", "we", "they", "i", "who",
    "here", "now", "also", "not", "your", "my", "dr", "doctor", "name",
    "patient", "symptoms", "vitals", "today", "came", "comes", "coming",
    "from", "of", "in", "on", "at", "for", "to", "but", "so", "then",
    "okay", "ok", "fine", "good", "well", "unwell", "sick", "ill", "very",
    "just", "since", "number", "no", "yes", "reports", "reported", "says",
    "said", "visiting", "here", "admitted", "referred", "sir", "madam",
}


def _clean_name(raw):
    out = []
    for w in raw.split():
        if w.lower().strip(".'’-") in _NAME_STOP:
            break
        out.append(w)
    if not out:
        return None
    return " ".join(w[:1].upper() + w[1:] for w in out)


def _find_name(text):
    for pat in _NAME_PATTERNS:
        for m in pat.finditer(text):
            name = _clean_name(m.group(1))
            if name:
                return name
    return None


_AGE_PATTERNS = [
    re.compile(r"\bage[d]?\s*(?:is|of|:|-)?\s*(\d{1,3})\b", re.I),
    re.compile(r"\b(\d{1,3})[\s-]*(?:years?|yrs?)[\s-]*(?:old|of\s+age)\b", re.I),
    re.compile(r"\b(\d{1,3})\s*(?:y/o|yo|yrs)\b", re.I),
]
_AGE_MONTHS = re.compile(r"\b(\d{1,2})[\s-]*months?[\s-]*old\b", re.I)


def _find_age(text):
    for pat in _AGE_PATTERNS:
        for m in pat.finditer(text):
            n = int(m.group(1))
            if 0 <= n <= 120:
                return str(n)
    m = _AGE_MONTHS.search(text)
    if m:
        return "%s months" % int(m.group(1))
    return None


# ------------------------------------------------------------------
# 3. Vitals
# ------------------------------------------------------------------
def _num(pattern_list, text, lo, hi):
    """First number captured by any pattern that is inside [lo, hi]."""
    for pat in pattern_list:
        for m in pat.finditer(text):
            v = float(m.group(1))
            if lo <= v <= hi:
                return v
    return None


def _fmt(v):
    return str(int(v)) if float(v).is_integer() else str(v)


_HR = [
    re.compile(r"\b(?:heart\s*rate|hr\b|pulse(?!\s*ox)(?:\s*rate)?)"
               r"\D{0,15}?(\d{2,3})\b", re.I),
    re.compile(r"\b(\d{2,3})\s*(?:bpm|beats?\s*(?:per|a|/)\s*min(?:ute)?s?)",
               re.I),
]
_SPO2 = [
    re.compile(r"\b(?:spo2|o2\s*sat(?:uration)?s?|"
               r"oxygen\s*(?:sat(?:uration)?s?|level)|saturation|sats?\b)"
               r"\D{0,15}?(\d{2,3}(?:\.\d)?)\b", re.I),
]
_BP_SEP = [
    re.compile(r"\b(?:bp\b|blood\s*pressure)\D{0,15}?(\d{2,3})\s*"
               r"(?:/|over|by|\\)\s*(\d{2,3})\b", re.I),
    re.compile(r"\b(?:bp\b|blood\s*pressure)\D{0,15}?(\d{2,3})\s+"
               r"(?:and\s+)?(\d{2,3})\b", re.I),
    re.compile(r"\b(\d{2,3})\s*/\s*(\d{2,3})\b"),
]
_RR = [
    re.compile(r"\b(?:resp(?:iratory|iration)?s?\.?\s*rate|respirations?|"
               r"breathing\s*rate|rr\b|resps?\b)\D{0,15}?(\d{1,2})\b", re.I),
    re.compile(r"\b(\d{1,2})\s*(?:breaths?|respirations?)\s*(?:per|a|/)\s*min",
               re.I),
]
_TEMP = re.compile(
    r"(?:\btemp(?:erature)?\b|\bfever\s+of\b)\D{0,15}?(\d{2,3}(?:\.\d+)?)"
    r"\s*(?:°|º|degrees?)?\s*(celsius|fahrenheit|c\b|f\b)?", re.I)


def _find_bp(text):
    for pat in _BP_SEP:
        for m in pat.finditer(text):
            s, d = int(m.group(1)), int(m.group(2))
            if 60 <= s <= 260 and 30 <= d <= 150 and s > d:
                return "%d/%d mmHg" % (s, d)
    return None


def _find_temp(text):
    for m in _TEMP.finditer(text):
        v = float(m.group(1))
        unit = (m.group(2) or "").lower()[:1]
        if not unit:
            unit = "f" if v >= 50 else "c"
        if unit == "c" and 30 <= v <= 45:
            return "%.1f °C" % v
        if unit == "f" and 86 <= v <= 113:
            return "%.1f °F" % v
    return None


def _find_vitals(text):
    vitals = {}
    v = _num(_HR, text, 30, 220)
    if v is not None:
        vitals["Heart rate"] = "%s bpm" % _fmt(v)
    bp = _find_bp(text)
    if bp:
        vitals["Blood pressure"] = bp
    v = _num(_SPO2, text, 50, 100)
    if v is not None:
        vitals["SpO2"] = "%s %%" % _fmt(v)
    v = _num(_RR, text, 6, 60)
    if v is not None:
        vitals["Resp. rate"] = "%s /min" % _fmt(v)
    t = _find_temp(text)
    if t:
        vitals["Temperature"] = t
    return vitals


# ------------------------------------------------------------------
# 4. Symptoms
# ------------------------------------------------------------------
_SYMPTOMS = [
    ("dry cough", r"dry\s+cough"),
    ("productive cough", r"(?:productive|wet)\s+cough"),
    ("cough", r"cough(?:ing)?"),
    ("fever", r"fever(?:ish)?|high\s+temperature"),
    ("headache", r"head\s*aches?"),
    ("fatigue", r"fatigue|tiredness|tired"),
    ("chest pain", r"chest\s+(?:pain|tightness|discomfort)"),
    ("shortness of breath",
     r"shortness\s+of\s+breath|breathlessness|dyspn(?:o)?ea|"
     r"difficulty\s+(?:in\s+)?breathing|breathing\s+difficulty"),
    ("sore throat", r"sore\s+throat|throat\s+pain"),
    ("runny nose", r"runny\s+nose|nasal\s+discharge"),
    ("nasal congestion",
     r"(?:stuffy|blocked)\s+nose|nasal\s+congestion|congestion"),
    ("nausea", r"nausea|nauseous"),
    ("vomiting", r"vomit(?:ing|s)?"),
    ("diarrhea", r"diarrh?o?ea"),
    ("constipation", r"constipation"),
    ("abdominal pain",
     r"(?:abdominal|stomach|belly|tummy)\s+(?:pain|ache)|stomach\s*ache"),
    ("body ache", r"body\s+(?:aches?|pains?)|myalgia"),
    ("joint pain", r"joint\s+pains?|arthralgia"),
    ("back pain", r"back\s*(?:pain|ache)"),
    ("dizziness", r"dizz(?:y|iness)|giddiness|light\s*headed(?:ness)?"),
    ("weakness", r"weakness|feeling\s+weak"),
    ("chills", r"chills|shivering|rigors?"),
    ("sweating", r"sweating|night\s+sweats"),
    ("palpitations", r"palpitations?"),
    ("loss of appetite", r"loss\s+of\s+appetite|poor\s+appetite"),
    ("loss of taste/smell", r"loss\s+of\s+(?:taste|smell)"),
    ("wheezing", r"wheez(?:e|ing)"),
    ("rash", r"rash(?:es)?"),
    ("swelling", r"swelling"),
]
_SYM_RES = [(n, re.compile(r"\b(?:%s)\b" % p, re.I)) for n, p in _SYMPTOMS]

_SENT_END = re.compile(r"[.;!?\n](?!\d)")
_NEG = re.compile(r"\b(?:no|denies|denied|denying|without|negative\s+for|"
                  r"never|free\s+of|absence\s+of|nil|has\s+no|had\s+no|"
                  r"not\s+(?:having|had|have|complaining|experiencing)|"
                  r"(?:does|did)\s+not\s+have|doesn't\s+have)\b", re.I)
_CONTRAST = re.compile(r"\b(?:but|however|although|though)\b", re.I)

_DUR = re.compile(
    r"\b(?:for|since|over|in|x)\s+(?:the\s+)?(?:(?:last|past)\s+)?"
    r"(\d+|an?|a\s+few|few|a\s+couple\s+of|couple\s+of|several)\s*"
    r"(hours?|days?|weeks?|months?|years?)\b", re.I)
_DUR_SINCE = re.compile(
    r"\bsince\s+(yesterday|last\s+night|this\s+morning|last\s+week|"
    r"last\s+month|last\s+year|the\s+morning)\b", re.I)
_DUR_BEFORE = re.compile(
    r"(\d+|an?|few)[\s-]*(hours?|days?|weeks?|months?)\s+"
    r"(?:of|history\s+of)\s+(?:(?:mild|high|severe|low\s+grade)\s+)*$", re.I)

_GAP_OK = re.compile(r"^[\s,&]*(?:and|as\s+well\s+as|along\s+with|with|plus)?"
                     r"[\s,&]*$", re.I)

_TRIGGER = re.compile(
    r"\b(?:complain(?:ing|s|ed)?\s+of|c/o|presenting\s+with|presents\s+with|"
    r"suffering\s+from|suffers\s+from|experiencing|"
    r"symptoms?\s+(?:are|include[sd]?|is|of))\b", re.I)
_VITAL_STOP = re.compile(
    r"\b(?:heart\s*rate|pulse|bp\b|blood\s*pressure|spo2|oxygen|saturation|"
    r"temperature|temp\b|respiratory|resp\b|age[d]?\b|vitals?|"
    r"on\s+examination|examination|o/e)", re.I)
_SPLIT = re.compile(r"\s*(?:,|;|&|\band\b|\bas\s+well\s+as\b|"
                    r"\balong\s+with\b|\bplus\b)\s*", re.I)
_LEAD = re.compile(r"^(?:a|an|the|some|my|his|her|their|very|really|also|"
                   r"just|having|and|with)\s+", re.I)
_PIECE_SKIP = {"symptoms", "symptom", "problems", "problem", "issues",
               "issue", "it", "that", "this", "well", "fine", "good", "been"}


def _fmt_dur(qty, unit):
    q = qty.lower().strip()
    q = re.sub(r"\s+", " ", q)
    if q in ("a", "an", "1"):
        n, plural = "1", False
    elif q in ("a few", "few"):
        n, plural = "few", True
    elif q in ("a couple of", "couple of"):
        n, plural = "2", True
    elif q == "several":
        n, plural = "several", True
    else:
        n, plural = q, q != "1"
    unit = unit.lower().rstrip("s")
    return "%s %s%s" % (n, unit, "s" if plural else "")


def _find_dur(chunk):
    m = _DUR.search(chunk)
    if m:
        return _fmt_dur(m.group(1), m.group(2))
    m = _DUR_SINCE.search(chunk)
    if m:
        return "since " + re.sub(r"\s+", " ", m.group(1).lower())
    return None


def _sentence_bounds(text, pos):
    start = 0
    for m in _SENT_END.finditer(text, 0, pos):
        start = m.end()
    m = _SENT_END.search(text, pos)
    return start, (m.start() if m else len(text))


def _is_negated(text, s):
    sent_start, _ = _sentence_bounds(text, s)
    pre = text[max(sent_start, s - 40):s]
    parts = _CONTRAST.split(pre)
    return bool(_NEG.search(parts[-1]))


def _cap(s):
    return s[:1].upper() + s[1:]


def _find_symptoms(text):
    # 1) known symptoms
    hits = []
    for name, rx in _SYM_RES:
        for m in rx.finditer(text):
            hits.append((m.start(), m.end(), name))
    # drop matches contained inside a longer one ("cough" inside "dry cough")
    hits = [h for h in hits
            if not any(o is not h and o[0] <= h[0] and h[1] <= o[1]
                       and (o[1] - o[0]) > (h[1] - h[0]) for o in hits)]
    hits.sort()

    found = []  # [name, duration, start, end]
    for s, e, name in hits:
        if _is_negated(text, s):
            continue
        found.append([name, None, s, e])

    for i, f in enumerate(found):
        _, sent_end = _sentence_bounds(text, f[3])
        limit = sent_end
        if i + 1 < len(found) and found[i + 1][2] < limit:
            limit = found[i + 1][2]
        dur = _find_dur(text[f[3]:limit])
        if not dur:
            m = _DUR_BEFORE.search(text[max(0, f[2] - 30):f[2]])
            if m:
                dur = _fmt_dur(m.group(1), m.group(2))
        f[1] = dur
    # "fever and cough for 2 days": earlier symptom shares the later duration
    for i in range(len(found) - 2, -1, -1):
        if found[i][1] is None and found[i + 1][1]:
            gap = text[found[i][3]:found[i + 1][2]]
            if _GAP_OK.match(gap):
                found[i][1] = found[i + 1][1]

    results, seen = [], set()
    for name, dur, _s, _e in found:
        if name in seen:
            continue
        seen.add(name)
        results.append("%s (%s)" % (_cap(name), dur) if dur else _cap(name))

    # 2) free-form phrases after "complaining of ...", "presenting with ..."
    for m in _TRIGGER.finditer(text):
        _, sent_end = _sentence_bounds(text, m.end())
        phrase = text[m.end():sent_end]
        stop = _VITAL_STOP.search(phrase)
        if stop:
            phrase = phrase[:stop.start()]
        for piece in _SPLIT.split(phrase):
            dur = _find_dur(piece)
            piece = re.sub(r"\b(?:for|since|from|over|in|x)\b.*$", "", piece,
                           flags=re.I).strip(" .:-")
            while _LEAD.match(piece):
                piece = _LEAD.sub("", piece, count=1)
            words = piece.split()
            if (len(piece) < 3 or len(words) > 6 or re.search(r"\d", piece)
                    or piece.lower() in _PIECE_SKIP or _NEG.match(piece)
                    or any(rx.search(piece) for _, rx in _SYM_RES)):
                continue
            label = _cap(piece.lower())
            if label.lower() in seen:
                continue
            seen.add(label.lower())
            results.append("%s (%s)" % (label, dur) if dur else label)
    return results


# ------------------------------------------------------------------
# Public API
# ------------------------------------------------------------------
def extract_info(text):
    t = normalize(text or "")
    return {
        "name": _find_name(t),
        "age": _find_age(t),
        "vitals": _find_vitals(t),
        "symptoms": _find_symptoms(t),
    }


if __name__ == "__main__":
    import json
    import sys
    sample = " ".join(sys.argv[1:]) or (
        "Patient name is John Smith, age forty five. He is complaining of "
        "fever and dry cough for two days, and headache. Heart rate seventy "
        "two, BP one twenty over eighty, SpO2 ninety eight percent, "
        "respiratory rate sixteen, temperature ninety nine point five."
    )
    print(json.dumps(extract_info(sample), indent=2, ensure_ascii=False))