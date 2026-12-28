"""The other correct readings of a written reference, for scoring a transcript against the one that was spoken.

The normalizers map the reference and the transcript to one form each. That works while every reading of an item can be
folded to the same words, but many written items have several correct readings that share no words: "12,50 €" is "douze
euros cinquante" or "douze virgule cinquante euros", "09/10" is "neuf octobre" or "neuf dix", "4471" is "four thousand
four hundred seventy-one" or "four four seven one". Only one of them matched, and a model that said another correct one
was charged an error per word.

`closest_reference` goes through the written items of a reference (a date, an amount, a code, ...) and replaces an item
by another of its readings when the transcript is then closer. It never changes the transcript, and it keeps the
original when no listed reading is closer, so it can only remove errors, for every model alike. A reading that is not
listed (a wrong digit, a dropped cent, "-5 °C" without its sign) still counts in full.

Before that search, prepare_components makes separators in ranges and software versions
explicit. Component boundaries come from the transcript itself, never from splitting
the digits of a single ASR number to match a reference.

Languages: the five of gradium-hard-sentences. Any other language, or a text without such an item, is left as it is.
"""

import re
from collections.abc import Callable
from functools import lru_cache

import num2words

from normalizer.normalizer import _MONTHS, expand_ranges
from normalizer.times_ordinals import roman_to_int

LANGUAGES = ("en", "fr", "es", "pt", "de")

MONTHS = {
    "fr": "janvier février mars avril mai juin juillet août septembre octobre novembre décembre".split(),
    "es": "enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre".split(),
    "pt": "janeiro fevereiro março abril maio junho julho agosto setembro outubro novembro dezembro".split(),
    "de": "Januar Februar März April Mai Juni Juli August September Oktober November Dezember".split(),
}
RANGE_WORD = {"fr": "à", "es": "a", "pt": "a", "de": "bis"}
MINUS_WORD = {"fr": "moins", "es": "menos", "pt": "menos", "de": "minus"}
NUMBER_SIGN = {"fr": ["numéro", "hashtag"], "es": ["número", "almohadilla", "hashtag"], "pt": ["número", "hashtag"],
               "de": ["Nummer", "Hashtag"]}
# A symbol of a web address, a file name or a code, with the names it is read by.
SYMBOL_NAMES = {
    "fr": {".": ["point"], "@": ["arobase", "at"], "-": ["tiret"], "_": ["underscore", "tiret bas"], "/": ["slash", "barre oblique"]},
    "es": {".": ["punto"], "@": ["arroba"], "-": ["guion", "guión"], "_": ["guion bajo", "guión bajo"], "/": ["barra", "slash"]},
    "pt": {".": ["ponto"], "@": ["arroba"], "-": ["hífen", "traço"], "_": ["underline", "underscore", "sublinhado"], "/": ["barra"]},
    "de": {".": ["Punkt"], "@": ["at", "ät"], "-": ["Bindestrich", "Strich"], "_": ["Unterstrich"], "/": ["Schrägstrich", "Slash"]},
}
DASH_WORDS = {"dash", "hyphen", "tiret", "guion", "guión", "hífen", "hifen", "traço", "bindestrich", "strich"}
PLUS_WORDS = {"plus", "más", "mas", "mais"}
# Currency sign -> (its name, its cents). The sign may stand before or after the amount.
CURRENCIES = {
    "fr": {"€": ("euros", "centimes"), "$": ("dollars", "cents"), "£": ("livres", "pence")},
    "es": {"€": ("euros", "céntimos"), "US$": ("dólares", "centavos"), "$": ("dólares", "centavos"), "£": ("libras", "peniques")},
    "pt": {"R$": ("reais", "centavos"), "€": ("euros", "cêntimos"), "US$": ("dólares", "centavos"), "$": ("dólares", "centavos"),
           "£": ("libras", "pence")},
    "de": {"€": ("Euro", "Cent"), "US$": ("US-Dollar", "Cent"), "$": ("Dollar", "Cent"), "CHF": ("Franken", "Rappen"),
           "£": ("Pfund", "Pence")},
}
CENTS_JOINERS = {"fr": ["", "et "], "es": ["con ", "y "], "pt": ["e "], "de": ["", "und "]}
# The scale written next to an amount ("1,5 M€", "R$ 2,3 bi"), with the preposition before the currency.
SCALES = {
    "fr": {"M": "millions d'", "Md": "milliards d'", "k": "mille "},
    "es": {"M": "millones de ", "k": "mil "},
    "pt": {"M": "milhões de ", "mi": "milhões de ", "bi": "bilhões de ", "mil": "mil "},
    "de": {"Mio.": "Millionen ", "Mrd.": "Milliarden ", "M": "Millionen "},
}


@lru_cache(maxsize=None)
def _number_phrases(lang):
    """(pattern of the numbers 0-999 in words, longest first; phrase -> digits)."""
    digits = {re.sub(r"[\s-]+", " ", num2words.num2words(n, lang=lang)): str(n) for n in range(1000)}
    digits.update({"en": {"oh": "0", "o": "0"}, "de": {"zwo": "2"}, "pt": {"meia": "6"}}.get(lang, {}))
    phrases = sorted(digits, key=len, reverse=True)
    return "|".join(re.escape(p).replace(r"\ ", r"[\s-]+") for p in phrases), digits


@lru_cache(maxsize=None)
def _ordinal(n, lang):
    """Every form of an ordinal: gender, number and case, and the short form before a noun ("tercer")."""
    word = num2words.num2words(n, lang=lang, to="ordinal")
    if lang == "de":
        return [word.rstrip("r") + ending for ending in ("", "n", "r", "s", "m")]
    feminine = re.sub(r"o\b", "a", word)
    return [word, feminine, *([word[:-1]] if lang == "es" and re.search(r"(?:primero|tercero)$", word) else [])]


# Each rule yields (start, end, other readings) for the matches of one kind of item
_NUMERIC_DATE = re.compile(r"(?<![\w/.-])(\d{1,2})([/.])(\d{1,2})(?:\2(\d{4}|\d{2}))?(?![\d/]|[.,]\d)")
_ISO_DATE = re.compile(r"(?<![\w-])(\d{4})-(\d\d)-(\d\d)(?![\w-])")


def _named_date(day, month, year, lang):
    """The readings of a date with the name of its month."""
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return []
    name = MONTHS[lang][month - 1]
    if lang == "de":
        ends = [f" {year}"] if year else [""]
        return [f"{d} {m}{end}" for d in (f"{day}.", *_ordinal(day, "de")) for m in (name, *_ordinal(month, "de")[:2]) for end in ends]
    days = [str(day)] + ({"fr": ["premier"], "es": ["primero"], "pt": ["primeiro"]}[lang] if day == 1 else [])
    if lang == "fr":
        return [f"{d} {name}" + (f" {year}" if year else "") for d in days]
    ends = [f" {of} {year}" for of in ("de", "del", "do")] + [f" {year}"] if year else [""]
    return [f"{d} de {name}{end}" for d in days for end in ends]


def _dates(text, lang, _):
    for m in _NUMERIC_DATE.finditer(text):
        a, separator, b, year = int(m[1]), m[2], int(m[3]), m[4]
        if lang == "en":
            # The references are day first, but "09/10" does not say so, and "September tenth" is how an American
            # voice reads it. "23/09" can only be day first. A fraction ("1/4") has no zeros.
            if separator == "/" and len(m[1]) == len(m[3]) == 2 and a <= 12 and b <= 31:
                yield m.start(), m.end(), [f"{int(x)}/{int(y)}" + (f"/{year}" if year else "") for x, y in ((a, b), (b, a))]
            continue
        if separator == "." and not year and lang != "de":
            continue  # "20.11" is a version
        yield m.start(), m.end(), _named_date(a, b, f"20{year}" if year and len(year) == 2 else year, lang)
    for m in _ISO_DATE.finditer(text):
        year, month, day = m[1], int(m[2]), int(m[3])
        if lang == "en":
            # ISO fixes the calendar date. English month names fold both
            # "December first" and "the first of December" to the same key.
            if 1 <= month <= 12 and 1 <= day <= 31:
                ordinal = num2words.num2words(day, lang="en", to="ordinal")
                named = f"{_MONTHS[month - 1]} {ordinal}"
                yield m.start(), m.end(), [f"{named} {year}", f"{year} {named}", f"{day:02}/{month:02}/{year}"]
        else:
            yield m.start(), m.end(), _named_date(day, month, year, lang)


@lru_cache(maxsize=None)
def _amount_patterns(lang):
    signs = "|".join(re.escape(s) for s in sorted(CURRENCIES[lang], key=len, reverse=True))
    scales = "|".join(re.escape(s) for s in sorted(SCALES[lang], key=len, reverse=True))
    number = r"(?P<whole>\d{1,3}(?:[.\s\u202f\xa0]\d{3})+|\d+)(?:,(?P<frac>\d{1,2}))?"
    return (re.compile(rf"(?<![\w.,])(?P<minus>[-−]\s?)?{number}\s?(?P<scale>{scales})?\s?(?P<sign>{signs})(?!\w)"),
            re.compile(rf"(?<!\w)(?P<minus>[-−]\s?)?(?P<sign>{signs})\s?{number}(?:\s?(?P<scale>{scales})(?!\w))?(?![\d,])"))


def _amounts(text, lang, _):
    if lang == "en":
        return
    for pattern in _amount_patterns(lang):
        for m in pattern.finditer(text):
            whole, frac = re.sub(r"\D", "", m["whole"]), m["frac"]
            minus = f"{MINUS_WORD[lang]} " if m["minus"] else ""
            name, cents = CURRENCIES[lang][m["sign"]]
            if m["scale"]:
                of = SCALES[lang][m["scale"]]
                if of.endswith("d'") and name[0] not in "aeiou":
                    of = of[:-2] + "de "
                yield m.start(), m.end(), [f"{minus}{whole}{',' + frac if frac else ''} {of}{name}"]
            elif frac is None or int(frac) == 0:
                yield m.start(), m.end(), [f"{minus}{whole} {name}"]
            else:
                value = int(frac.ljust(2, "0"))
                readings = [f"{minus}{whole} {name} {j}{value}{c}" for j in {"", *CENTS_JOINERS[lang]} for c in ("", f" {cents}")]
                yield m.start(), m.end(), readings + ([f"{minus}{value} {cents}"] if whole == "0" else [])


def _temperatures(text, lang, _):
    if lang == "en":
        return
    for m in re.finditer(r"(?<![\w.,])([-−]?)\s?(\d+(?:[.,]\d+)?)\s?°\s?C\b", text):
        number = f"{MINUS_WORD[lang]} {m[2]}" if m[1] else m[2]
        readings = [f"{number} °C"] if m[1] else []
        yield m.start(), m.end(), readings + ([f"{number} grados centígrados"] if lang == "es" else [])


def _ranges(text, lang, _):
    if lang == "en":
        return
    side = r"\d+(?:[.,:]\d+|\s?h(?:\d\d)?)?"
    for m in re.finditer(rf"(?<![\w.,:/#-])({side})\s?[-–]\s?({side})(?![\w:/-]|[.,]\d)", text):
        low, high = (float(re.sub(r"\D+", ".", s).rstrip(".")) for s in m.groups())
        if low < high and not re.match(r"0\d", m[1]) and not re.match(r"0\d{2}", m[2]):  # "2026-0417" is a code
            yield m.start(), m.end(), [f"{m[1]} {RANGE_WORD[lang]} {m[2]}"]


def _times(text, lang, _):
    if lang == "en":
        return
    for m in re.finditer(r"(?<![\w.,:-])([01]?\d|2[0-4])(?::|\s?h\s?|\.(?=\d\d\sUhr))([0-5]\d)?(?![\w:]|[.,]\d)(\sUhr\b)?", text):
        hour, minute = str(int(m[1])), int(m[2] or 0)
        if not m[2] and "h" not in m[0]:
            continue
        hours = {"fr": ["heures"], "es": ["horas"], "pt": ["horas"], "de": ["Uhr"]}[lang]
        if minute == 0:
            yield m.start(), m.end(), [hour, f"{hour} {hours[0]}"]
            continue
        if lang in ("fr", "de"):
            readings = [f"{hour} {hours[0]} {minute}"]
            if lang == "fr" and minute == 30:
                readings.append(f"{hour} heures et demie")
        else:
            conjunction = "y" if lang == "es" else "e"
            readings = [f"{hour} {h}{conjunction} {minute}{end}" for h in ("", "horas ") for end in ("", " minutos")]
            if minute == 30:
                readings.append(f"{hour} {conjunction} {'media' if lang == 'es' else 'meia'}")
            if minute == 15 and lang == "es":
                readings.append(f"{hour} y cuarto")
        yield m.start(), m.end(), readings


def _ordinals(text, lang, _):
    if lang in ("es", "pt"):
        for m in re.finditer(r"(?<![\w.,])(\d{1,3})\.?(?:[ºª]|er\b)", text):
            yield m.start(), m.end(), _ordinal(int(m[1]), lang)
    if lang == "de":
        for m in re.finditer(r"(?<![\w.,])(\d{1,3})\.(?=\s[^\W\d])", text):
            yield m.start(), m.end(), _ordinal(int(m[1]), "de")
    if lang != "en":
        for m in re.finditer(r"(?<![\w-])([IVX]{2,6})(\.?)(?![\w-])", text):  # "chapitre IV", "Heinrich VIII."
            value = roman_to_int(m[1])
            royal = [f"{article} {o}" for article in ("der", "die", "dem", "den") for o in _ordinal(value, "de")] if lang == "de" else []
            yield m.start(), m.end(), [str(value), *royal]


def _number_signs(text, lang, _):
    if lang == "en":
        return
    for m in re.finditer(r"#\s?(?=\w)|(?<!\w)[Nn]\.?\s?[º°]\s?(?=\w)", text):
        yield m.start(), m.end(), [f"{word} " for word in NUMBER_SIGN[lang]]


def _versions(text, lang, _):
    if lang == "en":
        return
    for m in re.finditer(r"(?<![\w.,])\d+(?:\.\d+)+(?![\w]|[.,]\d)", text):
        if not re.fullmatch(r"\d{1,3}(?:\.\d{3})+", m[0]):  # "8.849" groups thousands
            yield m.start(), m.end(), [m[0].replace(".", f" {SYMBOL_NAMES[lang]['.'][0]} ")]


def _addresses(text, lang, transcript):
    """A web address, an e-mail address or a file name, each symbol under the name the transcript uses for it."""
    if lang == "en":
        return
    heard = transcript.lower()
    for m in re.finditer(r"(?:https?://)?(?=[^\s,;]*[a-zA-Z_])(?=[^\s,;]*(?:\w\.[a-z][a-z0-9]{1,4}\b|@|\w_\w))\w[^\s,;]*\w", text):
        address = re.sub(r"^https?://", "", m[0])
        spoken = address
        for symbol, names in SYMBOL_NAMES[lang].items():
            name = next((n for n in names if n.lower() in heard), None)
            spoken = spoken.replace(symbol, f" {name} " if name else symbol if symbol == "." else " ")
        yield m.start(), m.end(), [address, spoken, re.sub(r"[_-]", " ", address)]


_CODE = re.compile(r"(?<![\w.,/-])\+?\(?[A-Z0-9]+(?![a-z])(?:[\s\-/().]{1,2}[A-Z0-9]+(?![a-zà-ÿ]))*(?:-[a-z]{1,3}\b)?(?!\w)")


# Numeric identifiers can look exactly like counts or ranges. Require a nearby
# label for ambiguous forms, using only the written reference as evidence.
_ID_LABEL = re.compile(
    r"\b(?:pin|id|sms|code|order|payment|ticket|claim|account|confirmation|extension|tracking|phone|mobile|call|dial|text|"
    r"commande|paiement|de compte|suivi|poste|appelez|référence|client|sinistre|saisissez|chiffres|"
    r"pedido|pago|cuenta|incidencia|confirmación|extensión|referencia|llame|llámenos|marque|móvil|fax|teléfono|cliente|siniestro|"
    r"pagamento|conta|chamado|confirmação|ramal|ligue|código|digite|sinistro|"
    r"bestellung|zahlung|\w*nummer|anrufen|telefon|kundenservice)\b"
    r"(?:\s+(?:is|number|ends|in|est|se|termine|par|le|es|el|termina|en|al|é|para|o|em|ist|lautet|endet|auf)){0,4}"
    r"[ :]*$|(?:[#№]|\b(?:nr\.|n\.?[º°]|hashtag|numéro|número|almohadilla))\s*$",
    re.IGNORECASE,
)


def _is_identifier(match, lang):
    value = match[0]
    # Dots separate version components, decimals or thousands. A French
    # domestic phone number has a distinctive five-pair format.
    if "." in value:
        return bool(re.fullmatch(r"0\d(?:\.\d{2}){4}", value))
    if re.search(r"[A-Z]-?\d|\d-?[A-Z]", value):
        return True
    if re.fullmatch(r"[A-Z]{2,}(?: \d+){2,}", value):
        return True  # e.g. PO 4471 203
    before = match.string[max(0, match.start() - 64):match.start()]
    if re.search(r"(?<!\d)\d{1,3}-\d{1,3}$", value) and value.count("-") == 1:
        return False  # short ranges, even after a label such as "order"
    if _ID_LABEL.search(before):
        return True
    if re.search(r"\b(?:matrícula es|kennzeichen lautet) $", before, re.I):
        return True
    if re.fullmatch(r"\d+", value):
        # Short numbers used for text messages and automated dial menus.
        return bool(
            re.search(r"\b(?:(?:sms|stop|baja|sair) (?:au|al|para)|geben sie dann|llame al \d+ o al) $", before, re.I)
            or re.match(r" per SMS\b", match.string[match.end():], re.I)
        )
    if re.fullmatch(r"\d{2,5} \d{4,}", value):
        return True  # grouped phone or account number
    if re.fullmatch(r"[1-9]\d{0,2}(?: \d{3})+", value):
        # A three-by-three phone number can also look like grouped thousands.
        if lang == "es" and re.fullmatch(r"[6789]\d{2} \d{3} \d{3}", value):
            return bool(re.search(r"\b(?:es el|al) $", before, re.I))
        return bool(re.search(r"\b(?:número|teléfono|telefone|rufen)\b", before, re.I))
    digits = re.sub(r"\D", "", value)
    return len(digits) >= 7 and (value.startswith(("+", "(")) or bool(re.fullmatch(r"\d+(?:[ -]\d+){2,}", value)))


def _codes(text, lang, transcript):
    """A phone number, an order number or a code: any grouping of its characters is right ("44 71", "four four seven
    one", "AB 4471" for "AB-4471"), as long as they are the same characters in the same order."""
    tokens = None
    for m in _CODE.finditer(text):
        characters = re.sub(r"[\W_]", "", m[0]).upper()
        if len(re.findall(r"\d", characters)) < 2 or len(characters) < 3 or _NUMERIC_DATE.fullmatch(m[0]) or _ISO_DATE.fullmatch(m[0]):
            continue
        if not _is_identifier(m, lang):
            continue
        tokens = _transcript_tokens(transcript, lang) if tokens is None else tokens
        span = _same_characters(characters, tokens, plus=m[0].startswith("+"))
        if span:
            yield m.start(), m.end(), [transcript[span[0]:span[1]]]


def _transcript_tokens(transcript, lang):
    """(start, end, characters) of each word; a number in words stands for its digits, a spoken dash for nothing."""
    pattern, digits = _number_phrases(lang)
    tokens = []
    for m in re.finditer(rf"(?<!\w)(?:{pattern})(?!\w)|[^\W_]+", transcript, flags=re.IGNORECASE):
        word = re.sub(r"[\s-]+", " ", m[0].lower())
        tokens.append((m.start(), m.end(), "" if word in DASH_WORDS else digits.get(word, m[0].upper()), word))
    return tokens


def _same_characters(characters, tokens, plus):
    for i, (start, _, first, _) in enumerate(tokens):
        said = ""
        if not first:
            continue
        for _, end, chars, _ in tokens[i:]:
            said += chars
            if said == characters:
                before = tokens[i - 1] if i and plus else None
                return (before[0] if before and before[3] in PLUS_WORDS else start), end
            if not characters.startswith(said):
                break
    return None


# Three or more components distinguish versions from decimal quantities.
# Leave calendar dates, grouped thousands and dotted phone numbers alone.
_VERSION = re.compile(r"(?<![\w.])([vV]?)(\d+(?:\.\d+){2,})(?:-(\d+))?(?!\w|\.\d)")
_INTEGER_RANGE = re.compile(r"(?<![\w.:/#-])([1-9]\d*)[-–]([1-9]\d*)(?![\w:/-]|[.,]\d)")


def _version_parts(match):
    value = match[2]
    if not match[1] and (
        re.fullmatch(r"\d{1,3}(?:\.\d{3})+|0\d(?:\.\d{2}){4}", value)
        or re.fullmatch(r"\d{1,2}\.\d{1,2}\.(?:\d{2}|\d{4})", value)
    ):
        return []
    return value.split(".")


def prepare_components(reference, transcript, lang):
    """Expose separators before normalization. Never infer a split inside a single number."""
    if lang not in LANGUAGES or not re.search(r"\d[-–.]\d", reference):
        return reference, transcript
    dot = "dot" if lang == "en" else SYMBOL_NAMES[lang]["."][0]

    def version(m):
        parts = _version_parts(m)
        if not parts:
            return m[0]
        # English strips leading zeros from "03", but preserves "0 3".
        if lang == "en":
            parts = [" ".join(part) if part.startswith("0") else part for part in parts]
        suffix = (" dash " if lang == "en" else " - ") + m[3] if m[3] else ""
        return (m[1] + " " if m[1] else "") + f" {dot} ".join(parts) + suffix

    versions = [parts + ([m[3]] if m[3] else []) for m in _VERSION.finditer(reference)
                if (parts := _version_parts(m))]
    if versions:
        reference = _VERSION.sub(version, reference)
        transcript = _VERSION.sub(version, transcript)

    ranges = []
    if _INTEGER_RANGE.search(reference):
        if lang == "en":
            expanded = expand_ranges(reference)
            ranges = [m.groups() for m in _INTEGER_RANGE.finditer(reference)
                      if f"{m[1]} to {m[2]}" in expanded]
        else:
            def expand(m):
                if int(m[1]) >= int(m[2]) or _is_identifier(m, lang):
                    return m[0]
                ranges.append(m.groups())
                return f"{m[1]} {RANGE_WORD[lang]} {m[2]}"
            reference = _INTEGER_RANGE.sub(expand, reference)
            if ranges:
                transcript = _INTEGER_RANGE.sub(
                    lambda m: f"{m[1]} {RANGE_WORD[lang]} {m[2]}" if m.groups() in ranges else m[0], transcript)

    if lang != "en" or not (versions or ranges):
        return reference, transcript
    # English number folding joins adjacent phrases ("twenty twenty-five" -> 2025).
    # Keep only boundaries evidenced by separate numeric phrases in the ASR text.
    tokens = _transcript_tokens(transcript, lang)
    edits = {}
    # A dotted component may itself be spoken in digits ("one two nine").
    # Restrict the point alias to chains so nearby decimals stay intact.
    if versions:
        points = []
        for token in tokens + [(0, 0, "", "")]:
            if token[2].isdigit():
                continue
            if token[3] in ("point", "dot"):
                points.append(token)
                continue
            if len(points) >= 2:
                edits.update({(start, end): "dot" for start, end, _, _ in points})
            points.clear()

    for i, left in enumerate(tokens[:-1]):
        if not left[2].isdigit():
            continue
        right = tokens[i + 1]
        if (right[2].isdigit() and transcript[left[1]:right[0]].isspace()
                and not (i and tokens[i - 1][2].isdigit())
                and not (i + 2 < len(tokens) and tokens[i + 2][2].isdigit())):
            if any(left[2] == low or right[2] == high for low, high in ranges):
                edits[right[0], right[0]] = "\0"

        # A version may contain both explicit and missing dots. Only split
        # a run of the right size with all but at most one component matching.
        for parts in versions:
            pos = i
            values = [left[2]]
            boundaries = {}
            while len(values) < len(parts) and pos + 1 < len(tokens):
                end = tokens[pos][1]
                pos += 1
                if tokens[pos][3] in ("point", "dot"):
                    pos += 1
                if pos >= len(tokens) or not tokens[pos][2].isdigit():
                    break
                start, _, value, _ = tokens[pos]
                gap = transcript[end:start].strip().lower()
                if gap not in ("", "point", "dot", "."):
                    break
                if gap == "point":
                    boundaries[tokens[pos - 1][0], tokens[pos - 1][1]] = "dot"
                if not gap:
                    boundaries[end, start] = "\0"
                values.append(value)
            if len(values) == len(parts) and sum(x != y for x, y in zip(values, parts)) <= 1:
                edits.update(boundaries)
    for (start, end), replacement in sorted(edits.items(), reverse=True):
        transcript = transcript[:start] + replacement + transcript[end:]
    return reference, transcript


def reading_normalizer(reference, transcript, lang, normalize):
    """Preserve field boundaries for explicit dates on English ISO rows only."""
    if lang != "en" or not _ISO_DATE.search(reference):
        return lambda text: normalize_components(text, normalize)

    def normalize_date(text):
        # Keep the historical numeric reading when the ASR spells out the
        # numbers. If both sides contain ISO literals, compare all eight digits.
        if explicit:
            text = _ISO_DATE.sub(r"\1\2\3", text)
        return normalize(text, preserve_date_fields=True)

    explicit = bool(_ISO_DATE.search(transcript))
    return lambda text: normalize_components(text, normalize_date)


def normalize_components(text, normalize):
    """A temporary boundary separates normalization calls and contributes no WER token."""
    if "\0" not in text:
        return normalize(text)
    return " ".join(normalize(part) for part in text.split("\0"))


# In this order: a range of times is split into its times before they are read.
_ITEMS = (_dates, _amounts, _temperatures, _ranges, _times, _ordinals, _addresses, _number_signs, _codes, _versions)


def closest_reference(reference: str, transcript: str, lang: str, errors: Callable[[str, str], int]) -> str:
    """`reference` with its written items replaced by the reading the transcript is closest to.

    `errors(reference, transcript)` is the number of word errors after normalization, the score itself.
    """
    if lang not in LANGUAGES or not re.search(r"[\dIVX@_]|\w\.\w", reference):
        return reference
    best = errors(reference, transcript)
    for items in _ITEMS:
        if best == 0:
            break
        for start, end, readings in sorted(items(reference, lang, transcript), key=lambda item: item[0], reverse=True):
            before, after = reference[:start], reference[end:]
            for reading in readings:
                candidate = before + reading + after
                count = errors(candidate, transcript)
                if count < best:
                    best, reference = count, candidate
    return reference
