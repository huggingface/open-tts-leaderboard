"""Spoken forms of the units, symbols and abbreviations that occur in the benchmark references.

For these items the ASR writes the written form in some transcripts and the spoken words in others ("12%" or "12
Prozent", "km/h" or "kilómetros por hora", "z.B." or "zum Beispiel"). Which one it writes is its formatting choice,
not something the TTS controls, so before alignment both the reference and the transcript are mapped to one spoken
form per item:

- `expand_written_forms` runs on the raw text, before punctuation and symbols are stripped: a unit or symbol after a
  number, and an abbreviation, become their spoken words.
- `fold_spoken_forms` runs on the normalized text: the other spellings of those spoken words that the ASR writes
  ("Kilo" for "Kilogramm", "kilomètres heure" for "kilomètres par heure", an inflected form) become the one spoken
  form, and a "plus" read as the sign of a number is dropped, as the "+" sign itself already is.
- `expand_minus_signs` writes the minus sign of a number as a word, so "-18 °C" read as eighteen degrees is an error.

Every entry is an item that occurs in the leaderboard's references, and every variant a spelling the ASR wrote in the
published results. A reading the TTS got wrong (letters spelled out, a unit left out) still differs from the reference.
"""

import re
from functools import lru_cache

# A unit or symbol after a number ("12 %", "480 km/h", "+30°C"), as written in the references. Case-sensitive.
# "°C" also matches "° C". The number may be written in words ("forty mph"), except before the units in DIGIT_ONLY,
# which are also words or too short to tell apart.
#
# Each unit is read the way the references use it. Short abbreviations can mean something else in other text: in
# technical writing "50m", "2h" and "30s" are often 50 minutes, 2 hours and 30 seconds. German and Spanish "m" after a
# number is read as metres, as in the references ("30 m", "100 m a 250 m"), and would be wrong where it means minutes.
# English "m" is read as metres only after a space, as every English reference writes it ("3.5 m by 4.2 m", "8,849 m
# high"); "50m", "2h" and "30s" stay as written. A rule for those needs the context.
UNITS = {
    "en": {"km": "kilometers", "km/h": "kilometers per hour", "kph": "kilometers per hour",
           "mph": "miles per hour", "°C": "degrees celsius",
           "m": "meters", "m²": "square meters", "cm": "centimeters", "mm": "millimeters", "kg": "kilograms",
           "mg": "milligrams", "ml": "milliliters", "mL": "milliliters", "L": "liters", "ha": "hectares", "hp": "horsepower",
           "kWh": "kilowatt hours", "mAh": "milliamp hours", "GB": "gigabytes", "MB": "megabytes",
           "tsp": "teaspoons", "min": "minutes"},
    "de": {"%": "prozent", "kg": "kilogramm", "m": "meter", "km/h": "kilometer pro stunde",
           "m/s": "meter pro sekunde", "MPH": "meilen pro stunde", "mph": "meilen pro stunde",
           "°C": "grad celsius", "cm": "zentimeter", "mm": "millimeter", "ml": "milliliter", "l": "liter",
           "g": "gramm", "GB": "gigabyte", "MB": "megabyte", "kWh": "kilowattstunden",
           "TL": "teelöffel", "EL": "esslöffel", "m²": "quadratmeter", "m³": "kubikmeter",
           "€": "euro", "$": "dollar", "£": "pfund", "CHF": "franken", "ct": "cent", "¢": "cent"},
    "es": {"%": "por ciento", "km": "kilómetros", "m": "metros", "mi": "millas", "km/h": "kilómetros por hora",
           "mph": "millas por hora", "°C": "grados celsius", "°F": "grados fahrenheit",
           "kg": "kilogramos", "g": "gramos", "cm": "centímetros", "mm": "milímetros", "ml": "mililitros",
           "m²": "metros cuadrados", "m³": "metros cúbicos", "€": "euros", "$": "dólares", "£": "libras", "¢": "céntimos"},
    "fr": {"%": "pour cent", "mm": "millimètres", "km/h": "kilomètres par heure", "mph": "miles par heure",
           "°C": "degrés celsius", "°F": "degrés fahrenheit", "km": "kilomètres", "m": "mètres",
           "cm": "centimètres", "kg": "kilogrammes", "g": "grammes", "ml": "millilitres",
           "m²": "mètres carrés", "m³": "mètres cubes", "€": "euros", "$": "dollars", "£": "livres"},
    "it": {"%": "per cento", "mm": "millimetri", "km/h": "chilometri orari", "°C": "gradi celsius"},
    "pt": {"%": "por cento", "m²": "metros quadrados", "m³": "metros cúbicos"},
    "nl": {"%": "procent"},
    "pl": {"%": "procent"},
    "cs": {"%": "procent"},
    "ro": {"%": "la sută"},
    "el": {"%": "τοις εκατό"},
    "ru": {"%": "процентов", "км/ч": "километров в час", "миль/ч": "миль в час", "кв. км": "квадратных километров"},
}
DIGIT_ONLY = {"m", "mi", "L", "ha", "hp", "min"}
# English one-letter units are expanded only when a space separates them from the number ("3.5 m", "1.5 L"); "50m"
# stays as written.
ENGLISH_SPACED = {"m", "L"}

# Abbreviations, as regular expressions over the raw text (the forms in the references, and the other ways the ASR
# writes the same abbreviation: a space or a dot left out, another case), with their spoken form.
ABBREVIATIONS = {
    # Abbreviations that are not said as written. ("max.", "approx." and "ref." are also said as written, so they
    # keep their written form and the full word is folded to it, see VARIANTS.)
    # "St." after a street name and before no other name is "street" ("Main St."); before a name it stays "saint"
    # ("St. James"). "Wed.", "Sat." and "Sun." are also words ("the Sun."), so they are days only before a date, a time
    # or a range. "No." before a number is "number" (and "number" before a number is then dropped like "#",
    # see fold_spoken_forms). "Mon.-Fri." is a day range.
    "en": [(r"(?i:dept)\.", "department"),
           (r"Est\.(?=\s*(?:in\s+)?\d{4})", "established"), (r"Est\.", "estimated"), (r"(?i:fig)\.(?=\s*\d)", "figure"), (r"(?i:vol)\.(?=\s*\d)", "volume"),
           (r"Sgt\.", "sergeant"), (r"Mt\.(?=\s+[A-Z])", "mount"), (r"fl\.(?!\s*oz)", "floor"),
           (r"St\.(?=\s*$|\s+[a-z]|[,;:!?])", "street"), (r"Ave\.", "avenue"), (r"Rd\.", "road"),
           (r"Blvd\.", "boulevard"), (r"Ln\.", "lane"),
           (r"Mon\.?\s?[-–]\s?Fri\.?", "monday to friday"), (r"Mon\.", "monday"), (r"Tue\.", "tuesday"),
           (r"Wed\.(?=\s*[-–,]|\s+\d)", "wednesday"), (r"Thu\.", "thursday"), (r"Fri\.", "friday"), (r"Sat\.(?=\s*[-–,]|\s+\d)", "saturday"),
           (r"Sun\.(?=\s*[-–,]|\s+\d)", "sunday"), (r"(?i:ref)\.\s*(?i:no)\.", "ref number"), (r"\bNo\.(?=\s*\d)", "number"),
           (r"(?<!\bis )(?<!\bwas )(?<!\bsay )(?<!\bsaid )(?<!\bsays )(?<!\banswer )(?<!\bjust )(?<!\bmeans )(?<!\bor )(?<!\bnot )(?<!\band )"
            r"(?<![.!?] )(?<!^)\bno\.(?=\s*\d)", "number"),
           (r"etc\.", "et cetera")],
    "de": [(r"z\.\s*B\.", "zum beispiel"), (r"bzw\.", "beziehungsweise"), (r"etc\.", "et cetera"),
           (r"Dr\.", "doktor"), (r"St\.?(?=\s+[A-Z])", "sankt"),
           (r"Abb\.", "abbildung"), (r"usw\.", "und so weiter"), (r"Nr\.", "nummer"), (r"Str\.", "straße"),
           (r"Mio\.", "millionen"), (r"Mrd\.", "milliarden"), (r"Tsd\.", "tausend")],
    "es": [(r"EE\.\s*UU\.|EEUU", "estados unidos"), (r"etc\.", "etcétera"), (r"a\.\s*C\.", "antes de cristo"),
           (r"n\.º|No\.(?=\s*\d)", "número"), (r"St\.", "saint"),
           (r"Dr\.", "doctor"), (r"dpto\.", "departamento")],
    "fr": [(r"av\.\s*J\.?-?\s*C\.?", "avant jésus christ"), (r"J\.?-\s*C\.?|J\.C\.", "jésus christ"),
           (r"Dr\.?(?=\s+[A-ZÀ-Ý])", "docteur"), (r"St\.?(?=\s+[A-ZÀ-Ý])", "saint"), (r"M\.(?=\s+[A-ZÀ-Ý])", "monsieur"),
           (r"Pr\b", "professeur"), (r"Mme\b", "madame"), (r"min\b", "minutes"), (r"bd\b", "boulevard"),
           (r"St-", "saint ")],
    "it": [(r"(?i:ad es)\.?", "ad esempio"), (r"a\.\s*C\.", "avanti cristo"), (r"St\.?(?=\s+[A-Z])", "saint")],
    "pt": [(r"Dr\.", "doutor"), (r"n[º°]\.?", "número")],
    "ru": [(r"т\.\s*е\.", "то есть"), (r"см\.", "смотрите"), (r"гг\.", "годов")],
}

# Other spellings of the spoken forms above, as the ASR wrote them (after normalization), folded on both sides.
VARIANTS = {
    # "degrees C" is a common English reading of "°C".
    "en": {"kilometers an hour": "kilometers per hour", "miles an hour": "miles per hour", "degrees c": "degrees celsius",
           # units read in the singular ("1 kilogram"); fold to the plural form the expansion uses.
           "meter": "meters", "centimeter": "centimeters", "millimeter": "millimeters", "kilogram": "kilograms",
           "milligram": "milligrams", "milliliter": "milliliters", "liter": "liters", "hectare": "hectares",
           "kilowatt hour": "kilowatt hours", "milliamp hour": "milliamp hours", "milliampere hours": "milliamp hours",
           "milliampere hour": "milliamp hours", "gigabyte": "gigabytes", "megabyte": "megabytes", "teaspoon": "teaspoons", "minute": "minutes",
           # clipped forms that are also said as written ("the max load", "approx twenty minutes", "the ref number").
           "maximum": "max", "approximately": "approx", "reference": "ref",
           # the "-" of an e-mail address, read "dash" or "hyphen".
           "hyphen": "dash"},
    "de": {"kilo": "kilogramm", "metern": "meter", "saint": "sankt",
           # math operators: the "oder" is often dropped in the comparison readings.
           "größer gleich": "größer oder gleich", "kleiner gleich": "kleiner oder gleich"},
    "es": {"kilómetros hora": "kilómetros por hora", "kilómetros h": "kilómetros por hora",
           # units and currency read in the singular; fold to the plural form the expansion uses.
           "kilogramo": "kilogramos", "gramo": "gramos", "centímetro": "centímetros",
           "euro": "euros", "dólar": "dólares", "libra": "libras"},
    "fr": {"kilomètres heure": "kilomètres par heure",
           # "×" is read both "fois" and "multiplié par" (with agreement); fold to one.
           "multiplié par": "fois", "multipliée par": "fois", "multipliés par": "fois",
           # units and currency read in the singular; fold to the plural form the expansion uses.
           "kilogramme": "kilogrammes", "centimètre": "centimètres", "millilitre": "millilitres", "gramme": "grammes",
           "euro": "euros", "dollar": "dollars", "livre": "livres"},
    "pt": {"grau": "graus"},  # "°" read "grau" (singular) or "graus"
    "it": {"chilometri per ora": "chilometri orari", "chilometri all ora": "chilometri orari",
           "chilometri ora": "chilometri orari", "chilometro ora": "chilometri orari"},
    "pl": {"procenta": "procent"},
    "cs": {"procenta": "procent"},
    "ru": {"процента": "процентов", "процент": "процентов", "километра": "километров",
           "километров ч": "километров в час", "км ч": "километров в час", "миль ч": "миль в час"},
}

# The word for a "+" sign, dropped before a number (the "+" itself is stripped with the other symbols).
PLUS_WORDS = {"de": {"plus"}, "es": {"más", "mas"}, "ru": {"плюс"}}

# Math operators in the references, read out around numbers to their spoken words (same idea as the
# English expand_math_symbols): the reference drops the symbol while the TTS voices it, so a model
# that voices the operator matches and one that drops or mis-reads it is penalized. The dominant
# reading per language is used; "<" / ">" are read aloud in German ("kleiner als" / "größer als")
# but dropped by the other languages' models, so only German expands them.
MATH_OPERATORS = {
    "de": {"±": "plus minus", "×": "mal", "÷": "geteilt durch", "=": "gleich",
           "≥": "größer oder gleich", "≤": "kleiner oder gleich", "<": "kleiner als", ">": "größer als"},
    "fr": {"±": "plus ou moins", "×": "fois", "÷": "divisé par", "=": "égale",
           "≥": "supérieur ou égal à", "≤": "inférieur ou égal à"},
    "es": {"±": "más o menos", "×": "por", "÷": "entre", "=": "igual",
           "≥": "mayor o igual que", "≤": "menor o igual que"},
    "pt": {"±": "mais ou menos", "×": "vezes", "÷": "dividido por", "=": "igual",
           "≥": "maior ou igual a", "≤": "menor ou igual a"},
}
MATH_DEGREE = {"de": "grad", "fr": "degrés", "es": "grados", "pt": "graus"}
MATH_MINUS = {"de": "minus", "fr": "moins", "es": "menos", "pt": "menos"}
MATH_PLUS = {"de": "plus", "fr": "plus", "es": "más", "pt": "mais"}
_DEGREE_NUM = re.compile(r"(\d)\s*°(?!\s?[CF])")  # bare degree, not "°C"/"°F"/"° C" (a temperature unit)
_MATH_MINUS_NUM = re.compile(r"(\d)\s*−\s*(?=\d)")  # Unicode minus (U+2212) between digits
# The sign of a number or an amount: "-3,5 °C", "(−2)", "-R$ 12,50", "€-12.50". Not the hyphen of a range, a phone
# number or a code ("10-15", "10 -12", "AB-12"), nor a dash ("Total - 5 items").
_MINUS_SIGN = re.compile(r"(?<![^\s(])(?<!\d\s)((?:R\$|US\$|[€$£])\s?)?[-−](?=(?:(?:R\$|US\$|[€$£])\s?)?\d)")
_PLUS_OPERATORS = (
    re.compile(r"(?<=\w)\+(?=\w)"),            # "Strg+C"
    re.compile(r"(?<=\d\s)\+(?=\s\d)"),        # "12 + 8" (between numbers, not a "+33" prefix/sign)
    re.compile(r"(?<=\s)\+(?=\s*[^\W\d_])"),   # "+ button" / "+-Taste"
)


def expand_minus_signs(text: str, word: str) -> str:
    """Raw text: the sign of a negative number to its spoken word, so that a reading without it is an error."""
    return _MINUS_SIGN.sub(lambda m: f"{word} {m[1] or ''}", text)


def expand_math_operators(text: str, lang: str) -> str:
    """Raw text: math operators read out around numbers to their spoken words (per language)."""
    ops = MATH_OPERATORS.get(lang)
    if ops is None:
        return text
    for symbol, word in ops.items():
        text = text.replace(symbol, f" {word} ")
    text = _DEGREE_NUM.sub(rf"\1 {MATH_DEGREE[lang]} ", text)
    text = _MATH_MINUS_NUM.sub(rf"\1 {MATH_MINUS[lang]} ", text)
    text = expand_minus_signs(text, MATH_MINUS[lang])
    for pattern in _PLUS_OPERATORS:
        text = pattern.sub(f" {MATH_PLUS[lang]} ", text)
    return text


@lru_cache(maxsize=None)
def number_words(lang):
    """The words num2words uses for the numbers 0-1000 (and the powers of a thousand) in `lang`."""
    import num2words
    words = set()
    for n in list(range(1001)) + [10 ** k for k in range(6, 13, 3)]:
        try:
            words.update(re.split(r"[\s-]+", num2words.num2words(n, lang=lang)))
        except Exception:
            pass
    return frozenset(w for w in words if w)


@lru_cache(maxsize=None)
def _compiled(lang):
    unit_re = None
    units = UNITS.get(lang, {})
    if units:
        # Longest first, so "km/h" wins over "km" and "m/s" over "m".
        alternatives = "|".join(re.escape(u).replace("°", r"°\s?") for u in sorted(units, key=len, reverse=True))
        # The number before the unit: its last digit, or a whole word (checked against the number words).
        unit_re = re.compile(rf"(\d|(?<![\w-])[^\W\d_]+(?:-[^\W\d_]+)*\s)\s?({alternatives})(?![\w/])")
    abbreviations = [
        (re.compile(rf"(?<![\w.])(?:{pattern})(?!\w)"), spoken) for pattern, spoken in ABBREVIATIONS.get(lang, [])
    ]
    variants = VARIANTS.get(lang, {})
    variant_re = None
    if variants:
        alternatives = "|".join(re.escape(v) for v in sorted(variants, key=len, reverse=True))
        variant_re = re.compile(rf"(?<!\S)({alternatives})(?!\S)")
    return unit_re, abbreviations, variant_re


def expand_written_forms(text: str, lang: str) -> str:
    """Raw text: units and symbols after a number, and abbreviations, to their spoken words."""
    unit_re, abbreviations, _ = _compiled(lang)
    for pattern, spoken in abbreviations:
        text = pattern.sub(f" {spoken} ", text)
    if unit_re is not None:
        units = {re.sub(r"\s", "", u): spoken for u, spoken in UNITS[lang].items()}

        def unit(m):
            number, written = m.group(1), re.sub(r"\s", "", m.group(2))
            last = number.strip().lower().split("-")[-1]   # "sixty-four"
            if not number[0].isdigit() and (written in DIGIT_ONLY or last not in number_words(lang)):
                return m.group(0)
            if lang == "en" and written == "mm" and not number[0].isdigit():
                return m.group(0)   # "two mm three" is a filler
            if lang == "en" and written in ENGLISH_SPACED and not re.match(r".*\d\s", m.group(0)):
                return m.group(0)   # "50m" (often 50 minutes) stays; "3.5 m" is metres
            if lang == "en" and written == "m" and re.search(r"[$£€]\s?[\d.,]*$", m.string[:m.start()] + number):
                return m.group(0)   # "$3.2 m" is million
            if lang == "en" and written == "m" and re.match(
                    r"\s*(?:people|users|views|subscribers|customers|downloads|visitors|viewers|followers|residents|"
                    r"inhabitants|copies|units|votes|dollars|euros|pounds)\b", m.string[m.end():], re.IGNORECASE):
                return m.group(0)   # "8 m people" is million
            if lang == "en" and written == "L" and re.search(r"\bsize\s+[\d.]*$", m.string[:m.start()], re.IGNORECASE):
                return m.group(0)   # "size 10 L" is a size
            if lang == "en" and written == "ha" and re.match(r"\s*ha\b", m.string[m.end():], re.IGNORECASE):
                return m.group(0)   # "ha ha" is laughter
            if lang == "en" and written == "min" and re.match(r"\.?\s*(?:order|purchase|spend|deposit|charge)", m.string[m.end():], re.IGNORECASE):
                return m.group(0)   # "5 min order" is a minimum
            return f"{number} {units[written]} "

        text = unit_re.sub(unit, text)
    return text


def _is_number(token, lang):
    if lang == "en":
        return bool(re.match(r"^[+-]?\d", token))
    return token.split("-")[0] in number_words(lang)


def fold_spoken_forms(text: str, lang: str) -> str:
    """Normalized text: the ASR's other spellings of a spoken form to that form; a spoken plus sign dropped."""
    _, _, variant_re = _compiled(lang)
    if variant_re is not None:
        variants = VARIANTS[lang]
        text = variant_re.sub(lambda m: variants[m.group(1)], text)
    if lang == "en":
        # The number normalizer writes "plus thirty" as "+30"; "+" before a number is a sign unless a number
        # precedes it ("2 +2" is a sum).
        words = text.split()
        for i, w in enumerate(words):
            if re.match(r"^\+\d", w) and not (i and _is_number(words[i - 1], lang)):
                words[i] = w[1:]
        text = " ".join(words)
        text = re.sub(r"\bnegative (?=[€$£¢]?\d|one\b)", "minus ", text)
        # A range read "three through seven" is "three to seven" (see expand_ranges); "three quarter(s)" one form.
        text = re.sub(r"(?<=\d) (?:through|till|until) (?=\d)", " to ", text)
        text = re.sub(r"(?<=\d) quarters\b", " quarter", text)
        # "<" and ">" are stripped too ("Values > 50" is "values 50"); a reading that voices the sign ("values greater
        # than fifty") is folded to the same form, like the "+" sign above. "or equal to" keeps "≥"/"≤" apart.
        text = re.sub(r"\b(?:greater|less) than (?=[+-]?\d)", "", text)
        # "#" is stripped with the other symbols, so "Ticket #4471" is "ticket 4471"; a reading of the sign as
        # "number" ("ticket number 4471", also "No. 5") is dropped the same way.
        text = re.sub(r"\bnumber (?=\d|one\b|[a-z]\d)", "", text)
    elif lang in PLUS_WORDS:
        words = text.split()
        text = " ".join(
            w for i, w in enumerate(words)
            if not (w in PLUS_WORDS[lang] and i + 1 < len(words) and _is_number(words[i + 1], lang)
                    and not (i and _is_number(words[i - 1], lang)))
        )
    return text
