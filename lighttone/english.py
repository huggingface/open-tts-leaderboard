"""Spoken English for structured tokens, before the released en-US phonemizer.

Pure text-in, text-out. No dataset metadata, pronunciation lookup by sentence,
ASR, or reference answers. Preserve ambiguous tokens we cannot safely parse.
"""

import re
from datetime import date

from num2words import num2words


_MONTHS = ("January February March April May June July August September October November December").split()
_CURRENCY = {
    "$": ("dollar", "dollars", "cent", "cents"),
    "€": ("euro", "euros", "cent", "cents"),
    "£": ("pound", "pounds", "penny", "pence"),
    "¥": ("yen", "yen", None, None),
}
_SCALE = {"k": "thousand", "m": "million", "mn": "million", "b": "billion", "bn": "billion", "tn": "trillion"}
_DIGITS = "zero one two three four five six seven eight nine".split()
_NUMBER = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"


def _words(n, kind="cardinal"):
    return num2words(n, to=kind, lang="en").replace(",", "").replace("-", " ")


def _digits(value):
    return " ".join(_DIGITS[int(c)] for c in value if c in "0123456789")


def _decimal(value):
    whole, _, fraction = value.replace(",", "").partition(".")
    return _words(int(whole)) + (" point " + _digits(fraction) if fraction else "")


def _date(m):
    a, b, c = re.split(r"[./-]", m[0])
    if len(a) == 4:
        year, month, day = map(int, (a, b, c))
    else:
        month, day, year = map(int, (a, b, c))
        if month > 12:  # unambiguous day-first date
            day, month = month, day
    if not 1000 <= year <= 2999:
        return m[0]
    date(year, month, day)  # reject impossible dates, including invalid leap days
    return f"{_MONTHS[month - 1]} {_words(day, 'ordinal')} {_words(year, 'year')}"


def _time(m):
    hour, minute, second, suffix = m.groups()
    h, mm = int(hour), int(minute)
    if h > 23 or mm > 59 or (suffix and not 1 <= h <= 12):
        return m[0]
    words = _words(h)
    if mm:
        words += (" oh " if mm < 10 else " ") + _words(mm)
    elif not suffix and not second:
        words += " o'clock"
    if second:
        sec = int(second)
        if sec > 59:
            return m[0]
        words += " and " + _words(sec) + (" second" if sec == 1 else " seconds")
    if suffix:
        words += " " + suffix[0].upper() + " M"
    return words


def _money(m):
    sign, symbol, number, scale = m.groups()
    one, many, minor_one, minor_many = _CURRENCY[symbol]
    whole, _, cents = number.replace(",", "").partition(".")
    n = int(whole)
    prefix = "minus " if sign in ("-", "−") else ""
    if scale or len(cents) > 2 or (cents and not minor_one):
        scale_words = " " + _SCALE[scale.lower()] if scale else ""
        return f"{prefix}{_decimal(number)}{scale_words} {many}"
    small = int(cents.ljust(2, "0"))
    parts = []
    if n or not small:
        parts.append(_words(n) + " " + (one if n == 1 else many))
    if small:
        parts.append(_words(small) + " " + (minor_one if small == 1 else minor_many))
    return prefix + " and ".join(parts)


def _phone(m):
    token = m[0]
    return ("plus " if token.startswith("+") else "") + _digits(token)


def _interval(m):
    return _decimal(m[1]) + " to " + _decimal(m[2])


def _identifier(m):
    return "number " + _digits(m[1])


# The first match consumes the entire structured token. Replacements are
# never fed back to the matcher. Dotted version strings remain untouched.
_RULES = [
    (
        r"(?<![\w./])(?:[12][0-9]{3}[-/][0-9]{1,2}[-/][0-9]{1,2}|"
        r"[0-9]{1,2}[-/][0-9]{1,2}[-/][12][0-9]{3})(?!\w|[./][0-9])",
        _date,
    ),
    (
        r"(?<![\w:])([0-9]{1,2}):([0-9]{2})(?::([0-9]{2}))?"
        r"(?:[ \t]*([AaPp]\.?[Mm]))?(?![\w:])",
        _time,
    ),
    (rf"([-−]?)([$€£¥])[ \t]*({_NUMBER})(?:[ \t]*(bn|mn|tn|[kKmMbB]))?(?!\w|\.[0-9])", _money),
    (
        r"(?<![\w.])(?:\+?[0-9]{1,3}[-. ]?)?(?:\([0-9]{3}\)[ ]*|[0-9]{3}[-. ])"
        r"[0-9]{3}[-. ][0-9]{4}(?!\w|\.[0-9])",
        _phone,
    ),
    (r"(?<!\w)#([0-9]{1,16})(?![\w-])", _identifier),
    (
        r"(?<![\w./-])([0-9]{1,4}(?:\.[0-9]+)?)[ \t]*[-–][ \t]*"
        r"([0-9]{1,4}(?:\.[0-9]+)?)(?![\w/-]|\.[0-9])",
        _interval,
    ),
]
_COMPILED = [(re.compile(pattern), fn) for pattern, fn in _RULES]
_SCAN = re.compile("|".join(f"(?P<rule{i}>{rx.pattern})" for i, (rx, _) in enumerate(_COMPILED)))


def normalize_english(text):
    """Expand structured numbers for speech without changing the scoring text."""
    if not any("0" <= c <= "9" for c in text):
        return text

    def expand(match):
        pattern, fn = _COMPILED[int(match.lastgroup[4:])]
        try:
            return fn(pattern.fullmatch(match[0]))
        except (ValueError, OverflowError):
            return match[0]

    spoken = _SCAN.sub(expand, text)
    return spoken if len(spoken) <= 1024 else text
