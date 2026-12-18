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

Languages: the five of gradium-hard-sentences. Any other language, or a text without such an item, is left as it is.
"""

import re
from collections.abc import Callable
from functools import lru_cache

import num2words

LANGUAGES = ("en", "fr", "es", "pt", "de")

MONTHS = {
    "fr": "janvier février mars avril mai juin juillet août septembre octobre novembre décembre".split(),
    "es": "enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre".split(),
    "pt": "janeiro fevereiro março abril maio junho julho agosto setembro outubro novembro dezembro".split(),
    "de": "Januar Februar März April Mai Juni Juli August September Oktober November Dezember".split(),
}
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
            yield m.start(), m.end(), [f"{month:02}/{day:02}/{year}", f"{day:02}/{month:02}/{year}"]
        else:
            yield m.start(), m.end(), _named_date(day, month, year, lang)


_ITEMS = (_dates,)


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
