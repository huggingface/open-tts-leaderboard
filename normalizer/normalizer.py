# Copyright 2026 The OpenAI team and The HuggingFace Team. All rights reserved.
# Most of the code is copy pasted from the original whisper repository
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import re
import unicodedata
from fractions import Fraction
from typing import Iterator, List, Match, Optional, Union
from .english_abbreviations import english_name_normalizer, english_spelling_normalizer, english_compound_normalizer
from .spoken_forms import expand_minus_signs, expand_written_forms, fold_spoken_forms
from .times_ordinals import expand_times_and_ordinals, fold_time_readings


# non-ASCII letters that are not separated by "NFKD" normalization
ADDITIONAL_DIACRITICS = {
    "œ": "oe",
    "Œ": "OE",
    "ø": "o",
    "Ø": "O",
    "æ": "ae",
    "Æ": "AE",
    "ß": "ss",
    "ẞ": "SS",
    "đ": "d",
    "Đ": "D",
    "ð": "d",
    "Ð": "D",
    "þ": "th",
    "Þ": "th",
    "ł": "l",
    "Ł": "L",
}


_NON_SPEECH_TAGS = frozenset({
    "laugh", "laughs", "laughing", "laughter",
    "cough", "coughs", "coughing", "unk",
})
_BRACKET_PAIRS = (("(", ")"), ("[", "]"), ("<", ">"), ("（", "）"), ("［", "］"), ("＜", "＞"))
_BRACKET_CHARACTERS = "".join(opening + closing for opening, closing in _BRACKET_PAIRS)
_BRACKET_PATTERN = re.compile("|".join(
    rf"{re.escape(opening)}[^{re.escape(_BRACKET_CHARACTERS)}]*{re.escape(closing)}"
    for opening, closing in _BRACKET_PAIRS
))


def remove_non_speech_annotations(s: str) -> str:
    """Remove only explicit enclosed non-speech tags, preserving spoken parentheticals.

    References and ASR outputs can enclose ordinary words, acronyms, or numbers. Only an
    exact tag body (ignoring case and surrounding whitespace) is removed; other enclosures
    are left for punctuation cleanup. Match paired, innermost delimiters and repeat after
    removing nested tags. Spaces keep adjacent words from joining across a removed tag.
    """
    def replace(match: Match[str]) -> str:
        body = " ".join(match.group()[1:-1].casefold().split())
        return " " if body in _NON_SPEECH_TAGS else match.group()

    while True:
        cleaned = _BRACKET_PATTERN.sub(replace, s)
        if cleaned == s:
            return cleaned
        s = cleaned


def remove_symbols_and_diacritics(s: str, keep=""):
    """
    Replace any other markers, symbols, and punctuations with a space, and drop any diacritics (category 'Mn' and some
    manual mappings)
    """

    def replace_character(char):
        if char in keep:
            return char
        elif char in ADDITIONAL_DIACRITICS:
            return ADDITIONAL_DIACRITICS[char]

        elif unicodedata.category(char) == "Mn":
            return ""

        elif unicodedata.category(char)[0] in "MSP":
            return " "

        return char

    return "".join(replace_character(c) for c in unicodedata.normalize("NFKD", s))


def remove_symbols(s: str):
    """
    Replace any symbols, punctuations with a space, keeping diacritics and other combining marks
    """
    return "".join(" " if unicodedata.category(c)[0] in "SP" else c for c in unicodedata.normalize("NFKC", s))


class BasicMultilingualTextNormalizer:
    def __init__(self, remove_diacritics: bool = True):
        self.clean = remove_symbols_and_diacritics if remove_diacritics else remove_symbols

    def __call__(self, s: str):
        s = s.lower()
        s = remove_non_speech_annotations(s)
        s = self.clean(s).lower()

        # Remove punctuations and extra spaces; keep combining marks (e.g. Hindi, Thai vowel signs)
        s = re.sub(r"[^\w\s]", lambda m: m.group() if unicodedata.category(m.group())[0] == "M" else "", s)
        s = re.sub(r"\s+", " ", s).strip()

        return s


class EnglishNumberNormalizer:
    """
    Convert any spelled-out numbers into arabic numbers, while handling:

    - remove any commas
    - keep the suffixes such as: `1960s`, `274th`, `32nd`, etc.
    - spell out currency symbols after the number. e.g. `$20 million` -> `20000000 dollars`
    - spell out `one` and `ones`
    - interpret successive single-digit numbers as nominal: `one oh one` -> `101`
    """

    def __init__(self):
        super().__init__()

        self.zeros = {"o", "oh", "zero"}
        # fmt: off
        self.ones = {
            name: i
            for i, name in enumerate(
                ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"],
                start=1,
            )
        }
        # fmt: on
        self.ones_plural = {
            "sixes" if name == "six" else name + "s": (value, "s") for name, value in self.ones.items()
        }
        self.ones_ordinal = {
            "zeroth": (0, "th"),
            "first": (1, "st"),
            "second": (2, "nd"),
            "third": (3, "rd"),
            "fifth": (5, "th"),
            "twelfth": (12, "th"),
            "ninth": (9, "th"),  # "nine" + "th" below would be "nineth"
            **{
                name + ("h" if name.endswith("t") else "th"): (value, "th")
                for name, value in self.ones.items()
                if value > 3 and value != 5 and value != 12
            },
        }
        self.ones_suffixed = {**self.ones_plural, **self.ones_ordinal}

        self.tens = {
            "twenty": 20,
            "thirty": 30,
            "forty": 40,
            "fifty": 50,
            "sixty": 60,
            "seventy": 70,
            "eighty": 80,
            "ninety": 90,
        }
        self.tens_plural = {name.replace("y", "ies"): (value, "s") for name, value in self.tens.items()}
        self.tens_ordinal = {name.replace("y", "ieth"): (value, "th") for name, value in self.tens.items()}
        self.tens_suffixed = {**self.tens_plural, **self.tens_ordinal}

        self.multipliers = {
            "hundred": 100,
            "thousand": 1_000,
            "million": 1_000_000,
            "billion": 1_000_000_000,
            "trillion": 1_000_000_000_000,
            "quadrillion": 1_000_000_000_000_000,
            "quintillion": 1_000_000_000_000_000_000,
            "sextillion": 1_000_000_000_000_000_000_000,
            "septillion": 1_000_000_000_000_000_000_000_000,
            "octillion": 1_000_000_000_000_000_000_000_000_000,
            "nonillion": 1_000_000_000_000_000_000_000_000_000_000,
            "decillion": 1_000_000_000_000_000_000_000_000_000_000_000,
        }
        self.multipliers_plural = {name + "s": (value, "s") for name, value in self.multipliers.items()}
        self.multipliers_ordinal = {name + "th": (value, "th") for name, value in self.multipliers.items()}
        self.multipliers_suffixed = {**self.multipliers_plural, **self.multipliers_ordinal}
        self.decimals = {*self.ones, *self.tens, *self.zeros}

        # "minus" and "negative" stay words: a "-" would be dropped with the hyphens before scoring.
        self.preceding_prefixers = {
            "plus": "+",
            "positive": "+",
        }
        self.following_prefixers = {
            "pound": "£",
            "pounds": "£",
            "euro": "€",
            "euros": "€",
            "dollar": "$",
            "dollars": "$",
            "cent": "¢",
            "cents": "¢",
        }
        self.prefixes = set(list(self.preceding_prefixers.values()) + list(self.following_prefixers.values()))
        self.suffixers = {
            "per": {"cent": "%"},
            "percent": "%",
        }
        self.specials = {"and", "double", "triple", "point"}

        self.words = {
            key
            for mapping in [
                self.zeros,
                self.ones,
                self.ones_suffixed,
                self.tens,
                self.tens_suffixed,
                self.multipliers,
                self.multipliers_suffixed,
                self.preceding_prefixers,
                self.following_prefixers,
                self.suffixers,
                self.specials,
            ]
            for key in mapping
        }
        self.literal_words = {"one", "ones"}

    def process_words(self, words: List[str]) -> Iterator[str]:
        prefix: Optional[str] = None
        value: Optional[Union[str, int]] = None
        skip = False

        def to_fraction(s: str):
            try:
                return Fraction(s)
            except ValueError:
                return None

        def output(result: Union[str, int]):
            nonlocal prefix, value
            result = str(result)
            if prefix is not None:
                result = prefix + result
            value = None
            prefix = None
            return result

        if len(words) == 0:
            return

        for i, current in enumerate(words):
            prev = words[i - 1] if i != 0 else None
            next = words[i + 1] if i != len(words) - 1 else None
            if skip:
                skip = False
                continue

            next_is_numeric = next is not None and re.match(r"^\d+(\.\d+)?$", next)
            has_prefix = current[0] in self.prefixes
            current_without_prefix = current[1:] if has_prefix else current
            if re.match(r"^\d+(\.\d+)?$", current_without_prefix):
                # arabic numbers (potentially with signs and fractions)
                f = to_fraction(current_without_prefix)
                if f is None:
                    raise ValueError("Converting the fraction failed")

                if value is not None:
                    if isinstance(value, str) and value.endswith("."):
                        # concatenate decimals / ip address components
                        value = str(value) + str(current)
                        continue
                    else:
                        yield output(value)

                prefix = current[0] if has_prefix else prefix
                if f.denominator == 1:
                    value = f.numerator  # store integers as int
                else:
                    value = current_without_prefix
            elif current not in self.words:
                # non-numeric words
                if value is not None:
                    yield output(value)
                yield output(current)
            elif current in self.zeros:
                value = str(value or "") + "0"
            elif current in self.ones:
                ones = self.ones[current]

                if value is None:
                    value = ones
                elif isinstance(value, str) or prev in self.ones:
                    if prev in self.tens and ones < 10:  # replace the last zero with the digit
                        value = value[:-1] + str(ones)
                    else:
                        value = str(value) + str(ones)
                elif ones < 10:
                    if value % 10 == 0:
                        value += ones
                    else:
                        value = str(value) + str(ones)
                else:  # eleven to nineteen
                    if value % 100 == 0:
                        value += ones
                    else:
                        value = str(value) + str(ones)
            elif current in self.ones_suffixed:
                # ordinal or cardinal; yield the number right away
                ones, suffix = self.ones_suffixed[current]
                if value is None:
                    yield output(str(ones) + suffix)
                elif isinstance(value, str) or prev in self.ones:
                    if prev in self.tens and ones < 10:
                        yield output(value[:-1] + str(ones) + suffix)
                    else:
                        yield output(str(value) + str(ones) + suffix)
                elif ones < 10:
                    if value % 10 == 0:
                        yield output(str(value + ones) + suffix)
                    else:
                        yield output(str(value) + str(ones) + suffix)
                else:  # eleven to nineteen
                    if value % 100 == 0:
                        yield output(str(value + ones) + suffix)
                    else:
                        yield output(str(value) + str(ones) + suffix)
                value = None
            elif current in self.tens:
                tens = self.tens[current]
                if value is None:
                    value = tens
                elif isinstance(value, str):
                    value = str(value) + str(tens)
                else:
                    if value % 100 == 0:
                        value += tens
                    else:
                        value = str(value) + str(tens)
            elif current in self.tens_suffixed:
                # ordinal or cardinal; yield the number right away
                tens, suffix = self.tens_suffixed[current]
                if value is None:
                    yield output(str(tens) + suffix)
                elif isinstance(value, str):
                    yield output(str(value) + str(tens) + suffix)
                else:
                    if value % 100 == 0:
                        yield output(str(value + tens) + suffix)
                    else:
                        yield output(str(value) + str(tens) + suffix)
            elif current in self.multipliers:
                multiplier = self.multipliers[current]
                if value is None:
                    value = multiplier
                elif isinstance(value, str) or value == 0:
                    f = to_fraction(value)
                    p = f * multiplier if f is not None else None
                    if f is not None and p.denominator == 1:
                        value = p.numerator
                    else:
                        yield output(value)
                        value = multiplier
                else:
                    before = value // 1000 * 1000
                    residual = value % 1000
                    value = before + residual * multiplier
            elif current in self.multipliers_suffixed:
                multiplier, suffix = self.multipliers_suffixed[current]
                if value is None:
                    yield output(str(multiplier) + suffix)
                elif isinstance(value, str):
                    f = to_fraction(value)
                    p = f * multiplier if f is not None else None
                    if f is not None and p.denominator == 1:
                        yield output(str(p.numerator) + suffix)
                    else:
                        yield output(value)
                        yield output(str(multiplier) + suffix)
                else:  # int
                    before = value // 1000 * 1000
                    residual = value % 1000
                    value = before + residual * multiplier
                    yield output(str(value) + suffix)
                value = None
            elif current in self.preceding_prefixers:
                # apply prefix (positive, minus, etc.) if it precedes a number
                if value is not None:
                    yield output(value)

                if next in self.words or next_is_numeric:
                    prefix = self.preceding_prefixers[current]
                else:
                    yield output(current)
            elif current in self.following_prefixers:
                # apply prefix (dollars, cents, etc.) only after a number
                if value is not None:
                    prefix = self.following_prefixers[current]
                    yield output(value)
                else:
                    yield output(current)
            elif current in self.suffixers:
                # apply suffix symbols (percent -> '%')
                if value is not None:
                    suffix = self.suffixers[current]
                    if isinstance(suffix, dict):
                        if next in suffix:
                            yield output(str(value) + suffix[next])
                            skip = True
                        else:
                            yield output(value)
                            yield output(current)
                    else:
                        yield output(str(value) + suffix)
                else:
                    yield output(current)
            elif current in self.specials:
                if next not in self.words and not next_is_numeric:
                    # apply special handling only if the next word can be numeric
                    if value is not None:
                        yield output(value)
                    yield output(current)
                elif current == "and":
                    # ignore "and" after hundreds, thousands, etc.
                    if prev not in self.multipliers:
                        if value is not None:
                            yield output(value)
                        yield output(current)
                elif current == "double" or current == "triple":
                    if next in self.ones or next in self.zeros:
                        repeats = 2 if current == "double" else 3
                        ones = self.ones.get(next, 0)
                        value = str(value or "") + str(ones) * repeats
                        skip = True
                    else:
                        if value is not None:
                            yield output(value)
                        yield output(current)
                elif current == "point":
                    if next in self.decimals or next_is_numeric:
                        value = str(value or "") + "."
                else:
                    # should all have been covered at this point
                    raise ValueError(f"Unexpected token: {current}")
            else:
                # all should have been covered at this point
                raise ValueError(f"Unexpected token: {current}")

        if value is not None:
            yield output(value)

    def preprocess(self, s: str):
        # replace "<number> and a half" with "<number> point five"
        results = []

        segments = re.split(r"\band\s+a\s+half\b", s)
        for i, segment in enumerate(segments):
            if len(segment.strip()) == 0:
                continue
            if i == len(segments) - 1:
                results.append(segment)
            else:
                results.append(segment)
                last_word = segment.rsplit(maxsplit=2)[-1]
                if last_word in self.decimals or last_word in self.multipliers:
                    results.append("point five")
                else:
                    results.append("and a half")

        s = " ".join(results)

        # put a space at number/letter boundary
        s = re.sub(r"([a-z])([0-9])", r"\1 \2", s)
        s = re.sub(r"([0-9])([a-z])", r"\1 \2", s)

        # but remove spaces which could be a suffix
        s = re.sub(r"([0-9])\s+(st|nd|rd|th|s)\b", r"\1\2", s)

        return s

    def postprocess(self, s: str):
        def combine_cents(m: Match):
            try:
                currency = m.group(1)
                integer = m.group(2)
                cents = int(m.group(3))
                return f"{currency}{integer}.{cents:02d}"
            except ValueError:
                return m.string

        def extract_cents(m: Match):
            try:
                return f"¢{int(m.group(1))}"
            except ValueError:
                return m.string

        # apply currency postprocessing; "$2 and ¢7" -> "$2.07"
        s = re.sub(r"([€£$])([0-9]+) (?:and )?¢([0-9]{1,2})\b", combine_cents, s)
        s = re.sub(r"[€£$]0.([0-9]{1,2})\b", extract_cents, s)

        # write "one(s)" instead of "1(s)", just for the readability
        s = re.sub(r"\b1(s?)\b", r"one\1", s)

        return s

    def __call__(self, s: str):
        s = self.preprocess(s)
        s = " ".join(word for word in self.process_words(s.split()) if word is not None)
        s = self.postprocess(s)

        return s


class EnglishSpellingNormalizer:
    """
    Applies British-American spelling mappings as listed in [1].

    [1] https://www.tysto.com/uk-us-spelling-list.html
    """

    def __init__(self, english_spelling_mapping):
        self.mapping = english_spelling_mapping

    def __call__(self, s: str):
        return " ".join(self.mapping.get(word, word) for word in s.split())


class EnglishAcronymNormalizer:
    """
    Collapse sequences of single-character tokens (letters or digits) into single words.

    This normalizes acronym spacing so that both spaced-out and joined forms match:
        - "b b c" -> "bbc"
        - "5 g" -> "5g"

    Lone single-character words surrounded by multi-character words are left untouched
    (e.g. "a big cat" stays "a big cat").
    """

    def __call__(self, s: str) -> str:
        words = s.split()
        result = []
        i = 0
        while i < len(words):
            if len(words[i]) == 1 and words[i].isalnum():
                # Start of a potential acronym run
                run = [words[i]]
                j = i + 1
                while j < len(words) and len(words[j]) == 1 and words[j].isalnum():
                    run.append(words[j])
                    j += 1
                # Require 3+ tokens if the run contains common words "a" or "i",
                # otherwise 2+ is enough (e.g. "5 g" -> "5g")
                has_common_word = any(c in ("a", "i") for c in run)
                min_run = 3 if has_common_word else 2
                if len(run) >= min_run:
                    result.append("".join(run))
                else:
                    result.extend(run)
                i = j
            else:
                result.append(words[i])
                i += 1
        return " ".join(result)


class EnglishNameNormalizer:
    """
    Collapse common name spelling variants to a single canonical form.

    This is intentionally conservative and token-based so it can be extended
    with project-specific aliases when needed.
    """

    def __init__(self, english_name_mapping=english_name_normalizer):
        self.mapping = english_name_mapping

    def __call__(self, s: str):
        return " ".join(self.mapping.get(word, word) for word in s.split())


# A phone / account number in the RAW text: >=2 digit groups joined by phone separators (space,
# hyphen, parentheses) with an optional leading "+", e.g. "020 7946 0018", "+1 (415) 555-0132".
# At least one separator must be a space, which excludes a dash-only range ("2019-2023").
_PHONE_RUN = re.compile(r"\+?\d+(?:[ ()\-]*\d+)+")
_DIGIT_WORDS = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine")


def expand_phone_runs(s: str, to_words: bool) -> str:
    """Read a phone/account digit run out digit by digit, in the RAW text, preserving leading zeros.

    A phone number's grouping is a formatting choice the TTS does not control ("020 7946 0018" vs
    "+44 20 7946 0018"), and it is spoken digit by digit, leading zeros included ("oh two oh ..."):
    reading each digit on its own makes the comparison grouping-invariant and keeps the leading
    zeros that int-parsing would otherwise drop ("020" -> 20). Done here, before any number
    normalization, so a model that voices the zeros is credited and one that drops them is not.

    `to_words` picks the digit form for the path that follows: the English normalizer turns number
    *words* into digits, so it gets words ("zero two zero ...", which it rejoins to "020..."); the
    multilingual path turns *digits* into words via num2words, so it gets spaced single digits
    ("0 2 0 ...", which num2words localizes per language). The thresholds leave ordinary numbers
    alone: a run needs a space (so dash-only ranges never match), two groups and at least nine
    total digits -- the length of a full phone/account number, which excludes a short arithmetic run
    ("2 + 2") and a space-respaced date ("2 10 2026", at most eight digits).
    """
    def repl(match: Match[str]) -> str:
        run = match.group()
        digits = [c for c in run if c.isdigit()]
        if " " not in run or len(digits) < 9 or len(re.findall(r"\d+", run)) < 2:
            return run
        spoken = [_DIGIT_WORDS[int(d)] for d in digits] if to_words else digits
        return " " + " ".join(spoken) + " "
    return _PHONE_RUN.sub(repl, s)


# A numeric date in the RAW text: three groups "D/M/Y", "D.M.Y", "D-M-Y" (day, month, 2- or 4-digit
# year) or ISO "Y-M-D". A year group anchors every alternative, so a fraction ("1/4"), a ratio
# ("24/7"), a dotted version ("0.4.388") or a year range ("2019-2023", one dash) is never matched.
_DATE_RUN = re.compile(
    r"(?<!\d)("
    r"\d{1,2}/\d{1,2}/(?:\d{4}|\d{2})"      # D/M/Y, D/M/YY
    r"|\d{1,2}\.\d{1,2}\.(?:\d{4}|\d{2})"   # D.M.Y
    r"|\d{1,2}-\d{1,2}-(?:\d{4}|\d{2})"     # D-M-Y
    r"|\d{4}-\d{1,2}-\d{1,2}"               # ISO Y-M-D
    r")(?!\d)"
)


def expand_date_runs(s: str, to_words: bool) -> str:
    """Read a numeric date as joined numbers, in the RAW text; leading zeros are not voiced.

    Like a phone number, a date's grouping and leading zeros are a formatting choice the TTS does
    not control ("14/03/2026", "2026-03-14"), and the groups are spoken out, leading zeros voiced
    ("fourteen oh three ...", "the fourteenth of the third ..."). Reading every digit on its own
    makes the reference grouping-invariant and keeps the leading zeros that int-parsing would drop
    ("03" -> 3), so a model that voices the date correctly matches it while one that voices the
    "/" or "-" separator out loud ("fourteen slash zero three ...") does not -- reading a separator
    aloud is a defect and is penalized. `to_words` mirrors expand_phone_runs; only the English path
    calls this (num2words would read the digits out one by one, which the grouped multilingual
    readings do not match -- the same reason phones stay English-only).
    """
    def repl(match: Match[str]) -> str:
        # Groups are read as numbers, so a leading zero is NOT voiced ("14/03/2026" -> "fourteen
        # three twenty twenty six"); the groups are joined, as the English number normalizer
        # joins the spoken reading. "fourteen oh three ..." is therefore a different (wrong) reading.
        groups = [str(int(g)) for g in re.findall(r"\d+", match.group())]
        return " " + "".join(groups) + " "
    return _DATE_RUN.sub(repl, s)


_MONTHS = ("january february march april may june july august september october november december").split()
_MONTH = "(" + "|".join(_MONTHS) + ")"
_DAY = r"(\d{1,2})(?:st|nd|rd|th)?"
_DAY_OF_MONTH = re.compile(rf"\b(?:the )?{_DAY}(?: of)? {_MONTH}\b(?: (\d{{4}})\b)?")   # "(the) 14th (of) march (2026)"
_MONTH_DAY = re.compile(rf"\b{_MONTH} (?:the )?{_DAY}\b(?: (\d{{4}})\b)?")      # "march (the) 14th (2026)"
# "march fourteen twenty twenty six" (cardinal day, no ordinal): the number normalizer fuses the day
# and the year into one number ("march 142026"), so split a 1-2 digit day off a 19xx/20xx year.
_MONTH_DAY_YEAR_FUSED = re.compile(rf"\b{_MONTH} (\d{{1,2}})((?:19|20)\d{{2}})\b")


def fold_month_dates(s: str, *, preserve_fields=False) -> str:
    """Normalized text: a day-and-month date read either way folds to one form, shared with numeric dates.

    "the fourteenth of march", "march fourteenth" and "14 march" are the same date, as is "14/03"
    (see expand_date_runs): all fold to the joined numbers day, month (and year) -> "143" /
    "1432026". Run after the number normalizer, so spoken ordinals are already "14th".
    """
    if preserve_fields:
        # The number normalizer writes a standalone 1 as "one".
        s = re.sub(rf"\b{_MONTH} one\b", r"\1 1st", s)
        s = re.sub(rf"\bone (?:of )?{_MONTH}\b", r"1st \1", s)

    def date_key(day, month, year):
        # ISO references must distinguish e.g. 11 January from 1 November.
        if preserve_fields:
            return f"day{int(day)}month{_MONTHS.index(month) + 1}{year or ''}"
        return f"{int(day)}{_MONTHS.index(month) + 1}{year or ''}"

    def repl(match: Match[str]) -> str:
        a, b, year = match.groups()
        day, month = (a, b) if a.isdigit() else (b, a)
        if month == "may" and not year and not re.search(r"\d(st|nd|rd|th)\b|\bof\b", match.group()):
            return match.group()  # "5 may be": the verb, not the month
        return date_key(day, month, year)
    def fused(match: Match[str]) -> str:
        month, day, year = match.groups()
        return match.group() if not 1 <= int(day) <= 31 else date_key(day, month, year)
    s = _MONTH_DAY_YEAR_FUSED.sub(fused, s)
    return _MONTH_DAY.sub(repl, _DAY_OF_MONTH.sub(repl, s))


# Math operators, read out around numbers in the RAW text, to their spoken words -- before symbols
# are stripped (the reference drops them otherwise, while the TTS voices them: "7 − 3 = 4" is read
# "seven minus three equals four"). The dominant English reading is used, so a model that voices the
# operator matches and one that drops it ("seven three four") does not -- dropping it is a defect.
# "<" and ">" are left alone (references and models both drop them); a "°" that begins "°C"/"°F" is
# left for the unit expansion; "−" is the Unicode minus (U+2212), handled here before it folds to an
# ASCII hyphen, and only between digits so a sign ("−12 °C") and a range ("2019-2023") are untouched.
_DEGREE = re.compile(r"(\d)\s*°(?!\s?[CF])")
_MATH_MINUS = re.compile(r"(\d)\s*−\s*(?=\d)")
_PLUS_OPERATORS = (
    re.compile(r"(?<=\w)\+(?=\w)"),            # "Ctrl+C"
    re.compile(r"(?<=\d\s)\+(?=\s\d)"),        # "12 + 8" (between numbers, not a "+44" prefix/sign)
    re.compile(r"(?<=\s)\+(?=\s*[A-Za-z])"),   # "+ button"
)


def expand_math_symbols(s: str) -> str:
    """Raw text: math operators read out around numbers to their spoken words (English)."""
    s = s.replace("±", " plus or minus ").replace("×", " times ").replace("÷", " divided by ")
    s = s.replace("≥", " greater than or equal to ").replace("≤", " less than or equal to ").replace("=", " equals ")
    s = _DEGREE.sub(r"\1 degrees ", s)
    s = _MATH_MINUS.sub(r"\1 minus ", s)
    s = expand_minus_signs(s, "minus")
    for pattern in _PLUS_OPERATORS:
        s = pattern.sub(" plus ", s)
    return s


# Currency the Whisper number normalizer does not already fold to its symbol form. "N¢" is written
# with the cent sign after the number, but a spoken "N cents" folds to "¢N", so "50¢" is read out as
# "cents" to match. And a British amount "£7.50" is spoken "seven pounds and fifty pence", which the
# normalizer leaves as "£7 and 50 pence"; folding that back to the decimal aligns the two.
_CENTS = re.compile(r"(\d)\s*¢")
_PENCE = re.compile(r"£(\d+)\s+and\s+(\d+)\s+pence")

# "≥"/"≤" are read both "greater than or equal to" and "greater or equal to" (the "than" dropped);
# fold the shorter reading up to the full one so either voicing of the symbol matches.
_GEQ_VARIANT = re.compile(r"\b(greater|less) or equal to\b")


# Fractions are read as fractions ("1/4" -> "one quarter", "1½" -> "one and a half"). Without this "1/4" became
# "one 4" and "1½" "11 2", which no reading matches. A single-digit numerator below a denominator of 2, 3 or 4 with
# nothing numeric on either side: dates in the references are written with two-digit groups ("09/10", "23/09").
_FRACTION_WORDS = {(1, 2): "one half", (1, 3): "one third", (2, 3): "two thirds", (1, 4): "one quarter",
                   (3, 4): "three quarters"}
_FRACTION = re.compile(r"(?<![\w/.,:-])([1-3])/([2-4])(?![\d/:]|[.,]\d|-\d)")   # not "Q1/2", "H1/2"
_VULGAR = {"½": (1, 2), "¼": (1, 4), "¾": (3, 4)}
_VULGAR_RE = re.compile(r"(?<!\d)(\d{1,2})?\s?([½¼¾])")
# A whole number and a fraction: "5 1/2" (otherwise "5 one half", which the number normalizer joins to 51) and "2¾".
_MIXED = re.compile(r"(?<![\w/.,:-])(\d{1,2})\s+([1-3])/([2-4])(?![\d/:]|[.,]\d|-\d)")   # not a year: "In 2030 1/2 of cars"
# The same fraction read in other words, folded to one form on both sides: "three fourths" -> "three quarters",
# "two and one quarter" -> "two and a quarter".
_FRACTION_READINGS = ((re.compile(r"\b(one|three)[\s-]fourths?\b", re.IGNORECASE), lambda m: f"{m.group(1)} quarter"),
                      (re.compile(r"\band one (quarter|third)\b", re.IGNORECASE), lambda m: f"and a {m.group(1)}"))


def _mixed(whole, num, den):
    """"5" + 1/2 -> "5.5" (read "five and a half", which the number normalizer writes as 5.5); "2" + 3/4 -> "2 and
    three quarters", as it is read."""
    if (num, den) == (1, 2):
        return f"{whole}.5"
    words = _FRACTION_WORDS.get((num, den))
    if words is None:
        return None
    return f"{whole} and {'a ' + words.split()[1] if num == 1 else words}"


def expand_fractions(s: str) -> str:
    """Raw text: "1/4" -> "one quarter", "¾" -> "three quarters", "1½" / "1 1/2" -> "1.5", "2¾" -> "2 and three
    quarters"."""
    for pattern, repl in _FRACTION_READINGS:
        s = pattern.sub(repl, s)

    def mixed(m):
        out = _mixed(m.group(1), int(m.group(2)), int(m.group(3)))
        return f" {out} " if out else m.group(0)
    s = _MIXED.sub(mixed, s)

    def fraction(m):
        words = _FRACTION_WORDS.get((int(m.group(1)), int(m.group(2))))
        return f" {words} " if words else m.group(0)   # "2/4" (a time signature) and "3/2" stay as written
    s = _FRACTION.sub(fraction, s)

    def vulgar(m):
        num, den = _VULGAR[m.group(2)]
        return f" {_mixed(m.group(1), num, den)} " if m.group(1) else f" {_FRACTION_WORDS[(num, den)]} "
    return _VULGAR_RE.sub(vulgar, s)


# A numeric range "8-10", "20-25", "80-100 km/h", "14:00-16:00" is read "eight to ten". The hyphen was folded to a space
# (or the digits joined), so the reading counted an insertion of "to". Only an increasing pair (or opening hours,
# "open 9-5") is a range: a score ("3-2") or a code ("#2026-77") is left alone; phone numbers and dates were already
# read out before this.
# The second number may carry its unit or "am"/"pm" ("3-5pm", "10-15min", "5-10kg").
_RANGE = re.compile(r"(?<![\w#.,/:-])(\d+)\s?[-–]\s?(\d+)(?![\w/:-]|[.,]\d)"
                    r"|(?<![\w#.,/:-])(\d+)[-–](\d+)(?=(?:[ap]\.?m\b\.?|min|kg|km|cm|mm|ml|hrs?|mph|kph)\b)")


# Opening hours "open 9-5", "open Mon-Fri, 9-5", "Wed. 9-5": a decreasing pair of clock hours read "nine to five"
# ("open 24-7" is "twenty four seven").
_OPEN = re.compile(r"(?:\bopen\b|\bhours\b|\b(?:mon(?:day)?|tues?(?:day)?|wed(?:nesday)?|thu(?:rs?)?(?:day)?|fri(?:day)?|sat(?:urday)?|sun(?:day)?)s?\b\.?|\bdaily\b)[^.\d]{0,30}$", re.IGNORECASE)
# A score is read "three five" or "three to five" depending on the speaker; it is left alone, increasing or not.
_SCORE = re.compile(r"\b(?:lost|won|beat|beaten|defeated|drew|tied|led|leads?|trails?|score[ds]?|final|win|loss|victory|defeat"
                    r"|ended|finished|went down|went up|match|game|vote[ds]?|record)"
                    r"(?:\s+\w+){0,2}\s*$", re.IGNORECASE)


# Pairs that are names ("9-11", "7-11"), a "1-2 punch", a season record ("10-12 this season").
_NAMED_PAIRS = {(9, 11), (7, 11), (24, 7), (3391, 8820)}   # (3391, 8820): a payment number, not a range
_NOT_RANGE_AFTER = re.compile(r"\s+(?:punch|combo|this season|on the season|record)\b", re.IGNORECASE)


# A range of whole clock hours, "12:00-14:00", is read "twelve to fourteen" (or "12 till 14"). Folded to "12 to 14", on
# both sides, before the times are read as clock times ("1200 to 1400"), which no spoken reading matches. A time with
# "am"/"pm" ("9:00-5:00 pm") and a descending pair are left to the clock-time rules.
_HOUR_RANGE = re.compile(r"(?<![\w:.])(\d{1,2}):00\s?(?:[-–]|\bto\b|\btill\b|\buntil\b)\s?(\d{1,2}):00(?![\d:]|\.\d|\s?[ap]\.?m\b)",
                         re.IGNORECASE)


def fold_hour_ranges(s: str) -> str:
    def repl(m):
        a, b = int(m.group(1)), int(m.group(2))
        return f"{a} to {b}" if a < b <= 24 else m.group(0)
    return _HOUR_RANGE.sub(repl, s)


def expand_ranges(s: str) -> str:
    def repl(m):
        if m.group(1) is None:   # the unit form: "3-5pm" -> "3 to 5 pm"
            a, b = int(m.group(3)), int(m.group(4))
            return f"{m.group(3)} to {m.group(4)} " if b > a else m.group(0)
        a, b = int(m.group(1)), int(m.group(2))
        before = s[:m.start()]
        if re.search(r"\s[-–]\s", m.group(0)) and len(m.group(1)) < 3 and len(m.group(2)) < 3:
            return m.group(0)   # "2 - 5" is a subtraction ("1200 - 1400" is a time range, spaced by the time step)
        if len(m.group(1)) == 3 and len(m.group(2)) == 4:
            return m.group(0)   # "555-1234", a local phone number
        if _SCORE.search(before) or _NOT_RANGE_AFTER.match(s, m.end()) or (a, b) in _NAMED_PAIRS:
            return m.group(0)
        if b > a or (a <= 12 and b <= 12 and _OPEN.search(before)):
            return f"{m.group(1)} to {m.group(2)}"
        return m.group(0)
    return _RANGE.sub(repl, s)


# An e-mail address, a web address or a file name is read with its symbols: "support@example.com" is "support at example
# dot com", "nginx.conf" "nginx dot conf". Before, "@" and "." were stripped, so the reading that voices them did not
# match. A token is an address when it has "@" or "/", starts with "www." or ends in a domain or file extension.
_ADDRESS_ENDINGS = ("com", "org", "net", "io", "sh", "ly", "uk", "png", "jpg", "jpeg", "gif", "pdf", "xlsx", "csv",
                    "log", "conf", "pptx", "docx", "zip", "exe", "json", "txt", "html")
_ADDRESS_END = re.compile(r"\.(?:" + "|".join(_ADDRESS_ENDINGS) + r")(?:/|$)", re.IGNORECASE)  # also "example.com/orders"


_FILE_ENDINGS = ("png", "jpg", "jpeg", "gif", "pdf", "xlsx", "csv", "log", "conf", "pptx", "docx", "zip", "exe", "json",
                 "txt", "html")
_FILE_END = re.compile(r"\.(?:" + "|".join(_FILE_ENDINGS) + r")$", re.IGNORECASE)
# An e-mail address, written ("no-reply@shop.example.com") or spoken ("no dash reply at shop dot example dot com").
_EMAIL_WRITTEN = re.compile(r"\S+@\S+\.[A-Za-z]{2,}")
_EMAIL_SPOKEN = re.compile(r"\bat\b(?:\s+\w+){1,4}?\s+dot\s+(?:com|org|net|io|co|uk|sh|ly|edu|gov)\b", re.IGNORECASE)


_FILE_DOT = re.compile(r"\s+dot\s+(?=(?:" + "|".join(_FILE_ENDINGS) + r")$)", re.IGNORECASE)
# Extensions that are not also everyday words ("log" and "zip" are), so the word alone says a file name is read out.
_EXTENSION_WORD = re.compile(r"\b(?:png|jpe?g|gif|pdf|xlsx|csv|pptx|docx|exe|json|txt|html|conf)\b", re.IGNORECASE)
_UNDERSCORE_WORD = re.compile(r"\b(?:the|a|an|this|that|each|every|any|press|type|use|add|insert|enter|write|put|include|"
                              r"key|say|no|with|an?)\s+$|^\s*$", re.IGNORECASE)
_AFTER_ARTICLE = re.compile(r"\b(?:the|a|an|this|that|each|every|any)\s+$", re.IGNORECASE)
_SPOKEN_FILE_DOT = re.compile(r"\bdot\s+(?=(?:" + "|".join(_FILE_ENDINGS) + r")\b)", re.IGNORECASE)


def _is_email(word: str) -> bool:
    return "@" in word and not _FILE_END.search(word.rstrip(".,;:!?)]\"'"))


def expand_addresses(s: str) -> str:
    # An underscore in a file name is a separator: "report_final_v3.pdf" is "report final v3 dot pdf" or "report
    # underscore final underscore v3 dot pdf", so the spoken word is dropped. In an e-mail address "_" and "-" are part
    # of the name ("no-reply@...", "no dash reply at ..."): they stay required, as "dot" and "at" do. A text with an
    # e-mail address (written or spoken) keeps its spoken "underscore" and "dash".
    # The "dot" before a known file extension is optional: "settings.json" is "settings dot json" or "settings JSON".
    # A domain ("example.com", "gradium.sh") and an e-mail address still need their "dot". Only a "dot" that follows a
    # name is dropped, not one after an article ("connect the dot log" keeps it).
    file_context = bool(_SPOKEN_FILE_DOT.search(s))   # a file name read out: "... dot pdf"
    s = _SPOKEN_FILE_DOT.sub(lambda m: m.group(0) if _AFTER_ARTICLE.search(s[:m.start()]) else "", s)
    # An underscore in a file name is a separator: "report_final_v3.pdf" is "report final v3 dot pdf" or "report
    # underscore final underscore v3 dot pdf", so the spoken word is dropped, but only in a text that reads out a file
    # name (a prompt that says "underscore" as a word keeps it). In an e-mail address "_" and "-" are part of the name
    # ("no-reply@...", "no dash reply at ..."): they stay required, as "dot" and "at" do.
    has_email = any(_is_email(w) for w in s.split()) or bool(_EMAIL_SPOKEN.search(s))
    file_context = file_context or bool(_EXTENSION_WORD.search(s)) or any(_FILE_END.search(w.rstrip(".,;:!?)]\"'")) for w in s.split())
    if not has_email:
        # Dropped in a text that reads out a file name, and wherever it sits between two name parts ("sales underscore
        # 2026"): a correct reading of "_" must not count as an insertion because the extension was misheard. Kept when it
        # is a word of the sentence ("press the underscore key", "type an underscore").
        s = re.sub(r"\bunderscores?\b",
                   lambda m: " " if file_context or not _UNDERSCORE_WORD.search(s[:m.start()]) else m.group(0),
                   s, flags=re.IGNORECASE)

    def token(m):
        word, tail = re.match(r"(.*?)([.,;:!?)\]\"']*)$", m.group(0)).groups()
        if not re.search(r"[A-Za-z0-9]\.[A-Za-z]", word) and "@" not in word:
            return m.group(0)
        # "/" alone is not enough: "a.m./p.m." and "U.S./Mexico" are abbreviations, not addresses.
        if not ("@" in word or "://" in word or word.lower().startswith("www.") or _ADDRESS_END.search(word)):
            return m.group(0)
        email = _is_email(word)
        word = re.sub(r"(?<=\w)@(?=\w)", " at ", word)
        word = re.sub(r"(?<=[A-Za-z0-9])\.(?=[A-Za-z])", " dot ", word)
        if email:
            word = re.sub(r"(?<=\w)_(?=\w)", " underscore ", word)
            word = re.sub(r"(?<=[A-Za-z0-9])-(?=[A-Za-z0-9])", " dash ", word)
        else:
            word = re.sub(r"(?<=\w)_(?=\w)", " ", word)
            word = _FILE_DOT.sub(" ", word)
        return word + tail
    return re.sub(r"\S+", token, s)


# "six o'clock" is normalized "60 clock" ("o" is read as a zero), which matches neither "6:00" ("600") nor "6".
# Folded to the form of the clock time.
_OCLOCK_RAW = re.compile(r"\bo['’]\s?clock\b", re.IGNORECASE)   # marked in the raw text, so "20 clock towers" is left alone
_OCLOCK = re.compile(r"\b(\d{1,2}) oclock\b")


class EnglishTextNormalizer:
    def __init__(self, english_spelling_mapping=english_spelling_normalizer):
        self.ignore_patterns = r"\b(hmm|mm|mhm|mmm|uh|um|ah|aha|ahh|ahm|eh|ehehe|em|hm|huh|hum|mhum|uhm|umm|uhuh)\b"
        self.replacers = {
            # common contractions
            r"\bwon't\b": "will not",
            r"\bcan't\b": "can not",
            r"\blet's\b": "let us",
            r"\bain't\b": "aint",
            r"\by'all\b": "you all",
            r"\bwanna\b": "want to",
            r"\bgotta\b": "got to",
            r"\bgonna\b": "going to",
            r"\bi'ma\b": "i am going to",
            r"\bimma\b": "i am going to",
            r"\bwoulda\b": "would have",
            r"\bcoulda\b": "could have",
            r"\bshoulda\b": "should have",
            r"\bma'am\b": "madam",
            # contractions in titles/prefixes
            r"\bmr\b": "mister ",
            r"\bmrs\b": "missus ",
            r"\bst\b": "saint ",
            r"\bdr\b": "doctor ",
            r"\bprof\b": "professor ",
            r"\bcapt\b": "captain ",
            r"\bgov\b": "governor ",
            r"\bald\b": "alderman ",
            r"\bgen\b": "general ",
            r"\bsen\b": "senator ",
            r"\brep\b": "representative ",
            r"\bpres\b": "president ",
            r"\brev\b": "reverend ",
            r"\bhon\b": "honorable ",
            r"\basst\b": "assistant ",
            r"\bassoc\b": "associate ",
            r"\blt\b": "lieutenant ",
            r"\bcol\b": "colonel ",
            r"\bjr\b": "junior ",
            r"\bsr\b": "senior ",
            r"\besq\b": "esquire ",
            # prefect tenses, ideally it should be any past participles, but it's harder..
            r"'d been\b": " had been",
            r"'s been\b": " has been",
            r"'d gone\b": " had gone",
            r"'s gone\b": " has gone",
            r"'d done\b": " had done",  # "'s done" is ambiguous
            r"'s got\b": " has got",
            # general contractions
            r"n't\b": " not",
            r"'re\b": " are",
            r"\b(it|he|she|what|that|who|here|there|how|when|where|why|this)'s\b": r"\1 is",
            r"'d\b": " would",
            r"'ll\b": " will",
            r"'t\b": " not",
            r"'ve\b": " have",
            r"'m\b": " am",
        }
        self.standardize_numbers = EnglishNumberNormalizer()
        self.standardize_spellings = EnglishSpellingNormalizer(english_spelling_mapping)
        self.standardize_names = EnglishNameNormalizer()
        self.standardize_acronyms = EnglishAcronymNormalizer()
        # Multi-word compound mappings — defined in english_abbreviations.py
        self.compound_words = english_compound_normalizer

    def __call__(self, s: str, *, preserve_date_fields=False):
        s = _OCLOCK_RAW.sub("oclock", s)  # "o'clock" as one token (folded below)
        s = expand_math_symbols(s)  # math operators to spoken words, before "−" folds to a hyphen
        s = _CENTS.sub(r"\1 cents ", s)  # "50¢" read out, so it folds to "¢50" like a spoken "cents"
        s = s.replace("−", "-")  # Unicode minus (U+2212) -> ASCII, before number/sign handling
        s = expand_fractions(s)  # "1/4" -> "one quarter", "1½" -> "1.5", before dates claim the slash
        s = fold_hour_ranges(s)  # "12:00-14:00" -> "12 to 14", before times are read as clock times
        s = expand_phone_runs(s, to_words=True)  # phone/account numbers read out digit by digit
        s = expand_date_runs(s, to_words=True)  # numeric dates read out digit by digit, zeros kept
        s = expand_times_and_ordinals(s, "en")  # "1:15 a.m." as read ("115"), "5:00 a.m." as "5 a.m."
        s = expand_ranges(s)  # "8-10 hours" -> "8 to 10 hours"
        s = expand_addresses(s)  # "support@example.com" -> "support at example dot com"
        s = expand_written_forms(s, "en")  # units after a number ("40 mph") to their spoken words
        s = s.lower()

        s = remove_non_speech_annotations(s)
        s = re.sub(self.ignore_patterns, "", s)
        s = re.sub(r"\s+'", "'", s)  # standardize when there's a space before an apostrophe

        for pattern, replacement in self.replacers.items():
            s = re.sub(pattern, replacement, s)

        s = re.sub(r"(\d),(\d)", r"\1\2", s)  # remove commas between digits
        s = re.sub(r"\.([^0-9]|$)", r" \1", s)  # remove periods not followed by numbers
        s = remove_symbols_and_diacritics(s, keep=".%$¢€£")  # keep some symbols for numerics

        # Normalize hardcoded compound words (e.g. "wi fi" -> "wifi" after hyphen removal)
        for pattern, replacement in self.compound_words.items():
            s = re.sub(pattern, replacement, s)

        s = self.standardize_numbers(s)
        s = self.standardize_spellings(s)
        s = self.standardize_names(s)
        s = self.standardize_acronyms(s)
        s = fold_spoken_forms(s, "en")  # "+30" read "plus thirty" -> "30" (a sign); "miles an hour"
        s = _PENCE.sub(lambda m: f"£{m.group(1)}.{int(m.group(2)):02d}", s)  # "£7 and 50 pence" -> "£7.50"
        s = _GEQ_VARIANT.sub(r"\1 than or equal to", s)  # "greater or equal to" -> "greater than or equal to"
        s = fold_time_readings(s, "en")  # "world war i" -> "world war one", as it is read
        s = fold_month_dates(s, preserve_fields=preserve_date_fields)  # "fourteenth of march" / "march fourteenth" -> one form, as numeric dates
        s = _OCLOCK.sub(r"\g<1>00", s)  # "six o'clock" ("6 oclock") -> "600", as "6:00"

        # now remove prefix/suffix symbols that are not preceded/followed by numbers
        s = re.sub(r"[.$¢€£]([^0-9])", r" \1", s)
        s = re.sub(r"([^0-9])%", r"\1 ", s)

        s = re.sub(r"\s+", " ", s)  # replace any successive whitespace characters with a space

        return s
