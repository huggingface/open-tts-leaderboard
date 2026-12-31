import re
import unicodedata

import num2words
from normalizer import EnglishTextNormalizer, BasicMultilingualTextNormalizer
from normalizer.arabic import fold_arabic
from normalizer.persian import PersianTextNormalizer
from normalizer.hindi import normalize_hi_numbers_after, normalize_hi_numbers_before
from normalizer.spoken_forms import expand_math_operators, expand_written_forms, fold_spoken_forms, number_words
from normalizer.times_ordinals import expand_times_and_ordinals, fold_time_readings

# Decimal numbers, in the languages whose transcripts read them in words ("drei Komma sieben", "cinco punto ocho",
# "drie en een half procent"): the word for the separator. The separator is "," (and "." in Spanish, whose
# references write "2.5") followed by one or two digits, so "10.000" and "1,000" stay thousands; "." in the other
# languages is left alone, as the ASR writes times with it ("20.30").
DECIMAL_WORDS = {"de": "komma", "fr": "virgule", "es": "coma", "it": "virgola", "pt": "vírgula", "nl": "komma",
                 "pl": "przecinek", "cs": "celá"}
# "<n> and a half" for n,5, as the ASR wrote it.
HALF_READINGS = {"nl": ("en een half", "en half", "en halve"), "pl": ("i pół",), "cs": ("a půl",), "pt": ("e meio",)}


# num2words's code where it differs from ours (Norwegian Bokmål is `no` there).
_NUM2WORDS_CODE = {"nb": "no"}


# Hebrew niqqud (vowel points) and cantillation marks. References are sometimes vocalized (Higgs-Multilingual-Eval:
# about one in five), but ASR output never is, so each vocalized word would count as an error. The maqaf (U+05BE),
# paseq (U+05C0) and sof pasuq (U+05C3) are punctuation, not vocalization, so they are left for the symbol
# stripping below (the maqaf joins two words, and the ASR writes them apart).
_HEBREW_VOCALIZATION = re.compile("[\u0591-\u05bd\u05bf\u05c1\u05c2\u05c4\u05c5\u05c7]")


def fold_hebrew(text):
    """Drop niqqud and cantillation marks, applied identically to references and ASR text."""
    return _HEBREW_VOCALIZATION.sub("", text)


# Latin texts mark vowel length with a macron (ā ē ī ō ū) and sometimes a breve. In Higgs-Multilingual-Eval 97 of the
# 100 Latin references carry them, but ASR output never does, so every word with a long vowel would count as an error.
_LATIN_QUANTITY_MARKS = {"\u0304", "\u0306"}


def fold_latin(text):
    """Drop macrons and breves, applied identically to references and ASR text."""
    decomposed = unicodedata.normalize("NFD", text)
    return unicodedata.normalize("NFC", "".join(c for c in decomposed if c not in _LATIN_QUANTITY_MARKS))


# Kikamba is written with ũ and ĩ in some sources and plain u and i in others. In Higgs-Multilingual-Eval the references
# use plain vowels while the ASR writes the tilde ones, so every such word would count as an error.
def fold_kamba(text):
    """Drop all combining marks (tilde vowels), applied identically to references and ASR text."""
    decomposed = unicodedata.normalize("NFD", text)
    return unicodedata.normalize("NFC", "".join(c for c in decomposed if unicodedata.category(c) != "Mn"))


class MultilingualNormalizer(BasicMultilingualTextNormalizer):
    """BasicMultilingualTextNormalizer with optional number normalization.

    Pass lang= to also convert digits to words via num2words.
    """

    def _normalize_numbers(self, text, lang):
        # Join space-separated thousand groups (e.g. "10 000" -> "10000")
        text = re.sub(r"(\d)\s+(\d{3})\b", r"\1\2", text)
        # Convert remaining digit sequences to words
        lang = _NUM2WORDS_CODE.get(lang, lang)
        def _replace(m):
            try:
                return num2words.num2words(int(m.group()), lang=lang)
            except Exception:
                return m.group()
        return re.sub(r"\d+", _replace, text)

    @staticmethod
    def _normalize_vi_numbers(text):
        # Vietnamese conventions, applied before punctuation is stripped: "." groups thousands
        # ("10.000"), "," is the decimal separator ("3,5" -> "3 phẩy 5", leading zeros read as
        # "không"), and "%" is read "phần trăm". Otherwise "3,5%" would become "ba năm".
        text = re.sub(r"(?<=\d)\.(?=\d{3}\b)", "", text)
        def _decimal(m):
            frac = m.group(2)
            zeros = len(frac) - len(frac.lstrip("0"))
            return " ".join([m.group(1), "phẩy"] + ["không"] * zeros + ([frac[zeros:]] if frac[zeros:] else []))
        text = re.sub(r"(\d+),(\d+)", _decimal, text)
        return text.replace("%", " phần trăm")

    @staticmethod
    def _normalize_decimals(text, lang):
        # "3,5" -> "3 komma 5", before punctuation is stripped (it was "drei fünf"). German reads the decimals one
        # by one; the other languages read them as a number, after any leading zeros ("0,01" -> "0 vírgula 0 1").
        separators = ",." if lang == "es" else ","
        def _decimal(m):
            frac = m.group(2)
            zeros = len(frac) if lang == "de" else len(frac) - len(frac.lstrip("0"))
            return " ".join([m.group(1), DECIMAL_WORDS[lang]] + list(frac[:zeros]) + ([frac[zeros:]] if frac[zeros:] else []))
        return re.sub(rf"(?<![\d.,:])(\d+)[{separators}](\d{{1,2}})(?!\d|[.,]\d)", _decimal, text)

    @staticmethod
    def _fold_decimal_readings(text, lang):
        # The ASR's other readings of a decimal, after the numbers are words: Spanish "punto" between two numbers is
        # "coma"; "<n> and a half" is "<n> <separator> <five>".
        numbers = number_words(lang)
        if lang == "es":
            text = re.sub(r"(?<!\S)(\S+) punto (?=(\S+))",
                          lambda m: f"{m.group(1)} {'coma' if m.group(1) in numbers and m.group(2) in numbers else 'punto'} ",
                          text)
        for half in HALF_READINGS.get(lang, ()):
            five = num2words.num2words(5, lang=lang)
            text = re.sub(rf"(?<!\S)(\S+) {half}(?!\S)",
                          lambda m: f"{m.group(1)} {DECIMAL_WORDS[lang]} {five}" if m.group(1) in numbers else m.group(0),
                          text)
        return text

    def __call__(self, s, lang=None):
        if lang == "fa":
            return persian_normalizer(s)
        if lang == "tr":
            # str.lower() turns "İ" into "i" + U+0307, so "İkinci" and "ikinci" would be different words. "I" stays
            # with str.lower(): "I" to "ı" breaks "Io'da" / "ioda", and "Io" and "Irak" are the only references with it.
            s = s.replace("İ", "i")
        if lang == "he":
            s = fold_hebrew(s)
        if lang == "la":
            s = fold_latin(s)
        if lang == "kam":
            s = fold_kamba(s)
        # Math operators (−, ×, ÷, ±, =, +, °, ≥, ≤, and <, > in German) to their spoken words per
        # language, before symbols are stripped and before the U+2212 fold below claims the math minus.
        s = expand_math_operators(s, lang)
        # Unicode minus (U+2212 "−") -> ASCII hyphen-minus, before any number/decimal handling. Some
        # references write a signed number with U+2212 ("−3,5 °C", "−12 °C"), but the number, decimal
        # and sign regexes only match ASCII "-", so the reference would keep the symbol while the ASR
        # reads it "minus ...". Folding it here (both reference and hypothesis pass through) aligns them.
        s = s.replace("−", "-")
        # No phone digit-by-digit expansion here: num2words reads the spaced digits out one by one
        # ("null zwei null ..."), but the multilingual models/ASR read a phone number as grouped
        # cardinals, so a digit-by-digit reference mismatches badly (de phones 22 -> 56). The
        # English path concatenates digits so it can preserve leading zeros; this one cannot, so it
        # reads the groups as written (num2words), the same as every other number.
        if lang == "vi":
            s = self._normalize_vi_numbers(s)
        elif lang == "hi":
            s = normalize_hi_numbers_before(s)
        elif lang is not None:
            # Times, ordinals and Roman numerals first: "10:00 Uhr", "7 h 19", "1er", "XVe", "siglo IX".
            s = expand_times_and_ordinals(s, lang)
            if lang in DECIMAL_WORDS:
                s = self._normalize_decimals(s, lang)
            # Units, symbols and abbreviations to their spoken words, before symbols and dots are stripped.
            s = expand_written_forms(s, lang)
        s = super().__call__(s)
        if lang == "ar":
            s = fold_arabic(s)
        if lang == "hi":
            s = normalize_hi_numbers_after(s)
        elif lang is not None:
            s = self._normalize_numbers(s, lang)
            s = fold_spoken_forms(s, lang)
            if lang in DECIMAL_WORDS:
                s = self._fold_decimal_readings(s, lang)
            s = fold_time_readings(s, lang)
        return s


normalizer = EnglishTextNormalizer()

persian_normalizer = PersianTextNormalizer()

ml_normalizer = MultilingualNormalizer(remove_diacritics=False)

