"""Portuguese: European and Brazilian spellings, before and after the 1990 agreement, scored as one language.

The `pt` references come from Portugal and Brazil (MiniMax mixes both, FLEURS-R is Brazilian, the European
Portuguese set is from Portugal), and the Qwen3-ASR transcripts mostly follow Brazilian spelling. So a word read
correctly counted an error when the reference and the transcript spelled it differently ("neurónios" / "neurônios",
"correcto" / "correto"), and some written forms were normalized into words nobody says: "22h" became "vinte e doish",
"1.º" "um o", "2,50 €" "dois vírgula cinquenta". Both the reference and the transcript are mapped to one form:

- `expand_portuguese` runs on the raw text, before punctuation and symbols are stripped: times ("22h", "22h30",
  "22:30"), ordinals ("1.º", "2.ª"), euro amounts with cents ("2,50 €") and centuries in Roman numerals ("século
  XIX") become the words they are read with.
- `fold_portuguese` runs on the normalized text: the spellings of one word become one spelling (the European one of
  the 1990 agreement), the Brazilian numerals ("dezesseis") the European ones num2words writes, a feminine numeral
  ("vinte e duas") the masculine one, and the ASR's other readings of a time, an amount or a century ("às nove e
  trinta", "dois euros e cinquenta cêntimos", "século quinto") the form above.

Only variants of the same word are folded, and only where they sound the same in Portugal. Where Portugal pronounces
the consonant ("facto", "contacto", "pacto", "ficção", "facção", "carácter", "egípcio"), the spellings stay apart: the
reading without it is another pronunciation, and sometimes another word ("fato" is a suit in Portugal, "pato" a
duck). Variants that move the stress ("metro" / "metrô", "penálti" / "pênalti") stay apart too. The one fold that is
not about spelling is the gender of a numeral ("duas" / "dois", "vinte e uma" / "vinte e um", "duzentas" /
"duzentos"): the reference writes the number in figures, num2words reads figures in the masculine, and a correct
reading agrees with the noun ("22 pessoas" is "vinte e duas pessoas"), so without it every correct feminine reading
the ASR writes in words would count an error. Every rule is for an item in the leaderboard's Portuguese references or
the European Portuguese set, or a spelling the ASR wrote for one; no rule was fitted to a model's scores.
"""

import re
from functools import lru_cache

# ── Raw text ─────────────────────────────────────────────────────────────────

# "22h", "22 h", "9h30", "22h00": read "vinte e duas (horas) e trinta". "22:30" too (the ASR writes either). One
# o'clock is "uma hora", in the singular.
_TIME_H = re.compile(r"\b([01]?\d|2[0-4])\s?h\s?([0-5]\d)?(?![\w/])")
_TIME_COLON = re.compile(r"\b([01]?\d|2[0-4]):([0-5]\d)\b(?!:\d)")
# "1.º", "1º", "2.ª", "21.º": masculine and feminine ordinals. ("n.º" has no digit before it; see spoken_forms.)
# The ASR also writes the ordinal sign for a degree ("38ºC"): that one is a temperature.
_DEGREE_SIGN = re.compile(r"(\d)\s?º\s?([CF])\b")
_ORDINAL = re.compile(r"\b(\d{1,3})\.?\s?([ºª])")
# "€2,50" and "€ 15": the sign before the number, moved after it.
_EURO_BEFORE = re.compile(r"€\s?(\d+(?:[.\s]\d{3})*(?:,\d{1,2})?)")
# "2,50 €" / "2,50 euros" are read "dois euros e cinquenta" (the decimal rule would read "dois vírgula cinquenta"),
# and "0,80 €" "oitenta cêntimos".
_EURO_CENTS = re.compile(r"\b(\d+),(\d{2})\s?(?:€|euros?\b)")
# "século XIX", "séculos XV e XVI", "séculos XI, XII e XIII", "séc. XX": centuries in Roman numerals are read as numbers.
_CENTURY = re.compile(r"\b([Ss]éculos?|[Ss]éc\.)\s+([IVXL]+(?:\s*,\s*[IVXL]+)*(?:\s+(?:e|a)\s+[IVXL]+)?)\b")
_ROMAN_NUMERAL = re.compile(r"\b[IVXL]+\b")
_ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50}


def _roman(numeral):
    values = [_ROMAN[c] for c in numeral]
    return sum(-v if i + 1 < len(values) and v < values[i + 1] else v for i, v in enumerate(values))


@lru_cache(maxsize=None)
def _ordinal(n, feminine):
    import num2words
    words = num2words.num2words(n, lang="pt", to="ordinal").split()
    return " ".join(w[:-1] + "a" if feminine and w.endswith("o") else w for w in words)


def _time(m):
    minutes = m.group(2)
    hours = "uma hora" if int(m.group(1)) == 1 else f"{m.group(1)} horas"
    return hours + (f" {minutes}" if minutes and minutes != "00" else "")


def _century(m):
    word = "século" if m.group(1).lower() == "séc." else m.group(1)
    return f"{word} " + _ROMAN_NUMERAL.sub(lambda n: str(_roman(n.group())), m.group(2))


def _euros(m):
    euros, cents = int(m.group(1)), m.group(2)
    if cents == "00":
        return f"{m.group(1)} euros"
    return f"{cents} cêntimos" if euros == 0 else f"{m.group(1)} euros e {cents}"


def expand_portuguese(text: str) -> str:
    """Raw text: times, ordinals, euro amounts and Roman-numeral centuries to the words they are read with."""
    text = _TIME_H.sub(_time, text)
    text = _TIME_COLON.sub(_time, text)
    text = _DEGREE_SIGN.sub(r"\1 °\2", text)
    text = _ORDINAL.sub(lambda m: f" {_ordinal(int(m.group(1)), m.group(2) == 'ª')} ", text)
    text = _EURO_BEFORE.sub(r"\1 €", text)
    text = _EURO_CENTS.sub(_euros, text)
    return _CENTURY.sub(_century, text)


# ── Normalized text: spelling ────────────────────────────────────────────────

# Consonants written before 1990 (and in Brazil where Brazil pronounces them) that are silent in Portugal: the 1990
# agreement dropped them there, so "acção" / "ação", "óptimo" / "ótimo", "recepção" / "receção" are one word, said
# the same way. Matched inside a word ("reacção", "inactivo", "arquitecto"). Not here, because Portugal pronounces the
# consonant: facto, contacto, pacto, tacto, compacto, ficção, facção, convicção, dicção, secção, opção, corrupção,
# carácter, egípcio.
SILENT_CONSONANTS = [
    # c before ç ("facção" keeps its c: see fold_word)
    ("acç", "aç"), ("accion", "acion"), ("direcç", "direç"), ("direccion", "direcion"), ("correcç", "correç"),
    ("colecç", "coleç"), ("coleccion", "colecion"), ("infecç", "infeç"), ("infeccios", "infecios"),
    ("selecç", "seleç"), ("seleccion", "selecion"), ("protecç", "proteç"), ("redacç", "redaç"),
    ("fracç", "fraç"), ("fraccion", "fracion"), ("injecç", "injeç"), ("objecç", "objeç"), ("projecç", "projeç"),
    ("inspecç", "inspeç"), ("intersecç", "interseç"), ("afecç", "afeç"), ("lecciona", "leciona"),
    # c before t ("act-" itself is below, at the start of a word only: "factual" keeps its c)
    ("exact", "exat"), ("direct", "diret"), ("correct", "corret"), ("colect", "colet"), ("electr", "eletr"),
    ("eléctr", "elétr"), ("efect", "efet"), ("afect", "afet"), ("infect", "infet"), ("object", "objet"),
    ("project", "projet"), ("traject", "trajet"), ("arquitect", "arquitet"), ("dialect", "dialet"),
    ("lectiv", "letiv"), ("nocturn", "noturn"), ("protect", "protet"), ("inspect", "inspet"),
    ("respectiv", "respetiv"), ("aspecto", "aspeto"), ("perspectiv", "perspetiv"), ("espectác", "espetác"),
    ("espectad", "espetad"), ("espectro", "espetro"), ("expectativ", "expetativ"), ("sector", "setor"),
    ("factur", "fatur"), ("factor", "fator"), ("abstract", "abstrat"), ("atract", "atrat"), ("extract", "extrat"),
    ("redact", "redat"), ("react", "reat"), ("detect", "detet"), ("select", "selet"),
    # p before ç / t
    ("adopç", "adoç"), ("recepç", "receç"), ("excepç", "exceç"), ("concepç", "conceç"), ("decepç", "deceç"), ("decepcion", "dececion"), ("recepcion", "rececion"),
    ("percepç", "perceç"), ("intercepç", "interceç"), ("óptim", "ótim"), ("optim", "otim"), ("óptic", "ótic"),
    ("adopt", "adot"), ("baptis", "batis"), ("baptiz", "batiz"), ("excepto", "exceto"), ("excepcion", "excecion"),
    ("recept", "recet"), ("concept", "concet"),
    # a silent h
    ("húmid", "úmid"),
]
_SILENT_RE = re.compile("|".join(re.escape(old) for old, _ in sorted(SILENT_CONSONANTS, key=lambda p: -len(p[0]))))
_SILENT = dict(SILENT_CONSONANTS)
# actual, actuar, activo, actor, actriz, also after a prefix (inactivo, reactivar, interactivo, radioactivo).
_ACT = re.compile(r"^(in|re|inter|radio|retro|co)?act(?=ua|iv|or|riz)")
# Whole words: the consonant rules above would over-reach on these short stems.
WORD_VARIANTS = {
    "acto": "ato", "actos": "atos", "tecto": "teto", "tectos": "tetos", "egipto": "egito",
    # Accents the 1990 agreement dropped in Portugal (homographs it left to context)
    "pára": "para", "pêlo": "pelo", "pêlos": "pelos", "pólo": "polo", "pólos": "polos", "pêra": "pera",
    "pêras": "peras",
    # Final stressed e/o, open in Portugal, closed in Brazil
    "bebê": "bebé", "bebês": "bebés", "purê": "puré", "matinê": "matiné", "crochê": "croché", "canapê": "canapé",
    "bidê": "bidé",
    # Brazilian numerals; num2words writes the European ones
    "dezesseis": "dezasseis", "dezessete": "dezassete", "dezenove": "dezanove", "quatorze": "catorze",
    # Brazilian spelling of one word said the same way
    "conosco": "connosco",
}
# Stressed e/o before m or n and a vowel: open (é, ó) in Portugal, closed (ê, ô) in Brazil, in one word:
# neurónio / neurônio, género / gênero, António / Antônio, ténis / tênis, económico / econômico.
_NASAL_ACCENT = re.compile(r"[êô](?=[mn][aeiouáéíóúâêôãõ])")
# Brazilian spelling before 2009: the acute accent of an open diphthong in a paroxytone (idéia, européia, heróico,
# jóia), and the diaeresis (freqüente, lingüiça).
_OPEN_DIPHTHONG = re.compile(r"([éó])(?=i(?:as?|os?|cas?|cos?)$)")


def fold_word(word: str) -> str:
    """One spelling for a word written the European or the Brazilian way, before or after 1990."""
    word = word.replace("ü", "u")
    word = WORD_VARIANTS.get(word, word)
    word = _NASAL_ACCENT.sub(lambda m: "é" if m.group() == "ê" else "ó", word)
    word = _OPEN_DIPHTHONG.sub(lambda m: "e" if m.group() == "é" else "o", word)
    word = _ACT.sub(lambda m: f"{m.group(1) or ''}at", word)
    # "facção" (faction) keeps its c, which Portugal pronounces; "putrefacção", "estupefacção" lose theirs.
    head, word = (word[:3], word[3:]) if word.startswith("facç") else ("", word)
    return head + _SILENT_RE.sub(lambda m: _SILENT[m.group()], word)


# ── Normalized text: numbers, times, amounts ─────────────────────────────────

# Feminine numerals ("vinte e duas pessoas", "duzentas") to the masculine form num2words writes for the digits.
_FEMININE_HUNDREDS = {f"{h}entas": f"{h}entos" for h in ("duz", "trez", "quatroc", "quinh", "seisc", "setec", "oitoc", "novec")}
_TENS = "vinte|trinta|quarenta|cinquenta|sessenta|setenta|oitenta|noventa|cento|duzentos|trezentos|quatrocentos|" \
        "quinhentos|seiscentos|setecentos|oitocentos|novecentos|mil"
_AND_ONE = re.compile(rf"(?<!\S)((?:{_TENS}) e) uma(?!\S)")
_CENTURY_ORDINALS = {"primeiro": "um", "segundo": "dois", "terceiro": "três", "quarto": "quatro", "quinto": "cinco",
                     "sexto": "seis", "sétimo": "sete", "oitavo": "oito", "nono": "nove", "décimo": "dez"}
_CENTURY_ORDINAL = re.compile(rf"(?<!\S)(séculos?) ({'|'.join(_CENTURY_ORDINALS)})(?!\S)")
_CENTS = re.compile(r"(?<!\S)(euros e (?:\S+ e )?\S+) (?:cêntimos|centimos)(?!\S)")
# "zero euros e oitenta (cêntimos)" is "oitenta cêntimos". ("centavos", the Brazilian word, is another word.)
_ZERO_EUROS = re.compile(r"(?<!\S)zero euros e ((?:\S+ e )?\S+?)(?: (?:cêntimos|centimos))?(?!\S)")
_CENT_WORD = re.compile(r"(?<!\S)centimos(?!\S)")


@lru_cache(maxsize=None)
def _number_phrases(low, high):
    """num2words' Portuguese words for low..high, longest first, as a regex alternation."""
    import num2words
    words = [num2words.num2words(n, lang="pt") for n in range(low, high + 1)]
    return frozenset(words), "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True))


@lru_cache(maxsize=None)
def _time_patterns():
    hours, hour_re = _number_phrases(0, 24)
    hour_re = f"{hour_re}|uma"
    _, minute_re = _number_phrases(1, 59)
    minute_re = f"{minute_re}|meia|um quarto"
    numbers, _ = _number_phrases(0, 99)
    after_hours = re.compile(rf"(?<!\S)(horas?) e ({minute_re})(?!\S)")
    minutes_word = re.compile(rf"(?<!\S)(horas?) ({minute_re}) minutos?(?!\S)")
    # "às nove e trinta", "às vinte e dois e trinta", "à uma e meia" (no "horas"): only after a preposition of time.
    no_hours = re.compile(rf"(?<!\S)(às|as|das|pelas|à|a) ({hour_re}) e ({minute_re})(?!\S)")
    return numbers, after_hours, minutes_word, no_hours


def _minutes(word):
    return {"meia": "trinta", "um quarto": "quinze"}.get(word, word)


def fold_times(text: str) -> str:
    """'22 horas e 30', '22 horas e 30 minutos', 'às 22 e 30', 'às nove e meia' -> 'N horas M'."""
    numbers, after_hours, minutes_word, no_hours = _time_patterns()

    def minutes_after_hours(m):
        # "22 horas e 23 horas" is two times, not 22:23.
        if re.match(r"(?: e \S+)* horas?(?!\S)", m.string[m.end():]):
            return m.group(0)
        return f"{m.group(1)} {_minutes(m.group(2))}"

    # "1 hora" (the ASR's digits) is "uma hora".
    text = re.sub(r"(?<!\S)um hora(?!\S)", "uma hora", text)
    text = after_hours.sub(minutes_after_hours, text)
    text = minutes_word.sub(lambda m: f"{m.group(1)} {m.group(2)}", text)

    def without_hours(m):
        # "às vinte e dois" is twenty-two o'clock, not twenty past two minutes: leave a number alone.
        if f"{m.group(2)} e {m.group(3)}" in numbers:
            return m.group(0)
        hours = "uma hora" if m.group(2) in ("um", "uma") else f"{m.group(2)} horas"
        return f"{m.group(1)} {hours} {_minutes(m.group(3))}"

    return no_hours.sub(without_hours, text)


def fold_portuguese(text: str) -> str:
    """Normalized text: spelling variants, Brazilian and feminine numerals, and readings of times and amounts."""
    words = []
    for word in text.split():
        word = fold_word(word)
        if word == "duas":
            word = "dois"
        words.append(_FEMININE_HUNDREDS.get(word, word))
    text = _AND_ONE.sub(r"\1 um", " ".join(words))
    text = fold_times(text)
    text = _ZERO_EUROS.sub(r"\1 cêntimos", text)
    text = _CENTS.sub(r"\1", text)
    text = _CENT_WORD.sub("cêntimos", text)
    return _CENTURY_ORDINAL.sub(lambda m: f"{m.group(1)} {_CENTURY_ORDINALS[m.group(2)]}", text)
