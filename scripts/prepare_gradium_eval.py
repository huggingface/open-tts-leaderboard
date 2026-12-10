"""
Script to prepare the Gradium TTS hard sentences set for the HF hub.

Hub: https://huggingface.co/datasets/gradium/tts-hard-sentences-202610

Pushed public: the source is CC BY 4.0, so everyone uses the one copy (hf-audio/gradium-hard-sentences-202610, the
default GRADIUM_EVAL_PATH). Text only (no prompt audio), so there is no voice-clone mode. The source is a single `test` split
with a `language` column; everything goes under the `tts` config with one split per language.

Each sentence isolates one or two structured tokens (a temperature, a phone number, a version, ...; see
the dataset card's "The categories") in a short carrier sentence. The source does not mark them, so they
are extracted here (`extract_entities`) into two columns, for scoring how well each was verbalized:
  - `entities`: the entity strings, as written in `text`, e.g. ["-18 °C"] or ["+34 952 960 111"]
  - `entity_spans`: their [start, end) character offsets in `text`
A rule-based extraction: a token is part of an entity when it holds a digit or a symbol, is a code
(AB-4471-Z, S-XL), a Roman numeral, an abbreviation (Dr., máx.) or a month name; a unit after a number
joins it ("500 kg", "10-15 minutes"), and so do the connectors of a date ("14 de marzo de 2026"). `--dry_run`
prints the coverage per category and a few examples, without pushing.

Usage:
```
python scripts/prepare_gradium_eval.py <hf_dataset_id> [--langs en fr ...]
python scripts/prepare_gradium_eval.py --dry_run          # check the entity extraction only
```
"""

import argparse
import random
import re
import unicodedata
from collections import defaultdict

from datasets import load_dataset
from huggingface_hub import DatasetCard


SOURCE = "gradium/tts-hard-sentences-202610"
CONFIG = "tts"
LANGUAGES = ["en", "fr", "es", "pt", "de"]

CARD_TEXT = """
# Gradium TTS hard sentences (Open TTS Leaderboard copy)

A copy of [gradium/tts-hard-sentences-202610](https://huggingface.co/datasets/gradium/tts-hard-sentences-202610)
by [Gradium](https://gradium.ai), released under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), reformatted for the
[Open TTS Leaderboard](https://huggingface.co/spaces/hf-audio/open_tts_leaderboard) evaluation scripts
([scripts/prepare_gradium_eval.py](https://github.com/huggingface/open-tts-leaderboard/blob/main/scripts/prepare_gradium_eval.py)).

Changes from the source:
- one split per language (`en`, `fr`, `es`, `pt`, `de`; 500 sentences each) under the `tts` config;
- columns `id` (source `item_id`), `category`, `text` (source `sentence`); the voice columns are dropped,
  as the set is used text only;
- two added columns, extracted with rules (not in the source): `entities`, the structured tokens of each
  sentence as written in `text` (e.g. `["-3,5 °C"]`), and `entity_spans`, their `[start, end)` character offsets.

See the [source dataset card](https://huggingface.co/datasets/gradium/tts-hard-sentences-202610) for the
categories and Gradium's suggested evaluation protocol.

## Citation

```bibtex
@misc{gradium2026ttshardsentences,
  title  = {TTS Hard Cases — Structured Data},
  author = {Gradium},
  year   = {2026},
  url    = {https://gradium.ai},
  note   = {A multilingual diagnostic set of structured-data sentences for text-to-speech}
}
```
"""


def push_card(repo_id):
    """Write the dataset card (attribution, license, changes), keeping the configs metadata push_to_hub wrote."""
    card = DatasetCard.load(repo_id, repo_type="dataset")
    card.data.license = "cc-by-4.0"
    card.data.language = LANGUAGES
    card.data.task_categories = ["text-to-speech"]
    card.data.pretty_name = "Gradium TTS hard sentences (Open TTS Leaderboard copy)"
    card.text = CARD_TEXT
    card.push_to_hub(repo_id, repo_type="dataset")


# ── Entity extraction ────────────────────────────────────────────────────────
# Symbols that make a token structured (currency, math, units, separators of codes / URLs / times).
_SYMBOLS = set("€$£¥¢%‰°º±≤≥<>=+×÷−#@/_:&*~^|\\")
_ROMAN = re.compile(r"^[IVXLCDM]{2,}$")
_CODE = re.compile(r"^[A-Z0-9]+(?:-[A-Z0-9]+)+$")           # AB-4471-Z, S-XL
_DOTTED = re.compile(r"\w\.[\w-]")                           # notes.txt, bit.ly, 15.1, c.-à-d.
# Unit words absorbed after a number ("2 TL", "6,1 Zoll", "9 h").
_UNITS = {
    "kg", "g", "mg", "t", "km", "m", "cm", "mm", "µm", "ml", "cl", "dl", "l", "gb", "mb", "kb", "tb", "hz", "khz",
    "mhz", "ghz", "w", "kw", "kwh", "v", "mah", "h", "min", "s", "ms", "mph", "ft", "inch", "inches", "lb", "lbs",
    "oz", "tl", "zoll", "pouces", "pulgadas", "polegadas", "uhr", "mil", "mio", "mrd", "millionen", "millions",
    "millones", "milhões", "bn", "k", "brt", "cet", "cest", "utc", "gmt",
    # time units written out ("25 minutes", "8-10 Stunden", "2,1 segundos", "3-5 Tagen")
    "sec", "sek", "second", "seconds", "seconde", "secondes", "segundo", "segundos", "sekunde", "sekunden",
    "minute", "minutes", "minuto", "minutos", "minuten", "hour", "hours", "heure", "heures", "hora", "horas",
    "std", "stunde", "stunden", "day", "days", "jour", "jours", "día", "días", "dia", "dias", "tag", "tage", "tagen",
}
# Words that join a date's parts into one span ("14 de marzo de 2026", "3rd of May"); see extract_entities.
_CONNECTORS = {"de", "of", "du", "à", "a", "y", "e", "et", "and", "und", "bis", "to"}
_MONTHS = {
    "en": "january february march april may june july august september october november december",
    "fr": "janvier février mars avril mai juin juillet août septembre octobre novembre décembre",
    "es": "enero febrero marzo abril mayo junio julio agosto septiembre setiembre octubre noviembre diciembre",
    "pt": "janeiro fevereiro março abril maio junho julho agosto setembro outubro novembro dezembro",
    "de": "januar jänner februar märz april mai juni juli august september oktober november dezember",
}
_MONTHS = {lang: set(names.split()) for lang, names in _MONTHS.items()}
# Fractions written as words (percents category: "Two thirds", "Ein halber", "demi-cuillère"), and the
# number words that can precede them.
_FRACTIONS = {
    "en": "half halves third thirds quarter quarters",
    "fr": "demi demie tiers quart quarts moitié",
    "es": "medio media medios medias tercio tercios cuarto cuartos mitad",
    "pt": "meio meia meios meias terço terços quarto quartos metade",
    "de": "halb halbe halber halbes halben drittel viertel hälfte",
}
_FRACTIONS = {lang: set(words.split()) for lang, words in _FRACTIONS.items()}
_NUMBER_WORDS = {
    "en": "a an one two three four five", "fr": "un une deux trois quatre cinq",
    "es": "un una uno dos tres cuatro cinco", "pt": "um uma dois duas três quatro cinco",
    "de": "ein eine einen einer zwei drei vier fünf",
}
_NUMBER_WORDS = {lang: set(words.split()) for lang, words in _NUMBER_WORDS.items()}
# Weekday abbreviations, the one kind that ends an abbreviations sentence next to another entity ("La Sra.
# López está de permiso hasta el vie."); any other final word with a period is the full stop.
_WEEKDAYS = {
    "en": "mon tue wed thu fri sat sun", "fr": "lun mar mer jeu ven sam dim", "es": "lun mar mié jue vie sáb dom",
    "pt": "seg ter qua qui sex sáb dom", "de": "mo di mi do fr sa so",
}
_WEEKDAYS = {lang: set(words.split()) for lang, words in _WEEKDAYS.items()}
# Abbreviations written without a period (abbreviations category): "Le Pr Nguyen", "St-Germain".
_BARE_ABBREVIATIONS = {"pr", "sgt", "cdt", "bd", "st", "ste", "dr", "mr", "mrs", "ms", "mme", "mlle"}
_TOKEN = re.compile(r"\S+")
_EDGE_PUNCT = "\"'«»“”‘’()[]{}!?,;"


def _core(token):
    """Token without surrounding quotes/brackets and sentence punctuation (but a trailing '.' is kept)."""
    token = token.strip(_EDGE_PUNCT)
    return token[:-1] if token.endswith(":") else token


def _is_entity_token(core, lang, is_last, category):
    bare = core.rstrip(".")
    if not bare:
        return False
    if any(ch.isdigit() for ch in bare) or any(ch in _SYMBOLS for ch in bare):
        return True
    if any(unicodedata.category(ch) == "No" for ch in bare):        # ¾ ½ ² ...
        return True
    if _CODE.match(bare) or _ROMAN.match(bare) or _DOTTED.search(bare):
        return True
    words = bare.lower().split("-")                                 # "mid-July", "demi-cuillère"
    if any(w in _MONTHS[lang] for w in words):
        return True
    if category == "percents" and any(w in _FRACTIONS[lang] for w in words):
        return True
    if category == "abbreviations" and (re.fullmatch(r"[A-ZÄÖÜ]{2,5}", bare) or words[0] in _BARE_ABBREVIATIONS):
        return True
    # Abbreviation: a short word with a trailing period, not just the sentence's final full stop (a final
    # one counts only for a weekday in the abbreviations category: "até sex.").
    if core.endswith(".") and bare.isalpha() and len(bare) <= 6 and (
            not is_last or (category == "abbreviations" and bare.lower() in _WEEKDAYS[lang])):
        return True
    return False


def extract_entities(text, language, category=None):
    """[(start, end, entity string)] for the structured tokens of `text` (see the module docstring)."""
    lang = language.lower()
    tokens = [(m.start(), m.end(), m.group()) for m in _TOKEN.finditer(text)]
    marks = []
    for i, (_, _, token) in enumerate(tokens):
        core = _core(token)
        marks.append(_is_entity_token(core, lang, i == len(tokens) - 1, category))
    # A unit word right after an entity token joins it ("2 TL", "9 h-17 h").
    for i in range(1, len(tokens)):
        if marks[i - 1] and not marks[i] and _core(tokens[i][2]).rstrip(".").lower() in _UNITS:
            marks[i] = True
    # A number word right before a fraction word joins it ("Two thirds", "Ein halber").
    if category == "percents":
        for i in range(len(tokens) - 1):
            nxt = _core(tokens[i + 1][2]).rstrip(".").lower().split("-")
            if (not marks[i] and _core(tokens[i][2]).lower() in _NUMBER_WORDS[lang]
                    and any(w in _FRACTIONS[lang] for w in nxt)):
                marks[i] = True
    # An abbreviation sentence with nothing marked ends on its abbreviation ("Hauptstr.", "HR dept.").
    if category == "abbreviations" and tokens and not any(marks):
        marks[-1] = True
    # A connector between two entity tokens joins them only within a date ("14 de marzo de 2026", "3rd of May"):
    # next to a month name. Elsewhere it separates two entities ("2°C and 8°C", "11:00 und 11:30").
    def is_month(k):
        return any(w in _MONTHS[lang] for w in _core(tokens[k][2]).rstrip(".").lower().split("-"))
    for i in range(1, len(tokens) - 1):
        if (not marks[i] and marks[i - 1] and marks[i + 1] and _core(tokens[i][2]).lower() in _CONNECTORS
                and (is_month(i - 1) or is_month(i + 1))):
            marks[i] = True
        # French spoon units are one unit: "2 c. à c." (teaspoon), "c. à s." (tablespoon).
        if (lang == "fr" and marks[i - 1] and _core(tokens[i - 1][2]) == "c." and _core(tokens[i][2]) == "à"
                and _core(tokens[i + 1][2]) in ("c.", "s.")):
            marks[i] = marks[i + 1] = True
    spans, i = [], 0
    while i < len(tokens):
        if not marks[i]:
            i += 1
            continue
        j = i
        # A token ending in "," or ";" closes the span ("L-2208-K7, 1,200 units": two entities).
        while j + 1 < len(tokens) and marks[j + 1] and not tokens[j][2].endswith((",", ";")):
            j += 1
        start, end = tokens[i][0], tokens[j][1]
        # Trim leading/trailing punctuation that is not part of the entity (keep "Dr.", "4.", "100.º").
        while start < end and text[start] in _EDGE_PUNCT and not (text[start] == "(" and ")" in text[start:end]):
            start += 1
        while end > start and text[end - 1] in _EDGE_PUNCT + ":" and not (text[end - 1] == ")" and "(" in text[start:end]):
            end -= 1
        if end > start and text[end - 1] == "." and j == len(tokens) - 1:
            # The sentence's full stop, unless the span ends on an abbreviation ("até sex.", "Hauptstr.").
            last = _core(tokens[j][2]).rstrip(".")
            # Not for a unit ("500 kg.") or an all-caps acronym ("3. OG."), which take no period.
            is_abbreviation = (last.isalpha() and not last.isupper() and last.lower() not in _UNITS
                               and last.lower() not in _MONTHS[lang]
                               and (category == "abbreviations" or len(last) <= 3))
            if not is_abbreviation:
                end -= 1
        if end > start:
            spans.append((start, end, text[start:end]))
        i = j + 1
    return spans


def add_entities(row, language):
    spans = extract_entities(row["text"], language, row["category"])
    return {"entities": [s for _, _, s in spans], "entity_spans": [[a, b] for a, b, _ in spans]}


def report(source, langs, examples=4, seed=0):
    """Print the share of sentences with at least one entity per category, the misses and a few examples."""
    rows = [r for r in source if r["language"].lower() in langs]
    by_category = defaultdict(list)
    for r in rows:
        by_category[r["category"]].append((r, extract_entities(r["sentence"], r["language"], r["category"])))
    rng = random.Random(seed)
    for category, items in sorted(by_category.items()):
        missed = [r for r, spans in items if not spans]
        print(f"\n## {category}: {len(items) - len(missed)}/{len(items)} with an entity")
        for r in missed:
            print(f"   MISSED {r['language']}: {r['sentence']}")
        for r, spans in rng.sample(items, min(examples, len(items))):
            print(f"   {r['language']}: {r['sentence']}  ->  {[s for _, _, s in spans]}")
    total_missed = sum(1 for items in by_category.values() for _, spans in items if not spans)
    print(f"\n{len(rows) - total_missed}/{len(rows)} sentences with at least one entity")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("repo_id", nargs="?", help="HF dataset id to push to, e.g. 'username/gradium-hard-sentences-202610'")
    parser.add_argument(
        "--langs",
        nargs="+",
        default=LANGUAGES,
        choices=LANGUAGES,
        help="Language codes to upload (default: all).",
    )
    parser.add_argument("--dry_run", action="store_true", help="Only report the entity extraction; push nothing.")
    parser.add_argument("--private", action="store_true", help="Push a private copy (default: public, as the source).")
    args = parser.parse_args()
    if not args.dry_run and not args.repo_id:
        parser.error("repo_id is required unless --dry_run")

    source = load_dataset(SOURCE, split="test")
    if args.dry_run:
        report(source, args.langs)
        return
    for lang in args.langs:
        print(f"Parsing '{CONFIG}/{lang}' ...")
        dataset = source.filter(lambda r: r["language"] == lang.upper())
        dataset = dataset.select_columns(["item_id", "category", "sentence"])
        dataset = dataset.rename_columns({"item_id": "id", "sentence": "text"})
        dataset = dataset.map(lambda r: add_entities(r, lang))
        print(f"  {len(dataset)} examples, {sum(1 for e in dataset['entities'] if e)} with an entity")

        print(f"Pushing config '{CONFIG}' split '{lang}' to {args.repo_id} ...")
        dataset.push_to_hub(args.repo_id, config_name=CONFIG, private=args.private, split=lang)
        print(f"  done ({CONFIG}/{lang}).")

    push_card(args.repo_id)
    print(f"Uploaded to https://huggingface.co/datasets/{args.repo_id}")


if __name__ == "__main__":
    main()
