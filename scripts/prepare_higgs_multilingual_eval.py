"""
Script to prepare Higgs-Multilingual-Eval, a 110-language voice-cloning benchmark, for the HF hub.

Hub: https://huggingface.co/datasets/bosonai/Higgs-Multilingual-Eval

The source is read straight from the Hub (nothing to download first). It has one config per language, each
with a single `test` split of 100 rows: a reference clip to clone the voice from (`prompt_audio`), its
transcript (`prompt_text`) and a different text to synthesize in that voice (`text_to_synthesize`).

Everything goes under the `tts` config; each language is a split (named by its language code). Three splits
are named by the code the leaderboard's other datasets use instead of the source's (see RENAMED_LANGUAGES).

Like the MiniMax copy, this one is pushed **public** by default: the benchmark is CC BY-SA 4.0, which allows
redistribution with attribution under the same license. The script writes a dataset card that does both
(see CARD_TEXT).

Usage:
```
python scripts/prepare_higgs_multilingual_eval.py [hf_dataset_id] [--langs af yue ...] [--dry-run] [--private]
```
"""

import argparse

from datasets import Dataset, load_dataset
from huggingface_hub import DatasetCard


CONFIG = "tts"
DEFAULT_REPO_ID = "hf-audio/higgs_multilingual_eval"
SOURCE_REPO_ID = "bosonai/Higgs-Multilingual-Eval"
SOURCE_SPLIT = "test"
LICENSE = "cc-by-sa-4.0"
SAMPLES_PER_LANGUAGE = 100
# Language codes (split names), 110 in all.
LANGUAGES = (
    "af", "am", "ar", "as", "ast", "az", "ba", "be", "bg", "bn", "bs", "ca", "ceb", "ckb", "cs", "cy", "da", "de",
    "el", "en", "eo", "es", "et", "eu", "fa", "ff", "fi", "fil", "fr", "ga", "gl", "gu", "ha", "he", "hi", "hr",
    "ht", "hu", "hy", "id", "ig", "is", "it", "ja", "jv", "ka", "kab", "kam", "kea", "kk", "km", "kn", "ko", "ky",
    "la", "lb", "lg", "ln", "lt", "luo", "lv", "mhr", "mi", "mk", "ml", "mn", "mr", "ms", "mt", "my", "nb", "ne",
    "nl", "nso", "ny", "oc", "om", "pa", "pl", "ps", "pt", "ro", "ru", "rw", "sd", "sk", "sl", "sn", "so", "sq",
    "sr", "sv", "sw", "ta", "te", "tg", "th", "tr", "ug", "uk", "umb", "ur", "uz", "vi", "wo", "xh", "yo", "yue",
    "zh", "zu",
)
# Split name -> the source's config name, where they differ. `fil` and `nb` are the codes ZTTS2-Eval Mini uses
# for Tagalog and Norwegian Bokmål, so the languages line up across datasets; `jv` is the ISO 639-1 code for
# Javanese (`jw` is a deprecated alias). Row ids keep the source's code (e.g. `jw_0000`).
RENAMED_LANGUAGES = {"fil": "tl", "jv": "jw", "nb": "no"}
# Source column -> column here. The source's other columns (see CARD_TEXT) are dropped.
COLUMNS = {"id": "id", "prompt_text": "prompt_text", "prompt_audio": "prompt_audio", "text_to_synthesize": "text"}
# Top of the dataset card: the attribution, license and change notice CC BY-SA 4.0 requires.
CARD_TEXT = f"""\
# Higgs-Multilingual-Eval (Open TTS Leaderboard copy)

This is a reformatted copy of [{SOURCE_REPO_ID}](https://huggingface.co/datasets/{SOURCE_REPO_ID}), created by
Boson AI and licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). This copy is
distributed under the same license.

**Changes:** reorganized into a single `tts` config with one split per language (named by language code), by
[`scripts/prepare_higgs_multilingual_eval.py`](https://github.com/huggingface/open-tts-leaderboard/blob/main/scripts/prepare_higgs_multilingual_eval.py).
The text and audio themselves are unchanged.
- The `text_to_synthesize` column is renamed `text`.
- The `language`, `source`, `source_id`, `speaker_id`, `gender` and `duration_s` columns are dropped. Look a row
  up by its `id` in the source dataset for them.
- Three splits are named by a different language code than the source's config: `fil` (source `tl`, Tagalog),
  `jv` (source `jw`, Javanese) and `nb` (source `no`, Norwegian Bokmål). Their row ids keep the source's code.

Used by the [Open TTS Leaderboard](https://github.com/huggingface/open-tts-leaderboard): 100 samples in each of
110 languages. Each is a reference clip (16 kHz mono, 4 to 30 seconds), its transcript, and a different text to
synthesize in the clip's voice.

## Data sources

Per the original card, the reference audio and transcripts are drawn from the following public corpora and
redistributed under their respective licenses:

| Source | Languages | License |
| --- | ---: | --- |
| [Common Voice 22](https://huggingface.co/datasets/fsicoli/common_voice_22_0) | 75 | CC0-1.0 |
| [FLEURS](https://huggingface.co/datasets/google/fleurs) | 15 | CC-BY-4.0 |
| OpenSLR [SLR35](https://openslr.org/35/), [SLR54](https://openslr.org/54/), [SLR66](https://openslr.org/66/), [SLR78](https://openslr.org/78/), [SLR80](https://openslr.org/80/) | 5 | CC-BY-SA-4.0 |
| [WAXAL](https://huggingface.co/datasets/google/WaxalNLP) | 4 | CC-BY-SA-4.0 |
| [NCHLT Speech](https://repo.sadilar.org/) | 3 | CC-BY-3.0 |
| [ParlaSpeech-HR](https://huggingface.co/datasets/classla/ParlaSpeech-HR) | 1 | CC-BY-SA-4.0 |
| [Samrómur](https://openslr.org/112/) | 1 | CC-BY-4.0 |
| [IISc-MILE Kannada, SLR126](https://openslr.org/126/) | 1 | CC-BY-2.0 |
| [Vox Classica](https://huggingface.co/datasets/Ken-Z/Latin-Audio) | 1 | CC-BY-4.0 |
| [NPSC](https://huggingface.co/datasets/NbAiLab/NPSC) | 1 | CC0-1.0 |
| [African Next Voices — Somali](https://huggingface.co/datasets/Anv-ke/Somali) | 1 | CC-BY-4.0 |
| [Kallaama, SLR151](https://openslr.org/151/) | 1 | CC-BY-4.0 |
| [CMU Haitian Creole speech](https://huggingface.co/datasets/jsbeaudry/cmu_haitian_creole_speech) | 1 | MIT |

## Citation

```bibtex
@misc{{higgs_multilingual_2026,
  title     = {{{{Higgs-Multilingual}}: An Open Benchmark for Zero-Shot Voice Cloning in 110 Languages}},
  author    = {{Mackey, Jonah and Bai, Ke and Manku, Ruskin Raj and Zhao, Xiling and Zhou, Huapeng and
               Yu, Hao and Adelani, David Ifeoluwa and Aubry, Murdock and Meng, Silin and Li, Mu and
               Smola, Alex}},
  year      = {{2026}},
  publisher = {{Boson AI}},
  url       = {{https://github.com/boson-ai/Higgs-Multilingual-Eval}},
  note      = {{Dataset: https://huggingface.co/datasets/{SOURCE_REPO_ID}}},
}}
```
"""


def build_dataset(lang: str) -> Dataset:
    """The source's rows for `lang`, with the leaderboard's columns. The audio is not decoded or re-encoded:
    the source's embedded wav bytes are carried over as they are."""
    source = load_dataset(SOURCE_REPO_ID, RENAMED_LANGUAGES.get(lang, lang), split=SOURCE_SPLIT)
    dataset = source.select_columns(list(COLUMNS)).rename_columns(
        {old: new for old, new in COLUMNS.items() if old != new})
    if len(dataset) != SAMPLES_PER_LANGUAGE:
        raise SystemExit(f"{CONFIG}/{lang}: {len(dataset)} examples, expected {SAMPLES_PER_LANGUAGE}")
    return dataset


def push_card(repo_id: str):
    """Set the license and put CARD_TEXT at the top of the card. Runs after every split is pushed, since each
    push_to_hub rewrites the card's metadata; the `configs` / `dataset_info` it wrote are kept."""
    card = DatasetCard.load(repo_id, repo_type="dataset")
    card.data.license = LICENSE
    card.data.task_categories = ["text-to-speech"]
    card.data.source_datasets = [SOURCE_REPO_ID]
    card.text = CARD_TEXT
    card.push_to_hub(repo_id, repo_type="dataset", commit_message="Add dataset card (CC BY-SA 4.0 attribution)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "repo_id",
        nargs="?",
        default=DEFAULT_REPO_ID,
        help=f"HF dataset id to push to (default: {DEFAULT_REPO_ID}).",
    )
    parser.add_argument("--private", action="store_true", help="Push a private copy (default: public).")
    parser.add_argument(
        "--langs",
        nargs="+",
        default=list(LANGUAGES),
        choices=list(LANGUAGES),
        metavar="LANG",
        help="Language codes to upload (default: all).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Build and validate only; do not upload.")
    args = parser.parse_args()

    for lang in args.langs:
        dataset = build_dataset(lang)
        print(f"  {CONFIG}/{lang}: {len(dataset)} examples")
        if not args.dry_run:
            # `private` only applies when the repo is created; an existing repo keeps its visibility.
            dataset.push_to_hub(args.repo_id, config_name=CONFIG, private=args.private, split=lang)

    print(f"{CONFIG}: {len(args.langs)} splits")
    if args.dry_run:
        print("Dry run — nothing uploaded.")
        return
    print("Writing the dataset card ...")
    push_card(args.repo_id)
    print(f"Uploaded to https://huggingface.co/datasets/{args.repo_id}")


if __name__ == "__main__":
    main()
