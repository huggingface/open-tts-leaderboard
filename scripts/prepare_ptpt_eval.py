"""Prepare the European Portuguese (pt-PT) evaluation set in the leaderboard's prompt/text schema.

The other Portuguese splits mix Portugal and Brazil (MiniMax) or are Brazilian (ZTTS2-Eval Mini, from FLEURS-R), so
they were not built to tell a European Portuguese voice from a Brazilian one. This set is European Portuguese only: 225 sentences
in scripts/data/ptpt_eval_sentences.tsv, each with its category, spelling, source and license. Most are written for
the set and released under CC0 1.0; 31 are excerpts from public-domain novels (Eça de Queirós, Júlio Dinis), set in
current European spelling. The text is the whole dataset source, so the set is rebuilt from this repository alone.

It becomes the `tts` config, split `pt` (scored with the `pt` normalizer, as the other Portuguese splits), at
hf-audio/ptpt_eval, public like hf-audio/minimax_eval and hf-audio/neyshekar_eval. It has the `prompt_text` and
`prompt_audio` columns of the leaderboard's schema only when built with --prompts.

Prompt clips, for voice cloning, come from --prompts, a TSV with the columns `speaker`, `audio` (a path, relative to
the TSV), `prompt_text`, `source` and `license`: one row per prompt speaker, European Portuguese, 3-10 s each. The
sentences take the speakers in turn, in order (with two speakers, as MiniMax has one female and one male prompt per
language, every other sentence). Without --prompts the set is text only, which serves fixed-voice models; the
public copy should carry prompts, so that voice-cloning backends can run it too.

Examples:
    python scripts/prepare_ptpt_eval.py --dry-run --output-dir /tmp/ptpt_eval       # build and check, no upload
    python scripts/prepare_ptpt_eval.py --prompts prompts/ptpt_prompts.tsv          # -> hf-audio/ptpt_eval
"""

import argparse
import csv
import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path

from datasets import Audio, Dataset, Features, Value
from huggingface_hub import DatasetCard

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from normalizer.data_utils import ml_normalizer  # noqa: E402

DEFAULT_REPO_ID = "hf-audio/ptpt_eval"
CONFIG, SPLIT = "tts", "pt"
SENTENCES = Path(__file__).resolve().parent / "data" / "ptpt_eval_sentences.tsv"
COLUMNS = ("id", "text", "category", "spelling", "source", "license")
LICENSES = {"CC0-1.0", "public domain"}


def read_sentences(path):
    """The sentence table, checked: unique ids and texts, NFC text, a known license, and a reference the `pt`
    normalizer turns into plain words (no digit or symbol left, which would mean a written form it cannot read)."""
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if not rows or tuple(rows[0]) != COLUMNS:
        raise ValueError(f"{path}: expected the columns {COLUMNS}")
    ids, texts = set(), set()
    for row in rows:
        text = row["text"]
        if row["id"] in ids or text in texts:
            raise ValueError(f"Duplicate id or text: {row['id']}")
        ids.add(row["id"])
        texts.add(text)
        if not text.strip() or text != unicodedata.normalize("NFC", text):
            raise ValueError(f"{row['id']}: empty or not NFC")
        if row["license"] not in LICENSES:
            raise ValueError(f"{row['id']}: license {row['license']!r} not in {sorted(LICENSES)}")
        normalized = ml_normalizer(text, lang="pt")
        if any(not (c.isalpha() or c == " ") for c in normalized.replace("-", " ")):
            raise ValueError(f"{row['id']}: the pt normalizer leaves {normalized!r}")
    return rows


def read_prompts(path):
    """Prompt speakers, checked: mono, 3-10 s, with a transcript and an open license."""
    import soundfile as sf

    base = Path(path).parent
    with open(path, encoding="utf-8", newline="") as f:
        prompts = list(csv.DictReader(f, delimiter="\t"))
    for p in prompts:
        p["audio"] = str(base / p["audio"])
        info = sf.info(p["audio"])
        if info.channels != 1 or not 3 <= info.duration <= 10:
            raise ValueError(f"Prompt {p['speaker']}: expected mono audio of 3-10 s, got {info}")
        if not p["prompt_text"].strip() or not p["license"].strip():
            raise ValueError(f"Prompt {p['speaker']}: transcript and license are required")
    return prompts


def build_dataset(rows, prompts):
    feature_dict = {c: Value("string") for c in COLUMNS}
    records = [dict(row) for row in rows]
    if prompts:
        feature_dict.update({"speaker_id": Value("string"), "prompt_text": Value("string"), "prompt_audio": Audio()})
        for i, record in enumerate(records):
            p = prompts[i % len(prompts)]
            record.update({"speaker_id": p["speaker"], "prompt_text": p["prompt_text"], "prompt_audio": p["audio"]})
    features = Features(feature_dict)
    return Dataset.from_dict({k: [r[k] for r in records] for k in features}, features=features)


def dataset_card(rows, prompts):
    categories = Counter(r["category"] for r in rows)
    long_words = [len(r["text"].split()) for r in rows if r["category"] == "long"] or [0]
    spellings = Counter(r["spelling"] for r in rows)
    sources = Counter(r["source"] for r in rows if r["license"] == "public domain")
    prompt_lines = "\n".join(f"- `{p['speaker']}`: {p['source']} ({p['license']})" for p in prompts) if prompts else \
        "- None yet: this copy is text only, for fixed-voice models."
    return f"""# European Portuguese (pt-PT) TTS evaluation

{len(rows)} sentences of European Portuguese, as written and spoken in Portugal, for the
[Open TTS Leaderboard](https://github.com/huggingface/open-tts-leaderboard). The leaderboard's other Portuguese
splits mix Portugal and Brazil (MiniMax) or are Brazilian (ZTTS2-Eval Mini, from FLEURS-R), so they were not built
to tell a European Portuguese voice from a Brazilian one; this set is.

## Contents

Each row has the sentence (`text`), an `id`, and its `category`, `spelling`, `source` and `license`; with prompt
speakers, also `speaker_id`, `prompt_text` and `prompt_audio`.

| Category | Sentences | What it covers |
|---|---:|---|
| news | {categories['news']} | news and general prose (includes the pre-1990 spelling rows) |
| dialogue | {categories['dialogue']} | everyday exchanges, two turns read by one voice |
| vocabulary | {categories['vocabulary']} | European words: telemóvel, autocarro, pequeno-almoço, comboio, casa de banho, ecrã |
| syntax | {categories['syntax']} | clitics (vê-lo, dá-mo, já lho disse), mesoclisis (far-te-ei), "porque é que", "estar a" + infinitive |
| homograph | {categories['homograph']} | words whose vowel changes with meaning: sede, seca, molho, leste, colher, almoço, gosto, acordo, cor, este |
| numbers | {categories['numbers']} | dates, times (15h30), money (2,50 €), percentages, ordinals (3.º, 2.ª), units, centuries in Roman numerals |
| question | {categories['question']} | yes/no and wh- questions |
| names | {categories['names']} | Portuguese places and people |
| long | {categories['long']} | {min(long_words)} to {max(long_words)} words |
| literature | {categories['literature']} | public-domain prose and dialogue (excerpts) |

**Spelling.** {spellings['AO1990']} sentences follow current European spelling (the 1990 agreement as applied in
Portugal: *ação*, *ótimo*, *receção*, but *facto* and *contacto*, whose consonant is pronounced). {spellings['pre-1990']}
sentences (`spelling = pre-1990`) keep the spelling still common in Portuguese books and press (*acção*, *óptimo*,
*director*, *Outubro*): they check that a voice reads that spelling without stumbling. The WER cannot tell whether
the silent consonants were pronounced, since the normalizer folds both spellings. The literature is set in current
European spelling; the words are the authors', in excerpts: dialogue tags ("exclamou Jacinto", "perguntou ele") were
removed and some sentences end before the original does.

**Sources and licenses.** {sum(r['license'] == 'CC0-1.0' for r in rows)} sentences were written for this set and are
released under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). {sum(sources.values())} come from
public-domain works (authors who died more than 70 years ago), transcribed on Portuguese Wikisource (for *A Cidade e
as Serras*, the 1901 first edition; for *As Pupilas do Senhor Reitor*, Wikisource does not say which edition, and its
text is already in a modernized spelling):
{'; '.join(f'{s} ({n})' for s, n in sources.items())}. The spelling update is released under CC0 1.0.

**Contamination.** No sentence is in the training or test text of the European Portuguese models we could check
(the training and test text of `joserui/tiny-voca-pt-pt` 1.1 and of its next version), nor in the MiniMax or ZTTS2-Eval
Portuguese splits, and none shares a run of eight words with that text. Other model authors should disclose any
overlap with their own training data. Public-domain literature may be in many models' training data, possibly the
ASR judge's too.

## Prompt speakers

{prompt_lines}

## Scoring

Qwen3-ASR (`pt`), WER after the leaderboard's `pt` normalizer, which treats European and Brazilian spellings, before
and after 1990, as one word (*neurónios* / *neurônios*, *acção* / *ação*), and reads times, money and ordinals the
way they are said. The normalizer is applied at scoring time only, never to the synthesis input. Preparation script:
[`prepare_ptpt_eval.py`](https://github.com/huggingface/open-tts-leaderboard/blob/main/scripts/prepare_ptpt_eval.py).
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("repo_id", nargs="?", default=DEFAULT_REPO_ID,
                        help=f"HF dataset id to push to (default: {DEFAULT_REPO_ID}).")
    parser.add_argument("--sentences", type=Path, default=SENTENCES, help="The sentence table (default: in this repo).")
    parser.add_argument("--prompts", type=Path, help="TSV of prompt speakers (see above); text only without it.")
    parser.add_argument("--dry-run", action="store_true", help="Prepare and validate without uploading.")
    parser.add_argument("--output-dir", type=Path, help="Also save the split (parquet) and the card locally, "
                        "loadable with load_dataset(<dir>, name='tts', split='pt').")
    parser.add_argument("--private", action="store_true", help="Create a private destination (default: public).")
    args = parser.parse_args()

    rows = read_sentences(args.sentences)
    prompts = read_prompts(args.prompts) if args.prompts else []
    dataset = build_dataset(rows, prompts)
    card_text = dataset_card(rows, prompts)
    print(f"{CONFIG}/{SPLIT}: {len(dataset)} sentences, {len(prompts)} prompt speakers, columns {dataset.column_names}")

    if args.output_dir:
        split_dir = args.output_dir / CONFIG
        split_dir.mkdir(parents=True, exist_ok=True)
        dataset.to_parquet(str(split_dir / f"{SPLIT}-00000-of-00001.parquet"))
        header = f"---\nconfigs:\n- config_name: {CONFIG}\n  data_files:\n  - split: {SPLIT}\n" \
                 f"    path: {CONFIG}/{SPLIT}-00000-of-00001.parquet\n---\n"
        (args.output_dir / "README.md").write_text(header + card_text, encoding="utf-8")
        (args.output_dir / "provenance.json").write_text(json.dumps({
            "sentences": len(rows), "categories": Counter(r["category"] for r in rows),
            "spelling": Counter(r["spelling"] for r in rows), "licenses": Counter(r["license"] for r in rows),
            "prompt_speakers": [p["speaker"] for p in prompts],
        }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.dry_run:
        print("Dry run — nothing uploaded.")
        return
    dataset.push_to_hub(args.repo_id, config_name=CONFIG, split=SPLIT, private=args.private)
    card = DatasetCard.load(args.repo_id, repo_type="dataset")
    card.data.license = "cc0-1.0"
    card.data.language = ["pt"]
    card.data.task_categories = ["text-to-speech"]
    card.text = card_text
    card.push_to_hub(args.repo_id, repo_type="dataset", commit_message="Document the European Portuguese set")


if __name__ == "__main__":
    main()
