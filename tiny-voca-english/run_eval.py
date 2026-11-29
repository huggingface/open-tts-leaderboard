"""
TTS synthesis for the Open TTS Leaderboard (tiny-voca-english backend, stage 1).

tiny-voca-english (https://huggingface.co/oddadmix/tiny-voca-english) is a 4,539,595-parameter English TTS
trained from scratch at 24 kHz with eight synthetic voices in four speaking styles (assistant, news, story,
promo; one female and one male voice each). It keeps the tiny-voca architecture
(https://huggingface.co/n4ze3m/tiny-voca): a compact acoustic model and a source-filter waveform generator
(no neural vocoder), trained from scratch on new voices. CPU-only. Licence apache-2.0.

Inference is the ONNX graph shipped in the repo (``onnx/model.onnx``, metadata in ``onnx/model.json``). The
front end is dizione (https://github.com/n4ze3m/dizione, apache-2.0), the tiny-voca phonemizer: the repo
vendors the exact copy the model card documents under ``code/dizione/`` (the training version plus reading
fixes for dates, ranges, acronyms, etc.; same phoneme set) and its data under ``phonemizer/``. dizione is
pure Python + NumPy (CMUdict-derived lexicon, a small NumPy G2P for unknown words, a homograph model), so
the job needs no espeak-ng, no git and no torch.

Text handling is what ``tiny_voca.infer.speak_text`` does: sentence split (abbreviation- and initial-aware),
an added full stop if the text has no closing mark, each sentence synthesised as one ONNX call, a sentence
over the model's budget (``max_tokens`` - 12 phonemes or ``max_frames`` frames) cut at commas then between
words, and the audio joined and peak-limited to 0.99. A text with nothing to pronounce, or one with a single
word too long to say, is scored as a tenth of a second of silence.

Voices: ``a000`` (assistant, female) is the default row (no manifest suffix). The other seven voices are
optional variant rows with manifest suffix ``_<voice>`` (publish with ``--variant <voice>``).

Device: CPU only. ``--threads`` caps onnxruntime intra-op threads (default 1: a fixed count keeps RTFx
independent of the host's core count, matching the tiny-voca / tiny-voca-arabic convention). The ONNX
graph draws its excitation noise with RandomNormalLike, so ``onnxruntime.set_seed(--seed)`` is set once to
make a run reproducible.
"""

import argparse
import json
import os
import re
import sys
import time

import numpy as np
import soundfile as sf
from tqdm import tqdm

from run_eval_utils import (
    add_common_args, load_done_entries, load_tts_dataset, manifest_entry, open_manifest, output_paths,
    pending_batches, print_next_steps, warm_up, wav_rel_path, write_entry,
)

SAMPLE_RATE = 24000
PEAK = 0.99
TOKEN_MARGIN = 12       # room for start/end/boundary tokens, as tiny_voca.infer.speak_text does

# Pinned model repo revisions (main of each repo on 2026-11-27). Same architecture, ONNX interface, voices and
# dizione front end; only the model size differs.
MODEL_REVISIONS = {
    "oddadmix/tiny-voca-english": "0acc20b46939aaffa045a38c472ad5fe2456c540",    # 4,539,595 params
    "oddadmix/micro-voca-english": "813d519fee4822d0538e4ba2bf948261860eebd3",   # 2,289,163 params
}
# Only the inference files: not the PyTorch checkpoint, not the samples.
ALLOW_PATTERNS = ["onnx/model.onnx", "onnx/model.json", "phonemizer/*", "code/dizione/**"]

VOICES = ["a000", "am6", "nf2", "nm2", "sf1", "sm3", "pf4", "pm2"]   # order of "voices" in onnx/model.json
DEFAULT_VOICE = "a000"

# Sentence and clause splitting: the same rules as tiny_voca.infer (sentences / finished / shorter).
_SPACE = re.compile("[\\s" + chr(0xFEFF) + "]+")
_SENTENCE_END = re.compile(r"""(?:(?<=[.!?…])|(?<=[.!?…]["')\]]))\s+(?=["'(\[]?[A-Z0-9])""")
_NOT_AN_END = re.compile(r"(?:\b(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|etc|no|inc|ltd|co|e\.g|i\.e|a\.m|p\.m)|\b[A-Z])\.$",
                         re.IGNORECASE | re.ASCII)
_CLAUSE_END = re.compile(r"(?<=[,;:—])\s+")
_TEXT_END = re.compile("[\\s" + chr(0xFEFF) + "]+$")
_CLOSING = "\"'”’)]»"


def sentences(text):
    parts, current = [], ""
    for piece in _SENTENCE_END.split(_SPACE.sub(" ", text).strip()):
        current = f"{current} {piece}" if current else piece
        if not _NOT_AN_END.search(current):
            parts.append(current)
            current = ""
    if current:
        parts.append(current)
    return [part for part in parts if any(char.isalnum() for char in part)]


def finished(text):
    body = _TEXT_END.sub("", text)
    if not body:
        return text
    last = _SPACE.split(body)[-1]
    if any(char.isalnum() for char in last):
        marked = last.rstrip(_CLOSING)[-1:] in tuple(".!?…,;:")
    else:
        marked = any(char in ".!?…" for char in last) or last in (",", ";", ":")
    return text if marked else body + "."


def shorter(text):
    pieces = _CLAUSE_END.split(text)
    if len(pieces) > 1:
        return pieces
    words = text.split(" ")
    if len(words) < 2:
        return []
    half = (len(words) + 1) // 2
    return [" ".join(words[:half]), " ".join(words[half:])]


def main(args):
    if not args.device.startswith("cpu"):
        raise SystemExit("tiny-voca-english runs on CPU only; pass --device=cpu.")
    if args.revision is None:
        if args.model_id not in MODEL_REVISIONS:
            raise SystemExit(f"--model_id must be one of {list(MODEL_REVISIONS)} (or pass --revision)")
        args.revision = MODEL_REVISIONS[args.model_id]
    if args.voice not in VOICES:
        raise SystemExit(f"--voice must be one of {VOICES}")

    import onnxruntime as ort
    from huggingface_hub import snapshot_download
    if args.checkpoint_path:
        repo_dir = args.checkpoint_path
    else:
        repo_dir = snapshot_download(
            args.model_id, revision=args.revision, allow_patterns=ALLOW_PATTERNS,
            local_dir=os.path.join(args.local_dir, args.model_id.replace("/", "-")),
        )
    print(f"Checkpoint: {repo_dir} (revision {args.revision})")

    # dizione reads its lexicon / G2P / homograph tables from this folder: set BEFORE importing it.
    os.environ["DIZIONE_DATA"] = os.path.join(repo_dir, "phonemizer")
    sys.path.insert(0, os.path.join(repo_dir, "code"))
    import dizione  # noqa: E402  (the repo's vendored copy, code/dizione)

    meta = json.load(open(os.path.join(repo_dir, "onnx", "model.json"), encoding="utf-8"))
    if list(dizione.symbols.SYMBOLS) != meta["symbols"]:
        raise SystemExit("dizione's symbol inventory differs from the model's (onnx/model.json)")
    if meta["voices"] != VOICES or meta["sample_rate"] != SAMPLE_RATE:
        raise SystemExit("onnx/model.json voices / sample rate differ from this backend's")
    voice_index = VOICES.index(args.voice)
    limit, max_frames = meta["max_tokens"] - TOKEN_MARGIN, meta["max_frames"]

    ort.set_seed(args.seed)
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(os.path.join(repo_dir, "onnx", "model.onnx"), options,
                                   providers=["CPUExecutionProvider"])
    dizione.phonemize("Warm up.")   # builds the lexicon and G2P tables once, outside the timed loop
    print(f"Loaded tiny-voca-english voice={args.voice} | onnxruntime {ort.__version__}, {SAMPLE_RATE} Hz, "
          f"threads={args.threads}.")

    one = lambda value: np.asarray([value], dtype=np.float32)  # noqa: E731

    def _run(phones):
        """One ONNX call; None when the utterance needs more than max_frames (split the input)."""
        audio, durations = session.run(None, {
            "tokens": np.asarray([phones.ids], dtype=np.int64),
            "stress": np.asarray([phones.stress], dtype=np.int64),
            "voice": np.asarray([voice_index], dtype=np.int64),
            "speed": one(1.0), "pitch_shift": one(0.0), "pitch_range": one(1.0),
        })
        if float(np.asarray(durations).sum()) > max_frames:
            return None
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        if not np.isfinite(audio).all():
            raise RuntimeError("model produced non-finite audio")
        return audio

    failures = []

    def synth_one(text):
        """Return (audio float32, elapsed_s)."""
        start = time.perf_counter()
        waves = []

        def read(piece):
            try:
                phones = dizione.phonemize(piece)
            except ValueError:          # nothing to pronounce (signs, emoji, another script)
                return
            if len(phones.ids) <= limit:
                wave = _run(phones)
                if wave is not None:
                    waves.append(wave)
                    return
            pieces = shorter(piece)
            if not pieces:
                raise ValueError(f"one word is too long to speak: {piece[:40]!r}")
            for part in pieces:
                read(part)

        try:
            for sentence in sentences(finished(text or "")):
                read(sentence)
        except (ValueError, RuntimeError) as exc:
            failures.append(str(exc))
            print(f"WARNING: refused ({exc}); writing silence for: {text[:80]!r}")
            waves = []
        if not waves:
            audio = np.zeros(SAMPLE_RATE // 10, dtype=np.float32)
        else:
            wave = np.concatenate(waves)
            loudest = float(np.abs(wave).max())
            audio = (wave * (PEAK / loudest) if loudest > PEAK else wave).astype(np.float32)
        return audio, time.perf_counter() - start

    # MODE_SUFFIX picks the per-voice manifest name: the orchestrator's _wait_and_score looks for
    # ``..._<split><MODE_SUFFIX>.jsonl`` in the bucket (see scripts/tts_jobs_common.sh).
    mode_suffix = "" if args.voice == DEFAULT_VOICE else f"_{args.voice}"
    paths = output_paths(args, mode_suffix)
    model_dir, dataset_dir_name, manifest_path = paths.model_dir, paths.dataset_dir_name, paths.manifest_path

    dataset = load_tts_dataset(args)

    # ── TTFA probe: latency only, writing nothing but a JSON sidecar ─────────
    # No streaming API, so `first` is None and the probe records the whole-utterance time.
    if args.ttfa_probe != 0:
        from ttfa_probe import run_probe, sample_indices
        run_probe(
            lambda job: (synth_one(job["text"])[0], SAMPLE_RATE, None),
            [{"text": dataset[i][args.text_column]} for i in sample_indices(args.ttfa_probe, len(dataset))],
            model_id=args.model_id, dataset_path=args.dataset_path,
            dataset_config=args.dataset, split=args.split,
            out_dir=model_dir, mode_suffix=mode_suffix, n=args.ttfa_probe,
            extra={"device": args.device, "voice": args.voice, "seed": args.seed,
                   "threads": args.threads, "revision": args.revision},
        )
        return

    done_entries = load_done_entries(manifest_path, args.resume)
    manifest_file = open_manifest(manifest_path, done_entries)

    starts = pending_batches(dataset, 1, done_entries, dataset_dir_name)
    warm_up(lambda batch: [synth_one(t) for t in batch[args.text_column]], dataset, starts, 1, args.warmup_steps)
    failures.clear()

    for i in tqdm(starts, desc="Generating"):
        sample_id = dataset[i]["id"]
        text = dataset[i][args.text_column]
        rel_path = wav_rel_path(dataset_dir_name, sample_id)
        audio, elapsed = synth_one(text)
        sf.write(os.path.join(model_dir, rel_path), audio, SAMPLE_RATE)
        write_entry(manifest_file, manifest_entry(rel_path, len(audio) / SAMPLE_RATE, elapsed, text))
        manifest_file.flush()

    manifest_file.close()
    print(f"Refused texts (scored as silence): {len(failures)} of {len(starts)}")
    print("Results saved at path:", os.path.abspath(manifest_path))
    print_next_steps(voice_clone=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="oddadmix/tiny-voca-english",
                        help=f"One of {list(MODEL_REVISIONS)} (apache-2.0).")
    parser.add_argument("--revision", type=str, default=None,
                        help="Model repo revision (default: the pin in MODEL_REVISIONS).")
    parser.add_argument("--checkpoint_path", type=str, default=None,
                        help="Local copy of the repo. Default: download --model_id under --local_dir.")
    parser.add_argument("--local_dir", type=str, default="/tmp/tiny_voca_english",
                        help="Where to materialise the model repo as real files.")
    parser.add_argument("--voice", type=str, default=DEFAULT_VOICE,
                        help=f"One of {VOICES}. {DEFAULT_VOICE} is the default row.")
    parser.add_argument("--threads", type=int, default=1,
                        help="onnxruntime intra-op threads (default 1 for RTFx independent of host cores).")
    add_common_args(parser)
    # ``--device`` comes from ``add_common_args``; override the default to cpu since tiny-voca-english is
    # CPU-only (``main`` refuses a GPU device).
    parser.set_defaults(seed=0, device="cpu")

    args = parser.parse_args()

    print("*" * 100)
    print(f"Generating TTS with {args.model_id} voice={args.voice} on "
          f"{args.dataset_path} / {args.dataset} / {args.split}")
    print("*" * 100)

    main(args)
