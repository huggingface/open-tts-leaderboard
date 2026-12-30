"""
TTS synthesis for the Open TTS Leaderboard (Kaji TTS backend, stage 1).

Kaji TTS (https://huggingface.co/pujan888/kaji-tts) is a 1.19 M-parameter Nepali + English text-to-speech
model with one fixed male voice at 24 kHz. CPU-only; inference is one ONNX graph (``kaji.onnx``) plus the
pure-Python text front end shipped in the repo (``kaji_front/``, NumPy only), loaded through ``kaji.py``.
No espeak-ng, no git, no torch.

The model repo is gated (custom non-commercial license, access is granted automatically): the job's HF_TOKEN
must belong to an account that has accepted the terms at https://huggingface.co/pujan888/kaji-tts.

Text handling: the text gets a closing full stop if it has none, is split into sentences, and each sentence
is one ONNX call; a sentence the model cannot read in one call is cut at commas, then between words. The
sentences are joined with 0.25 s of silence and peak-limited to 0.99. A text with nothing to pronounce is
scored as a tenth of a second of silence.

Device: CPU only. ``--threads`` caps onnxruntime intra-op threads (default 1, so RTFx does not depend on
the host's core count). The excitation noise is drawn from ``--seed``, so a run is reproducible.
"""
import argparse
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
GAP = np.zeros(SAMPLE_RATE // 4, dtype=np.float32)   # 0.25 s between sentences

# Pinned model repo revision (main on 2026-12-08).
MODEL_REVISIONS = {
    "pujan888/kaji-tts": "b860b6e8a244f4f37d6135f3cd9c1519e9a3eee2",   # 1,185,229 params
}
# Only the inference files: not the samples or the banner.
ALLOW_PATTERNS = ["kaji.onnx", "kaji.py", "kaji_front/**"]

# Sentence and clause splitting (abbreviation- and initial-aware).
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
        marked = last.rstrip(_CLOSING)[-1:] in tuple(".!?…,;:।॥")
    else:
        marked = any(char in ".!?…।॥" for char in last) or last in (",", ";", ":")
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
        raise SystemExit("Kaji TTS runs on CPU only; pass --device=cpu.")
    if args.revision is None:
        if args.model_id not in MODEL_REVISIONS:
            raise SystemExit(f"--model_id must be one of {list(MODEL_REVISIONS)} (or pass --revision)")
        args.revision = MODEL_REVISIONS[args.model_id]

    from huggingface_hub import snapshot_download
    if args.checkpoint_path:
        repo_dir = args.checkpoint_path
    else:
        repo_dir = snapshot_download(
            args.model_id, revision=args.revision, allow_patterns=ALLOW_PATTERNS,
            local_dir=os.path.join(args.local_dir, args.model_id.replace("/", "-")),
        )
    print(f"Checkpoint: {repo_dir} (revision {args.revision})")
    sys.path.insert(0, repo_dir)
    from kaji import Kaji  # noqa: E402  (the repo's loader)

    tts = Kaji(os.path.join(repo_dir, "kaji.onnx"), threads=args.threads)
    tts.sentence("Warm up.")
    print(f"Loaded Kaji TTS | {SAMPLE_RATE} Hz, threads={args.threads}.")

    failures = []

    def synth_one(text):
        """Return (audio float32, elapsed_s)."""
        start = time.perf_counter()
        waves = []

        def read(piece):
            try:
                wave = tts.sentence(piece, seed=args.seed)
            except Exception:
                wave = None
            if wave is not None and wave.size and np.isfinite(wave).all():
                waves.append(np.asarray(wave, dtype=np.float32))
                return
            pieces = shorter(piece)
            if not pieces:
                raise ValueError(f"cannot read: {piece[:40]!r}")
            for part in pieces:
                read(part)

        try:
            for k, sentence in enumerate(sentences(finished(text or ""))):
                if k:
                    waves.append(GAP)
                read(sentence)
        except ValueError as exc:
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

    paths = output_paths(args)
    model_dir, dataset_dir_name, manifest_path = paths.model_dir, paths.dataset_dir_name, paths.manifest_path

    dataset = load_tts_dataset(args)

    if args.ttfa_probe != 0:
        from ttfa_probe import run_probe, sample_indices
        run_probe(
            lambda job: (synth_one(job["text"])[0], SAMPLE_RATE, None),
            [{"text": dataset[i][args.text_column]} for i in sample_indices(args.ttfa_probe, len(dataset))],
            model_id=args.model_id, dataset_path=args.dataset_path,
            dataset_config=args.dataset, split=args.split,
            out_dir=model_dir, mode_suffix="", n=args.ttfa_probe,
            extra={"device": args.device, "seed": args.seed, "threads": args.threads, "revision": args.revision},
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
    parser.add_argument("--model_id", type=str, default="pujan888/kaji-tts")
    parser.add_argument("--revision", type=str, default=None,
                        help="Model repo revision (default: the pin in MODEL_REVISIONS).")
    parser.add_argument("--checkpoint_path", type=str, default=None,
                        help="Local copy of the repo. Default: download --model_id under --local_dir.")
    parser.add_argument("--local_dir", type=str, default="/tmp/kaji_tts",
                        help="Where to materialise the model repo as real files.")
    parser.add_argument("--threads", type=int, default=1,
                        help="onnxruntime intra-op threads (default 1 for RTFx independent of host cores).")
    add_common_args(parser)
    parser.set_defaults(seed=0, device="cpu")
    args = parser.parse_args()

    print("*" * 100)
    print(f"Generating TTS with {args.model_id} on {args.dataset_path} / {args.dataset} / {args.split}")
    print("*" * 100)

    main(args)
