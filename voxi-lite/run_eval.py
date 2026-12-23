"""
TTS synthesis for the Open TTS Leaderboard (Voxi Lite backend, stage 1).

Voxi Lite (https://huggingface.co/IOTEverythin/voxi-lite) is an Apache-2.0 text-to-speech model for Hindi, Tamil,
Kannada and Indian English that runs on CPU. The leaderboard row uses one fixed voice, ``meera``, whose path has 60 M
parameters: a 21 M word encoder, a 19 M prosody writer and her own 20 M waveform decoder.

Inference is the repo's own runtime (``voxi.VoxiLite.synthesize``) at its default settings, given the raw text: number
and symbol reading, sentence splitting and the audio check (a bad take is rendered again) all run inside the timed call.
Model loading and warm-up do not. A text with nothing to pronounce is scored as a tenth of a second of silence.

Batching: none, one text per call (the runtime has no batch API).

TTFA: ``--ttfa_probe`` uses the runtime's streaming API (``VoxiLite.stream``), which yields audio clause by clause.

Device: CPU only. ``--threads`` sets torch and onnxruntime intra-op threads (default 4, the release's own default).
"""

import argparse
import os
import sys
import time

import numpy as np
import soundfile as sf
from tqdm import tqdm

from run_eval_utils import (
    add_common_args, load_done_entries, load_tts_dataset, manifest_entry, open_manifest, output_paths,
    pending_batches, print_next_steps, warm_up, wav_rel_path, write_entry,
)

# Pinned model repo revision (IOTEverythin/voxi-lite main on 2026-12-23, release 1.1.1).
MODEL_REVISION = "efc7d52057b897005b0ce4de39c113df8152754f"

# The one voice of the leaderboard row, and the leaderboard languages it reads.
VOICE = "meera"
LANGUAGES = ("hi", "en")


def main(args):
    if not args.device.startswith("cpu"):
        raise SystemExit("Voxi Lite runs on CPU only; pass --device=cpu.")
    if args.split not in LANGUAGES:
        raise SystemExit(f"Voice {VOICE} reads {LANGUAGES}; got --split={args.split}.")

    if args.checkpoint_path:
        repo_dir = args.checkpoint_path
    else:
        from huggingface_hub import snapshot_download
        repo_dir = snapshot_download(args.model_id, revision=args.revision, ignore_patterns=["samples/*"])
    print(f"Checkpoint: {repo_dir} (revision {args.revision})")

    sys.path.insert(0, repo_dir)
    from voxi import SR, VoxiLite  # noqa: E402

    tts = VoxiLite(repo_dir, threads=args.threads)
    print(f"Loaded Voxi Lite voice={VOICE} | CPU, {SR} Hz, threads={args.threads}.")

    unspoken = []

    def synth_one(text):
        """Return (audio float32, elapsed_s). Text with nothing pronounceable is scored as silence."""
        start = time.perf_counter()
        audio = tts.synthesize(text, args.split, VOICE)
        elapsed = time.perf_counter() - start
        if audio.size == 0:
            unspoken.append(text)
            print(f"WARNING: nothing to pronounce; writing silence for: {text[:80]!r}")
            audio = np.zeros(SR // 10, dtype=np.float32)
        return audio, elapsed

    paths = output_paths(args)
    model_dir, dataset_dir_name, manifest_path = paths.model_dir, paths.dataset_dir_name, paths.manifest_path

    dataset = load_tts_dataset(args)

    # ── TTFA probe: latency only, writing nothing but a JSON sidecar ─────────
    if args.ttfa_probe != 0:
        from ttfa_probe import run_probe, sample_indices

        def stream_one(job, early_stop=False):
            tts._cache.clear()   # stream() keeps rendered chunks; every request must be synthesized
            chunks, first = [], None
            for chunk in tts.stream(job["text"], args.split, VOICE):
                if first is None:
                    first = time.perf_counter()
                chunks.append(chunk)
                if early_stop:
                    break
            return (np.concatenate(chunks) if chunks else np.zeros(SR // 10, dtype=np.float32)), SR, first

        run_probe(
            stream_one,
            [{"text": dataset[i][args.text_column]} for i in sample_indices(args.ttfa_probe, len(dataset))],
            model_id=args.model_id, dataset_path=args.dataset_path,
            dataset_config=args.dataset, split=args.split,
            out_dir=model_dir, n=args.ttfa_probe,
            extra={"device": args.device, "voice": VOICE, "threads": args.threads, "revision": args.revision},
        )
        return

    done_entries = load_done_entries(manifest_path, args.resume)
    manifest_file = open_manifest(manifest_path, done_entries)

    starts = pending_batches(dataset, 1, done_entries, dataset_dir_name)
    warm_up(lambda batch: [synth_one(t) for t in batch[args.text_column]], dataset, starts, 1, args.warmup_steps)
    unspoken.clear()

    for i in tqdm(starts, desc="Generating"):
        text = dataset[i][args.text_column]
        rel_path = wav_rel_path(dataset_dir_name, dataset[i]["id"])
        audio, elapsed = synth_one(text)
        sf.write(os.path.join(model_dir, rel_path), audio, SR)
        write_entry(manifest_file, manifest_entry(rel_path, len(audio) / SR, elapsed, text))
        manifest_file.flush()

    manifest_file.close()
    print(f"Texts with nothing to pronounce (scored as silence): {len(unspoken)} of {len(starts)}")
    print("Results saved at path:", os.path.abspath(manifest_path))
    print_next_steps(voice_clone=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="IOTEverythin/voxi-lite", help="Voxi Lite model repo.")
    parser.add_argument("--revision", type=str, default=MODEL_REVISION,
                        help="Model repo revision (default: release 1.1.1).")
    parser.add_argument("--checkpoint_path", type=str, default=None,
                        help="Local copy of the repo. Default: download --model_id.")
    parser.add_argument("--threads", type=int, default=4,
                        help="CPU threads (default 4, the release's own default).")
    add_common_args(parser)
    parser.set_defaults(device="cpu", split="hi")

    args = parser.parse_args()

    print("*" * 100)
    print(f"Generating TTS with {args.model_id} voice={VOICE} on "
          f"{args.dataset_path} / {args.dataset} / {args.split}")
    print("*" * 100)

    main(args)
