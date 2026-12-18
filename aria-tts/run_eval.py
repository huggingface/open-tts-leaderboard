"""
TTS synthesis for the Open TTS Leaderboard (aria-tts backend, stage 1).

Aria (https://huggingface.co/manueldona/aria-tts, code https://github.com/manuel-ds/aria-tts)
is a 6.1M-parameter Italian TTS model built from scratch at 24 kHz (MIT license). It combines a
pure-Python rule + dictionary Italian phonemizer (no eSpeak NG), a small non-autoregressive
transformer with FiLM emotion conditioning (joy, anger, sadness, fear), an 80 KB word-based
sentence emotion classifier, and a differentiable source-filter synthesizer (DDSP, no neural
vocoder).

Weights (`aria.safetensors` and `aria.json`) are downloaded from `manueldona/aria-tts` at the
pinned revision. Synthesis uses `aria.speak.read_aloud` (the same path as `python -m aria.speak`),
which handles text normalization, sentence splitting, long-clause breaths, emotion conditioning
(`--emotion auto`, the default: each sentence's emotion read from its words by the 80 KB
classifier; or a fixed one such as `--emotion neutral`), and peak limiting.

Device: CPU only. `--threads` caps torch intra-op threads (default 1: a fixed count keeps RTFx
independent of the host's core count, matching the tiny-voca/sanotts convention).
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from tqdm import tqdm

from run_eval_utils import (
    add_common_args, load_done_entries, load_tts_dataset, manifest_entry, open_manifest, output_paths,
    pending_batches, print_model_size, print_next_steps, warm_up, wav_rel_path, write_entry,
)

# Pinned model repo revision (manueldona/aria-tts main on 2026-12-04).
MODEL_REVISION = "dce91b6230c84e682c1b7ccf77dca0d3487a3fab"


def main(args):
    if not args.device.startswith("cpu"):
        raise SystemExit("aria-tts runs on CPU only; pass --device=cpu.")

    import torch
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)

    from huggingface_hub import hf_hub_download
    if args.checkpoint_path:
        ckpt_path = Path(args.checkpoint_path)
    else:
        ckpt_dir = Path("/tmp/aria-tts-ckpt") / args.model_id.replace("/", "-")
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        for fname in ("aria.safetensors", "aria.json"):
            hf_hub_download(args.model_id, fname, revision=args.revision, local_dir=str(ckpt_dir))
        ckpt_path = ckpt_dir / "aria.safetensors"
    print(f"Checkpoint: {ckpt_path} (revision {args.revision})")

    from aria.speak import read_aloud
    from aria.train import load

    model = load(ckpt_path)
    sample_rate = int(model.c.sr)
    print(f"Loaded Aria ({args.model_id}) | PyTorch + DDSP, {sample_rate} Hz, emotion={args.emotion}, "
          f"threads={args.threads}.")
    print_model_size(model)

    failures = []

    def synth_one(text):
        """Return (audio float32, elapsed_s). Unpronounceable text is scored as 0.1 s silence."""
        start = time.perf_counter()
        try:
            with torch.inference_mode():
                y, _, _, _ = read_aloud(model, text, emotion=args.emotion, intensity=args.intensity, seed=args.seed)
            audio = np.asarray(y, dtype=np.float32).reshape(-1)
        except (ValueError, KeyError, RuntimeError, IndexError) as exc:
            failures.append(str(exc))
            print(f"WARNING: refused ({exc}); writing silence for: {text[:80]!r}")
            audio = np.zeros(sample_rate // 10, dtype=np.float32)
        if audio.size == 0 or not np.isfinite(audio).all():
            audio = np.zeros(sample_rate // 10, dtype=np.float32)
        return audio, time.perf_counter() - start

    paths = output_paths(args)
    model_dir, dataset_dir_name, manifest_path = paths.model_dir, paths.dataset_dir_name, paths.manifest_path

    dataset = load_tts_dataset(args)

    # TTFA probe: latency only, writing nothing but a JSON sidecar.
    if args.ttfa_probe != 0:
        from ttfa_probe import run_probe, sample_indices
        run_probe(
            lambda job: (synth_one(job["text"])[0], sample_rate, None),
            [{"text": dataset[i][args.text_column]} for i in sample_indices(args.ttfa_probe, len(dataset))],
            model_id=args.model_id, dataset_path=args.dataset_path,
            dataset_config=args.dataset, split=args.split,
            out_dir=model_dir, mode_suffix="", n=args.ttfa_probe,
            extra={"device": args.device, "emotion": args.emotion, "threads": args.threads, "revision": args.revision},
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
        sf.write(os.path.join(model_dir, rel_path), audio, sample_rate)
        write_entry(manifest_file, manifest_entry(rel_path, len(audio) / sample_rate, elapsed, text))
        manifest_file.flush()

    manifest_file.close()
    print(f"Refused texts (scored as silence): {len(failures)} of {len(starts)}")
    print("Results saved at path:", os.path.abspath(manifest_path))
    print_next_steps(voice_clone=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="manueldona/aria-tts",
                        help="Aria Italian TTS model repo (MIT).")
    parser.add_argument("--revision", type=str, default=MODEL_REVISION,
                        help="Model repo revision.")
    parser.add_argument("--checkpoint_path", type=str, default=None,
                        help="Local aria.safetensors. Default: download from --model_id.")
    parser.add_argument("--emotion", type=str, default="auto",
                        help="Emotion mode: auto (default, read from the words of each sentence) or neutral/joy/anger/sadness/fear.")
    parser.add_argument("--intensity", type=float, default=1.0,
                        help="Emotion strength (default 1.0).")
    parser.add_argument("--threads", type=int, default=1,
                        help="torch intra-op threads (default 1 for RTFx independent of host cores).")
    add_common_args(parser)
    parser.set_defaults(seed=0, device="cpu")

    args = parser.parse_args()

    print("*" * 100)
    print(f"Generating TTS with {args.model_id} emotion={args.emotion} on "
          f"{args.dataset_path} / {args.dataset} / {args.split}")
    print("*" * 100)

    main(args)
