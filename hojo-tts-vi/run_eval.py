"""
TTS synthesis for the Open TTS Leaderboard (Hojo-TTS-Light V2 Vietnamese backend, stage 1).

A Vietnamese fine-tune of HojoAI/Hojo-TTS-Light-V2: a 7-layer Qwen3 backbone that predicts 12.5 Hz
audio-VAE latents with a small, step-distilled flow-matching head (24 kHz output, zero-shot voice cloning from audio
only: `prompt_text` is not used). It is not on PyPI and not loadable with `transformers`: the HF repo
ships the runtime package `hojo_vi/`, so this script downloads the repo at a pinned revision, puts it on
`sys.path` and loads `HojoVi` in-process.

With `--voice_clone` each sample is cloned from the first 8 s of `prompt_audio`; by default
(`--no-voice_clone`) the repo's bundled synthetic voice is used (no SIM). Rows are synthesized in batches.
The raw dataset text goes to the model, whose bundled front-end spells out Vietnamese numbers, dates and
units; the leaderboard normalizer is applied at scoring time only.
"""

import argparse
import io
import os
import sys
import time

import soundfile as sf
import torch
from huggingface_hub import snapshot_download
from tqdm import tqdm

from run_eval_utils import (
    add_common_args, load_done_entries, load_tts_dataset, manifest_entry, open_manifest, output_paths,
    pending_batches, print_model_size, print_next_steps, set_seed, warm_up, wav_rel_path, write_entry,
)


def load_model(args):
    """Download the pinned repo revision and build HojoVi from the package it ships."""
    local_dir = args.model_id
    if not os.path.isdir(local_dir):
        local_dir = snapshot_download(args.model_id, revision=args.revision)
    print(f"Model snapshot: {local_dir} (requested revision: {args.revision or 'default branch'})")
    sys.path.insert(0, os.path.abspath(local_dir))
    from hojo_vi import HojoVi

    return HojoVi(local_dir, args.device)


def main(args):
    if args.ttfa_probe != 0:
        raise SystemExit("--ttfa_probe is not implemented for this backend.")
    set_seed(args.seed)

    tts = load_model(args)
    print_model_size(tts.model)

    # Layout: results/<model_safe>/{MODEL_<safe>_DATASET_<dsid>.jsonl, <dsid>/output_<id>.wav}.
    # Manifest paths are relative to model_dir so later stages resolve them wherever it is copied.
    paths = output_paths(args, "_voice_clone" if args.voice_clone else "")
    model_dir, dataset_dir_name, manifest_path = paths.model_dir, paths.dataset_dir_name, paths.manifest_path
    if args.voice_clone:
        os.makedirs(os.path.join(paths.output_dir, "prompts"), exist_ok=True)

    dataset = load_tts_dataset(args, ("prompt_audio",) if args.voice_clone else (), decode_audio=False)

    def synth(batch, seed):
        """Synthesize a batch. Return (wavs, prompt paths relative to model_dir, elapsed seconds)."""
        prompts = [None] * len(batch["id"])
        if args.voice_clone:  # write the prompts before timing; stage 3 reads them back to score SIM
            prompts = [os.path.join(dataset_dir_name, "prompts", f"prompt_{i}.wav") for i in batch["id"]]
            for prompt, audio in zip(prompts, batch["prompt_audio"]):
                wav, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32")
                sf.write(os.path.join(model_dir, prompt), wav, sr)
        refs = [os.path.join(model_dir, p) for p in prompts] if args.voice_clone else None
        torch.cuda.synchronize()
        start = time.perf_counter()
        wavs = tts.generate(batch[args.text_column], refs, steps=args.steps, cfg=args.cfg, seed=seed)
        torch.cuda.synchronize()
        return wavs, prompts, time.perf_counter() - start

    done_entries = load_done_entries(manifest_path, args.resume)
    manifest_file = open_manifest(manifest_path, done_entries)
    starts = pending_batches(dataset, args.batch_size, done_entries, dataset_dir_name)
    warm_up(lambda batch: synth(batch, args.seed), dataset, starts, args.batch_size, args.warmup_steps)

    for start in tqdm(starts, desc="Generating"):
        batch = dataset[start : start + args.batch_size]
        # Seed per batch (base seed + first row index): independent of warm-up and --resume.
        wavs, prompts, elapsed = synth(batch, args.seed + start)
        for sample_id, text, wav, prompt in zip(batch["id"], batch[args.text_column], wavs, prompts):
            rel_path = wav_rel_path(dataset_dir_name, sample_id)
            if rel_path in done_entries:
                continue
            sf.write(os.path.join(model_dir, rel_path), wav, tts.sample_rate)
            # per-sample generation time (RTFx is aggregated over the whole set at scoring time)
            write_entry(manifest_file, manifest_entry(rel_path, len(wav) / tts.sample_rate, elapsed / len(wavs), text, prompt))
        manifest_file.flush()

    manifest_file.close()
    print("Results saved at path:", os.path.abspath(manifest_path))
    print_next_steps(voice_clone=args.voice_clone)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--model_id", type=str, required=True, help="HF repo id of the model (or a local copy).")
    parser.add_argument("--revision", type=str, default=None,
                        help="Model repo revision (full commit sha) to pin; default: the pin in model_revisions.json.")
    parser.add_argument("--steps", type=int, default=4, help="Steps per frame of the distilled flow-matching head (1, 2 or 4).")
    parser.add_argument("--cfg", type=float, default=2.0, help="Classifier-free guidance strength.")
    add_common_args(parser, batch_size=32, voice_clone=False)

    args = parser.parse_args()

    print("*" * 100)
    print(f"Generating TTS with {args.model_id} on {args.dataset_path} / {args.dataset} / {args.split}")
    print("*" * 100)

    main(args)
