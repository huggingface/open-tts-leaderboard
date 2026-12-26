"""
TTS synthesis for the Open TTS Leaderboard (Caramel-2 TR backend, stage 1).

Caramel-2 TR (ekremcet/caramel-2-tr) is a 1.1B parameter Turkish fine-tune of naklecha/caramel-2 written in MLX,
with four built-in Turkish voices and 48 kHz output (https://huggingface.co/ekremcet/caramel-2-tr). The model's own
`caramel.py` (downloaded from the model repo at the pinned revision) holds the engine and its built-in Turkish text
normalizer (on by default), so this script imports it and runs the same steps as `CaramelEngine.generate`:
best-of-N takes in one batch, the cleanest one chosen by the model's own candidate scoring, then its mastering.
Only the WAV file write is left out of the timed region.

Defaults match the model card: voice `caramel-2-tr-female-2`, tone `normal`, 16 flow steps, seed 697, 4 takes,
and the built-in Turkish normalizer enabled (`normalize=True`). RTFx includes normalization and the cost of all
4 takes. MLX runs on the GPU through its CUDA build (`mlx[cuda12]`).

Fixed voice only: no voice cloning.
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from huggingface_hub import snapshot_download
from tqdm import tqdm

from run_eval_utils import (
    add_common_args, load_done_entries, load_tts_dataset, manifest_entry, open_manifest, output_paths,
    pending_batches, print_next_steps, wav_rel_path, write_entry,
)

SAMPLING_RATE = 48_000
FILES = ["caramel.py", "config.json", "tokenizer.json", "model.safetensors", "vocoder.safetensors", "voices.safetensors"]


def load_engine(args):
    root = args.model_path or snapshot_download(args.model_id, allow_patterns=FILES)
    sys.path.insert(0, root)
    import mlx.core as mx

    # caramel.py limits MLX's memory to 6 GB for a unified-memory Mac; a GPU has its own memory, so no limit here.
    mx.set_memory_limit = lambda *a, **k: 0
    mx.set_cache_limit = lambda *a, **k: 0
    import caramel

    print(f"MLX device: {mx.default_device()}")
    return mx, caramel, caramel.CaramelEngine(Path(root))


def main(args):
    mx, caramel, engine = load_engine(args)
    if args.voice not in engine.voices:
        raise SystemExit(f"--voice must be one of {sorted(engine.voices)}, got {args.voice!r}")
    normalize = not args.no_normalize
    print(f"Loaded Caramel-2 TR ({args.model_path or args.model_id}), voice={args.voice}, tone={args.style}, "
          f"best_of={args.best_of}, steps={args.steps}, seed={args.seed}, normalize={normalize}")

    def synth_one(text):
        """One text -> (mastered mono audio at 48 kHz, seconds). Mirrors CaramelEngine.generate, minus the file."""
        start = time.perf_counter()
        takes = engine._patches_batch(
            text, args.voice, args.seed, args.steps, args.style, args.schedule, args.best_of, normalize=normalize
        )
        decoded = []
        for patches, stopped in takes:
            wav = engine.vocoder.decode(patches)
            decoded.append((np.array(patches.astype(mx.float32), dtype=np.float32), wav, stopped))
        best = caramel._score_candidates(decoded, engine.voices[args.voice]["vec"], SAMPLING_RATE)
        audio = caramel._master_audio(decoded[best][1], SAMPLING_RATE)
        mx.clear_cache()
        return audio, time.perf_counter() - start

    def cache_bucket(text):
        """KV-cache size the engine compiles a step function for (mirrors `_prepare_prefix`)."""
        clean_text = caramel.normalize_turkish_text(text) if normalize else text
        style_text = caramel.STYLES[args.style]
        prompt_text = f"({style_text}){clean_text}" if style_text else clean_text
        n_text = len(engine.tokenizer.encode(prompt_text)) + 1
        prefix_len = int(engine.voices[args.voice]["bk"].shape[3]) + n_text
        cap = min(4096, 6 * (n_text - 1) + 10)
        size = 512
        while size < prefix_len + cap + 4:
            size *= 2
        return min(size, engine.max_length)

    paths = output_paths(args)
    model_dir, dataset_dir_name, manifest_path = paths.model_dir, paths.dataset_dir_name, paths.manifest_path
    dataset = load_tts_dataset(args)

    done_entries = load_done_entries(manifest_path, args.resume)
    manifest_file = open_manifest(manifest_path, done_entries)
    starts = pending_batches(dataset, 1, done_entries, dataset_dir_name)

    # Untimed warm-up. The engine compiles one step function per KV-cache size, the first time a text needs it,
    # which would otherwise land in some sample's time: run the longest pending text of each size first.
    if args.warmup_steps > 0 and starts:
        longest = {}
        for i in starts:
            text = dataset[i][args.text_column]
            bucket = cache_bucket(text)
            if bucket not in longest or len(text) > len(longest[bucket]):
                longest[bucket] = text
        for bucket, text in tqdm(sorted(longest.items()), desc="Warming up (one text per cache size)"):
            synth_one(text)

    for i in tqdm(starts, desc="Generating"):
        sample_id = dataset[i]["id"]
        text = dataset[i][args.text_column]
        rel_path = wav_rel_path(dataset_dir_name, sample_id)
        audio, elapsed = synth_one(text)
        sf.write(os.path.join(model_dir, rel_path), audio, SAMPLING_RATE, subtype="PCM_24")
        write_entry(manifest_file, manifest_entry(rel_path, len(audio) / SAMPLING_RATE, elapsed, text))
        manifest_file.flush()

    manifest_file.close()
    print("Results saved at path:", os.path.abspath(manifest_path))
    print_next_steps(voice_clone=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="ekremcet/caramel-2-tr", help="Hugging Face model repo id.")
    parser.add_argument("--model_path", type=str, default=None,
                        help="Local folder with caramel.py and the weights. Default: download --model_id.")
    parser.add_argument("--voice", type=str, default="caramel-2-tr-female-2",
                        help="caramel-2-tr-female-2, caramel-2-tr-male, caramel-2-tr-narrator, or caramel-2-tr-assistant-m.")
    parser.add_argument("--style", type=str, default="normal",
                        help="Tone: normal, thinking, happy, excited, serious or shout.")
    parser.add_argument("--best_of", type=int, default=4, help="Takes per text; the model keeps the cleanest.")
    parser.add_argument("--steps", type=int, default=16, help="Flow-matching steps (the model's default).")
    parser.add_argument("--schedule", type=str, default="cosine125_180", help="Guidance schedule.")
    parser.add_argument("--no_normalize", action="store_true",
                        help="Disable caramel.py's built-in Turkish text normalizer (enabled by default).")
    add_common_args(parser)
    parser.set_defaults(seed=697)   # the model's default seed

    args = parser.parse_args()

    print("*" * 100)
    print(f"Generating TTS with {args.model_id} on {args.dataset_path} / {args.dataset} / {args.split}")
    print("*" * 100)

    main(args)
