"""Topmix-Echo backend (preset voice & voice cloning): https://huggingface.co/TopmixAI/Topmix-Echo

Adapted from the leaderboard Reverb backend. In --voice_clone mode, reference encoding is timed.
Without --voice_clone, each split uses its language preset voice loaded once before timing.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import snapshot_download
from tqdm import tqdm

from run_eval_utils import (
    add_common_args, load_done_entries, load_tts_dataset, manifest_entry, open_manifest, output_paths,
    pending_batches, print_model_size, print_next_steps, set_seed, wav_rel_path, warm_up, write_entry,
)

torch.set_float32_matmul_precision("high")
torch.backends.cuda.enable_cudnn_sdp(False)

MODEL = "TopmixAI/Topmix-Echo"
REVISION = "c63eacab7a924d8bac0167966cbfeceaf00a14be"

VOICES = {
    "zh": "zh_female_standard",
    "en": "en_female_narrator",
}


def synchronize(device):
    if device.startswith("cuda"):
        torch.cuda.synchronize(device=device)


def main(args):
    set_seed(args.seed)
    if args.model_id != MODEL:
        raise ValueError("Topmix-Echo requires its pinned model")
    snapshot = snapshot_download(MODEL, revision=REVISION)
    sys.path.insert(0, snapshot)
    import infer
    # The Hub snapshot contains symlinks. Resolving infer.py leads to blobs/.
    infer.ROOT = Path(snapshot)
    tts = infer.load(device=args.device)
    sampling_rate = tts.sample_rate
    print_model_size(tts.network)
    mode_suffix = "_voice_clone" if args.voice_clone else ""
    paths = output_paths(args, mode_suffix)
    model_dir, dataset_dir_name, output_dir = paths.model_dir, paths.dataset_dir_name, paths.output_dir
    if args.voice_clone:
        os.makedirs(os.path.join(output_dir, "prompts"), exist_ok=True)
        preset = None
    else:
        preset = tts.preset_voice(VOICES[args.language])
        print(f"Preset voice: {VOICES[args.language]}")

    def generate_tts(texts, ids, prompt_audios, prompt_texts):
        """Synthesizes a batch, timed for RTFx; returns manifest-ready paths, lengths and per-sample times."""
        n = len(texts)
        prompt_rel_paths = [""] * n
        if args.voice_clone:
            prompt_rel_paths = []
            for sample_id, prompt_audio in zip(ids, prompt_audios):
                rel = os.path.join(dataset_dir_name, "prompts", f"prompt_{sample_id}.wav")
                full = os.path.join(model_dir, rel)
                if not os.path.exists(full):
                    sf.write(full, np.asarray(prompt_audio["array"], dtype=np.float32), prompt_audio["sampling_rate"])
                prompt_rel_paths.append(rel)

        synchronize(args.device)
        start = time.perf_counter()
        if args.voice_clone:
            voices = [tts.voice(np.asarray(a["array"], dtype=np.float32), t, args.language, sample_rate=a["sampling_rate"])
                      for a, t in zip(prompt_audios, prompt_texts)]
        else:
            voices = [preset] * n
        audios = tts.generate(list(texts), voices, args.language)
        synchronize(args.device)
        per_sample_time = (time.perf_counter() - start) / n

        gen_paths, audio_length_s = [], []
        for audio, sample_id in zip(audios, ids):
            rel = wav_rel_path(dataset_dir_name, sample_id)
            audio = np.asarray(audio, dtype=np.float32).reshape(-1)
            sf.write(os.path.join(model_dir, rel), audio, sampling_rate)
            gen_paths.append(rel)
            audio_length_s.append(len(audio) / sampling_rate)
        return gen_paths, prompt_rel_paths, audio_length_s, n * [per_sample_time]

    dataset = load_tts_dataset(args, ("prompt_text", "prompt_audio") if args.voice_clone else ())

    manifest_path = paths.manifest_path
    done_entries = load_done_entries(manifest_path, args.resume)
    manifest_file = open_manifest(manifest_path, done_entries)

    def run_batch(batch):
        n = len(batch["id"])
        prompt_audios = batch["prompt_audio"] if args.voice_clone else [None] * n
        prompt_texts = list(batch["prompt_text"]) if args.voice_clone else [None] * n
        return generate_tts(list(batch[args.text_column]), batch["id"], prompt_audios, prompt_texts)

    starts = pending_batches(dataset, args.batch_size, done_entries, dataset_dir_name)
    warm_up(run_batch, dataset, starts, args.batch_size, args.warmup_steps)
    for batch_start in tqdm(starts, desc="Generating"):
        batch = dataset[batch_start: batch_start + args.batch_size]
        gen_paths, prompt_paths, lengths, times = run_batch(batch)
        for afp, ppath, alen, gtime, ref in zip(gen_paths, prompt_paths, lengths, times, batch[args.text_column]):
            write_entry(manifest_file, manifest_entry(afp, alen, gtime, ref, ppath if args.voice_clone else None))
        manifest_file.flush()

    manifest_file.close()
    print("Results saved at path:", os.path.abspath(manifest_path))
    print_next_steps(args.voice_clone)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", default=MODEL, choices=[MODEL])
    parser.add_argument("--language", choices=["zh", "en"], required=True)
    add_common_args(parser, batch_size=32, voice_clone=False)
    main(parser.parse_args())
