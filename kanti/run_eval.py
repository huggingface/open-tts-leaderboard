"""Kanti Tiny 1.0.1 stage 1. The CPU wheel embeds the fixed English voice."""

import argparse
import os
import time
from importlib.metadata import version

import soundfile as sf
from kanti_tts import sample_rate, say
from tqdm import tqdm

from run_eval_utils import (
    add_common_args, load_done_entries, load_tts_dataset, manifest_entry, open_manifest,
    output_paths, pending_batches, print_next_steps, set_seed, warm_up, wav_rel_path, write_entry,
)

MODEL_ID = "kantiml/kanti-tiny"


def main(args):
    if args.device != "cpu" or args.split != "en":
        raise ValueError("Kanti Tiny requires --device cpu and --split en")
    if version("kanti-tts") != "1.0.1":
        raise RuntimeError("Install kanti-tts==1.0.1 for the pinned engine and voice")
    set_seed(args.seed)
    paths = output_paths(args)
    dataset = load_tts_dataset(args)

    def synth_one(text):
        # Keep the wheel's default synthesis seed. Include the English front end in timing.
        start = time.perf_counter()
        pcm = say(text, numpy=True)
        return pcm, time.perf_counter() - start

    if args.ttfa_probe:
        raise ValueError("This backend implements full-utterance evaluation only")

    done = load_done_entries(paths.manifest_path, args.resume)
    starts = pending_batches(dataset, 1, done, paths.dataset_dir_name)
    warm_up(lambda batch: synth_one(batch[args.text_column][0]), dataset, starts, 1, args.warmup_steps)
    set_seed(args.seed)

    with open_manifest(paths.manifest_path, done) as manifest:
        for i in tqdm(starts, desc="Generating"):
            row = dataset[i]
            text = row[args.text_column]
            rel = wav_rel_path(paths.dataset_dir_name, row["id"])
            pcm, elapsed = synth_one(text)
            sf.write(os.path.join(paths.model_dir, rel), pcm, sample_rate, subtype="PCM_16")
            write_entry(manifest, manifest_entry(rel, len(pcm) / sample_rate, elapsed, text))
            manifest.flush()

    print("Results saved at path:", os.path.abspath(paths.manifest_path))
    print_next_steps(voice_clone=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", default=MODEL_ID, choices=[MODEL_ID])
    add_common_args(parser)
    parser.set_defaults(device="cpu")
    main(parser.parse_args())
