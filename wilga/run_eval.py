"""
TTS synthesis for the Open TTS Leaderboard (Wilga backend, stage 1).

Wilga (https://huggingface.co/lion-ai/wilga) is a 5.95M-parameter text-to-speech model for Polish
(7 synthetic voices, default ``dorota``) and English (3 voices from Hi-Fi TTS, default ``emma``) at
24 kHz. Inference runs ONNX Runtime on CPU using a compact ConvNeXt neural iSTFT vocoder (24.2 MB
ONNX per language) and Wilga's own Python/NumPy front ends (numbers, dates, abbreviations, Polish
case/gender declension, CMUdict + G2P + heteronyms for English — no eSpeak, no PyTorch). Licence:
CC-BY-NC-4.0.

Device: CPU only. ``--threads`` caps onnxruntime intra-op threads (default 1: a fixed count keeps
RTFx independent of the host's core count, matching the tiny-voca backend convention).
"""

import argparse
import os
import time

import numpy as np
import soundfile as sf
from tqdm import tqdm

from run_eval_utils import (
    add_common_args, load_done_entries, load_tts_dataset, manifest_entry, open_manifest, output_paths,
    pending_batches, print_next_steps, warm_up, wav_rel_path, write_entry,
)

SAMPLE_RATE = 24000
SUPPORTED_LANGUAGES = ("pl", "en")

MODEL_REVISIONS = {
    "lion-ai/wilga": "21dc156d4550354d88b2d47da02da6f18b86a87c",
}


def main(args):
    if not args.device.startswith("cpu"):
        raise SystemExit("wilga runs on CPU only; pass --device=cpu.")
    if args.lang not in SUPPORTED_LANGUAGES:
        raise SystemExit(f"--lang must be one of {SUPPORTED_LANGUAGES}, got {args.lang!r}")
    if args.revision is None:
        args.revision = MODEL_REVISIONS.get(args.model_id)

    import onnxruntime as ort
    from wilga import NothingToPronounce, Wilga

    ort.set_seed(args.seed)
    tts = Wilga(
        language=args.lang,
        model_dir=args.checkpoint_path,
        repo_id=args.model_id,
        revision=args.revision,
        threads=args.threads,
    )
    voice = tts.default_voice if (not args.voice or args.voice == "default") else args.voice
    if voice not in tts.voices:
        raise SystemExit(f"--voice must be one of {tts.voices} for {args.lang}, got {voice!r}")

    # Build front-end tables once outside the timed loop.
    tts.speak("Test." if args.lang == "en" else "Test.", voice=voice)
    print(f"Loaded wilga ({args.model_id}@{args.revision or 'main'}) lang={args.lang} voice={voice} | "
          f"onnxruntime {ort.__version__}, {tts.sample_rate} Hz, threads={args.threads}.")

    failures = []

    def synth_one(text):
        start = time.perf_counter()
        try:
            audio = tts.speak(text or "", voice=voice)
        except (NothingToPronounce, ValueError, RuntimeError) as exc:
            failures.append(str(exc))
            print(f"WARNING: refused ({exc}); writing silence for: {(text or '')[:80]!r}")
            audio = np.zeros(tts.sample_rate // 10, dtype=np.float32)
        return audio, time.perf_counter() - start

    mode_suffix = "" if voice == tts.default_voice else f"_{voice}"
    paths = output_paths(args, mode_suffix)
    model_dir, dataset_dir_name, manifest_path = paths.model_dir, paths.dataset_dir_name, paths.manifest_path

    dataset = load_tts_dataset(args)

    if args.ttfa_probe != 0:
        from ttfa_probe import run_probe, sample_indices
        run_probe(
            lambda job: (synth_one(job["text"])[0], tts.sample_rate, None),
            [{"text": dataset[i][args.text_column]} for i in sample_indices(args.ttfa_probe, len(dataset))],
            model_id=args.model_id, dataset_path=args.dataset_path,
            dataset_config=args.dataset, split=args.split,
            out_dir=model_dir, mode_suffix=mode_suffix, n=args.ttfa_probe,
            extra={"device": args.device, "lang": args.lang, "voice": voice, "seed": args.seed,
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
        sf.write(os.path.join(model_dir, rel_path), audio, tts.sample_rate)
        write_entry(manifest_file, manifest_entry(rel_path, len(audio) / tts.sample_rate, elapsed, text))
        manifest_file.flush()

    manifest_file.close()
    print(f"Refused texts (scored as silence): {len(failures)} of {len(starts)}")
    print("Results saved at path:", os.path.abspath(manifest_path))
    print_next_steps(voice_clone=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="lion-ai/wilga",
                        help="Hugging Face model repo id (default: lion-ai/wilga).")
    parser.add_argument("--revision", type=str, default=None,
                        help="Model repo revision (default: the pin in MODEL_REVISIONS).")
    parser.add_argument("--checkpoint_path", type=str, default=None,
                        help="Local model language directory (pl/ or en/). Default: download from Hub.")
    parser.add_argument("--lang", type=str, default="pl", choices=SUPPORTED_LANGUAGES,
                        help="Language code: pl or en.")
    parser.add_argument("--voice", type=str, default="default",
                        help="Voice name, or 'default' (dorota for pl, emma for en).")
    parser.add_argument("--threads", type=int, default=1,
                        help="onnxruntime intra-op threads (default 1 for RTFx independent of host cores).")
    add_common_args(parser)
    parser.set_defaults(seed=0, device="cpu")

    args = parser.parse_args()

    print("*" * 100)
    print(f"Generating TTS with {args.model_id} lang={args.lang} voice={args.voice} on "
          f"{args.dataset_path} / {args.dataset} / {args.split}")
    print("*" * 100)

    main(args)
