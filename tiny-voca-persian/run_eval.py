"""
TTS synthesis for the Open TTS Leaderboard (tiny-voca-persian backend, stage 1).

tiny-voca-persian (https://huggingface.co/oddadmix/tiny-voca-persian) is a 4.5 M-parameter Persian TTS trained
from scratch at 24 kHz on two synthetic voices (one female, one male). It keeps the tiny-voca architecture
(https://huggingface.co/n4ze3m/tiny-voca): a compact acoustic model and a source-filter waveform generator
(no neural vocoder). No tiny-voca weights were reused. CPU-only. Licence apache-2.0.

Inference is the PyTorch checkpoint and the code shipped in the model repo (``tiny-voca-persian.pt`` and
``code/tiny_voca/``), both pinned to ``MODEL_REVISIONS``. The front end in ``code/tiny_voca/text.py``:
``fa_normalize`` (numbers to words, Arabic/Persian letter forms, ZWNJ), then grapheme-to-phoneme with
mehdi-hf/persian-g2p-tiny (https://huggingface.co/mehdi-hf/persian-g2p-tiny, a small ByT5, MIT; beam search,
so deterministic), pinned to ``G2P_REVISION`` and run on CPU, then rule-based stress. The G2P runs inside the
timed call, so RTFx includes it.

Text handling is the repo's own ``tiny_voca.infer.speak_text``: sentence split, an added full stop if the text
has no closing mark, each sentence synthesised as one model call, a sentence over the model's budget cut at
commas then between words, and the audio joined and peak-limited to 0.99. A text with nothing to pronounce
(``NothingToPronounce``) or a single word too long to say is scored as a tenth of a second of silence.

Voices: ``fa_female`` is the default row (no manifest suffix); ``fa_male`` is an optional variant row with
manifest suffix ``_fa_male`` (publish with ``--variant fa_male``).

Device: CPU only. ``--threads`` caps torch intra-op threads (default 1: a fixed count keeps RTFx independent
of the host's core count, matching the other tiny-voca backends). The waveform generator draws its excitation
noise from ``--seed`` (default 0, as ``speak_text``), so a run is reproducible.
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

SAMPLE_RATE = 24000
PEAK = 0.99

# Pinned model repo revision (main on 2026-12-03).
MODEL_REVISIONS = {
    "oddadmix/tiny-voca-persian": "1de559f77a885fc5534a07c415dcb109e08f31db",   # 4.5 M params
}
CHECKPOINT = "tiny-voca-persian.pt"
# Only the inference files: not model.safetensors (same weights), not the samples.
ALLOW_PATTERNS = [CHECKPOINT, "code/tiny_voca/*.py"]

# The front end's grapheme-to-phoneme model, pinned (main on 2026-12-01, the revision the model was trained with).
G2P_REVISION = "3f6994c82e52628fe948102a7009d281fc9aa99d"

VOICES = ["fa_female", "fa_male"]
DEFAULT_VOICE = "fa_female"


def main(args):
    if not args.device.startswith("cpu"):
        raise SystemExit("tiny-voca-persian runs on CPU only; pass --device=cpu.")
    if args.revision is None:
        if args.model_id not in MODEL_REVISIONS:
            raise SystemExit(f"--model_id must be one of {list(MODEL_REVISIONS)} (or pass --revision)")
        args.revision = MODEL_REVISIONS[args.model_id]
    if args.voice not in VOICES:
        raise SystemExit(f"--voice must be one of {VOICES}")

    # The front end reads these when it is imported: pin the G2P and keep it on CPU.
    os.environ["TV_FA_G2P_REVISION"] = G2P_REVISION
    os.environ["TV_FA_G2P_DEVICE"] = "cpu"
    os.environ["OMP_NUM_THREADS"] = str(args.threads)

    import torch
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)

    from huggingface_hub import snapshot_download
    if args.checkpoint_path:
        repo_dir = args.checkpoint_path
    else:
        repo_dir = snapshot_download(
            args.model_id, revision=args.revision, allow_patterns=ALLOW_PATTERNS,
            local_dir=os.path.join(args.local_dir, args.model_id.replace("/", "-")),
        )
    print(f"Checkpoint: {repo_dir} (revision {args.revision})")

    sys.path.insert(0, os.path.join(repo_dir, "code"))
    from tiny_voca.infer import load_model, speak_text  # noqa: E402  (the repo's code, code/tiny_voca)

    # load_model refuses a checkpoint whose front-end fingerprint differs from this code's.
    model = load_model(os.path.join(repo_dir, CHECKPOINT))
    if sorted(model.config.speakers) != sorted(VOICES):
        raise SystemExit(f"checkpoint voices {model.config.speakers} differ from this backend's {VOICES}")
    with torch.inference_mode():
        speak_text(model, "سلام.", args.voice)   # loads the G2P once, outside the timed loop
    print(f"Loaded tiny-voca-persian voice={args.voice} | torch {torch.__version__}, {SAMPLE_RATE} Hz, "
          f"threads={args.threads}, G2P mehdi-hf/persian-g2p-tiny@{G2P_REVISION[:7]}.")

    failures = []

    def synth_one(text):
        """Return (audio float32, elapsed_s)."""
        start = time.perf_counter()
        try:
            with torch.inference_mode():
                wave, _ = speak_text(model, text or "", args.voice, seed=args.seed, peak=PEAK)
            audio = wave.float().numpy().reshape(-1)
            if audio.size == 0:
                raise ValueError("empty audio")
        except (ValueError, RuntimeError) as exc:   # NothingToPronounce is a ValueError
            failures.append(str(exc))
            print(f"WARNING: refused ({exc}); writing silence for: {text[:80]!r}")
            audio = np.zeros(SAMPLE_RATE // 10, dtype=np.float32)
        return audio.astype(np.float32), time.perf_counter() - start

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
    parser.add_argument("--model_id", type=str, default="oddadmix/tiny-voca-persian",
                        help=f"One of {list(MODEL_REVISIONS)} (apache-2.0).")
    parser.add_argument("--revision", type=str, default=None,
                        help="Model repo revision (default: the pin in MODEL_REVISIONS).")
    parser.add_argument("--checkpoint_path", type=str, default=None,
                        help="Local copy of the repo. Default: download --model_id under --local_dir.")
    parser.add_argument("--local_dir", type=str, default="/tmp/tiny_voca_persian",
                        help="Where to materialise the model repo as real files.")
    parser.add_argument("--voice", type=str, default=DEFAULT_VOICE,
                        help=f"One of {VOICES}. {DEFAULT_VOICE} is the default row.")
    parser.add_argument("--threads", type=int, default=1,
                        help="torch intra-op threads (default 1 for RTFx independent of host cores).")
    add_common_args(parser)
    # ``--device`` comes from ``add_common_args``; override the default to cpu since tiny-voca-persian is
    # CPU-only (``main`` refuses a GPU device). Seed 0 is speak_text's default.
    parser.set_defaults(seed=0, device="cpu")

    args = parser.parse_args()

    print("*" * 100)
    print(f"Generating TTS with {args.model_id} voice={args.voice} on "
          f"{args.dataset_path} / {args.dataset} / {args.split}")
    print("*" * 100)

    main(args)
