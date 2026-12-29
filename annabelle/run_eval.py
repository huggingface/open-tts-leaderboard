"""
TTS synthesis for the Open TTS Leaderboard (Annabelle backend, stage 1).

Annabelle (opencerebral/Annabelle) is a 10.2M-parameter single-voice American English
StyleTTS2 + iSTFTNet model loaded via `transformers.AutoModel.from_pretrained(...,
trust_remote_code=True)`. This script loads the model once, synthesizes each target text
with its built-in voice at 24 kHz, times generation for RTFx, saves wavs, and writes a
manifest with `text`, `duration`, and generation `time` (empty `pred_text`).

Stage 2 (`transformers/transcribe.py`, run in the shared `bezzam/evals` image) transcribes
the wavs with Qwen3-ASR to fill `pred_text`, stage 4 (`transformers/score_utmos.py`) scores
UTMOS22, and local scoring computes WER + RTFx + UTMOS. Fixed voice, so no stage 3 (SIM).
"""

import argparse
import os
import time

import numpy as np
import soundfile as sf
import torch
from tqdm import tqdm
from transformers import AutoModel

from run_eval_utils import (
    add_common_args, load_done_entries, load_tts_dataset, manifest_entry, open_manifest, output_paths,
    pending_batches, print_model_size, print_next_steps, set_seed, warm_up, wav_rel_path, write_entry,
)

SAMPLING_RATE = 24_000


def main(args):
    set_seed(args.seed)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    is_cuda = device.startswith("cuda")

    model = AutoModel.from_pretrained(args.model_id, trust_remote_code=True).eval().to(device)
    sample_rate = getattr(model, "sample_rate", SAMPLING_RATE)
    print(f"Loaded Annabelle ({args.model_id}, device={device}, sr={sample_rate})")
    print_model_size(model)

    def synth_one(text):
        """Synthesize one text. Return (audio_1d_numpy, elapsed_s)."""
        if is_cuda:
            torch.cuda.synchronize()
        start = time.perf_counter()
        wav = model.tts(text, speed=args.speed)
        if is_cuda:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        if wav.numel() == 0:
            audio = np.zeros(1, dtype=np.float32)
        else:
            audio = wav.detach().to(torch.float32).cpu().numpy().reshape(-1)
        return audio, elapsed

    def synth_one_streaming(text, early_stop=False):
        """TTFA probe only: return (audio_1d_numpy, first_segment_ts, n_segments).

        Annabelle synthesizes whole utterances (or one chunk per paragraph/newline), so
        single-sentence prompts have n_segments == 1 (first audio is last audio).
        """
        first, segments = None, []
        n_chunks = 0
        dev = next(model.parameters()).device
        for ps in model._phonemize(text):
            ids = [0] + [model.vocab[c] for c in ps if c in model.vocab] + [0]
            if len(ids) <= 2:
                continue
            n_chunks += 1
            x = torch.tensor([ids], dtype=torch.long, device=dev)
            audio = model.synthesize(x, speed=args.speed).detach().to(torch.float32).cpu().reshape(-1)
            if first is None:
                first = time.perf_counter()
                segments.append(audio)
                if early_stop:
                    break
                continue
            segments.append(audio)
        if not segments:
            return np.zeros(1, dtype=np.float32), None, 0
        return torch.cat(segments).numpy(), first, n_chunks

    # Layout: results/<model_safe>/{MODEL_<safe>_DATASET_<dsid>.jsonl, <dsid>/output_<id>.wav}.
    # Manifest paths are relative to model_dir so later stages resolve them wherever it is copied.
    paths = output_paths(args)
    model_dir, dataset_dir_name, manifest_path = paths.model_dir, paths.dataset_dir_name, paths.manifest_path

    dataset = load_tts_dataset(args)

    # ── TTFA probe: latency only, writing nothing but a JSON sidecar ─────────
    if args.ttfa_probe != 0:
        from ttfa_probe import run_probe, sample_indices
        segment_counts = []

        def _ttfa_gen(job, early_stop):
            audio, first, n_chunks = synth_one_streaming(job["text"], early_stop)
            segment_counts.append(n_chunks)
            return audio, sample_rate, first

        run_probe(
            _ttfa_gen,
            [{"text": dataset[i][args.text_column]} for i in sample_indices(args.ttfa_probe, len(dataset))],
            model_id=args.model_id, dataset_path=args.dataset_path,
            dataset_config=args.dataset, split=args.split,
            out_dir=model_dir, n=args.ttfa_probe,
            extra={"device": device, "segments_per_utterance": segment_counts},
        )
        return

    done_entries = load_done_entries(manifest_path, args.resume)
    manifest_file = open_manifest(manifest_path, done_entries)

    # Serial synthesis: one sample per "batch"; warm-up runs untimed on the first pending samples.
    starts = pending_batches(dataset, 1, done_entries, dataset_dir_name)
    warm_up(lambda batch: [synth_one(t) for t in batch[args.text_column]], dataset, starts, 1, args.warmup_steps)
    set_seed(args.seed)  # so warm-up does not shift the RNG stream of the timed run

    # ── Main loop: synthesize one sample at a time → write JSONL ─────────────
    for i in tqdm(starts, desc="Generating"):
        sample_id = dataset[i]["id"]
        text = dataset[i][args.text_column]

        rel_path = wav_rel_path(dataset_dir_name, sample_id)
        path = os.path.join(model_dir, rel_path)

        audio, elapsed = synth_one(text)
        sf.write(path, audio, sample_rate)

        write_entry(manifest_file, manifest_entry(rel_path, len(audio) / sample_rate, elapsed, text))
        manifest_file.flush()

    manifest_file.close()
    print("Results saved at path:", os.path.abspath(manifest_path))
    print_next_steps(voice_clone=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--model_id", type=str, default="opencerebral/Annabelle", help="Annabelle repo id.")
    parser.add_argument("--speed", type=float, default=1.0, help="Speech speed multiplier.")
    add_common_args(parser)

    args = parser.parse_args()

    print("*" * 100)
    print(f"Generating TTS with {args.model_id} on {args.dataset_path} / {args.dataset} / {args.split}")
    print("*" * 100)

    main(args)
