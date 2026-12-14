"""TTS synthesis for the Open TTS Leaderboard (NC-TTS backend, stage 1).

NC-TTS (karlhajal/neural-concat-tts) concatenates FAISS OPQ+PQ-compressed WavLM-Large layer 6
half-phone units with zero acoustic model training, applies self-pool kNN-VC, and vocodes 16 kHz
audio with HiFi-GAN V1 or Vocos-Base v2.

Fixed-voice English evaluation: stage 1 generates WAVs + manifest, stage 2 transcribes with
Qwen3-ASR, and UTMOS22 scores naturalness.
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf
import torch
from neural_concat_tts import NeuralConcatSynthesizer
from neural_concat_tts.vc.knn import knn_vc
from run_eval_utils import (
    add_common_args,
    load_done_entries,
    load_tts_dataset,
    manifest_entry,
    open_manifest,
    output_paths,
    pending_batches,
    print_model_size,
    print_next_steps,
    set_seed,
    warm_up,
    wav_rel_path,
    write_entry,
)
from tqdm import tqdm

SAMPLING_RATE = 16_000

PRESETS: dict[str, tuple[str, str]] = {
    "best": ("lj_24h_pq64", "hifigan-v1"),
    "compact": ("slt_pq64", "vocos-base-v2"),
    "slt": ("slt_pq64", "hifigan-v1"),
}
DEFAULT_PRESET = "best"


def main(args: argparse.Namespace) -> None:
    set_seed(args.seed)

    preset_voice, preset_vocoder = PRESETS[args.preset]
    voice = args.voice or preset_voice
    vocoder = args.vocoder or preset_vocoder

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    is_cuda = device.startswith("cuda")

    batch_size = max(1, int(args.batch_size))
    max_workers = (
        int(args.num_workers)
        if args.num_workers > 0
        else min(batch_size, max(1, os.cpu_count() or 1))
    )
    # Prevent CPU OpenMP thread oversubscription inside the tiny CPU ProsodyPredictor when
    # multiple worker threads run Viterbi unit selection in parallel alongside GPU inference.
    if is_cuda and max_workers > 1 and args.ttfa_probe == 0:
        torch.set_num_threads(1)

    synth = NeuralConcatSynthesizer.from_pretrained(
        repo_id=args.model_id,
        voice=voice,
        vocoder=vocoder,
        revision=args.revision,
        use_prosody=args.use_prosody,
        device=device,
    )
    # Keep the sampled self-retrieval kNN pool resident on the inference device so per-utterance
    # / per-batch kNN-VC avoids repeated host-to-device transfers.
    self_pool_np = synth.db.sample_frame_pool(max_frames=args.pool_frames, seed=args.seed)
    self_pool = torch.as_tensor(self_pool_np, dtype=torch.float32, device=device)

    print(
        f"Loaded NC-TTS ({args.model_id}@{args.revision or 'main'}, "
        f"preset={args.preset}, voice={voice}, vocoder={vocoder}, "
        f"prosody={args.use_prosody}, device={device}, "
        f"batch_size={batch_size}, workers={max_workers})"
    )
    voc_module = getattr(synth.vocoder, "generator", None)
    print_model_size(voc_module)

    def _vocode_one(feats: np.ndarray) -> np.ndarray:
        if feats.shape[0] == 0 or synth.vocoder is None:
            return np.zeros(SAMPLING_RATE // 10, dtype=np.float32)
        wav = np.asarray(synth.vocoder(feats), dtype=np.float32)
        wav = np.clip(wav, -1.0, 1.0)
        if wav.size == 0:
            return np.zeros(SAMPLING_RATE // 10, dtype=np.float32)
        return wav

    def synth_one(text: str) -> tuple[np.ndarray, float]:
        if is_cuda:
            torch.cuda.synchronize()
        start = time.perf_counter()
        out = synth.synthesize_detailed(
            text or "",
            target_speaker_feats=self_pool,
            use_knn_vc=True,
            context_window=args.context_window,
        )
        if is_cuda:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        audio = np.clip(out.audio, -1.0, 1.0).astype(np.float32)
        if audio.size == 0:
            audio = np.zeros(SAMPLING_RATE // 10, dtype=np.float32)
        return audio, elapsed

    mode_suffix = "" if args.preset == DEFAULT_PRESET else f"_{args.preset}"
    paths = output_paths(args, mode_suffix)
    model_dir = paths.model_dir
    dataset_dir_name = paths.dataset_dir_name
    manifest_path = paths.manifest_path

    dataset = load_tts_dataset(args)

    # TTFA probe: batch size 1 per-request latency (non-streaming -> `first` is None).
    if args.ttfa_probe != 0:
        from ttfa_probe import run_probe, sample_indices

        run_probe(
            lambda job: (synth_one(job["text"])[0], SAMPLING_RATE, None),
            [
                {"text": dataset[i][args.text_column]}
                for i in sample_indices(args.ttfa_probe, len(dataset))
            ],
            model_id=args.model_id,
            dataset_path=args.dataset_path,
            dataset_config=args.dataset,
            split=args.split,
            out_dir=model_dir,
            mode_suffix=mode_suffix,
            n=args.ttfa_probe,
            extra={
                "device": device,
                "preset": args.preset,
                "voice": voice,
                "vocoder": vocoder,
                "seed": args.seed,
            },
        )
        return

    executor = ThreadPoolExecutor(max_workers=max_workers) if max_workers > 1 else None

    def _extract_raw(text: str) -> np.ndarray:
        raw, _, _ = synth.text_to_features(text or "")
        return raw

    def synth_batch(texts: list[str]) -> tuple[list[np.ndarray], float]:
        if is_cuda:
            torch.cuda.synchronize()
        start = time.perf_counter()

        # 1. Parallel CPU Viterbi unit selection + stitching (NumPy releases the GIL).
        if executor is not None and len(texts) > 1:
            raw_list = list(executor.map(_extract_raw, texts))
        else:
            raw_list = [_extract_raw(t) for t in texts]

        # 2. Batched GPU kNN-VC: for context_window == 1, frames are independent so one matmul
        # over concatenated batch frames is bit-identical to per-utterance kNN-VC.
        lengths = [int(r.shape[0]) for r in raw_list]
        total_frames = sum(lengths)
        if total_frames == 0:
            conv_list = raw_list
        elif args.context_window == 1:
            non_empty = [r for r in raw_list if r.shape[0] > 0]
            concat_raw = np.concatenate(non_empty, axis=0)
            concat_conv = knn_vc(
                source_frames=concat_raw,
                target_pool=self_pool,
                topk=4,
                context_window=1,
                device=device,
            )
            conv_list = []
            offset = 0
            for n_fr, r in zip(lengths, raw_list):
                if n_fr > 0:
                    conv_list.append(concat_conv[offset : offset + n_fr])
                    offset += n_fr
                else:
                    conv_list.append(r)
        else:
            conv_list = [
                knn_vc(
                    source_frames=r,
                    target_pool=self_pool,
                    topk=4,
                    context_window=args.context_window,
                    device=device,
                )
                if r.shape[0] > 0
                else r
                for r in raw_list
            ]

        # 3. Vocode each utterance on device (exact, zero right-padding conv bleed).
        audios = [_vocode_one(c) for c in conv_list]

        if is_cuda:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        return audios, elapsed

    try:
        done_entries = load_done_entries(manifest_path, args.resume)
        manifest_file = open_manifest(manifest_path, done_entries)

        starts = pending_batches(dataset, batch_size, done_entries, dataset_dir_name)
        warm_up(
            lambda batch: synth_batch(list(batch[args.text_column])),
            dataset,
            starts,
            batch_size,
            args.warmup_steps,
        )
        set_seed(args.seed)

        for batch_start in tqdm(starts, desc="Generating"):
            batch = dataset[batch_start : batch_start + batch_size]
            sample_ids = list(batch["id"])
            texts = list(batch[args.text_column])

            audios, batch_elapsed = synth_batch(texts)
            per_sample_s = batch_elapsed / max(len(texts), 1)

            for sample_id, text, audio in zip(sample_ids, texts, audios):
                rel_path = wav_rel_path(dataset_dir_name, sample_id)
                path = os.path.join(model_dir, rel_path)
                sf.write(path, audio, SAMPLING_RATE)
                write_entry(
                    manifest_file,
                    manifest_entry(rel_path, len(audio) / SAMPLING_RATE, per_sample_s, text),
                )
            manifest_file.flush()

        manifest_file.close()
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    print("Results saved at path:", os.path.abspath(manifest_path))
    print_next_steps(voice_clone=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="karlhajal/neural-concat-tts")
    parser.add_argument("--revision", type=str, default=None)
    parser.add_argument(
        "--preset",
        type=str,
        default=DEFAULT_PRESET,
        choices=list(PRESETS.keys()),
        help="best (lj_24h_pq64 + hifigan-v1, default row), compact (slt_pq64 + vocos-base-v2), "
        "or slt (slt_pq64 + hifigan-v1).",
    )
    parser.add_argument("--voice", type=str, default=None, help="Override preset voice DB.")
    parser.add_argument(
        "--vocoder",
        type=str,
        default=None,
        choices=["hifigan-v1", "vocos-base-v2"],
        help="Override preset vocoder.",
    )
    parser.add_argument("--use_prosody", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--context_window", type=int, default=1)
    parser.add_argument("--pool_frames", type=int, default=50_000)
    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="CPU threads for parallel Viterbi unit selection (0 = min(batch_size, cpu_count)).",
    )
    add_common_args(parser, batch_size=32)

    parsed = parser.parse_args()
    print("*" * 100)
    print(
        f"Generating NC-TTS ({parsed.model_id}, preset={parsed.preset}, "
        f"batch_size={parsed.batch_size}) on "
        f"{parsed.dataset_path} / {parsed.dataset} / {parsed.split}"
    )
    print("*" * 100)
    main(parsed)
