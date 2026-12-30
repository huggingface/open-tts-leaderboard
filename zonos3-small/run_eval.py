"""
TTS synthesis for the Open TTS Leaderboard (ZONOS3-Small backend, stage 1).

ZONOS3-Small (Zyphra/ZONOS3-Small, Apache-2.0) is a 61B total / 3.9B active MoE audio-language model (44.1 kHz
ZAC 1 codec) with the native CuTe DSL (`sm_90a`, Hopper-only) continuous-batching engine of
https://github.com/Zyphra/ZONOS3-Small.

By default (`--no-voice_clone`) every sample is synthesized with the model's built-in default voice (`voices=()`,
no reference clip; pass `--voice` to condition on a fixed reference file instead). With `--voice_clone`, each
sample's `prompt_audio` (and `prompt_text`, when present) is encoded with `Engine.voice()` inside the timed
minibatch and passed to `Engine.speak()`. Minibatches of `--batch_size` requests are submitted concurrently to
the engine's continuous-batching scheduler (`max_streams = batch_size`), and per-sample generation time is the
minibatch wall time divided by its size, matching the other batched backends.

Text: ZONOS3-Small normalizes 43 languages via `zyphra-textnorm` (`fil` maps to `tl`); all other supported
languages pass through as written (`language=None`).

TTFA (`--ttfa_probe`): streams one utterance at a time via `Engine.speak()`, timestamping the first non-empty
`Audio` chunk and cancelling early when `early_stop=True`.
"""

import argparse
import math
import os
import time

import numpy as np
import soundfile as sf
from tqdm import tqdm

from run_eval_utils import (
    add_common_args, load_done_entries, load_tts_dataset, manifest_entry, open_manifest, output_paths,
    pending_batches, print_next_steps, set_seed, warm_up, wav_rel_path, write_entry,
)

EMPTY_AUDIO_SECONDS = 0.1  # an empty output is written as this much silence so it scores as a full miss
# Open TTS Leaderboard language code -> zyphra-textnorm language code where they differ.
TEXTNORM_LANG_MAP = {"fil": "tl"}


def resolve_textnorm_language(lang):
    """Return the zyphra-textnorm language code for `lang`, or None if `lang` passes through unnormalized."""
    import zyphra_textnorm

    if not lang:
        return None
    code = TEXTNORM_LANG_MAP.get(lang.lower(), lang.lower())
    return code if zyphra_textnorm.supported(code) else None


def build_voice(engine, prompt_audio, prompt_text=None):
    """Encode one reference clip into a `zonos3.Voice`, padding clips shorter than MIN_REFERENCE_SECONDS."""
    import torch
    from zonos3.engine import MIN_REFERENCE_SECONDS

    arr = np.asarray(prompt_audio["array"], dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    sr = int(prompt_audio["sampling_rate"])
    min_samples = int(math.ceil((MIN_REFERENCE_SECONDS + 0.05) * sr))
    if arr.shape[0] < min_samples:
        arr = np.pad(arr, (0, min_samples - arr.shape[0]))
    transcript = prompt_text.strip() if isinstance(prompt_text, str) and prompt_text.strip() else None
    return engine.voice(torch.from_numpy(arr), sr, transcript=transcript)


def main(args):
    if args.device == "cpu":
        raise SystemExit("Zyphra/ZONOS3-Small requires an NVIDIA Hopper GPU (sm_90a); CPU is not supported.")

    import torch
    from zonos3 import Audio, Engine
    from zonos3.config import SAMPLE_RATE

    set_seed(args.seed)
    device_index = int(args.device.split(":")[1]) if ":" in args.device else 0
    is_probe = args.ttfa_probe != 0
    has_voice = args.voice_clone or bool(args.voice)
    ref_twin = int(has_voice and args.reference_cfg > 1.0)
    instr_twin = int(bool(args.instructions) and args.instruction_cfg > 1.0)
    tag_twin = int(args.tag_cfg > 1.0)
    slots_per_req = 1 + ref_twin + instr_twin
    min_slots = 1 + ref_twin + instr_twin + tag_twin
    max_streams = min_slots if is_probe else max(args.batch_size * slots_per_req, min_slots)
    kv_pages = args.kv_pages or (max(512, max_streams * 256) if is_probe else max(1024, min(4096, max_streams * 64)))

    norm_lang = resolve_textnorm_language(args.language)
    print(f"Loading {args.model_id} (precision={args.precision}, max_streams={max_streams}, kv_pages={kv_pages}, "
          f"pauses={args.pauses}, cfg=({args.reference_cfg}, {args.instruction_cfg}, {args.tag_cfg}))")
    print(f"TTS model size: 61.00B parameters (3.90B active)")
    print(f"language={args.language} -> textnorm={norm_lang}")

    engine = Engine.load(
        args.model_id,
        devices=[device_index],
        precision=args.precision,
        max_streams=max_streams,
        kv_pages=kv_pages,
        max_queue=max(64, max_streams * 2),
        warmup=True,
    )

    try:
        fixed_voices = ()
        if not args.voice_clone and args.voice:
            wav, sr = sf.read(args.voice, dtype="float32", always_2d=True)
            engine.register_voice("fixed", engine.voice(torch.from_numpy(wav.mean(axis=1)), sr))
            fixed_voices = ("fixed",)
            print(f"Fixed voice: {args.voice}")

        mode_suffix = "_voice_clone" if args.voice_clone else ""
        paths = output_paths(args, mode_suffix)
        model_dir, dataset_dir_name, manifest_path = paths.model_dir, paths.dataset_dir_name, paths.manifest_path
        extra_cols = ("prompt_audio", "prompt_text") if args.voice_clone else ()
        dataset = load_tts_dataset(args, extra_cols)

        # ── TTFA probe: batch size 1, streaming first-chunk latency ──────────
        if is_probe:
            from ttfa_probe import run_probe, sample_indices

            has_prompt_text = args.voice_clone and args.use_prompt_text and "prompt_text" in dataset.column_names

            def _ttfa_gen(job, early_stop):
                torch.cuda.synchronize(device_index)
                voices = fixed_voices
                if args.voice_clone:
                    voices = (build_voice(engine, job["prompt_audio"], job.get("prompt_text")),)
                first, chunks = None, []
                stream = engine.speak(
                    job["text"],
                    voices=voices,
                    instructions=args.instructions,
                    pauses=args.pauses,
                    language=norm_lang,
                    sampling={"seed": args.seed},
                    max_seconds=args.max_seconds,
                    reference_cfg=args.reference_cfg,
                    instruction_cfg=args.instruction_cfg,
                    tag_cfg=args.tag_cfg,
                )
                try:
                    for event in stream:
                        if isinstance(event, Audio) and event.pcm.numel() > 0:
                            if first is None:
                                first = time.perf_counter()
                            chunks.append(event.pcm.numpy())
                            if early_stop:
                                stream.cancel()
                                break
                finally:
                    if early_stop:
                        stream.cancel()
                audio = np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(1, dtype=np.float32)
                return audio, SAMPLE_RATE, first

            jobs = [
                {
                    "text": dataset[i][args.text_column],
                    "prompt_audio": dataset[i]["prompt_audio"] if args.voice_clone else None,
                    "prompt_text": dataset[i]["prompt_text"] if has_prompt_text else None,
                }
                for i in sample_indices(args.ttfa_probe, len(dataset))
            ]
            run_probe(
                _ttfa_gen,
                jobs,
                model_id=args.model_id,
                dataset_path=args.dataset_path,
                dataset_config=args.dataset,
                split=args.split,
                out_dir=model_dir,
                mode_suffix=mode_suffix,
                n=args.ttfa_probe,
                extra={
                    "device": args.device,
                    "precision": args.precision,
                    "language": norm_lang or args.language,
                    "streaming_api": "zonos3.Engine.speak",
                    "voice": "voice_clone" if args.voice_clone else (args.voice or "default"),
                },
            )
            return

        # ── Batched evaluation ───────────────────────────────────────────────
        if args.voice_clone:
            os.makedirs(os.path.join(paths.output_dir, "prompts"), exist_ok=True)
        has_prompt_text = args.voice_clone and args.use_prompt_text and "prompt_text" in dataset.column_names

        def run_batch(batch):
            texts = list(batch[args.text_column])
            prompt_rels = [None] * len(texts)
            prompts = list(batch["prompt_audio"]) if args.voice_clone else [None] * len(texts)
            prompt_texts = list(batch["prompt_text"]) if has_prompt_text else [None] * len(texts)

            # Write prompt wavs before timing so stage 3 (SIM) can read them without polluting RTFx.
            if args.voice_clone:
                prompt_rels = []
                for sample_id, prompt in zip(batch["id"], prompts):
                    prel = os.path.join(dataset_dir_name, "prompts", f"prompt_{sample_id}.wav")
                    ppath = os.path.join(model_dir, prel)
                    if not os.path.exists(ppath):
                        sf.write(ppath, np.asarray(prompt["array"], dtype=np.float32), prompt["sampling_rate"])
                    prompt_rels.append(prel)

            torch.cuda.synchronize(device_index)
            start = time.perf_counter()

            streams = []
            for text, prompt, ptext in zip(texts, prompts, prompt_texts):
                voices = (build_voice(engine, prompt, ptext),) if args.voice_clone else fixed_voices
                try:
                    streams.append(
                        engine.speak(
                            text,
                            voices=voices,
                            instructions=args.instructions,
                            pauses=args.pauses,
                            language=norm_lang,
                            sampling={"seed": args.seed},
                            max_seconds=args.max_seconds,
                            reference_cfg=args.reference_cfg,
                            instruction_cfg=args.instruction_cfg,
                            tag_cfg=args.tag_cfg,
                        )
                    )
                except ValueError as e:
                    print(f"WARNING: skipping invalid text ({e}); emitting {EMPTY_AUDIO_SECONDS}s silence.")
                    streams.append(None)

            wavs = []
            for stream in streams:
                if stream is None:
                    wavs.append(np.zeros(int(EMPTY_AUDIO_SECONDS * SAMPLE_RATE), dtype=np.float32))
                else:
                    audio = stream.audio().numpy().astype(np.float32)
                    if audio.size == 0:
                        audio = np.zeros(int(EMPTY_AUDIO_SECONDS * SAMPLE_RATE), dtype=np.float32)
                    wavs.append(audio)

            torch.cuda.synchronize(device_index)
            elapsed = time.perf_counter() - start
            return wavs, SAMPLE_RATE, prompt_rels, elapsed

        done_entries = load_done_entries(manifest_path, args.resume)
        manifest_file = open_manifest(manifest_path, done_entries)
        starts = pending_batches(dataset, args.batch_size, done_entries, dataset_dir_name)
        warm_up(run_batch, dataset, starts, args.batch_size, args.warmup_steps)
        set_seed(args.seed)

        for start in tqdm(starts, desc="Generating"):
            batch = dataset[start : start + args.batch_size]
            texts = list(batch[args.text_column])
            wavs, sampling_rate, prompt_rels, elapsed = run_batch(batch)
            per_sample = elapsed / len(texts)
            for sample_id, text, audio, prompt_rel in zip(batch["id"], texts, wavs, prompt_rels):
                rel_path = wav_rel_path(dataset_dir_name, sample_id)
                sf.write(os.path.join(model_dir, rel_path), audio, sampling_rate)
                write_entry(manifest_file, manifest_entry(rel_path, len(audio) / sampling_rate, per_sample, text, prompt_rel))
            manifest_file.flush()

        manifest_file.close()
        print("Results saved at path:", os.path.abspath(manifest_path))
        print_next_steps(args.voice_clone)
    finally:
        engine.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="Zyphra/ZONOS3-Small")
    parser.add_argument("--language", type=str, default="en", help="ASR language code of the split (e.g. 'en', 'zh').")
    parser.add_argument("--precision", type=str, default="nvfp4", choices=("nvfp4", "q8", "bf16"),
                        help="Expert weight precision (default: nvfp4, matching QAT training; 1x Hopper GPU).")
    parser.add_argument("--pauses", action=argparse.BooleanOptionalAction, default=True,
                        help="Include the ⟨pauses⟩ marker in speech prompts (default: True, matching production).")
    parser.add_argument("--reference_cfg", type=float, default=1.4,
                        help="Voice-reference CFG scale in [1, 5] (1 = off; default: 1.4).")
    parser.add_argument("--instruction_cfg", type=float, default=2.0,
                        help="Instruction CFG scale in [1, 5] (1 = off; default: 2.0).")
    parser.add_argument("--tag_cfg", type=float, default=1.5,
                        help="Bracket-tag CFG scale in [1, 5] (1 = off; default: 1.5).")
    parser.add_argument("--voice", type=str, default=None,
                        help="Optional reference clip for fixed-voice mode (--no-voice_clone); default: model built-in voice.")
    parser.add_argument("--instructions", type=str, default=None,
                        help="Optional voice/delivery instructions passed to Engine.speak.")
    parser.add_argument("--max_seconds", type=float, default=None,
                        help="Optional per-utterance duration cap in seconds (default: engine automatic cap).")
    parser.add_argument("--kv_pages", type=int, default=0,
                        help="KV-cache pages of 128 positions (0 = automatic from batch_size).")
    parser.add_argument("--use_prompt_text", action=argparse.BooleanOptionalAction, default=True,
                        help="Pass dataset prompt_text as reference transcript in --voice_clone mode when present.")
    add_common_args(parser, batch_size=64, voice_clone=False)

    args = parser.parse_args()

    print("*" * 100)
    print(f"Generating TTS with {args.model_id} on {args.dataset_path} / {args.dataset} / {args.split}")
    print("*" * 100)

    main(args)
