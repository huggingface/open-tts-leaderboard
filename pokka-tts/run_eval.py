"""Generate Pokka / Pokka Mini audio (native Rust CUDA or CPU) with a built-in studio voice or zero-shot voice cloning."""

import argparse
import io
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from pokka import PokkaTTS
from tqdm import tqdm

from run_eval_utils import (
    add_common_args,
    load_done_entries,
    load_tts_dataset,
    manifest_entry,
    open_manifest,
    output_paths,
    pending_batches,
    print_next_steps,
    warm_up,
    wav_rel_path,
    write_entry,
)

POKKA_LANGUAGES = (
    "ar", "bn", "cs", "de", "en", "es", "fa", "fr", "hi", "id", "it", "ja", "ko",
    "nl", "pl", "pt", "ru", "sv", "th", "tr", "uk", "ur", "vi", "yue", "zh",
)
MINI_LANGUAGES = (
    "ar", "cs", "de", "en", "es", "fa", "fr", "hi", "it", "ja", "ko", "pt", "ru", "uk", "zh",
)


def decode_prompt_audio(sample):
    audio = sample["prompt_audio"]
    source = io.BytesIO(audio["bytes"]) if audio["bytes"] is not None else audio["path"]
    return sf.read(source, dtype="float32")


def resolve_backend(device):
    if device == "cpu":
        return "cpu"
    if device in ("cuda", "cuda:0"):
        return "cuda"
    if device in ("metal", "mps"):
        return "metal"
    return None


# Built-in studio voice overrides for fixed-voice evaluation (all shipped in bgub/pokka).
# `hi-m`, `ko-f`, and `ja-f` avoid early-EOS / intelligibility regressions seen with the
# default language aliases on those splits (`hi` hits early EOS on ~16% of Pokka 1.0 prompts).
FIXED_VOICE_OVERRIDES = {
    ("pokka", "hi"): "hi-m",
    ("mini", "hi"): "hi-m",
    ("pokka", "ko"): "ko-f",
    ("pokka", "ja"): "ja-f",
}


def main(args):
    if args.variant == "mini" and args.language not in MINI_LANGUAGES:
        raise ValueError(f"Pokka Mini does not support language '{args.language}'")

    backend = resolve_backend(args.device)
    tts = PokkaTTS.from_pretrained(args.model_id, variant=args.variant, backend=backend)
    variety = args.variety or ("en-US" if args.language == "en" else None)
    voice_id = args.voice or FIXED_VOICE_OVERRIDES.get((args.variant, args.language), args.language)
    fixed_voice = None if args.voice_clone else tts.load_voice(voice_id, variety=variety)

    extra = ("prompt_audio",) if args.voice_clone else ()
    data = load_tts_dataset(args, extra, decode_audio=False)

    variant_suffix = "_mini" if args.variant == "mini" else ""
    mode_suffix = f"{variant_suffix}_voice_clone" if args.voice_clone else variant_suffix
    paths = output_paths(args, mode_suffix)

    def resolve_voice(sample):
        if not args.voice_clone:
            return fixed_voice
        ref_wav, ref_sr = decode_prompt_audio(sample)
        return tts.encode_voice(ref_wav, sample_rate=ref_sr)

    if args.ttfa_probe:
        import ttfa_probe

        # Pre-warm lazy frontend assets (including the English heteronym POS tagger)
        # so the first heteronym after ttfa_probe's warmup discard doesn't pay load time.
        if args.language == "en":
            tts.frontend.encode("en", "I read the bass note.", variety=variety)

        indices = ttfa_probe.sample_indices(args.ttfa_probe, len(data))
        jobs = [data[i] for i in indices]

        def probe_one(sample, early_stop=False):
            voice = resolve_voice(sample)
            stream = tts.stream(
                sample[args.text_column],
                lang=args.language,
                voice=voice,
                variety=variety,
                temp=args.temp,
                seed=args.seed,
            )
            chunks = []
            first = None
            try:
                for chunk in stream:
                    if len(chunk) == 0:
                        continue
                    if first is None:
                        first = time.perf_counter()
                        if early_stop:
                            chunks.append(chunk)
                            break
                    chunks.append(chunk)
            finally:
                stream.close()
            audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
            return audio, tts.SAMPLE_RATE, first

        ttfa_probe.run_probe(
            probe_one,
            jobs,
            model_id=args.model_id,
            dataset_path=args.dataset_path,
            dataset_config=args.dataset,
            split=args.split,
            out_dir=paths.model_dir,
            mode_suffix=mode_suffix,
            n=args.ttfa_probe,
            extra={
                "device": args.device,
                "backend": tts.backend,
                "variant": args.variant,
                "language": args.language,
                "variety": variety,
                "temp": args.temp,
                "seed": args.seed,
            },
        )
        return

    def synthesize(sample):
        start = time.perf_counter()
        voice = resolve_voice(sample)
        audio, _ = tts.generate(
            sample[args.text_column],
            lang=args.language,
            voice=voice,
            variety=variety,
            temp=args.temp,
            seed=args.seed,
        )
        return audio, tts.SAMPLE_RATE, time.perf_counter() - start

    done = load_done_entries(paths.manifest_path, args.resume)
    pending = pending_batches(data, 1, done, paths.dataset_dir_name)
    warm_up(
        lambda batch: synthesize({k: v[0] for k, v in batch.items()}),
        data,
        pending,
        1,
        args.warmup_steps,
    )

    root = Path(paths.model_dir)
    if args.voice_clone:
        (Path(paths.output_dir) / "prompts").mkdir(exist_ok=True)

    with open_manifest(paths.manifest_path, done) as manifest:
        for i in tqdm(pending, desc="Generating"):
            sample = data[i]
            audio, rate, seconds = synthesize(sample)
            output = wav_rel_path(paths.dataset_dir_name, sample["id"])
            sf.write(root / output, audio, rate)
            prompt = None
            if args.voice_clone:
                prompt = f"{paths.dataset_dir_name}/prompts/prompt_{sample['id']}.wav"
                sf.write(root / prompt, *decode_prompt_audio(sample))
            write_entry(
                manifest,
                manifest_entry(
                    output,
                    len(audio) / rate,
                    seconds,
                    sample[args.text_column],
                    prompt,
                ),
            )
            manifest.flush()

    print_next_steps(args.voice_clone)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser, voice_clone=False)
    parser.add_argument("--model_id", default="bgub/pokka")
    parser.add_argument("--variant", choices=("pokka", "mini"), default="pokka")
    parser.add_argument("--language", choices=POKKA_LANGUAGES, default="en")
    parser.add_argument("--variety", default=None)
    parser.add_argument("--voice", default=None, help="Override built-in fixed voice id (e.g. 'en-us-f', 'hi-m').")
    parser.add_argument("--temp", type=float, default=0.25)
    parser.set_defaults(seed=470)
    args = parser.parse_args()
    if resolve_backend(args.device) is None:
        parser.error(f"Unsupported --device={args.device!r} (expected 'cuda', 'cuda:0', 'cpu', or 'metal')")
    main(args)
