"""Generate NeuTTS Mini 1 TR audio on CPU with a fixed Turkish voice or a prompt per utterance.

Uses the Turkish fine-tune ekremcet/neutts-mini-1-tr (https://huggingface.co/ekremcet/neutts-mini-1-tr)
with its patched Turkish-enabled `neutts` v2 wheel (`language="tr"`). Because the wheel's bundled
built-in voices do not include a Turkish speaker, fixed-voice mode pre-encodes the model repo's
held-out Turkish reference clip (`samples/ahenk_f022_ref1.wav`, Apache-2.0) into a temporary `.mtv`
voice file once outside the timed loop and reloads it per utterance, mirroring built-in speakers in
`neutts-mini/run_eval.py`. In `--voice_clone` mode, each utterance's `prompt_audio` / `prompt_text`
is encoded inside the timed region.
"""

import argparse
import io
import tempfile
import time
from contextlib import closing
from pathlib import Path

import numpy as np
import soundfile as sf
from huggingface_hub import snapshot_download
from neutts import NeuTTSMini
from tqdm import tqdm

from run_eval_utils import (
    add_common_args, load_done_entries, load_tts_dataset, manifest_entry, open_manifest,
    output_paths, pending_batches, print_next_steps, warm_up, wav_rel_path, write_entry,
)

FIXED_SPEAKER = "default_tr"
DEFAULT_FIXED_REF = "samples/ahenk_f022_ref1.wav"
DEFAULT_FIXED_REF_TEXT = "Bu yazma kenarını dün akşam bitirdim. İğne oyası sabır istiyor, herkes yapamıyor."


def prompt_audio(sample):
    audio = sample["prompt_audio"]
    source = io.BytesIO(audio["bytes"]) if audio["bytes"] is not None else audio["path"]
    return sf.read(source, dtype="float32")


def main(args):
    patterns = ["config.json", NeuTTSMini.BACKBONE_FILE, NeuTTSMini.DECODER_FILE, NeuTTSMini.ENCODER_FILE]
    if not args.voice_clone:
        patterns.append(args.fixed_ref)
    folder = snapshot_download(args.model_id, allow_patterns=patterns)
    extra = ("prompt_audio", "prompt_text") if args.voice_clone else ()
    data = load_tts_dataset(args, extra, decode_audio=False)
    suffix = "_voice_clone" if args.voice_clone else ""
    paths = output_paths(args, suffix)

    def new_engine():
        return NeuTTSMini(folder, language=args.language, seed=args.seed, n_threads=args.threads,
                          neural_engine="off", watermark=False, telemetry=False)

    with tempfile.TemporaryDirectory() as tmpdir:
        fixed_mtv = None
        if not args.voice_clone:
            ref_wav = Path(folder) / args.fixed_ref
            if not ref_wav.is_file():
                raise FileNotFoundError(f"Fixed reference clip not found: {ref_wav}")
            fixed_mtv = str(Path(tmpdir) / f"{FIXED_SPEAKER}.mtv")
            # Pre-encode the fixed Turkish reference once, outside the timed region.
            with closing(new_engine()) as engine:
                engine.add_voice(FIXED_SPEAKER, str(ref_wav), args.fixed_ref_text,
                                 language=args.language, save_as=fixed_mtv)

        def generate(engine, sample, stream=False, early_stop=False):
            if args.voice_clone:
                speaker = "reference"
                engine.add_voice(speaker, prompt_audio(sample), sample["prompt_text"], language=args.language)
            else:
                speaker = FIXED_SPEAKER
            text = sample[args.text_column]
            if not stream:
                return engine.infer(text, speaker=speaker, language=args.language), None
            chunks = []
            for chunk in engine.infer_stream(text, speaker=speaker, language=args.language):
                if not chunks:
                    first = time.perf_counter()
                chunks.append(chunk)
                if early_stop:
                    break
            if not chunks:
                raise RuntimeError("No audio returned by NeuTTS Mini TR")
            return np.concatenate(chunks), first

        if args.ttfa_probe:
            from ttfa_probe import run_probe, sample_indices

            with closing(new_engine()) as engine:
                if not args.voice_clone:
                    engine.add_voice(FIXED_SPEAKER, fixed_mtv, args.fixed_ref_text, language=args.language)

                def probe(sample, early_stop):
                    audio, first = generate(engine, sample, stream=True, early_stop=early_stop)
                    return audio, engine.sample_rate, first

                run_probe(probe, [data[i] for i in sample_indices(args.ttfa_probe, len(data))],
                          model_id=args.model_id, dataset_path=args.dataset_path, dataset_config=args.dataset,
                          split=args.split, out_dir=paths.model_dir, mode_suffix=suffix, n=args.ttfa_probe,
                          extra={"device": "cpu", "language": args.language, "threads": args.threads, "seed": args.seed})
            return

        # Reset the engine and seed per utterance, including on resume. In fixed-voice mode, load the
        # pre-encoded .mtv outside the timer; in voice-clone mode, time voice creation + synthesis.
        def synthesize(sample):
            with closing(new_engine()) as engine:
                if not args.voice_clone:
                    engine.add_voice(FIXED_SPEAKER, fixed_mtv, args.fixed_ref_text, language=args.language)
                start = time.perf_counter()
                audio, _ = generate(engine, sample)
                return audio, engine.sample_rate, time.perf_counter() - start

        done = load_done_entries(paths.manifest_path, args.resume)
        pending = pending_batches(data, 1, done, paths.dataset_dir_name)
        warm_up(lambda batch: synthesize({k: v[0] for k, v in batch.items()}),
                data, pending, 1, args.warmup_steps)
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
                    sf.write(root / prompt, *prompt_audio(sample))
                write_entry(manifest, manifest_entry(output, len(audio) / rate, seconds,
                                                     sample[args.text_column], prompt))
                manifest.flush()
        print_next_steps(args.voice_clone)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_args(parser, voice_clone=False)
    parser.add_argument("--model_id", default="ekremcet/neutts-mini-1-tr")
    parser.add_argument("--language", choices=("tr",), default="tr")
    parser.add_argument("--fixed_ref", default=DEFAULT_FIXED_REF,
                        help="Repo-relative reference WAV used when --voice_clone is off.")
    parser.add_argument("--fixed_ref_text", default=DEFAULT_FIXED_REF_TEXT,
                        help="Exact transcript of --fixed_ref.")
    parser.add_argument("--threads", type=int, default=4)
    parser.set_defaults(seed=0, device="cpu")
    args = parser.parse_args()
    if args.device != "cpu":
        parser.error("NeuTTS Mini 1 TR requires --device=cpu")
    main(args)
