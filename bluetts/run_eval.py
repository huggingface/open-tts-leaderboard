"""
TTS synthesis for the Open TTS Leaderboard (BlueTTS backend, stage 1).

BlueV3 v3.0.1 (https://huggingface.co/notmax123/BlueV3-onnx) is a multilingual zero-shot flow-matching TTS
(Hebrew, English, German, Spanish, Italian, Russian, Yiddish; 44.1 kHz mono) run with ONNX Runtime through the
`blue-onnx` PyPI package. The settings are the ones the bundle ships: 8 Euler steps, CFG 4.0, speed 1.0.

Text: the package's own front end (number/date normalizer, G2P, sentences packed into chunks of at most 300
tokens), the same calls as `BlueTTS.synthesize`; it is part of the timed generation. The chunks of a minibatch
then go through `TextToSpeech.batch` together, and each text's chunks are joined with the bundle's 0.1 s of
silence. Batched rows are padded to the longest one, so each is cut to its own number of latent frames.

Voice: a preset voice JSON (default `noa`, the package's default), or with --voice_clone the voice of each
sample's prompt clip (`BlueTTS.voice_from_wav`; no transcript needed), whose encoding is timed as well.

Timing: `InferenceSession.run` is synchronous, also under the CUDA EP (outputs are on the host when it returns),
so `time.perf_counter()` around the minibatch is the full latency.
"""

import argparse
import os
import tempfile
import time

import numpy as np
import onnxruntime as ort
import soundfile as sf
from blue_onnx import (
    BlueTTS, Style, _strip_tags_keep_spans, chunk_text, latent_frames_for_duration, limit_peak,
    prepare_text_for_synthesis, tag_latin_runs,
)
from huggingface_hub import snapshot_download
from tqdm import tqdm

from run_eval_utils import (
    add_common_args, load_done_entries, load_tts_dataset, manifest_entry, open_manifest, output_paths,
    pending_batches, print_next_steps, set_seed, warm_up, wav_rel_path, write_entry,
)

LANGUAGES = ("he", "en", "de", "es", "it", "ru", "yi")


def load_model(args):
    """BlueTTS on the requested device; stops if ONNX Runtime silently fell back to the CPU."""
    bundle = snapshot_download(args.model_id, allow_patterns=["onnx/*", "voices/*", "frontend/*"])
    providers = None  # the package's CPU default
    if args.device.startswith("cuda"):
        ort.preload_dlls()  # CUDA / cuDNN from the nvidia-* wheels (see job_image.sh)
        # HEURISTIC, not the default EXHAUSTIVE: every batch has a new length, and EXHAUSTIVE re-benchmarks
        # each convolution for each new shape inside the timed loop.
        providers = [
            ("CUDAExecutionProvider", {"device_id": int(args.device.partition(":")[2] or 0),
                                       "cudnn_conv_algo_search": "HEURISTIC"}),
            "CPUExecutionProvider",
        ]
    tts = BlueTTS(onnx_dir=os.path.join(bundle, "onnx"), style_json=os.path.join(bundle, "voices", f"{args.voice}.json"),
                  providers=providers)
    for name in ("dp_ort", "text_enc_ort", "vector_est_ort", "vocoder_ort"):
        active = getattr(tts.tts, name).get_providers()
        print(f"  {name}: providers={active}")
        if providers and active[0] != "CUDAExecutionProvider":
            raise SystemExit(f"{name} fell back to {active}: the CUDA EP did not load.")
    return tts


def main(args):
    set_seed(args.seed)  # the package samples the flow's initial noise with numpy
    blue = load_model(args)
    tts = blue.tts
    sampling_rate = blue.sample_rate
    settings = tts.release["inference"]  # the bundle's own operating point, as BlueTTS.synthesize reads it
    steps, cfg_scale = int(settings["steps"]), float(settings["cfg_scale"])
    gap = np.zeros(int(settings["join_silence_s"] * sampling_rate), dtype=np.float32)
    print(f"Loaded {args.model_id} ({tts.release['model']}, {sampling_rate} Hz) lang={args.lang} "
          f"voice={'cloned' if args.voice_clone else args.voice} steps={steps} cfg={cfg_scale}")

    mode_suffix = "_voice_clone" if args.voice_clone else ""
    paths = output_paths(args, mode_suffix)
    model_dir, dataset_dir_name = paths.model_dir, paths.dataset_dir_name
    if args.voice_clone:
        os.makedirs(os.path.join(paths.output_dir, "prompts"), exist_ok=True)

    def text_chunks(text):
        """The text part of `BlueTTS.synthesize`: normalize, phonemize, split into chunks (phoneme strings)."""
        text = tag_latin_runs(prepare_text_for_synthesis(text, lang=args.lang, mark_slow=False), args.lang)
        phonemes, in_span = _strip_tags_keep_spans(tts.g2p.phonemize(text, lang=args.lang), args.lang)
        return chunk_text(phonemes, fits=tts._chunk_fits(args.lang), in_span=in_span)

    def write_prompt(prompt_audio, prompt_path):
        sf.write(prompt_path, np.asarray(prompt_audio["array"], dtype=np.float32), prompt_audio["sampling_rate"])

    def generate_tts(batch):
        """Synthesize speech for a minibatch of target texts; time the batch generation for RTFx."""
        texts, ids = list(batch[args.text_column]), list(batch["id"])
        prompts = [None] * len(ids)
        if args.voice_clone:  # files written before timing (I/O is not generation)
            prompts = [os.path.join(dataset_dir_name, "prompts", f"prompt_{i}.wav") for i in ids]
            for audio, prompt in zip(batch["prompt_audio"], prompts):
                write_prompt(audio, os.path.join(model_dir, prompt))

        # START TIMING
        start = time.perf_counter()
        styles = [blue.voice_from_wav(os.path.join(model_dir, p)) if p else blue.style for p in prompts]
        rows = [(i, chunk) for i, text in enumerate(texts) for chunk in text_chunks(text)]
        audios = [[] for _ in texts]
        for r in range(0, len(rows), args.batch_size):
            part = rows[r : r + args.batch_size]
            picked = [styles[i] for i, _ in part]
            style = Style(np.concatenate([s.ttl for s in picked]), np.concatenate([s.dp for s in picked]),
                          model=picked[0].model, speed_scale=[(s.speed_scale or [None])[0] for s in picked])
            wavs, durations = tts.batch([chunk for _, chunk in part], [args.lang] * len(part), style, steps,
                                        cfg_scale=cfg_scale, text_is_phonemes=True)
            for (i, _), wav, duration in zip(part, wavs, durations):
                n_frames = latent_frames_for_duration(float(duration), sampling_rate, tts.base_chunk_size,
                                                      tts.chunk_compress_factor)
                wav = wav[: n_frames * tts.base_chunk_size * tts.chunk_compress_factor]
                audios[i] += [gap, wav] if audios[i] else [wav]
        audios = [limit_peak(np.concatenate(a)) if a else gap for a in audios]
        runtime = time.perf_counter() - start
        # END TIMING

        entries = []
        for sample_id, text, audio, prompt in zip(ids, texts, audios, prompts):
            rel_path = wav_rel_path(dataset_dir_name, sample_id)
            sf.write(os.path.join(model_dir, rel_path), audio, sampling_rate)
            # per-sample generation time (RTFx is aggregated over the whole set at scoring time)
            entries.append(manifest_entry(rel_path, len(audio) / sampling_rate, runtime / len(ids), text, prompt))
        return entries

    dataset = load_tts_dataset(args, extra_columns=("prompt_audio",) if args.voice_clone else ())

    # ── TTFA probe: one request at a time through BlueTTS.stream, which yields one chunk per sentence. ──
    # Writes only a JSON sidecar. 0 = off; N > 0 = N evenly spaced samples; N < 0 = the whole split.
    if args.ttfa_probe != 0:
        from ttfa_probe import run_probe, sample_indices  # injected only by submit_ttfa_jobs.sh

        prompt_path = os.path.join(tempfile.mkdtemp(prefix="ttfa_"), "prompt.wav")

        def gen(row, early_stop):
            first, chunks, style = None, [], None
            if args.voice_clone:
                write_prompt(row["prompt_audio"], prompt_path)
                style = blue.voice_from_wav(prompt_path)
            for chunk in blue.stream(row[args.text_column], lang=args.lang, style=style):
                first = first or time.perf_counter()
                chunks.append(chunk)
                if early_stop:
                    break
            return np.concatenate(chunks), sampling_rate, first

        run_probe(
            gen, [dataset[i] for i in sample_indices(args.ttfa_probe, len(dataset))],
            model_id=args.model_id, dataset_path=args.dataset_path, dataset_config=args.dataset, split=args.split,
            out_dir=model_dir, mode_suffix=mode_suffix, n=args.ttfa_probe,
            extra={"device": args.device, "voice": args.voice, "note": "BlueTTS.stream, one chunk per sentence"},
        )
        return

    done_entries = load_done_entries(paths.manifest_path, args.resume)
    manifest_file = open_manifest(paths.manifest_path, done_entries)

    starts = pending_batches(dataset, args.batch_size, done_entries, dataset_dir_name)
    warm_up(generate_tts, dataset, starts, args.batch_size, args.warmup_steps)
    set_seed(args.seed)  # so warm-up does not shift the noise of the timed run

    # ── Main loop: TTS → write JSONL, one batch at a time ───────────────────
    for batch_start in tqdm(starts, desc="Generating"):
        for entry in generate_tts(dataset[batch_start : batch_start + args.batch_size]):
            write_entry(manifest_file, entry)
        manifest_file.flush()

    manifest_file.close()
    print("Results saved at path:", os.path.abspath(paths.manifest_path))
    print_next_steps(args.voice_clone)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="notmax123/BlueV3-onnx", help="BlueV3 ONNX bundle on the Hub.")
    parser.add_argument("--voice", type=str, default="noa", help="Preset voice: a file name in the bundle's voices/.")
    parser.add_argument("--lang", type=str, default="en", choices=LANGUAGES, help="Language of the texts.")
    add_common_args(parser, batch_size=32, voice_clone=False)
    args = parser.parse_args()

    print("*" * 100)
    print(f"Generating TTS with {args.model_id} on {args.dataset_path} / {args.dataset} / {args.split}")
    print("*" * 100)

    main(args)
