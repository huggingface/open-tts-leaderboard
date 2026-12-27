"""
TTS synthesis for the Open TTS Leaderboard (VoXtream3 backend, stage 1).

VoXtream3 (herimor/voxtream3) is a zero-shot, full-stream TTS model in 80 languages: an
autoregressive transformer over the frames of the Mimi codec (24 kHz, one 80 ms frame per step),
loaded in-process with the `voxtream` package (https://github.com/herimor/voxtream). It reads the
text through the front end of its language, so the language of the split is passed to it
(`--language`); the prompt is audio only, its transcript is not used.

Voice cloning (`--voice_clone`) speaks each sample in the voice of its `prompt_audio`, which is
encoded inside the timed call; outputs get a `_voice_clone` suffix. The default
(`--no-voice_clone`) uses one built-in voice per language, or the clip given with
`--prompt_audio_path`: for English the example voice the package carries
(`assets/audio/english_<voice>.flac`), for the other languages the one the demo offers
(`<language>/<voice>.flac` of herimor/voxtream3-prompts). A built-in voice is encoded once, before
the timed loop, as the demo ships its voices encoded; SIM is skipped.

Batched generation. On a GPU a minibatch of `--batch_size` texts (default 32) is generated together
by `voxtream.batch.BatchSpeechGenerator`: one frame loop for all of them, each text with its own
prompt and its own random generator. The whole call is timed (text front end, prompt encoding in
voice-clone mode, the frames, Mimi decoding), and per-sample time = batch time / batch size. Mimi
decodes every frame as it is generated, with its streaming decoder, as the streaming path does.
With `--batch_size=1`, on the CPU, or with a `voxtream` release that has no `voxtream.batch`, the
texts are synthesized one at a time with `SpeechGenerator.generate_stream()`.

The model streams: `generate_stream()` yields the audio frame by frame, and `--ttfa_probe` drives
it one request at a time and takes the time of the first frame. On a GPU the transformers run in
PyTorch with CUDA graphs; with `--device=cpu` they run through llama.cpp (the q8_0 GGUF files of
the model repo) on `--threads` threads.
"""

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from tqdm import tqdm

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
    warm_up,
    write_entry,
)

# Dataset language code -> the code VoXtream3 lists the language under, where they differ.
LANGUAGE_CODES = {"zh": "cmn"}

# The built-in voices of the demo: <language>/<male|female>.flac for each of the 80 languages.
VOICES_REPO = "herimor/voxtream3-prompts"
# The built-in voices that come with the `voxtream` package instead: the English example voices of
# its README, which the streaming (TTFA) evaluation runs with as well.
PACKAGE_VOICES = {"en": "assets/audio/english_{voice}.flac"}


def main(args):
    # The generator picks its device itself (CUDA when there is one), so a CPU run hides the GPUs
    # before torch is imported; torch and voxtream are imported here for that reason.
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    import torch

    from voxtream.config import SpeechGeneratorConfig
    from voxtream.generator import SpeechGenerator
    from voxtream.resources import find_file
    from voxtream.utils.generator import set_seed

    on_gpu = args.device != "cpu"
    if on_gpu:
        if not torch.cuda.is_available():
            raise RuntimeError(f"--device={args.device}, but CUDA is not available (use --device=cpu).")
        if ":" in args.device:
            torch.cuda.set_device(args.device)

    # The generator config of the package (sampling, guidance, text front ends), as the model card
    # runs it; only the model repo and the CPU threads come from the command line.
    with open(find_file(args.config)) as f:
        config = SpeechGeneratorConfig(**json.load(f))
    with open(find_file("configs/speaking_rate.json")) as f:
        spk_rate_config = json.load(f)
    config.model_repo = args.model_id
    if not on_gpu:
        # --threads (default 8: one per vCPU of `cpu-upgrade`, the CPU flavor of the leaderboard).
        # With --threads=0: the job's CPU quota (OMP_NUM_THREADS, which submit_ttfa_jobs.sh sets
        # from the cgroup), else the config's own count.
        quota = int(os.environ.get("OMP_NUM_THREADS") or 0)
        config.cpu_threads = args.threads or quota or config.cpu_threads

    set_seed(args.seed)
    generator = SpeechGenerator(config, spk_rate_config)
    sampling_rate = config.mimi_sr
    threads = config.cpu_threads
    backend = "PyTorch, CUDA graphs" if on_gpu else (
        f"llama.cpp GGUF, {threads} threads" if generator.gguf else f"PyTorch CPU, {threads} threads"
    )

    # Batched generation: on a GPU, for the eval loop (the TTFA probe is one request at a time).
    BatchSpeechGenerator = None
    if on_gpu and args.batch_size > 1 and args.ttfa_probe == 0:
        try:
            from voxtream.batch import BatchSpeechGenerator
        except ImportError:
            print("WARNING: this `voxtream` release has no `voxtream.batch`: generating one text at a time "
                  "(RTFx is then that of batch size 1).")
    engine = None
    if BatchSpeechGenerator is not None:
        engine = BatchSpeechGenerator(
            generator,
            batch_size=args.batch_size,
            speaker_batch_size=args.speaker_batch_size,
        )
        backend += f", batches of {args.batch_size}, streaming Mimi decode"

    language = args.language or args.split
    language = LANGUAGE_CODES.get(language, language)
    if language not in generator.languages:
        raise ValueError(
            f"{args.model_id} has no language {language!r} (split {args.split!r}); it has: "
            + ", ".join(sorted(generator.languages))
        )
    print(f"Loaded {args.model_id} ({backend}; sr={sampling_rate}, language={language}, "
          f"voice_clone={args.voice_clone})")

    # The model, the Mimi codec it decodes with and the speaker encoder of the prompt.
    try:
        print_model_size(generator.model, generator.mimi, generator.ctx.spk_enc)
    except Exception as e:
        print(f"Could not determine model size: {e}")

    # Layout: results/<model_safe>/MODEL_<safe>_DATASET_<dsid>.jsonl + <dsid>/output_<id>.wav.
    # Manifest paths are relative to model_dir so later stages resolve them wherever it is copied.
    # Keep the two modes' audio separate so voice-clone and built-in-voice runs don't overwrite.
    mode_suffix = "_voice_clone" if args.voice_clone else ""
    paths = output_paths(args, mode_suffix)
    model_dir, dataset_dir_name, output_dir = paths.model_dir, paths.dataset_dir_name, paths.output_dir

    # ── Voice ────────────────────────────────────────────────────────────────
    # Built-in-voice mode: one prompt for the whole split, encoded here (Mimi codes + speaker
    # embedding) and handed to every generation.
    fixed_prompt_path, fixed_prompt_encoding = None, None
    if not args.voice_clone:
        if args.prompt_audio_path:
            fixed_prompt_path = Path(args.prompt_audio_path)
        elif language in PACKAGE_VOICES:
            fixed_prompt_path = Path(find_file(PACKAGE_VOICES[language].format(voice=args.voice)))
        else:
            from huggingface_hub import hf_hub_download

            fixed_prompt_path = Path(
                hf_hub_download(VOICES_REPO, f"{language}/{args.voice}.flac", repo_type="dataset")
            )
        fixed_prompt_encoding = generator.encode_prompt(fixed_prompt_path)
        print(f"Built-in voice: {fixed_prompt_path}")

    def write_prompt(prompt_audio, path):
        """Write a dataset `prompt_audio` to a wav (`generate_stream` takes the prompt as a file)."""
        if not os.path.exists(path):
            sf.write(path, np.asarray(prompt_audio["array"], dtype=np.float32), prompt_audio["sampling_rate"])

    def synthesize(text, prompt_path, on_first_frame=None, early_stop=False):
        """One utterance as a 1-D float32 array, and how many frames the stream yielded."""
        # Re-seed per sample so generation is reproducible regardless of the order of the samples.
        set_seed(args.seed)
        stream = generator.generate_stream(
            prompt_audio_path=Path(prompt_path),
            text=text,
            language=language,
            # None in voice-clone mode: the prompt is then encoded by this call
            prompt_encoding=fixed_prompt_encoding,
        )
        frames = []
        for frame, _ in stream:
            if not frames and on_first_frame is not None:
                on_first_frame()
            frames.append(np.asarray(frame, dtype=np.float32).reshape(-1))
            if early_stop:
                break
        stream.close()
        audio = np.concatenate(frames) if frames else np.zeros(0, dtype=np.float32)
        return audio, len(frames)

    def generate_tts(batch):
        """Synthesize a minibatch - together with the batch engine, else one utterance at a time -
        and time the whole call for RTFx."""
        texts_to_generate = list(batch[args.text_column])
        minibatch_size = len(texts_to_generate)

        # Write the cloning prompts to wavs BEFORE timing (I/O is not generation). They go under
        # `results/` so stage 3 can read them back to score speaker similarity.
        if args.voice_clone:
            prompt_rel_paths, prompt_full_paths = [], []
            for sample_id, prompt_audio in zip(batch["id"], batch["prompt_audio"]):
                prel = os.path.join(dataset_dir_name, "prompts", f"prompt_{sample_id}.wav")
                ppath = os.path.join(model_dir, prel)
                write_prompt(prompt_audio, ppath)
                prompt_rel_paths.append(prel)
                prompt_full_paths.append(ppath)
        else:
            prompt_rel_paths = [None] * minibatch_size
            prompt_full_paths = [fixed_prompt_path] * minibatch_size

        # START TIMING (TTS generation for the whole minibatch: text front end, prompt encoding in
        # voice-clone mode, generation and Mimi decoding). The audio comes back as NumPy arrays, so
        # the GPU work of the minibatch is finished when the call returns.
        if on_gpu:
            torch.cuda.synchronize()
        start = time.perf_counter()

        if engine is not None:
            # Every utterance draws from a random generator of its own, seeded with --seed, so its
            # noise does not depend on the order of the samples.
            wavs = engine.generate(
                texts_to_generate,
                # the prompts are read and encoded by this call in voice-clone mode
                prompt_audio_paths=prompt_full_paths if args.voice_clone else None,
                prompt_encodings=None if args.voice_clone else [fixed_prompt_encoding] * minibatch_size,
                languages=language,
                seed=args.seed,
            )
        else:
            wavs = [synthesize(text, prompt_path)[0] for text, prompt_path in zip(texts_to_generate, prompt_full_paths)]

        # END TIMING
        if on_gpu:
            torch.cuda.synchronize()
        runtime = time.perf_counter() - start
        # per-sample generation time (RTFx is aggregated over the whole set at scoring time)
        batch["generation_time_s"] = minibatch_size * [runtime / minibatch_size]

        gen_paths, audio_length_s = [], []
        for audio, sample_id in zip(wavs, batch["id"]):
            if len(audio) == 0:
                # no frame at all: keep a readable (silent) file for the later stages
                print(f"WARNING: no audio generated for sample {sample_id}; writing 0.1 s of silence.")
                audio = np.zeros(sampling_rate // 10, dtype=np.float32)
            # Store the path relative to model_dir (the manifest's dir); write to the full path.
            rel_path = os.path.join(dataset_dir_name, f"output_{sample_id}.wav")
            sf.write(os.path.join(model_dir, rel_path), audio, sampling_rate)
            gen_paths.append(rel_path)
            audio_length_s.append(len(audio) / sampling_rate)

        batch["gen_audio_filepath"] = gen_paths
        batch["prompt_audio_filepath"] = prompt_rel_paths
        batch["audio_length_s"] = audio_length_s
        batch["references"] = list(batch[args.text_column])  # raw; normalized at scoring time
        return batch

    # For voice cloning also keep the reference `prompt_audio` (the prompt's transcript is not used).
    dataset = load_tts_dataset(args, extra_columns=("prompt_audio",) if args.voice_clone else ())
    if args.voice_clone:
        os.makedirs(os.path.join(output_dir, "prompts"), exist_ok=True)

    # ── TTFA probe: one request at a time, timestamping the first frame of generate_stream(); ──
    # writes only a JSON sidecar. Prompt clips go to a temp dir so the results tree is untouched.
    # 0 = off; N > 0 = N evenly spaced samples; N < 0 = the whole split (see scripts/ttfa_probe.py).
    if args.ttfa_probe != 0:
        # Imported lazily: ttfa_probe.py is only injected by submit_ttfa_jobs.sh.
        from ttfa_probe import run_probe, sample_indices

        prompt_dir = tempfile.mkdtemp(prefix="ttfa_prompts_")
        jobs = []
        for i in sample_indices(args.ttfa_probe, len(dataset)):
            row = dataset[i]
            job = {"text": row[args.text_column], "prompt_path": fixed_prompt_path}
            if args.voice_clone:
                # written before the clock starts; encoding the prompt stays inside it
                job["prompt_path"] = os.path.join(prompt_dir, f"prompt_{i}.wav")
                write_prompt(row["prompt_audio"], job["prompt_path"])
            jobs.append(job)

        # Untimed generations first (CUDA graph capture, the front end of the language), as in the eval.
        for job in jobs[: args.warmup_steps]:
            synthesize(job["text"], job["prompt_path"])

        frame_counts = []  # frames per utterance

        def _gen(job, early_stop):
            """One generation, as in the eval, timestamping the first frame."""
            first = []
            audio, num_frames = synthesize(
                job["text"], job["prompt_path"],
                on_first_frame=lambda: first.append(time.perf_counter()), early_stop=early_stop,
            )
            frame_counts.append(num_frames)
            if not num_frames:
                return np.zeros(1, dtype=np.float32), sampling_rate, None
            return audio, sampling_rate, first[0]

        run_probe(
            _gen, jobs,
            model_id=args.model_id, dataset_path=args.dataset_path,
            dataset_config=args.dataset, split=args.split,
            out_dir=model_dir, mode_suffix=mode_suffix, n=args.ttfa_probe,
            # chunks_per_utterance distinguishes "no incremental output" (1 chunk) from late delivery.
            extra={"device": args.device, "backend": backend,
                   "note": f"driven at batch size 1, generate_stream(); one chunk is one "
                           f"{config.mimi_frame_ms} ms Mimi frame",
                   "chunks_per_utterance": frame_counts},
        )
        return

    manifest_path = paths.manifest_path
    done_entries = load_done_entries(manifest_path, args.resume)
    manifest_file = open_manifest(manifest_path, done_entries)

    starts = pending_batches(dataset, args.batch_size, done_entries, dataset_dir_name)
    # Untimed: CUDA graph capture, the front end of the language. Whole minibatches with the batch
    # engine (its graphs are those of a batch), single samples when the texts go one at a time.
    warm_up(generate_tts, dataset, starts, args.batch_size if engine is not None else 1, args.warmup_steps)

    # ── Main loop: TTS → write JSONL, one batch at a time ───────────────────
    total_audio_s, total_time_s = 0.0, 0.0
    for batch_start in tqdm(starts, desc="Generating"):
        batch = generate_tts(dataset[batch_start : batch_start + args.batch_size])

        # Append each sample to the JSONL immediately. `pred_text` is filled by stage 2 (ASR);
        # `sim` by stage 3 (speaker similarity, voice-clone only).
        for afp, ppath, alen, gtime, ref in zip(
            batch["gen_audio_filepath"], batch["prompt_audio_filepath"], batch["audio_length_s"],
            batch["generation_time_s"], batch["references"],
        ):
            if afp in done_entries:
                continue
            write_entry(manifest_file, manifest_entry(afp, alen, gtime, ref, ppath if args.voice_clone else None))
            total_audio_s += alen
            total_time_s += gtime
        manifest_file.flush()

    manifest_file.close()
    if total_time_s:
        print(f"Generated {total_audio_s:.1f} s of audio in {total_time_s:.1f} s (RTFx {total_audio_s / total_time_s:.2f})")
    print("Results saved at path:", os.path.abspath(manifest_path))
    print_next_steps(args.voice_clone)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_common_args(parser, batch_size=32, voice_clone=False)

    parser.add_argument(
        "--model_id",
        type=str,
        default="herimor/voxtream3",
        help="VoXtream3 model repo on the Hub (or a local directory with the same files).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/generator.json",
        help="Generator config: a file of the `voxtream` package (default: the VoXtream3 config) or a path.",
    )
    parser.add_argument(
        "--language",
        type=str,
        default=None,
        help="Language of the texts, by the dataset's code (en, zh, de, ...). Default: the split name.",
    )
    parser.add_argument(
        "--voice",
        type=str,
        default="male",
        choices=["male", "female"],
        help="--no-voice_clone only: which built-in voice of the language to speak with "
             "(English: the example voice of the package; other languages: herimor/voxtream3-prompts).",
    )
    parser.add_argument(
        "--prompt_audio_path",
        type=str,
        default=None,
        help="--no-voice_clone only: use this clip as the fixed voice instead of the built-in one.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=8,
        help="--device=cpu only: CPU threads. Default 8, one per vCPU of the leaderboard's CPU flavor "
             "(0 = OMP_NUM_THREADS, else the generator config's `cpu_threads`).",
    )
    parser.add_argument(
        "--speaker_batch_size",
        type=int,
        default=16,
        help="Batched voice cloning only: prompts the speaker encoder takes together, each repeated up "
             "to the length of the longest (1 = every prompt alone, as the streaming path does).",
    )

    args = parser.parse_args()

    print("*" * 100)
    print(f"Generating TTS with {args.model_id} on {args.dataset_path} / {args.dataset} / {args.split}")
    print("*" * 100)

    main(args)
