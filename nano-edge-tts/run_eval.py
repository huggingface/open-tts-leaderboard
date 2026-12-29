"""
TTS synthesis for the Open TTS Leaderboard (nano-edge-tts-standalone backend, stage 1).

A 3.26M-parameter English model distilled from Kokoro-82M, with its own front end and Kokoro's voices
(https://huggingface.co/drmhse/nano-edge-tts-standalone). Fixed voice, so no stage 3 (SIM).
  --device cuda  (submit_jobs.sh default) --batch_size texts per batch (tts.batch); the front end (text -> phonemes,
                 CPU) runs in --frontend_workers threads, one batch ahead of the GPU. A batch's time is the wall time
                 from waiting for its phonemes to its audio on the CPU, so the sum is the run's generation time.
  --device cpu   one sample at a time on --threads CPU threads (1: RTFx independent of the host)
"""

import argparse
import importlib.util
import os
import sys
import time

# numpy's BLAS (the front end's tagger) defaults to many threads; on small matrices that is ~15x slower (61 vs 4 ms per
# sentence on a 192-core host). Pin it to --threads before numpy loads.
_argv_threads = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--threads=")),
                     sys.argv[sys.argv.index("--threads") + 1] if "--threads" in sys.argv else "1")
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = _argv_threads

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import hf_hub_download
from tqdm import tqdm

from run_eval_utils import (
    add_common_args, load_done_entries, load_tts_dataset, manifest_entry, open_manifest, output_paths,
    pending_batches, print_model_size, print_next_steps, set_seed, warm_up, wav_rel_path, write_entry,
)

SAMPLING_RATE = 24_000
MODEL_FILES = ("nano6.py", "nano6.aew", "nano6.en", "lib/linux-x86_64/libnano6.so", "lib/linux-x86_64/libnano6_cuda.so")


def load_model(model_id, device="cpu"):
    paths = [hf_hub_download(model_id, f) for f in MODEL_FILES]
    spec = importlib.util.spec_from_file_location("nano_tts", paths[0])
    nano_tts = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(nano_tts)
    return nano_tts.load(folder=os.path.dirname(paths[0]), device=device)


def main(args):
    gpu = args.device.startswith("cuda")
    if not gpu and args.device != "cpu":
        raise ValueError("--device is cpu or cuda")
    torch.set_num_threads(args.threads)
    if torch.get_num_threads() != args.threads:
        raise RuntimeError(f"could not set {args.threads} thread(s); torch reports {torch.get_num_threads()}")
    set_seed(args.seed)

    tts = load_model(args.model_id, args.device)
    print(f"Loaded {args.model_id} (voice={args.voice}, device={args.device}, threads={torch.get_num_threads()}, "
          f"batch={args.batch_size})")
    print_model_size(tts)
    lang = args.voice[0]  # a = American, b = British English
    tts("Warm up.", args.voice)  # load the voice and front end before anything is timed

    def synth_one(text):
        start = time.perf_counter()
        audio = tts(text, voice=args.voice, speed=args.speed)
        return audio, time.perf_counter() - start

    def synth_streaming(text, early_stop=False):
        """TTFA probe: first audio is the first block of tts.stream."""
        first, parts = None, []
        for block in tts.stream(text, voice=args.voice, speed=args.speed):
            parts.append(block)
            if first is None:
                first = time.perf_counter()
                if early_stop:
                    break
        audio = np.concatenate(parts) if parts else np.zeros(1, np.float32)
        return audio, first, len(parts)

    paths = output_paths(args)
    model_dir, dataset_dir_name, manifest_path = paths.model_dir, paths.dataset_dir_name, paths.manifest_path
    dataset = load_tts_dataset(args)

    if args.ttfa_probe != 0:
        from ttfa_probe import run_probe, sample_indices
        chunks = []

        def _ttfa_gen(job, early_stop):
            audio, first, n = synth_streaming(job["text"], early_stop)
            chunks.append(n)
            return audio, SAMPLING_RATE, first

        run_probe(
            _ttfa_gen,
            [{"text": dataset[i][args.text_column]} for i in sample_indices(args.ttfa_probe, len(dataset))],
            model_id=args.model_id, dataset_path=args.dataset_path,
            dataset_config=args.dataset, split=args.split,
            out_dir=model_dir, n=args.ttfa_probe,
            extra={"device": args.device, "threads": args.threads, "chunks_per_utterance": chunks},
        )
        return

    done_entries = load_done_entries(manifest_path, args.resume)
    manifest_file = open_manifest(manifest_path, done_entries)

    if gpu:
        generate_batched(args, tts, dataset, done_entries, dataset_dir_name, model_dir, manifest_file, lang)
        manifest_file.close()
        print("Results saved at path:", os.path.abspath(manifest_path))
        print_next_steps(voice_clone=False)
        return

    starts = pending_batches(dataset, 1, done_entries, dataset_dir_name)
    warm_up(lambda batch: [synth_one(t) for t in batch[args.text_column]], dataset, starts, 1, args.warmup_steps)
    set_seed(args.seed)

    for i in tqdm(starts, desc="Generating"):
        sample_id = dataset[i]["id"]
        text = dataset[i][args.text_column]
        rel_path = wav_rel_path(dataset_dir_name, sample_id)
        audio, elapsed = synth_one(text)
        sf.write(os.path.join(model_dir, rel_path), audio, SAMPLING_RATE)
        write_entry(manifest_file, manifest_entry(rel_path, len(audio) / SAMPLING_RATE, elapsed, text))
        manifest_file.flush()

    manifest_file.close()
    print("Results saved at path:", os.path.abspath(manifest_path))
    print_next_steps(voice_clone=False)


def generate_batched(args, tts, dataset, done_entries, dataset_dir_name, model_dir, manifest_file, lang):
    """GPU: batches of --batch_size texts through tts.say; phonemes come from a thread pool one batch ahead."""
    from concurrent.futures import ThreadPoolExecutor

    bs = args.batch_size
    starts = pending_batches(dataset, bs, done_entries, dataset_dir_name)
    pool = ThreadPoolExecutor(args.frontend_workers)
    submit = lambda k: (pool.map(lambda text: tts.phonemize(text, lang), dataset[starts[k]:starts[k] + bs][args.text_column])
                        if k < len(starts) else None)

    def synth(texts, chunks):
        audio = iter(tts.say(sum(chunks, []), [args.voice] * sum(map(len, chunks)), args.speed, args.seed, pcm=True))
        return [np.concatenate([next(audio) for _ in cs]) for cs in chunks]

    for k in range(min(args.warmup_steps, len(starts))):  # untimed; every sample is regenerated below
        batch = dataset[starts[k]:starts[k] + bs]
        synth(batch[args.text_column], list(submit(k)))
    torch.cuda.synchronize()
    set_seed(args.seed)

    ahead = submit(0)
    for k in tqdm(range(len(starts)), desc="Generating"):
        batch = dataset[starts[k]:starts[k] + bs]
        t0 = time.perf_counter()
        chunks = list(ahead)
        ahead = submit(k + 1)  # the next batch's phonemes while the GPU renders this one
        audio = synth(batch[args.text_column], chunks)  # numpy on the CPU: the GPU work is done
        per = (time.perf_counter() - t0) / len(audio)
        for sid, text, y in zip(batch["id"], batch[args.text_column], audio):
            rel_path = wav_rel_path(dataset_dir_name, sid)
            if rel_path in done_entries:
                continue
            sf.write(os.path.join(model_dir, rel_path), y, SAMPLING_RATE)
            write_entry(manifest_file, manifest_entry(rel_path, len(y) / SAMPLING_RATE, per, text))
        manifest_file.flush()
    pool.shutdown()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="drmhse/nano-edge-tts-standalone")
    parser.add_argument("--voice", type=str, default="af_heart",
                        help="A Kokoro-82M English voice: af_*/am_* (American) or bf_*/bm_* (British).")
    parser.add_argument("--speed", type=float, default=1.0, help="Speech speed multiplier.")
    parser.add_argument("--threads", type=int, default=1, help="CPU threads (1 for the leaderboard).")
    parser.add_argument("--frontend_workers", type=int, default=8, help="--device cuda: front-end threads.")
    add_common_args(parser, batch_size=1)
    args = parser.parse_args()
    print("*" * 100)
    print(f"Generating TTS with {args.model_id} on {args.dataset_path} / {args.dataset} / {args.split}")
    print("*" * 100)
    main(args)
