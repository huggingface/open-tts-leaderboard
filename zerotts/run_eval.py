"""
TTS synthesis for the Open TTS Leaderboard (ZeroTTS backend, stage 1).

ZeroTTS (zeroweight-ai/ZeroTTS, MIT) is a Vietnamese zero-shot TTS model (48 kHz) driven through the
`zerotts` package (https://github.com/zeroweight-ai/ZeroTTS). With `device="cuda"` the model and its
speech codec run in PyTorch, each frame as two CUDA graphs over fused Triton kernels, and so does
voice cloning: the PyTorch MOSS-Audio-Tokenizer encoder and ZeroTTS's voice encoder, on the same GPU.

Text normalization is the model's frontend, so it runs inside the timed region:
  * Vietnamese splits: the package's own normalizer (`zerotts.text_norm.normalize_vi_text`: dates,
    times, numbers, units, abbreviations), as the `zerotts say` CLI does by default;
  * English splits: NeMo text normalization (`nemo_text_processing`, English, cased input).
Its grammars are compiled once at load time (cached under `--nemo_cache_dir`), untimed.
The manifest keeps the dataset's original text as the WER reference. `--no-text_norm` turns it off.

Two modes:
  * `--no-voice_clone` (default): every sample is read with one preset voice (`--voice`, default
    `nhatphong`), so no SIM.
  * `--voice_clone`: each sample is cloned from its `prompt_audio`, resampled to 24 kHz and back up
    to 48 kHz first (`prepare_reference`, the package's clone preprocessing). ZeroTTS clones from
    audio alone, so `prompt_text` is unused. The reference encode runs inside the timed region, since it
    is part of producing a cloned utterance, as it is for backends that take the prompt in `generate()`.

Batched (default, `--gen_batch 64`): each `--batch_size` chunk of the split goes through
`ZeroTTS.synthesize_batch`, which generates `--gen_batch` utterances side by side (one CUDA graph
replay per frame for all of them) and refills a finished utterance's place with the next text. The
chunk's whole time — normalization, reference preprocessing and encoding, generation, codec decode —
is divided by its size, as the other batched backends do. Cloning encodes the chunk's references in
one batched pass, with the CPU resampling spread over threads.

`--gen_batch 1`: one `synthesize()` call per sample, timed around each call, re-seeded per sample.
"""

import argparse
import os
import re
import time
from importlib.metadata import version

import numpy as np
import soundfile as sf
import torch
from tqdm import tqdm

from zerotts import ZeroTTS
from concurrent.futures import ThreadPoolExecutor

from zerotts.cloning import prepare_reference
from zerotts.text_norm import normalize_vi_text

from run_eval_utils import (
    add_common_args, load_done_entries, load_tts_dataset, manifest_entry, open_manifest, output_paths,
    pending_batches, print_model_size, print_next_steps, set_seed, warm_up, wav_rel_path, write_entry,
)


_NORMALIZE = None  # the split's text normalizer; inherited by the forked workers

# "a date.It's": a sentence end with its space missing, which NeMo reads as a web address
# ("date dot It quote s"). Lowercase word, then a capitalised word: real addresses rarely look like that.
_MISSING_SPACE = re.compile(r"(?<=[a-z]{2}[.!?])(?=[A-Z][a-z'])")


def _normalize(text):
    return _NORMALIZE(text)


def make_normalizer(args):
    """(normalize one text, normalize a list) for the split's language, or (None, None).

    The list form fans out over a pool of processes forked once the normalizer is built, so
    they inherit it (NeMo's compiled grammars included) rather than rebuilding or unpickling
    it, and only texts cross the process boundary. NeMo holds the GIL, so threads do not help.
    Call this before anything touches CUDA: the workers are forked from this process.
    """
    global _NORMALIZE
    if args.language == "vi":
        _NORMALIZE = normalize_vi_text
    elif args.language == "en":
        import logging

        from nemo_text_processing.text_normalization.normalize import Normalizer

        logging.getLogger("NeMo-text-processing").setLevel(logging.WARNING)
        nemo = Normalizer(input_case="cased", lang="en", cache_dir=args.nemo_cache_dir)
        _NORMALIZE = lambda text: nemo.normalize(_MISSING_SPACE.sub(" ", text), punct_post_process=True)  # noqa: E731
    else:
        return None, None
    if args.gen_batch <= 1 or args.normalize_workers <= 1:
        return _NORMALIZE, lambda texts: [_NORMALIZE(t) for t in texts]
    import multiprocessing as mp

    workers = mp.get_context("fork").Pool(args.normalize_workers)
    return _NORMALIZE, lambda texts: workers.map(_normalize, texts, chunksize=4)


def main(args):
    set_seed(args.seed)
    # Before the model: the normalizer's worker processes are forked here, with no CUDA yet.
    normalize, normalize_many = make_normalizer(args) if args.text_norm else (None, None)

    tts = ZeroTTS.from_pretrained(args.model_id, revision=args.revision, device=args.device)
    if args.voices_dir:
        print("Added voices:", tts.add_voices(args.voices_dir))
    is_cuda = tts.device.startswith("cuda")
    sampling_rate = int(tts.sample_rate)
    # On a torch device the cloner runs in PyTorch on the same GPU (zerotts.torch_cloning).
    cloner = tts.cloner() if args.voice_clone else None
    text_norm = normalize is not None
    cloner_kind = "-" if cloner is None else "torch" if cloner.voice_encoder_sess is None else "onnx"
    print(f"Loaded ZeroTTS {args.model_id} (zerotts {version('zerotts')}, device={tts.device}, "
          f"sample_rate={sampling_rate}, triton={os.environ.get('ZEROTTS_TRITON', '1') != '0'}, "
          f"voice={'clone' if args.voice_clone else args.voice}, "
          f"cloner={cloner_kind}, gen_batch={args.gen_batch}, "
          f"text_norm={text_norm})")
    if tts._torch is not None:
        print_model_size(tts._torch)

    synth_kwargs = dict(
        cfg_scale=args.cfg_scale, audio_temperature=args.audio_temperature, audio_topk=args.audio_topk,
        audio_topp=args.audio_topp, audio_repetition_penalty=args.audio_repetition_penalty,
    )
    fixed_voice = None if args.voice_clone else tts.load_voice(args.voice)

    def synth_one(text, prompt_audio=None):
        """Synthesize one text (cloning from `prompt_audio` if given). Return (1d float32, elapsed_s)."""
        if is_cuda:
            torch.cuda.synchronize()
        start = time.perf_counter()
        if normalize is not None:
            text = normalize(text)
        if prompt_audio is not None:
            wav, _ = prepare_reference(
                np.asarray(prompt_audio["array"], dtype=np.float32), cloner.codec_encoder.sample_rate,
                sample_rate=int(prompt_audio["sampling_rate"]))
            voice, _ = cloner.encode_wav(wav)
        else:
            voice = fixed_voice
        audio = tts.synthesize(text, voice=voice, **synth_kwargs)
        if is_cuda:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        return (audio if audio.size else np.zeros(1, dtype=np.float32)), elapsed

    mode_suffix = "_voice_clone" if args.voice_clone else ""
    paths = output_paths(args, mode_suffix)
    model_dir, dataset_dir_name, output_dir = paths.model_dir, paths.dataset_dir_name, paths.output_dir
    if args.voice_clone:
        os.makedirs(os.path.join(output_dir, "prompts"), exist_ok=True)

    extra = ("prompt_audio",) if args.voice_clone else ()
    dataset = load_tts_dataset(args, extra_columns=extra)

    if args.ttfa_probe != 0:
        raise SystemExit("--ttfa_probe is not implemented for this backend.")

    def batch_prompts(batch):
        return batch["prompt_audio"] if args.voice_clone else [None] * len(batch["id"])

    pool = ThreadPoolExecutor(8)

    def prepare(prompt):
        return prepare_reference(np.asarray(prompt["array"], dtype=np.float32),
                                 cloner.codec_encoder.sample_rate,
                                 sample_rate=int(prompt["sampling_rate"]))[0]

    def synth_chunk(texts, prompts):
        """The batched path: every text of a chunk at once. Return (audios, per-sample seconds)."""
        if is_cuda:
            torch.cuda.synchronize()
        start = time.perf_counter()
        if normalize_many is not None:
            texts = normalize_many(texts)
        if args.voice_clone:
            voices = cloner.encode_wavs(list(pool.map(prepare, prompts)))
        else:
            voices = fixed_voice
        audios = tts.synthesize_batch(
            texts, voice=voices, batch_size=args.gen_batch, seed=args.seed,
            audio_temperature=args.audio_temperature, audio_topk=args.audio_topk,
            audio_topp=args.audio_topp, audio_repetition_penalty=args.audio_repetition_penalty)
        if is_cuda:
            torch.cuda.synchronize()
        per_sample = (time.perf_counter() - start) / len(texts)
        out = []
        for a in audios:
            a = np.asarray(a, dtype=np.float32).reshape(-1)
            out.append(a if a.size else np.zeros(1, dtype=np.float32))
        return out, per_sample

    batched = args.gen_batch > 1
    if batched and args.cfg_scale != 1.0:
        raise SystemExit("--cfg_scale > 1 is not batched; use --gen_batch 1")

    def run_batch(batch):
        if batched:
            return synth_chunk(list(batch[args.text_column]), list(batch_prompts(batch)))
        return [synth_one(t, p) for t, p in zip(batch[args.text_column], batch_prompts(batch))]

    manifest_path = paths.manifest_path
    done_entries = load_done_entries(manifest_path, args.resume)
    manifest_file = open_manifest(manifest_path, done_entries)

    starts = pending_batches(dataset, args.batch_size, done_entries, dataset_dir_name)
    warm_up(run_batch, dataset, starts, args.batch_size, args.warmup_steps)

    for start in tqdm(starts, desc="Generating"):
        batch = dataset[start : start + args.batch_size]
        ids, texts, prompts = list(batch["id"]), list(batch[args.text_column]), list(batch_prompts(batch))
        prompt_rels = []
        for sample_id, prompt in zip(ids, prompts):
            prompt_rel = None
            if prompt is not None:
                # Written before timing (I/O is not generation); stage 3 reads it back for SIM.
                prompt_rel = os.path.join(dataset_dir_name, "prompts", f"prompt_{sample_id}.wav")
                prompt_path = os.path.join(model_dir, prompt_rel)
                if not os.path.exists(prompt_path):
                    sf.write(prompt_path, np.asarray(prompt["array"], dtype=np.float32), prompt["sampling_rate"])
            prompt_rels.append(prompt_rel)
        if batched:
            audios, per_sample = synth_chunk(texts, prompts)
            results = [(a, per_sample) for a in audios]
        else:
            results = []
            for text, prompt in zip(texts, prompts):
                set_seed(args.seed)  # per sample: output independent of order / resume / warm-up
                results.append(synth_one(text, prompt))
        for sample_id, text, prompt_rel, (audio, elapsed) in zip(ids, texts, prompt_rels, results):
            rel_path = wav_rel_path(dataset_dir_name, sample_id)
            sf.write(os.path.join(model_dir, rel_path), audio, sampling_rate)
            write_entry(manifest_file, manifest_entry(rel_path, len(audio) / sampling_rate, elapsed, text, prompt_rel))
        manifest_file.flush()

    manifest_file.close()
    print("Results saved at path:", os.path.abspath(manifest_path))
    print_next_steps(voice_clone=args.voice_clone)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_id", type=str, default="zeroweight-ai/ZeroTTS", help="Model repo id or local dir.")
    parser.add_argument("--revision", type=str, default=None, help="Hub revision to load.")
    parser.add_argument("--voice", type=str, default="nhatphong",
                        help="Preset voice for --no-voice_clone (baotrang, giahuy, hamy, huuduc, kimoanh, "
                             "maichi, nhatphong, quangminh, tiendat).")
    parser.add_argument("--voices_dir", type=str, default=None,
                        help="Extra voice packs (a pack dir, a dir of packs, or a voice zip) for --voice.")
    parser.add_argument("--language", type=str, default=None,
                        help="Language of the split (default: --split): picks the text normalizer.")
    parser.add_argument("--text_norm", action=argparse.BooleanOptionalAction, default=True,
                        help="Normalize the text before synthesis: zerotts' normalizer for vi, NeMo for en.")
    parser.add_argument("--normalize_workers", type=int, default=16,
                        help="Processes normalizing a chunk's texts in the batched path.")
    parser.add_argument("--nemo_cache_dir", type=str, default=os.path.expanduser("~/.cache/nemo_tn"),
                        help="Where NeMo caches its compiled English grammars.")
    # The package's benchmarked sampling defaults.
    parser.add_argument("--cfg_scale", type=float, default=1.0)
    parser.add_argument("--audio_temperature", type=float, default=0.8)
    parser.add_argument("--audio_topk", type=int, default=25)
    parser.add_argument("--audio_topp", type=float, default=0.95)
    parser.add_argument("--audio_repetition_penalty", type=float, default=1.2)
    parser.add_argument("--gen_batch", type=int, default=32,
                        help="Utterances generated side by side (synthesize_batch); 1 = one at a time.")
    add_common_args(parser, batch_size=256, voice_clone=False)
    parser.set_defaults(warmup_steps=1)
    parser.set_defaults(dataset_path="hf-audio/minimax_eval", dataset="tts", split="vi")

    args = parser.parse_args()
    args.language = args.language or args.split

    print("*" * 100)
    print(f"Generating TTS with {args.model_id} on {args.dataset_path} / {args.dataset} / {args.split}")
    print("*" * 100)

    main(args)
