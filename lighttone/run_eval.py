"""Public preset inference for LightTone v3.2 Nano. No enrollment modules needed."""

import argparse
import hashlib
import re
import sys
import time
from pathlib import Path

import soundfile as sf
from english import normalize_english
from run_eval_utils import (
    add_common_args,
    load_done_entries,
    load_tts_dataset,
    manifest_entry,
    open_manifest,
    output_paths,
    pending_batches,
    set_seed,
    wav_rel_path,
    write_entry,
)

MODEL_ID = "LightTone/LightTone-TTS-v3.2-Nano"
REVISION = "e3e3a7b0791f1c1d9acf5a102f10b0907b72b9f2"


PRESETS = {"en": "ja-f", "ko": "stuart_bell", "ja": "en-m"}
BATCH_SIZE = 32

# Only used if the published front end rejects a Korean utterance.
# Preserve the unmodified dataset text in the manifest for scoring.
LETTERS = dict(
    zip(
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
        (
            "에이 비 씨 디 이 에프 지 에이치 아이 제이 케이 엘 엠 엔 오 피 큐 알 에스 티 유 브이 더블유 엑스 와이 제트"
        ).split(),
    )
)


def spell_acronyms(text):
    return re.sub(r"(?<![A-Za-z])[A-Z]{2,}(?![A-Za-z])", lambda m: "".join(LETTERS[c] for c in m[0]), text)


def korean_segments(text):
    """Route mixed Latin words to the public English front end, retaining Korean particles."""
    # Conventional spoken forms for common metric unit symbols after a number.
    units = {
        "mm": "밀리미터",
        "cm": "센티미터",
        "m": "미터",
        "km": "킬로미터",
        "mg": "밀리그램",
        "g": "그램",
        "kg": "킬로그램",
        "ml": "밀리리터",
        "l": "리터",
    }
    text = re.sub(r"(?<=\d)\s*(?:mm|cm|km|mg|kg|ml|m|g|l)(?![a-zA-Z])", lambda m: units[m[0].strip()], text)
    parts = re.split(r"([A-Za-z]+(?:[ '-][A-Za-z]+)*)", text)
    chunks = []
    for j, part in enumerate(parts):
        if not part:
            continue
        if not any(c.isalnum() for c in part):
            if chunks:
                chunks[-1][1] += part
            continue
        chunks.append(["en" if j % 2 else "ko", part])
    return chunks


def reading_segments(text, lang, frontend):
    """Check the public frontend inside the timer, without touching the scoring reference."""
    if lang == "en":
        return [(lang, normalize_english(text))]
    if lang != "ko":
        return [(lang, text)]
    try:
        frontend(text, lang)
        return [(lang, text)]
    except ValueError as exc:
        if "unsupported Korean symbol" not in str(exc):
            raise
    expanded = spell_acronyms(text)
    if expanded != text:
        try:
            frontend(expanded, lang)
            return [(lang, expanded)]
        except ValueError as exc:
            if "unsupported Korean symbol" not in str(exc):
                raise
    return korean_segments(expanded)


def _korean_ids(text):
    # Worker imports only the released vocabulary and native frontend.
    from frontend import tokens, N

    return encode_parts(text, "ko", lambda s, l: [N, *tokens(s, l), N + 1])


def encode_parts(text, lang, frontend):
    # Reuse the validated Korean sequence only within this utterance.
    encoded = {}

    def check(s, l):
        encoded[l, s] = frontend(s, l)

    pieces = reading_segments(text, lang, check)
    return [(l, encoded[l, s] if (l, s) in encoded else frontend(s, l)) for l, s in pieces]


def prepare_korean(model):
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    import os

    pool = ProcessPoolExecutor(
        max_workers=min(6, len(os.sched_getaffinity(0))), mp_context=mp.get_context("spawn")
    )
    model.ko_pool = pool


def synthesize(args):
    if args.ttfa_probe:
        raise ValueError("This backend implements offline inference only")
    if args.model_id != MODEL_ID:
        raise ValueError("Unexpected model")
    if args.split not in ("en", "ja", "ko"):
        raise ValueError("Expected en, ja or ko")
    if args.local_snapshot:
        root = Path(args.local_snapshot).resolve()
    else:
        from huggingface_hub import snapshot_download

        root = Path(
            snapshot_download(
                args.model_id,
                revision=REVISION,
                local_dir="lt_snapshot",
                allow_patterns=[
                    "*.py",
                    "model.json",
                    "SHA256SUMS",
                    "assets/*",
                    "onnx/*",
                    f"voices/{PRESETS[args.split]}.ltv",
                ],
            )
        )
    for line in (root / "SHA256SUMS").read_text().splitlines():
        relative = line[66:]
        fname = (root / relative).resolve()
        if not fname.is_relative_to(root):
            raise ValueError("Invalid file path")
        if fname.is_file() and hashlib.sha256(fname.read_bytes()).hexdigest() != line[:64]:
            raise ValueError(relative)
    sys.path.insert(0, str(root))
    if not args.device.startswith("cuda"):
        raise ValueError("Use CUDA for the batched evaluation")
    if not 1 <= args.batch_size <= 32:
        raise ValueError("Batch size must be in 1..32")
    import torch
    from batch_engine import BatchNano, synthesize_batch

    model = BatchNano(root=root, backend="ort", device=args.device)
    preset = PRESETS[args.split]
    voice = model.preset(preset)
    model._flow(voice)
    if args.split == "ko":
        prepare_korean(model)
    print("MODEL", args.model_id, REVISION, torch.cuda.get_device_name(), preset, args.batch_size, flush=True)
    dataset = load_tts_dataset(args)
    paths = output_paths(args)
    done = load_done_entries(paths.manifest_path, args.resume)
    bs = args.batch_size
    pending = pending_batches(dataset, bs, done, paths.dataset_dir_name)

    def generate(start):
        ids = range(start, min(start + bs, len(dataset)))
        batch = [(dataset[i][args.text_column], args.seed + i) for i in ids]
        torch.cuda.synchronize(args.device)
        t = time.perf_counter()
        audios = synthesize_batch(model, voice, reading_segments, args.split, batch, bs)
        torch.cuda.synchronize(args.device)
        elapsed = time.perf_counter() - t
        if len(audios) != len(batch):
            raise ValueError("Incomplete batch")
        return audios, elapsed / len(audios)

    set_seed(args.seed)
    for start in pending[: args.warmup_steps]:
        generate(start)
    set_seed(args.seed)
    with open_manifest(paths.manifest_path, done) as manifest:
        for start in pending:
            audios, elapsed = generate(start)
            for i, audio in enumerate(audios, start):
                item = dataset[i]
                rel = wav_rel_path(paths.dataset_dir_name, item["id"])
                if rel in done:
                    continue
                dst = Path(paths.model_dir) / rel
                if not dst.resolve().is_relative_to(Path(paths.output_dir).resolve()):
                    raise ValueError("Unsafe sample path")
                sf.write(dst, audio, 44100, subtype="PCM_16")
                write_entry(manifest, manifest_entry(rel, len(audio) / 44100, elapsed, item[args.text_column]))
            manifest.flush()
            print("progress", args.split, start + len(audios), len(dataset), flush=True)
    if hasattr(model, "ko_pool"):
        model.ko_pool.shutdown()
    print("DONE", args.split, len(dataset), paths.manifest_path, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    add_common_args(p, batch_size=BATCH_SIZE)
    p.add_argument("--model_id", default=MODEL_ID)
    p.add_argument("--local_snapshot")
    synthesize(p.parse_args())
