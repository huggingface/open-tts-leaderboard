"""English reference-conditioned synthesis with Pikaia-Presto-310M."""

import argparse
import hashlib
import io
import sys
import tempfile
from pathlib import Path

import numpy as np
import run_eval_utils as utils
import soundfile as sf

MODEL = "pikaia-ai/Pikaia-Presto-310M"
RATE = 24000
SOURCE_SHA256 = "e97def1825a9de96ccb41dda3972aee62fb5bbe97fe635b1682b7459711134d8"


def source_digest(root):
    """Check the entire inference source tree before importing model code."""
    h = hashlib.sha256()
    paths = [root / "assets.json", root / "infer.py"]
    paths.extend(sorted((root / "runtime").rglob("*")))
    for path in paths:
        if path.is_file() and path.suffix in {".py", ".dict", ".json"}:
            h.update(path.relative_to(root).as_posix().encode() + b"\0")
            h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def prepare(root, local=None):
    if local is None:
        from huggingface_hub import snapshot_download

        # The leaderboard pins this download via model_revisions.json.
        snapshot_download(
            repo_id=MODEL,
            local_dir=root,
            allow_patterns=[
                "assets.json",
                "infer.py",
                "runtime/*.py",
                "runtime/**/*.py",
                "runtime/*.dict",
                "model.safetensors",
            ],
        )
    else:
        root = local.resolve()
    if source_digest(root) != SOURCE_SHA256:
        raise ValueError(
            "Unexpected Presto inference source. Check the pinned revision."
        )
    sys.path.insert(0, str(root))
    import infer

    if Path(infer.__file__).resolve() != (root / "infer.py").resolve():
        raise RuntimeError("Unexpected inference module")
    return infer


def reference(audio, *, canonicalize=True):
    if not isinstance(audio.get("bytes"), bytes):
        raise TypeError("Expected encoded prompt bytes")
    x, hz = sf.read(io.BytesIO(audio["bytes"]), dtype="float32")
    if (
        x.ndim != 1
        or not 8000 <= hz <= 48000
        or not 0.4 * hz <= len(x) < 60 * hz
        or not np.isfinite(x).all()
        or not x.any()
    ):
        raise ValueError("Invalid mono reference")
    if not canonicalize:
        return x, hz
    buf = io.BytesIO()
    sf.write(buf, x, hz, format="WAV", subtype="PCM_16")
    return sf.read(io.BytesIO(buf.getvalue()), dtype="float32")


def inputs(batch, column, dataset_path):
    canonicalize = dataset_path.split("/")[-1] != "seed_tts_eval"
    return [
        (reference(audio, canonicalize=canonicalize), text)
        for audio, text in zip(batch["prompt_audio"], batch[column], strict=True)
    ]


def evaluate(args, dataset, generate):
    if not len(dataset):
        raise ValueError("No examples")
    names = list(map(str, dataset["id"]))
    if len(set(names)) != len(names) or any(
        not k or "/" in k or "\\" in k or "\0" in k for k in names
    ):
        raise ValueError("Invalid or duplicate example ID")
    paths = utils.output_paths(args, mode_suffix="_voice_clone")
    (Path(paths.output_dir) / "prompts").mkdir(exist_ok=True)
    starts = list(range(0, len(dataset), args.batch_size))

    def call(batch):
        pairs = inputs(batch, args.text_column, args.dataset_path)
        # Keep prompt decoding and file I/O outside the synchronized timer.
        # The public API accepts seekable WAV streams as references.
        requests = []
        for (x, hz), text in pairs:
            wav = io.BytesIO()
            sf.write(wav, x, hz, format="WAV", subtype="FLOAT")
            wav.seek(0)
            requests.append((wav, text))
        waves, info = generate(requests)
        if (
            len(waves) != len(pairs)
            or info["n"] != len(pairs)
            or not np.isfinite(info["elapsed"])
            or info["elapsed"] <= 0
        ):
            raise ValueError("Invalid batch count or timing")
        return pairs, waves, info["elapsed"] / len(pairs)

    utils.warm_up(call, dataset, starts, args.batch_size, steps=args.warmup_steps)
    utils.set_seed(args.seed)
    with utils.open_manifest(paths.manifest_path, {}) as out:
        for start in starts:
            batch = dataset[start : start + args.batch_size]
            pairs, waves, seconds = call(batch)
            for key, ((x, hz), text), wave in zip(
                batch["id"], pairs, waves, strict=True
            ):
                if (
                    wave.ndim != 1
                    or wave.dtype != np.int16
                    or not 256 <= wave.size <= 2812 * 256
                    or wave.size % 256
                    or not wave.any()
                ):
                    raise ValueError("Expected one PCM16 waveform per item")
                rel = utils.wav_rel_path(paths.dataset_dir_name, key)
                prompt = f"{paths.dataset_dir_name}/prompts/prompt_{key}.wav"
                sf.write(Path(paths.model_dir) / rel, wave, RATE, subtype="PCM_16")
                sf.write(Path(paths.model_dir) / prompt, x, hz, subtype="PCM_16")
                utils.write_entry(
                    out,
                    utils.manifest_entry(rel, wave.size / RATE, seconds, text, prompt),
                )
    return Path(paths.manifest_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    utils.add_common_args(parser, batch_size=32, voice_clone=True)
    parser.set_defaults(seed=112186)
    parser.add_argument("--model_id", default=MODEL, choices=[MODEL])
    parser.add_argument("--local_model", type=Path)
    args = parser.parse_args()
    if not args.voice_clone or args.split != "en" or not 1 <= args.batch_size <= 32:
        parser.error("English voice cloning requires a batch size from 1 to 32")
    if args.ttfa_probe or args.resume or args.device not in ("cuda", "cuda:0", "cpu"):
        parser.error(
            "Batch generation only, from the first example, on CPU or CUDA device 0"
        )
    if any(
        "/" in k or "\\" in k or k in (".", "..") for k in (args.dataset, args.split)
    ):
        parser.error("Invalid config or split")
    utils.set_seed(args.seed)
    dataset = utils.load_tts_dataset(
        args, extra_columns=("prompt_audio",), decode_audio=False
    )
    with tempfile.TemporaryDirectory() as tmp:
        infer = prepare(Path(tmp), args.local_model)
        device = "cpu" if args.device == "cpu" else "cuda"
        # load_model verifies the model hash against the pinned assets.json.
        with infer.load_model(device=device, seed=args.seed) as generate:
            print("TTS model size: 0.311B parameters")
            print(evaluate(args, dataset, generate))
    utils.print_next_steps(True)


if __name__ == "__main__":
    main()
