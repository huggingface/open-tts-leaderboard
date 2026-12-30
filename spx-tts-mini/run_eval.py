"""Open TTS stage 1 for SurdAI/spx-tts-mini, fixed E06 FP32 in both languages."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

os.environ["HF_ENDPOINT"] = "https://huggingface.co"

from huggingface_hub import hf_hub_download
import soundfile as sf
import torch
from tqdm import tqdm

from run_eval_utils import (
    add_common_args, load_done_entries, load_tts_dataset, manifest_entry, open_manifest,
    output_paths, pending_batches, count_parameters, print_next_steps, set_seed,
    warm_up, wav_rel_path, write_entry,
)

MODEL_ID = "SurdAI/spx-tts-mini"
RUNTIME_SHA256 = "8791bde8d9567d0036f72511decd88588a093dedb9c8fd1ad3deda316b965d56"
WEIGHTS_SHA256 = "22a7ff8d6260c69593ecbb75579fecbed39c05effb024de7d04406cb2f8c6294"


def artifact(name, digest):
    repo = Path(__file__).resolve().parents[1]
    pins = repo / "model_revisions.json"
    if not pins.exists():
        pins = repo / "hf_pin/model_revisions.json"
    revision = json.loads(pins.read_text())[MODEL_ID]
    path = Path(hf_hub_download(MODEL_ID, name, revision=revision, token=False))
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected digest for {name}")
    return path


def load_engine(root, device):
    archive = artifact("spx-tts-mini-runtime.zip", RUNTIME_SHA256)
    weights = artifact("E06.safetensors", WEIGHTS_SHA256)
    with zipfile.ZipFile(archive) as runtime:
        for entry in runtime.infolist():
            if not entry.filename.startswith("w8a8/"):
                runtime.extract(entry, root)
    shutil.copyfile(weights, root / weights.name)
    # The FP32 backend needs only the native text frontend.
    subprocess.run(["cmake", "-S", "spx_tts_frontend", "-B", "spx_tts_frontend/build",
                    "-DCMAKE_BUILD_TYPE=Release", "-DBUILD_TESTING=OFF"], cwd=root, check=True)
    subprocess.run(["cmake", "--build", "spx_tts_frontend/build", "-j", os.getenv("JOBS", "4")],
                   cwd=root, check=True)
    sys.path.insert(0, str(root))
    from spx_tts import MiniTTS
    from spx_tts.threads import inference_threads
    torch.set_num_threads(inference_threads(device))

    print(f"{MODEL_ID} runtime={RUNTIME_SHA256} E06 FP32 on {device}")
    return MiniTTS("E06", device=device, precision="fp32")


def generate(args, engine):
    paths = output_paths(args)
    dataset = load_tts_dataset(args, decode_audio=False)
    device = torch.device(args.device)

    def synth(text):
        return engine.synth(text, lang=args.language)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    print(f"TTS model size: {count_parameters(engine.model) / 1e6:.3f}M parameters")
    if args.ttfa_probe:
        from ttfa_probe import run_probe, sample_indices

        def probe(text):
            audio = synth(text)
            sync()
            # MiniTTS returns the complete waveform, with no earlier playable chunk.
            return audio, engine.sample_rate, None

        texts = [dataset[i][args.text_column] for i in sample_indices(args.ttfa_probe, len(dataset))]
        sync()
        run_probe(
            probe, texts, model_id=args.model_id, dataset_path=args.dataset_path,
            dataset_config=args.dataset, split=args.split, out_dir=paths.model_dir,
            n=args.ttfa_probe, extra={"device": args.device, "voice": "E06", "threads": torch.get_num_threads()},
        )
        return

    done = load_done_entries(paths.manifest_path, args.resume)
    starts = pending_batches(dataset, 1, done, paths.dataset_dir_name)
    warm_up(lambda batch: synth(batch[args.text_column][0]), dataset, starts, 1, args.warmup_steps)
    set_seed(args.seed)
    with open_manifest(paths.manifest_path, done) as manifest:
        for i in tqdm(starts, desc="Generating"):
            row = dataset[i]
            text = row[args.text_column]
            rel = wav_rel_path(paths.dataset_dir_name, row["id"])
            sync()
            start = time.perf_counter()
            audio = synth(text)
            sync()
            elapsed = time.perf_counter() - start
            sf.write(Path(paths.model_dir) / rel, audio, engine.sample_rate, subtype="PCM_16")
            write_entry(manifest, manifest_entry(rel, len(audio) / engine.sample_rate, elapsed, text))
            manifest.flush()
    print("Results saved at path:", os.path.abspath(paths.manifest_path))
    print_next_steps(voice_clone=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_id", choices=[MODEL_ID], default=MODEL_ID)
    parser.add_argument("--language", choices=["en", "zh"])
    add_common_args(parser)
    args = parser.parse_args()
    args.language = args.language or args.split
    if args.language not in ("en", "zh") or (args.split in ("en", "zh") and args.language != args.split):
        parser.error("Expected the matching en or zh language for this split")
    set_seed(args.seed)
    with tempfile.TemporaryDirectory() as tmp, load_engine(Path(tmp), args.device) as engine:
        generate(args, engine)
