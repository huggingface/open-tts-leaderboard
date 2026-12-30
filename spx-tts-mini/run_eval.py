"""Open TTS stage 1 for SurdAI/spx-tts-mini, fixed E06 FP32 in both languages."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

os.environ["HF_ENDPOINT"] = "https://huggingface.co"

import soundfile as sf
import torch
from tqdm import tqdm

from run_eval_utils import (
    add_common_args, load_done_entries, load_tts_dataset, manifest_entry, open_manifest,
    output_paths, pending_batches, count_parameters, print_next_steps, set_seed,
    warm_up, wav_rel_path, write_entry,
)

MODEL_ID = "SurdAI/spx-tts-mini"
RUNTIME_SHA256 = "e17667f52573adc725bef4e2853c2d6177900c9cb2dd83e847909ebb824b708e"


def load_engine(root, device):
    mount = Path(os.environ["SPX_MODEL_DIR"])
    archive = mount / "spx-tts-mini-runtime.zip"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != RUNTIME_SHA256:
        raise ValueError("Unrecognized SPX runtime archive")
    with zipfile.ZipFile(archive) as runtime:
        runtime.extractall(root)
    weights = mount / "E06.safetensors"
    shutil.copyfile(weights, root / "E06.safetensors")
    subprocess.run(["bash", "build.sh"], cwd=root, check=True)
    sys.path.insert(0, str(root))
    from spx_tts import MiniTTS

    print(f"{MODEL_ID} runtime={RUNTIME_SHA256} E06 FP32 on {device}")
    return MiniTTS("E06", device=device, precision="fp32")


def generate(args, engine):
    paths = output_paths(args)
    dataset = load_tts_dataset(args, decode_audio=False)
    done = load_done_entries(paths.manifest_path, args.resume)
    starts = pending_batches(dataset, 1, done, paths.dataset_dir_name)
    device = torch.device(args.device)

    def synth(text):
        return engine.synth(text, lang=args.language)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    print(f"TTS model size: {count_parameters(engine.model) / 1e6:.3f}M parameters")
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
    if args.ttfa_probe:
        parser.error("The released MiniTTS API returns full utterances only")
    torch.set_num_threads(1)
    set_seed(args.seed)
    with tempfile.TemporaryDirectory() as tmp, load_engine(Path(tmp), args.device) as engine:
        generate(args, engine)
