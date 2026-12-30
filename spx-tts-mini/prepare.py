"""Build the pinned evaluation bundle locally. This script does not start Jobs."""
import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download

MODEL = "SurdAI/spx-tts-mini"
BASE_SHA = "47c26bce37df65c69174cdd886859fd75894cdcdac5d826cdd51c8cb40ed828d"
SOURCE_SHA = "248142f9e38d2db40d83e471416fb081ca1e16fd15e1bdddcc2026a66687e9d9"
RUNTIME_SHA = "e17667f52573adc725bef4e2853c2d6177900c9cb2dd83e847909ebb824b708e"
WEIGHTS_SHA = "22a7ff8d6260c69593ecbb75579fecbed39c05effb024de7d04406cb2f8c6294"


def verify(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Unexpected digest for {path.name}")
    return path


def prepare(frontend, output, model_dir=None):
    revision = json.loads((Path(__file__).resolve().parents[1] / "model_revisions.json").read_text())[MODEL]

    def artifact(name):
        if model_dir:
            return model_dir / name
        return Path(hf_hub_download(MODEL, name, revision=revision, endpoint="https://huggingface.co"))

    source = verify(frontend / "src/main.cpp", SOURCE_SHA)
    weights = verify(artifact("E06.safetensors"), WEIGHTS_SHA)
    base = verify(artifact("spx-tts-mini-runtime.zip"), BASE_SHA)
    output.mkdir(parents=True, exist_ok=False)
    target = output / base.name
    with zipfile.ZipFile(base) as original, zipfile.ZipFile(target, "w") as bundle:
        for entry in original.infolist():
            if entry.filename.startswith("w8a8/"):
                continue
            data = original.read(entry)
            if entry.filename == "spx_tts_frontend/src/main.cpp":
                data = source.read_bytes()
            elif entry.filename == "build.sh":
                data = data.split(b"cmake -S w8a8/host")[0]
            entry.date_time = (2026, 12, 30, 0, 0, 0)
            bundle.writestr(entry, data)
    verify(target, RUNTIME_SHA)
    shutil.copyfile(weights, output / weights.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frontend", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, help="Use a local snapshot of the pinned Hub revision")
    args = parser.parse_args()
    prepare(args.frontend, args.output, args.model_dir)
