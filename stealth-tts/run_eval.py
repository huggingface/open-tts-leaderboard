"""Open TTS Leaderboard stage 1 for stealth-tts (CPU only): one text at a time through the
pip package stealth-tts, NumPy BLAS capped at --threads. Each row's `time` covers text processing
and synthesis; --ttfa_probe streams."""
import argparse
import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from threadpoolctl import threadpool_info, threadpool_limits
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from run_eval_utils import (add_common_args, load_done_entries, load_tts_dataset, manifest_entry,  # noqa: E402
                            open_manifest, output_paths, pending_batches, set_seed, warm_up, wav_rel_path, write_entry)

MODEL_ID = "shadow-line/stealth-tts"
# Same weights as 789f112. The runtime now comes from the pinned pip package, not from Hub engine files.
MODEL_REVISION = "e77cf19a9a6b8afd74b004438934ff88ec1fdf4b"


def load(model_id, revision):
    """-> (StealthTTS, sample rate, parameter count, library path or None, package version)."""
    import stealth_tts
    from stealth_tts import StealthTTS

    tts = StealthTTS(revision=revision) if model_id == MODEL_ID else StealthTTS(model_dir=model_id, revision=revision)
    if tts.runtime != "native":
        raise RuntimeError("stealth-tts eval requires the packaged Linux C++ runtime")
    engine = Path(stealth_tts.__file__).resolve().parent / "engine"
    sys.path.insert(0, str(engine))
    from native_runtime import prebuilt
    lib = prebuilt()
    import torch
    ck = torch.load(tts.model_dir / "model.pt", map_location="cpu")
    params = sum(v.numel() for v in ck["model"].values())
    return tts, tts.sample_rate, params, lib, stealth_tts.__version__


def main(a):
    if a.device != "cpu":
        raise ValueError(f"stealth-tts runs on CPU only; got --device={a.device}")
    set_seed(a.seed)
    _blas = threadpool_limits(limits=a.threads)  # noqa: F841 (held for the whole run)
    pools = [p.get("num_threads") for p in threadpool_info() if p.get("user_api") == "blas"]
    if not pools or any(n != a.threads for n in pools):
        raise RuntimeError(f"could not cap NumPy's BLAS pool at {a.threads} thread(s): {pools}")
    tts, sr, params, lib, version = load(a.model_id, a.revision)
    lib_sha = hashlib.sha256(lib.read_bytes()).hexdigest()
    print(f"Loaded {a.model_id}@{a.revision} ({params:,} params, {sr} Hz, BLAS threads {a.threads}, "
          f"stealth-tts {version}, C++ runtime {lib.name} sha256 {lib_sha})")
    paths = output_paths(a)
    dataset = load_tts_dataset(a)

    if a.ttfa_probe:
        from ttfa_probe import run_probe, sample_indices

        def stream_gen(job, early_stop):
            first, parts, text = None, [], job["text"]
            for part in tts.stream(text, seed=a.seed):
                parts.append(part)
                if first is None:
                    first = time.perf_counter()
                    if early_stop:
                        break
            return np.concatenate(parts), sr, first

        run_probe(stream_gen, [{"text": dataset[i][a.text_column]} for i in sample_indices(a.ttfa_probe, len(dataset))],
                  model_id=a.model_id, dataset_path=a.dataset_path, dataset_config=a.dataset, split=a.split,
                  out_dir=paths.model_dir, n=a.ttfa_probe,
                  extra={"device": "cpu", "runtime": "native (libkernels)", "threads": a.threads,
                         "revision": a.revision, "package": f"stealth-tts=={version}",
                         "library": lib.name, "library_sha256": lib_sha})
        return

    done = load_done_entries(paths.manifest_path, a.resume)
    out = open_manifest(paths.manifest_path, done)

    def gen(text):
        t0 = time.perf_counter()
        y = tts(text, seed=a.seed)
        return y, time.perf_counter() - t0

    starts = pending_batches(dataset, 1, done, paths.dataset_dir_name)
    warm_up(lambda b: [gen(t) for t in b[a.text_column]], dataset, starts, 1, a.warmup_steps)
    set_seed(a.seed)
    for i in tqdm(starts, desc="Generating"):
        rel = wav_rel_path(paths.dataset_dir_name, dataset[i]["id"])
        text = dataset[i][a.text_column]
        y, elapsed = gen(text)
        sf.write(os.path.join(paths.model_dir, rel), np.clip(y, -1, 1), sr)
        write_entry(out, manifest_entry(rel, len(y) / sr, elapsed, text))
        out.flush()
    out.close()
    print("Results saved at path:", os.path.abspath(paths.manifest_path))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", default=MODEL_ID)
    ap.add_argument("--revision", default=MODEL_REVISION)
    ap.add_argument("--threads", type=int, default=1, help="NumPy BLAS threads (threadpoolctl)")
    add_common_args(ap)
    ap.set_defaults(device="cpu")
    main(ap.parse_args())
