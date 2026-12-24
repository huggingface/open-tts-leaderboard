"""Open TTS Leaderboard stage 1 for stealth-tts (CPU only): one text at a time through the model repo's C++ runtime,
NumPy BLAS capped at --threads. Each row's `time` covers text processing and synthesis; --ttfa_probe streams."""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import soundfile as sf
from threadpoolctl import threadpool_info, threadpool_limits
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from run_eval_utils import (add_common_args, load_done_entries, load_tts_dataset, manifest_entry,  # noqa: E402
                            open_manifest, output_paths, pending_batches, set_seed, warm_up, wav_rel_path, write_entry)

MODEL_ID = "shadow-line/stealth-tts"
# Last Hub revision that ships the prebuilt Linux kernels. Weights and front end match 789f112.
MODEL_REVISION = "5ed777547e5aac8f927d018ce565281fec931c35"


def load(model_id, revision):
    """-> (runtime, text -> token ids, text -> ids of its first 3 words or None, sample rate, parameter count, library path)."""
    from huggingface_hub import snapshot_download
    d = os.path.abspath(model_id) if os.path.isdir(model_id) else snapshot_download(model_id, revision=revision)
    os.environ.update(FE_DATA=f"{d}/fe")
    sys.path.insert(0, f"{d}/engine")
    import torch  # only to read the checkpoint and build the fixed band matrices
    from en_frontend import Frontend
    from native_runtime import NativeRuntime, prebuilt
    ck = torch.load(f"{d}/model.pt", map_location="cpu")
    lib = prebuilt()
    m, fe = NativeRuntime(ck["cfg"], ck["model"]), Frontend()
    lut, vocab = {s: i for i, s in enumerate(ck["src_ids"])}, json.load(open(f"{d}/vocab.json"))["vocab"]
    ids = lambda src: [lut[i] for i in src]
    ph = lambda s: [vocab[c] for c in s if c in vocab]
    to_ids = lambda t: ids([0] + ph("".join(ch.phonemes for ch in fe(t))) + [0])
    prefix = lambda t: (lambda s: None if s is None else ids([0] + ph(s)))(fe.prefix(t, 3))
    return m, to_ids, prefix, ck["cfg"]["sr"], sum(v.numel() for v in ck["model"].values()), lib


def main(a):
    if a.device != "cpu":
        raise ValueError(f"stealth-tts runs on CPU only; got --device={a.device}")
    set_seed(a.seed)
    _blas = threadpool_limits(limits=a.threads)  # noqa: F841 (held for the whole run)
    pools = [p.get("num_threads") for p in threadpool_info() if p.get("user_api") == "blas"]
    if not pools or any(n != a.threads for n in pools):
        raise RuntimeError(f"could not cap NumPy's BLAS pool at {a.threads} thread(s): {pools}")
    m, to_ids, prefix, sr, params, lib = load(a.model_id, a.revision)
    lib_sha = hashlib.sha256(lib.read_bytes()).hexdigest()
    print(f"Loaded {a.model_id}@{a.revision} ({params:,} params, {sr} Hz, BLAS threads {a.threads}, "
          f"C++ runtime {lib.name} sha256 {lib_sha})")
    paths = output_paths(a)
    dataset = load_tts_dataset(a)

    if a.ttfa_probe:
        from ttfa_probe import run_probe, sample_indices

        def stream_gen(job, early_stop):
            first, parts, text = None, [], job["text"]
            for part in m.stream(lambda: to_ids(text), seed=a.seed, prefix=prefix(text)):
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
                         "revision": a.revision, "library": lib.name, "library_sha256": lib_sha})
        return

    done = load_done_entries(paths.manifest_path, a.resume)
    out = open_manifest(paths.manifest_path, done)

    def gen(text):
        t0 = time.perf_counter()
        y = m.infer(to_ids(text), seed=a.seed)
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
