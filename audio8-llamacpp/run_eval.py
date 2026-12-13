"""TTFA only, using Edge0's native Audio8 llama.cpp server and F32 bundle.

The batch evaluation in audio8/ uses Transformers. This engine streams mono F32LE
over loopback HTTP, with a different event format from audio.cpp's Preview model.
See https://github.com/Edge0-AI/Audio8_TTS/blob/0f8c4fade0cb14e38fbf737d0488553f16a0d658/guides/llama-cpp.md
"""

import argparse
import base64
import json
import os
from pathlib import Path
import socket
import subprocess
import time

from huggingface_hub import snapshot_download
import numpy as np
import requests

from run_eval_utils import add_common_args, load_tts_dataset
from ttfa_probe import run_probe, sample_indices

MODEL_ID = "Edge0/Audio8-TTS-Realistic-Air"
# The TTFA launcher injects the probe without the quality jobs' Hub pinning hook.
REVISION = "6bf7a980759d8022a66922ee975dab99229a2dd9"
SAMPLE_RATE = 44100
CHUNK_FRAMES = 12
POLICY = "cached_incremental_v1"


def events(response):
    """Edge0 sends one event line and one JSON data line per SSE message."""
    kind = None
    for line in response.iter_lines(chunk_size=None):
        if line.startswith(b"event:"):
            kind = line[6:].strip()
        elif line.startswith(b"data:"):
            data = json.loads(line[5:])
            if kind == b"error":
                raise RuntimeError(data["message"])
            yield kind, data
            kind = None


def decode_pcm(data):
    pcm = np.frombuffer(base64.b64decode(data["pcm_base64"], validate=True), dtype="<f4")
    if pcm.size != data["samples"] or not np.isfinite(pcm).all():
        raise ValueError("Invalid Audio8 PCM")
    return pcm


def read_stream(response):
    stream = events(response)
    kind, start = next(stream, (None, {}))
    if kind != b"start" or (start["format"], start["channels"], start["sample_rate"]) != ("f32le", 1, SAMPLE_RATE):
        raise ValueError(f"Unexpected Audio8 stream header: {start}")

    first = None
    samples = chunks = 0
    for kind, data in stream:
        if kind == b"done":
            check_completion(data, samples, chunks)
            # Drain the HTTP response before reusing the single-generation server.
            if next(stream, None) is not None:
                raise ValueError("Unexpected event after Audio8 completion")
            return samples / SAMPLE_RATE, first, chunks
        if kind != b"audio" or data["offset_samples"] != samples:
            raise ValueError("Unexpected event or discontinuous Audio8 stream")
        pcm = decode_pcm(data)
        if pcm.size and first is None:
            first = time.perf_counter()
        samples += pcm.size
        chunks += 1
    raise ValueError("Audio8 stream ended without a done event")


def check_completion(data, samples, chunks):
    if data["stop_reason"] != "eos" or data["streaming_decode_policy"] != POLICY:
        raise ValueError(f"Unexpected Audio8 completion: {data}")
    expected = (SAMPLE_RATE, samples, samples, chunks)
    actual = (data["sample_rate"], data["samples"], data["delivered_samples"], data["delivered_chunks"])
    if not samples or actual != expected:
        raise ValueError(f"Incomplete Audio8 stream: {data}")


def wait_ready(server, url):
    for _ in range(120):
        if server.poll() is not None:
            raise RuntimeError(f"llama-server exited with code {server.returncode}")
        try:
            if requests.get(url + "/health", timeout=2).ok:
                return
        except requests.ConnectionError:
            pass
        time.sleep(1)
    raise TimeoutError("Audio8 server did not become ready")


def synthesize(session, url, body):
    # The previous HTTP connection can close just before Edge0 releases its slot.
    # A 429 rejects the request before generation. Count the wait in TTFA.
    for attempt in range(2):
        with session.post(url + "/audio8/stream", json=body, stream=True, timeout=600) as response:
            if response.status_code == 429 and attempt == 0:
                time.sleep(0.01)
                continue
            response.raise_for_status()
            return read_stream(response)


def probe(args, texts, threads, url, session):
    chunks = []

    def generate(text):
        body = {"model": "audio8", "input": text, "seed": args.seed, "chunk_frames": CHUNK_FRAMES}
        duration, first, count = synthesize(session, url, body)
        chunks.append(count)
        return duration, first

    for _ in range(args.warmup_steps):
        generate("This is a warm-up sentence for the streaming engine.")
    chunks.clear()
    run_probe(
        generate, texts, model_id=args.model_id, dataset_path=args.dataset_path,
        dataset_config=args.dataset, split=args.split, n=args.ttfa_probe,
        out_dir=os.path.join("results", args.model_id.replace("/", "-")),
        extra={
            "engine": "llama.cpp", "revision": REVISION, "device": args.device,
            "server_threads": threads, "voice_clone": False, "seed": args.seed,
            "sample_rate": SAMPLE_RATE, "chunk_frames": CHUNK_FRAMES,
            "streaming_decode_policy": POLICY, "chunks_per_utterance": chunks,
            "first_audio": "first non-empty decoded F32LE PCM over loopback HTTP",
        },
    )


def server_command(args, bundle, threads):
    command = ["llama-server", "--audio8-model-dir", str(bundle), "--host", "127.0.0.1",
               "--port", str(args.port), "--threads", str(threads)]
    if args.device != "cpu":
        command += ["--gpu-layers", "99", "--codec-gpu"]
    return command


def main(args):
    if args.device not in ("cpu", "cuda", "cuda:0"):
        raise SystemExit("Audio8 supports CPU or one visible CUDA device.")
    if not args.ttfa_probe or args.voice_clone:
        raise SystemExit("Audio8 llama.cpp requires --ttfa_probe and the default voice.")
    dataset = load_tts_dataset(args, decode_audio=False)
    texts = [dataset[i][args.text_column] for i in sample_indices(args.ttfa_probe, len(dataset))]
    root = snapshot_download(args.model_id, revision=REVISION, allow_patterns="llama-cpp/*")
    bundle = Path(root) / "llama-cpp"
    subprocess.run(["sha256sum", "--check", "SHA256SUMS"], cwd=bundle, check=True)

    cpu = args.device == "cpu"
    threads = min(16, int(os.environ.get("OMP_NUM_THREADS", 4))) if cpu else 4
    command = server_command(args, bundle, threads)
    # Avoid accepting /health from an existing server while ours loads the model.
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", args.port))
    with subprocess.Popen(command) as server, requests.Session() as session:
        try:
            url = f"http://127.0.0.1:{args.port}"
            wait_ready(server, url)
            probe(args, texts, threads, url, session)
        finally:
            server.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_common_args(parser, voice_clone=False)
    parser.set_defaults(dataset_path="hf-audio/cv3_eval", dataset="zero_shot")
    parser.add_argument("--model_id", choices=[MODEL_ID], default=MODEL_ID)
    parser.add_argument("--port", type=int, default=8080)
    main(parser.parse_args())
