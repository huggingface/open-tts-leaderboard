# Kaji TTS backend

Evaluates [pujan888/kaji-tts](https://huggingface.co/pujan888/kaji-tts): a 1,185,229-parameter Nepali + English
text-to-speech model with one fixed male voice (24 kHz). CPU-only, ONNX (`onnxruntime` + NumPy), no espeak-ng, no torch.

- Stages: `generate`, `transcribe`, `utmos` (no SIM: fixed voice, no cloning).
- Languages on the leaderboard: `en` and `ne` (Higgs-Multilingual-Eval).
- Gated repo, access granted automatically: `HF_TOKEN` must belong to an account that accepted the terms.
- Threads: 1 (`KAJI_THREADS`), so RTFx does not depend on the host's core count.

Smoke test from the repo root:

```bash
PYTHONPATH=scripts python kaji_tts/run_eval.py --model_id pujan888/kaji-tts \
    --dataset_path hf-audio/minimax_eval --dataset tts --split en --device cpu --max_eval_samples 6
```

Full run: `HF_TOKEN=hf_... bash kaji_tts/submit_jobs.sh`
