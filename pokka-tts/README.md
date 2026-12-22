# Pokka 1.0 & Pokka Mini

Evaluates [Pokka (`bgub/pokka`, `pokka-q8`, 421M, 25 languages)](https://huggingface.co/bgub/pokka) and
[Pokka Mini (`bgub/pokka`, `pokka-mini-q8`, 120M w/ Vocos, 15 languages)](https://huggingface.co/bgub/pokka)
using the unified native Rust CUDA & CPU runtime (`pokka-tts`, Apache-2.0, ungated).

Preview the splits, then run an 8-sample smoke test in a scratch bucket:

```bash
DRY_RUN=true bash pokka-tts/submit_jobs.sh
export RESULTS_BUCKET=your-namespace/your-scratch-bucket
ONLY_DATASETS=minimax ONLY_LANGS=en MAX_EVAL_SAMPLES=8 bash pokka-tts/submit_jobs.sh "bgub/pokka mini"
```

Run the full evaluation for both variants in fixed-voice and zero-shot voice-cloning modes:

```bash
bash pokka-tts/submit_jobs.sh
VOICE_CLONE=true bash pokka-tts/submit_jobs.sh
```

To run a single variant only, pass `"bgub/pokka pokka"` or `"bgub/pokka mini"`.
Pokka Mini outputs use the `_mini` variant suffix (`_mini_voice_clone` when cloning), so both variants
coexist under `results/bgub-pokka/`.

Stage 1 uses the public `python:3.12` image and installs `pokka-tts[cjk]` (no custom Docker Space needed).
RTFx includes Mimi voice-encoder prompt processing when `VOICE_CLONE=true` and excludes model loading,
warm-up, and WAV writes.

For a local smoke test:

```bash
HF_PIN_FILE="$PWD/model_revisions.json" PYTHONPATH=scripts/hf_pin:scripts \
  python pokka-tts/run_eval.py --variant mini --dataset_path hf-audio/minimax_eval \
  --dataset tts --split en --language en --max_eval_samples 8
```

Add `--voice_clone` for zero-shot voice cloning, or `--device=cpu` for CPU. For English streaming TTFA on HF Jobs:

```bash
bash submit_ttfa_jobs.sh pokka pokka-mini                # A100 GPU (native Rust CUDA)
TTFA_DEVICE=cpu bash submit_ttfa_jobs.sh pokka pokka-mini # CPU (AVX-512 VNNI / AVX2)
```
