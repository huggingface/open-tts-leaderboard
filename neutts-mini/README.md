# NeuTTS Mini 1

Accept the [model terms](https://huggingface.co/neuphonic/neutts-mini-1) and set
`HF_TOKEN` to a token with read access to the model and evaluation datasets.
Run from the repository root with the leaderboard launcher dependencies installed.

Preview the splits, then run an eight-sample smoke test in your scratch bucket.

```bash
DRY_RUN=true bash neutts-mini/submit_jobs.sh
export RESULTS_BUCKET=your-namespace/your-scratch-bucket
ONLY_DATASETS=minimax ONLY_LANGS=en MAX_EVAL_SAMPLES=8 bash neutts-mini/submit_jobs.sh
```

Run the complete evaluation in each mode.

```bash
bash neutts-mini/submit_jobs.sh
VOICE_CLONE=true bash neutts-mini/submit_jobs.sh
```

The default H200 host runs the native engine on four CPU threads. RTFx includes
prompt processing for cloning and excludes loading, warm-up and file writes.
English uses British date and time readings. Watermarking is disabled. The
launcher includes Korean KOMOS and skips text-only datasets for cloning.

For a local run, install the versions in [job_image.sh](job_image.sh) in a
Python 3.12 environment. Use the repository pin when downloading the model.

```bash
HF_PIN_FILE="$PWD/model_revisions.json" PYTHONPATH=scripts/hf_pin:scripts \
  python neutts-mini/run_eval.py --dataset_path hf-audio/minimax_eval \
  --dataset tts --split ja --language ja --max_eval_samples 8
```

Add `--voice_clone` for prompt conditioning. For English streaming latency on
HF Jobs, run `TTFA_DEVICE=cpu bash submit_ttfa_jobs.sh neutts-mini`.
