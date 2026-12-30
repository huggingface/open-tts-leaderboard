# SPX TTS Mini

[SPX TTS Mini](https://huggingface.co/SurdAI/spx-tts-mini) uses one E06 FP32 checkpoint for English and Mandarin. It synthesizes 24 kHz audio one utterance at a time with SPX TTS Frontend Lite. There is no voice cloning or streaming API in this backend.

## Reproduce the evaluation

Use the repository's setup instructions and a recent Hugging Face Hub CLI with Jobs volume support. Access to the pinned model and [frontend](https://github.com/Surd-AI-Research/spx-tts-frontend-lite/tree/71c951b8c72631b428c32d48b7c298ddf740b2c6) is required. The following commands run locally.

```bash
DRY_RUN=true ONLY_LANGS="en zh" bash spx-tts-mini/submit_jobs.sh
git clone https://github.com/Surd-AI-Research/spx-tts-frontend-lite.git
git -C spx-tts-frontend-lite checkout 71c951b8c72631b428c32d48b7c298ddf740b2c6
python spx-tts-mini/prepare.py --frontend spx-tts-frontend-lite --output spx-input
```

The helper verifies the pinned bundle, replaces the frontend source file that changed, and omits the unused embedded build. It checks the resulting archive and E06 weights. Use Python 3.13 on Linux. Pass `--model-dir` to use an existing download of the pinned model.

Create a dedicated private input bucket and a separate empty private result bucket for each run. Set `SPX_INPUT_BUCKET` and `RESULTS_BUCKET` to the respective names in `owner/name` form. Set `DATASET_NAMESPACE` to the owner of your private Seed-TTS and CV3 copies. This fixed-voice backend uses just the ID and text columns. Keep the original texts and split order.

```bash
hf buckets sync ./spx-input "hf://buckets/${SPX_INPUT_BUCKET}"
```

## Paid runs

Provide a fine-grained token via `SPX_JOBS_TOKEN` locally. It needs Jobs access, read access to the evaluation datasets and input bucket, and write access to the result bucket. Jobs mount inputs read-only. The launcher's token is not sent to the containers. Review your spending limit before running.

```bash
SPX_ALLOW_PAID=yes DRY_RUN=false MAX_EVAL_SAMPLES=8 ONLY_LANGS=en bash spx-tts-mini/submit_jobs.sh
# Switch RESULTS_BUCKET to a fresh private bucket before the full run.
SPX_ALLOW_PAID=yes DRY_RUN=false ONLY_LANGS="en zh" bash spx-tts-mini/submit_jobs.sh
```

Generation uses the default H200 image configuration with two untimed warm-ups. Transcription and English UTMOS use the shared scoring image. Interpret results with care because evaluation prompts were used for development checks.
