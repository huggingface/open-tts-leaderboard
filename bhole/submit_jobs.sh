#!/bin/bash
# HF Jobs TTS eval — BHOLE backend (fixed voice → generate → transcribe → UTMOS → score; no SIM). English.
# Runs locally; submits HF Jobs. Usage: HF_TOKEN=hf_... bash bhole/submit_jobs.sh ["N0t-Harshil/BHOLE" ...]
# Smoke test: MAX_EVAL_SAMPLES=8 bash bhole/submit_jobs.sh
# Shared orchestration (stages 2/3, injection, logging, scoring) lives in scripts/tts_jobs_common.sh.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/tts_jobs_common.sh"

# ── Backend config ───────────────────────────────────────────────────────────
# No Docker Space: ONNX on CPU, so the public slim Python image plus a few pinned wheels is enough.
GEN_IMAGE="${GEN_IMAGE:-python:3.12-slim}"
GEN_PIP_DEPS="numpy==2.4.2 soundfile==0.13.1 datasets==3.6.0 tqdm==4.70.1 huggingface_hub==0.36.2 onnxruntime==1.20.1"
# gen FLAVOR (h200) is set centrally in tts_jobs_common.sh for RTFx comparability — don't override.
DEFAULT_STAGES="generate transcribe utmos"      # no SIM (fixed voice)
RUN_EVAL_INJECT="$(inject_run_eval)"
SUPPORTED_LANGUAGES="en"

# ── Stage 1: TTS generation (on the host CPU of the h200 flavor, one sample at a time) ──
generate_stage() {
    hf jobs run \
        --flavor "${FLAVOR}" --timeout 2h --secrets HF_TOKEN ${NAMESPACE_ARG} \
        --volume "hf://buckets/${RESULTS_BUCKET}:/results" "${GEN_IMAGE}" \
        bash -c "
            ${RUN_EVAL_INJECT}
            pip install --no-cache-dir -q ${GEN_PIP_DEPS} &&
            cd /app/bhole && python run_eval.py \
                --model_id=${MODEL_ID} \
                --dataset_path=${DATASET_PATH} \
                --dataset=${DATASET} \
                --split=${SPLIT} \
                --device=cpu \
                --max_eval_samples=${MAX_EVAL_SAMPLES} &&
            mkdir -p /results &&
            cp -r results/${MODEL_SAFE} /results/
        "
}

# ── Models: "model_id" (CLI args override) ───────────────────────────────────
MODEL_CONFIGS=("N0t-Harshil/BHOLE")
[[ $# -gt 0 ]] && MODEL_CONFIGS=("$@")

run_pipeline
