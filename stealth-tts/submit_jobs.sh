#!/bin/bash
# HF Jobs TTS eval — stealth-tts backend (fixed voice → generate → transcribe → utmos → score; no SIM).
# Runs locally; submits HF Jobs. Usage: HF_TOKEN=hf_... bash stealth-tts/submit_jobs.sh [model_id ...]
# Smoke test: MAX_EVAL_SAMPLES=8 ONLY_LANGS=en bash stealth-tts/submit_jobs.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/tts_jobs_common.sh"

# ── Backend config ───────────────────────────────────────────────────────────
source "${BACKEND_DIR}/job_image.sh"
# NumPy BLAS threads. 1: the model card's setting, and RTFx independent of the h200 host's core count.
STEALTH_THREADS="${STEALTH_THREADS:-1}"
GEN_TIMEOUT="${GEN_TIMEOUT:-2h}"                 # a 0.1M model takes minutes per split; a hang must not burn H200 hours
# gen FLAVOR (h200) is set centrally in tts_jobs_common.sh for RTFx comparability — don't override.
DEFAULT_STAGES="generate transcribe utmos"       # no SIM (fixed voice)
RUN_EVAL_INJECT="$(inject_run_eval)"
SUPPORTED_LANGUAGES="en"

# ── Stage 1: TTS generation, one sample at a time on the host CPU of the h200 flavor (run_eval.py refuses a GPU).
# The job pip-installs stealth-tts==0.1.0; that package loads the prebuilt Linux C++ kernels. ──
generate_stage() {
    hf jobs run \
        --flavor "${FLAVOR}" --timeout "${GEN_TIMEOUT}" --secrets HF_TOKEN ${NAMESPACE_ARG} \
        --volume "hf://buckets/${RESULTS_BUCKET}:/results" "${GEN_IMAGE}" \
        bash -c "
            ${RUN_EVAL_INJECT}
            $(gen_setup cpu)
            cd /app/stealth-tts && python run_eval.py \
                --model_id=${MODEL_ID} \
                --dataset_path=${DATASET_PATH} \
                --dataset=${DATASET} \
                --split=${SPLIT} \
                --device=cpu \
                --threads=${STEALTH_THREADS} \
                --max_eval_samples=${MAX_EVAL_SAMPLES} &&
            mkdir -p /results &&
            cp -r results/${MODEL_SAFE} /results/
        "
}

MODEL_CONFIGS=("shadow-line/stealth-tts")
[[ $# -gt 0 ]] && MODEL_CONFIGS=("$@")

run_pipeline
