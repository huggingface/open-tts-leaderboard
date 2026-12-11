#!/bin/bash
# HF Jobs TTS eval — Kaji TTS backend (fixed voice → generate → transcribe → UTMOS → score;
# no SIM). English. Runs locally; submits HF Jobs.
# Usage: HF_TOKEN=hf_... bash kaji_tts/submit_jobs.sh ["pujan888/kaji-tts" ...]
# The HF_TOKEN must belong to an account with access to the gated model repo (access is granted automatically after
# accepting the terms on https://huggingface.co/pujan888/kaji-tts).
# Smoke test: MAX_EVAL_SAMPLES=8 bash kaji_tts/submit_jobs.sh
# Shared orchestration (stages 2/3, injection, logging, scoring) lives in scripts/tts_jobs_common.sh.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/tts_jobs_common.sh"

# ── Backend config ───────────────────────────────────────────────────────────
# Stage-1 environment: no Docker Space. GEN_IMAGE and gen_setup live in job_image.sh.
source "${BACKEND_DIR}/job_image.sh"
# onnxruntime intra-op threads (run_eval.py's --threads). 1: the matrices are small, and a fixed count
# keeps RTFx independent of the h200 host's core count.
KAJI_THREADS="${KAJI_THREADS:-1}"
GEN_TIMEOUT="${GEN_TIMEOUT:-2h}"
# gen FLAVOR (h200) is set centrally in tts_jobs_common.sh for RTFx comparability — don't override.
DEFAULT_STAGES="generate transcribe utmos"       # no SIM (fixed voice)
RUN_EVAL_INJECT="$(inject_run_eval)"

# ── One fixed voice: no variants ─────────────────────────────────────────────
resolve_mode() {
    CLONE="false"; VOICE_CLONE_FLAG=""; MODE_SUFFIX=""
    true
}

# English on the leaderboard (the model also speaks Nepali, which no leaderboard dataset covers).
SUPPORTED_LANGUAGES="en"

# ── Stage 1: TTS generation ─────────────────────────────────────────────────
# CPU on the host CPU of the h200 flavor; --device=cpu is enforced inside run_eval.py.
generate_stage() {
    hf jobs run \
        --flavor "${FLAVOR}" --timeout "${GEN_TIMEOUT}" --secrets HF_TOKEN ${NAMESPACE_ARG} \
        --volume "hf://buckets/${RESULTS_BUCKET}:/results" "${GEN_IMAGE}" \
        bash -c "
            ${RUN_EVAL_INJECT}
            $(gen_setup cpu)
            cd /app/kaji_tts && python run_eval.py \
                --model_id=${MODEL_ID} \
                --dataset_path=${DATASET_PATH} \
                --dataset=${DATASET} \
                --split=${SPLIT} \
                --device=cpu \
                --threads=${KAJI_THREADS} \
                --max_eval_samples=${MAX_EVAL_SAMPLES} &&
            mkdir -p /results &&
            cp -r results/${MODEL_SAFE} /results/
        "
}

# ── Models (CLI args override) ───────────────────────────────────────────────
MODEL_CONFIGS=(
    "pujan888/kaji-tts"
)
[[ $# -gt 0 ]] && MODEL_CONFIGS=("$@")

run_pipeline
