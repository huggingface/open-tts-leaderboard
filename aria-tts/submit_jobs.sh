#!/bin/bash
# HF Jobs TTS eval — aria-tts backend (fixed Italian voice -> generate -> transcribe -> UTMOS -> score; no SIM).
# Usage: HF_TOKEN=hf_... bash aria-tts/submit_jobs.sh ["manueldona/aria-tts" ...]
# Smoke test: MAX_EVAL_SAMPLES=8 bash aria-tts/submit_jobs.sh
# Shared orchestration (stages 2/3, injection, logging, scoring) lives in scripts/tts_jobs_common.sh.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/tts_jobs_common.sh"

# ── Backend config ───────────────────────────────────────────────────────────
source "${BACKEND_DIR}/job_image.sh"
ARIA_THREADS="${ARIA_THREADS:-1}"
ARIA_EMOTION="${ARIA_EMOTION:-auto}"   # auto = the emotion of each sentence read from its words
GEN_TIMEOUT="${GEN_TIMEOUT:-2h}"
# gen FLAVOR (h200) is set centrally in tts_jobs_common.sh for RTFx comparability — don't override.
DEFAULT_STAGES="generate transcribe utmos"       # no SIM (fixed voice); UTMOS auto-skips non-en
RUN_EVAL_INJECT="$(inject_run_eval)"

# Italian only.
SUPPORTED_LANGUAGES="it"

# ── Stage 1: TTS generation ─────────────────────────────────────────────────
generate_stage() {
    hf jobs run \
        --flavor "${FLAVOR}" --timeout "${GEN_TIMEOUT}" --secrets HF_TOKEN ${NAMESPACE_ARG} \
        --volume "hf://buckets/${RESULTS_BUCKET}:/results" "${GEN_IMAGE}" \
        bash -c "
            ${RUN_EVAL_INJECT}
            $(gen_setup cpu)
            cd /app/aria-tts && python run_eval.py \
                --model_id=${MODEL_ID} \
                --emotion=${ARIA_EMOTION} \
                --dataset_path=${DATASET_PATH} \
                --dataset=${DATASET} \
                --split=${SPLIT} \
                --device=cpu \
                --threads=${ARIA_THREADS} \
                --max_eval_samples=${MAX_EVAL_SAMPLES} &&
            mkdir -p /results &&
            cp -r results/${MODEL_SAFE} /results/
        "
}

# ── Models: "model_id" (CLI args override) ──────────────────────────────────
MODEL_CONFIGS=(
    "manueldona/aria-tts"
)
[[ $# -gt 0 ]] && MODEL_CONFIGS=("$@")

run_pipeline
