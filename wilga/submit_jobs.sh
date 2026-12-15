#!/bin/bash
# HF Jobs TTS eval — Wilga backend (fixed voice → generate → transcribe → UTMOS → score; no SIM).
# Polish and English. Runs locally; submits HF Jobs.
# Usage: HF_TOKEN=hf_... bash wilga/submit_jobs.sh ["lion-ai/wilga default" ...]
# Smoke test: MAX_EVAL_SAMPLES=8 ONLY_LANGS="pl" bash wilga/submit_jobs.sh
# Shared orchestration (stages 2/3, injection, logging, scoring) lives in scripts/tts_jobs_common.sh.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/tts_jobs_common.sh"

# ── Backend config ───────────────────────────────────────────────────────────
# Stage-1 environment: no Docker Space. GEN_IMAGE and gen_setup live in job_image.sh.
source "${BACKEND_DIR}/job_image.sh"
# onnxruntime intra-op threads (run_eval.py's --threads). Quality default is 4 (as suxin-light);
# run_eval.py itself defaults to 1 for direct / TTFA invocations.
WILGA_THREADS="${WILGA_THREADS:-4}"
GEN_TIMEOUT="${GEN_TIMEOUT:-2h}"
# gen FLAVOR (h200) is set centrally in tts_jobs_common.sh for RTFx comparability — don't override.
DEFAULT_STAGES="generate transcribe utmos"       # no SIM (fixed voice); UTMOS runs on en splits only
RUN_EVAL_INJECT="$(inject_run_eval)"

# ── Voice → output suffix ────────────────────────────────────────────────────
# default selects dorota (pl) / emma (en) and writes the default row (no suffix).
resolve_mode() {
    local _ VOICE
    read -r _ VOICE <<< "${MODEL_CFG}"
    CLONE="false"; VOICE_CLONE_FLAG=""
    case "${VOICE:-default}" in
        default|dorota|emma) MODE_SUFFIX="" ;;
        marta|zosia|nela|tomasz|kuba|jerzy|james|henry) MODE_SUFFIX="_${VOICE}" ;;
        *) echo "wilga: unknown voice '${VOICE}'" >&2; exit 1 ;;
    esac
    true
}

# Polish (7 voices) and English (3 voices).
SUPPORTED_LANGUAGES="pl en"

# ── Stage 1: TTS generation ─────────────────────────────────────────────────
# CPU on the host CPU of the h200 flavor; --device=cpu is enforced inside run_eval.py.
generate_stage() {
    local _ VOICE
    read -r _ VOICE <<< "${MODEL_CFG}"
    hf jobs run \
        --flavor "${FLAVOR}" --timeout "${GEN_TIMEOUT}" --secrets HF_TOKEN ${NAMESPACE_ARG} \
        --volume "hf://buckets/${RESULTS_BUCKET}:/results" "${GEN_IMAGE}" \
        bash -c "
            ${RUN_EVAL_INJECT}
            $(gen_setup cpu)
            cd /app/wilga && python run_eval.py \
                --model_id=${MODEL_ID} \
                --lang=${ASR_LANG} \
                --voice=${VOICE:-default} \
                --dataset_path=${DATASET_PATH} \
                --dataset=${DATASET} \
                --split=${SPLIT} \
                --device=cpu \
                --threads=${WILGA_THREADS} \
                --max_eval_samples=${MAX_EVAL_SAMPLES} &&
            mkdir -p /results &&
            cp -r results/${MODEL_SAFE} /results/
        "
}

# ── Models: "model_id voice" (CLI args override) ────────────────────────────
MODEL_CONFIGS=(
    "lion-ai/wilga default"
)
[[ $# -gt 0 ]] && MODEL_CONFIGS=("$@")

run_pipeline
