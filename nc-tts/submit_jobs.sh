#!/bin/bash
# HF Jobs TTS eval — NC-TTS backend (English, fixed voice -> generate -> transcribe -> utmos -> score;
# no SIM). Runs locally; submits HF Jobs.
# Usage:
#   HF_TOKEN=hf_... RESULTS_BUCKET=YOUR_USERNAME/bucket \
#     bash nc-tts/submit_jobs.sh ["karlhajal/neural-concat-tts" ...]
# Compact variant (45 MB, slt_pq64 + Vocos-Base v2):
#   bash nc-tts/submit_jobs.sh "karlhajal/neural-concat-tts compact"
# Smoke test:
#   MAX_EVAL_SAMPLES=8 ONLY_LANGS=en ONLY_DATASETS=minimax bash nc-tts/submit_jobs.sh
# Shared orchestration (stages 2/4, injection, logging, scoring) lives in scripts/tts_jobs_common.sh.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/tts_jobs_common.sh"

# ── Backend config ───────────────────────────────────────────────────────────
# Stage-1 environment: no Docker Space. GEN_IMAGE and gen_setup live in job_image.sh.
source "${BACKEND_DIR}/job_image.sh"
GEN_TIMEOUT="${GEN_TIMEOUT:-1h}"
# gen FLAVOR (h200) is set centrally in tts_jobs_common.sh for RTFx comparability — don't override.
DEFAULT_STAGES="generate transcribe utmos"       # no SIM (fixed voice)
RUN_EVAL_INJECT="$(inject_run_eval)"
NC_TTS_DEVICE="${NC_TTS_DEVICE:-cuda:0}"
NC_TTS_BATCH_SIZE="${NC_TTS_BATCH_SIZE:-32}"

# ── Preset -> output suffix ──────────────────────────────────────────────────
# "best" (lj_24h_pq64 + hifigan-v1) is the default row (empty MODE_SUFFIX);
# "compact" (slt_pq64 + vocos-base-v2) and "slt" (slt_pq64 + hifigan-v1) run as variants.
resolve_mode() {
    local _ PRESET
    read -r _ PRESET <<< "${MODEL_CFG}"
    CLONE="false"; VOICE_CLONE_FLAG=""
    case "${PRESET:-best}" in
        best) MODE_SUFFIX="" ;;
        compact|slt) MODE_SUFFIX="_${PRESET}" ;;
        *) echo "nc-tts: unknown preset '${PRESET}' (best compact slt)" >&2; exit 1 ;;
    esac
    true
}

SUPPORTED_LANGUAGES="en"

# ── Stage 1: TTS generation ──────────────────────────────────────────────────
generate_stage() {
    local _ PRESET
    read -r _ PRESET <<< "${MODEL_CFG}"
    hf jobs run \
        --flavor "${FLAVOR}" --timeout "${GEN_TIMEOUT}" --secrets HF_TOKEN ${NAMESPACE_ARG} \
        --volume "hf://buckets/${RESULTS_BUCKET}:/results" "${GEN_IMAGE}" \
        bash -c "
            ${RUN_EVAL_INJECT}
            $(gen_setup "${NC_TTS_DEVICE}")
            cd /app/nc-tts && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python run_eval.py \
                --model_id=${MODEL_ID} \
                --preset=${PRESET:-best} \
                --batch_size=${NC_TTS_BATCH_SIZE} \
                --dataset_path=${DATASET_PATH} \
                --dataset=${DATASET} \
                --split=${SPLIT} \
                --device=${NC_TTS_DEVICE} \
                --max_eval_samples=${MAX_EVAL_SAMPLES} &&
            mkdir -p /results &&
            cp -r results/${MODEL_SAFE} /results/
        "
}

# ── Models: "model_id [preset]" (CLI args override) ──────────────────────────
MODEL_CONFIGS=(
    "karlhajal/neural-concat-tts"
)
[[ $# -gt 0 ]] && MODEL_CONFIGS=("$@")

run_pipeline
