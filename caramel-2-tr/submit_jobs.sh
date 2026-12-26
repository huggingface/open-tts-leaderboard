#!/bin/bash
# HF Jobs TTS eval — Caramel-2 TR backend (fixed voice → generate → transcribe → score; no SIM).
# Turkish. Runs locally; submits HF Jobs.
# Usage: HF_TOKEN=hf_... bash caramel-2-tr/submit_jobs.sh ["ekremcet/caramel-2-tr" ...]
# Smoke test: MAX_EVAL_SAMPLES=8 ONLY_LANGS="tr" ONLY_DATASETS=minimax bash caramel-2-tr/submit_jobs.sh
# Shared orchestration (stages 2-4, injection, logging, scoring) lives in scripts/tts_jobs_common.sh.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/tts_jobs_common.sh"

# ── Backend config ───────────────────────────────────────────────────────────
source "${BACKEND_DIR}/job_image.sh"             # GEN_IMAGE, gen_setup: no Docker Space
# gen FLAVOR (h200) is set centrally in tts_jobs_common.sh for RTFx comparability — don't override.
DEFAULT_STAGES="generate transcribe"             # no SIM (fixed voice); UTMOS is English only
RUN_EVAL_INJECT="$(inject_run_eval)"

# Caramel-2 TR speaks Turkish only. Default voice matches the model card (caramel-2-tr-female-2).
SUPPORTED_LANGUAGES="tr"
CARAMEL_VOICE="${CARAMEL_VOICE:-caramel-2-tr-female-2}"
CARAMEL_BEST_OF="${CARAMEL_BEST_OF:-4}"          # takes per line; the model keeps the cleanest (its default)

# ── Stage 1: TTS generation (one sample at a time; each does best-of-N takes in one batch) ──
generate_stage() {
    hf jobs run \
        --flavor "${FLAVOR}" --timeout 8h --secrets HF_TOKEN ${NAMESPACE_ARG} \
        --volume "hf://buckets/${RESULTS_BUCKET}:/results" "${GEN_IMAGE}" \
        bash -c "
            ${RUN_EVAL_INJECT}
            $(gen_setup cuda)
            cd /app/caramel-2-tr && python run_eval.py \
                --model_id=${MODEL_ID} \
                --voice=${CARAMEL_VOICE} \
                --best_of=${CARAMEL_BEST_OF} \
                --dataset_path=${DATASET_PATH} \
                --dataset=${DATASET} \
                --split=${SPLIT} \
                --device=cuda:0 \
                --max_eval_samples=${MAX_EVAL_SAMPLES} &&
            mkdir -p /results &&
            cp -r results/${MODEL_SAFE} /results/
        "
}

# ── Models: "model_id" (CLI args override) ───────────────────────────────────
MODEL_CONFIGS=("ekremcet/caramel-2-tr")
[[ $# -gt 0 ]] && MODEL_CONFIGS=("$@")

run_pipeline
