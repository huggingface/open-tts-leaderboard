#!/bin/bash
# HF Jobs TTS eval — BlueTTS backend (generate → transcribe → SIM* → UTMOS → score; *voice-clone only).
# Runs locally; submits HF Jobs. Usage: HF_TOKEN=hf_... bash submit_jobs.sh ["notmax123/BlueV3-onnx 32 noa" ...]
# Shared orchestration (stages 2/3, injection, logging, scoring) lives in scripts/tts_jobs_common.sh.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/tts_jobs_common.sh"

# ── Backend config ───────────────────────────────────────────────────────────
source "${BACKEND_DIR}/job_image.sh"   # GEN_IMAGE + gen_setup: a public Python image, no Docker Space
GEN_TIMEOUT="${GEN_TIMEOUT:-2h}"
# gen FLAVOR (h200) is set centrally in tts_jobs_common.sh for RTFx comparability — don't override.
RUN_EVAL_INJECT="$(inject_run_eval)"
SUPPORTS_VOICE_CLONE=true   # VOICE_CLONE=true clones each sample's reference speaker + scores SIM

# ── Stage 1: TTS generation. MODEL_CFG = "model_id batch_size voice". ──
generate_stage() {
    local _ BATCH_SIZE VOICE
    read -r _ BATCH_SIZE VOICE <<< "${MODEL_CFG}"
    hf jobs run \
        --flavor "${FLAVOR}" --timeout "${GEN_TIMEOUT}" --secrets HF_TOKEN ${NAMESPACE_ARG} \
        --volume "hf://buckets/${RESULTS_BUCKET}:/results" "${GEN_IMAGE}" \
        bash -c "
            ${RUN_EVAL_INJECT}
            $(gen_setup cuda)
            cd /app/bluetts && python run_eval.py \
                --model_id=${MODEL_ID} \
                --voice=${VOICE} \
                --lang=${ASR_LANG} \
                --dataset_path=${DATASET_PATH} \
                --dataset=${DATASET} \
                --split=${SPLIT} \
                --device=cuda:0 \
                --batch_size=${BATCH_SIZE} \
                --max_eval_samples=${MAX_EVAL_SAMPLES} \
                ${VOICE_CLONE_FLAG} &&
            mkdir -p /results &&
            cp -r results/${MODEL_SAFE} /results/
        "
}

# The model card's languages (no split has Yiddish yet; Hebrew is in ZTTS2-Eval Mini).
SUPPORTED_LANGUAGES="he en de es it ru yi"

# ── Models: "model_id batch_size voice" (CLI args override) ──────────────────
MODEL_CONFIGS=("notmax123/BlueV3-onnx 32 noa")
[[ $# -gt 0 ]] && MODEL_CONFIGS=("$@")

run_pipeline
