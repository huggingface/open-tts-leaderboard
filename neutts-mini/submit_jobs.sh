#!/bin/bash
# Accept the model terms at https://huggingface.co/neuphonic/neutts-mini-1 first.
# Smoke test: ONLY_DATASETS=minimax ONLY_LANGS=en MAX_EVAL_SAMPLES=8 bash neutts-mini/submit_jobs.sh
# Set VOICE_CLONE=true to use each sample's reference and score speaker similarity.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/tts_jobs_common.sh"

source "${BACKEND_DIR}/job_image.sh"
SUPPORTED_LANGUAGES="en fr de es pt it ja ko zh"
SUPPORTS_VOICE_CLONE=true
DEFAULT_STAGES="generate transcribe sim utmos komos"
MODEL_CONFIGS=("neuphonic/neutts-mini-1")
[[ $# -gt 0 ]] && MODEL_CONFIGS=("$@")
RUN_EVAL_INJECT="$(inject_run_eval)"
NEUTTS_THREADS="${NEUTTS_THREADS:-4}"

# Keep the standard generation host. The native engine runs on its CPU.
generate_stage() {
    hf jobs run \
        --flavor "${FLAVOR}" --timeout 4h --secrets HF_TOKEN ${NAMESPACE_ARG} \
        "${GEN_IMAGE}" bash -c "
            $(gen_setup cpu)
            ${RUN_EVAL_INJECT}
            cd /app/neutts-mini &&
            python run_eval.py \
                --model_id=${MODEL_ID} \
                --dataset_path=${DATASET_PATH} \
                --dataset=${DATASET} \
                --split=${SPLIT} \
                --language=${ASR_LANG} \
                --threads=${NEUTTS_THREADS} \
                --max_eval_samples=${MAX_EVAL_SAMPLES} \
                ${VOICE_CLONE_FLAG} &&
            hf buckets sync results/${MODEL_SAFE} hf://buckets/${RESULTS_BUCKET}/${MODEL_SAFE}
        "
}

run_pipeline
