#!/bin/bash
# HF Jobs TTS eval — NeuTTS Mini 1 TR backend (Turkish; fixed voice or voice cloning).
# Smoke test: ONLY_DATASETS=minimax ONLY_LANGS=tr MAX_EVAL_SAMPLES=8 bash neutts-mini-tr/submit_jobs.sh
# Set VOICE_CLONE=true to use each sample's reference and score speaker similarity.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/tts_jobs_common.sh"

source "${BACKEND_DIR}/job_image.sh"
SUPPORTED_LANGUAGES="tr"
SUPPORTS_VOICE_CLONE=true
DEFAULT_STAGES="generate transcribe sim"
MODEL_CONFIGS=("ekremcet/neutts-mini-1-tr")
[[ $# -gt 0 ]] && MODEL_CONFIGS=("$@")
RUN_EVAL_INJECT="$(inject_run_eval)"
NEUTTS_THREADS="${NEUTTS_THREADS:-4}"

# Keep the standard generation host. The native engine runs on its CPU.
# RUN_EVAL_INJECT runs before gen_setup so hf_pin pins the wheel download too.
generate_stage() {
    hf jobs run \
        --flavor "${FLAVOR}" --timeout 4h --secrets HF_TOKEN ${NAMESPACE_ARG} \
        "${GEN_IMAGE}" bash -c "
            ${RUN_EVAL_INJECT}
            $(gen_setup cpu)
            cd /app/neutts-mini-tr &&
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
