#!/bin/bash
# Topmix-Echo: supports fixed preset voice (VOICE_CLONE=false, default) and voice cloning (VOICE_CLONE=true).
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/tts_jobs_common.sh"
GEN_IMAGE="pytorch/pytorch:2.14.1-cuda13.0-cudnn9-runtime"
RUN_EVAL_INJECT="$(inject_run_eval)"
SUPPORTS_VOICE_CLONE=true
SUPPORTED_LANGUAGES="zh en"
MODEL_CONFIGS=("TopmixAI/Topmix-Echo 32")
generate_stage() {
    local _ BATCH_SIZE
    read -r _ BATCH_SIZE <<< "${MODEL_CFG}"
    hf jobs run \
        --flavor "${FLAVOR}" --timeout 8h --secrets HF_TOKEN ${NAMESPACE_ARG} \
        --volume "hf://buckets/${RESULTS_BUCKET}:/results" "${GEN_IMAGE}" \
        bash -c "
            ${RUN_EVAL_INJECT}
            pip install --break-system-packages -q torchaudio==2.11.1 transformers==5.20.2 verbalis==0.1.1 datasets==3.6.0 librosa soundfile tqdm &&
            cd /app/topmix-echo && OMP_NUM_THREADS=4 python run_eval.py \
                --model_id=${MODEL_ID} \
                --dataset_path=${DATASET_PATH} \
                --dataset=${DATASET} \
                --split=${SPLIT} \
                --language=${ASR_LANG} \
                --device=cuda:0 \
                --batch_size=${BATCH_SIZE} \
                --seed=1042 \
                --max_eval_samples=${MAX_EVAL_SAMPLES} \
                ${VOICE_CLONE_FLAG} &&
            mkdir -p /results &&
            cp -r results/${MODEL_SAFE} /results/
        "
}
run_pipeline
