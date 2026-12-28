#!/bin/bash
# HF Jobs TTS eval — Pokka 1.0 & Pokka Mini backend (native Rust CUDA runtime, fixed voice or VOICE_CLONE=true).
# Usage: HF_TOKEN=hf_... bash pokka-tts/submit_jobs.sh ["bgub/pokka pokka" "bgub/pokka mini"]
# Smoke test: ONLY_DATASETS=minimax ONLY_LANGS=en MAX_EVAL_SAMPLES=8 bash pokka-tts/submit_jobs.sh "bgub/pokka mini"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/tts_jobs_common.sh"

source "${BACKEND_DIR}/job_image.sh"
SUPPORTS_VOICE_CLONE=true
DEFAULT_STAGES="generate transcribe sim utmos komos"
POKKA_LANGUAGES="ar bn cs de en es fa fr hi id it ja ko nl pl pt ru sv th tr uk ur vi yue zh"
MINI_LANGUAGES="ar cs de en es fa fr hi it ja ko pt ru uk zh"
MODEL_CONFIGS=("bgub/pokka pokka" "bgub/pokka mini")
[[ $# -gt 0 ]] && MODEL_CONFIGS=("$@")
RUN_EVAL_INJECT="$(inject_run_eval)"

pokka_variant() {
    local _ variant
    read -r _ variant <<< "${MODEL_CFG}"
    echo "${variant:-pokka}"
}

resolve_mode() {
    local variant
    variant="$(pokka_variant)"
    case "${variant}" in
        pokka) voice_clone_mode "" ;;
        mini)  voice_clone_mode "_mini" ;;
        *)     echo "pokka: unknown variant '${variant}' (pokka, mini)" >&2; exit 1 ;;
    esac
}

supports_language() {
    local variant langs
    variant="$(pokka_variant)"
    if [[ "${variant}" == "mini" ]]; then
        langs="${MINI_LANGUAGES}"
    else
        langs="${POKKA_LANGUAGES}"
    fi
    [[ " ${langs} " == *" $1 "* ]]
}

# Runs on the standard h200 host via Pokka's native Rust CUDA backend (dynamically loads libcuda.so.1; no CUDA toolkit needed).
generate_stage() {
    local variant
    variant="$(pokka_variant)"
    hf jobs run \
        --flavor "${FLAVOR}" --timeout 4h --secrets HF_TOKEN ${NAMESPACE_ARG} \
        --volume "hf://buckets/${RESULTS_BUCKET}:/results" "${GEN_IMAGE}" \
        bash -c "
            $(gen_setup cuda)
            ${RUN_EVAL_INJECT}
            cd /app/pokka-tts &&
            python run_eval.py \
                --model_id=${MODEL_ID} \
                --variant=${variant} \
                --dataset_path=${DATASET_PATH} \
                --dataset=${DATASET} \
                --split=${SPLIT} \
                --language=${ASR_LANG} \
                --device=cuda:0 \
                --max_eval_samples=${MAX_EVAL_SAMPLES} \
                ${VOICE_CLONE_FLAG} &&
            mkdir -p /results &&
            cp -r results/${MODEL_SAFE} /results/
        "
}

run_pipeline
