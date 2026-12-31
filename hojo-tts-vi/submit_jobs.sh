#!/bin/bash
# HF Jobs TTS eval: Hojo-TTS-Light V2 Vietnamese backend (generate -> transcribe -> SIM* -> score; *voice-clone only).
# Runs locally; submits HF Jobs. Usage:
#   HF_TOKEN=hf_... RESULTS_BUCKET=YOUR_USERNAME/bucket VOICE_CLONE=true bash hojo-tts-vi/submit_jobs.sh ["qnaug/Hojo-TTS-Light-V2-Vietnamese 32"]
# Smoke test: add  MAX_EVAL_SAMPLES=8 ONLY_DATASETS=minimax_eval
# Shared orchestration (stages 2/3, injection, logging, scoring) lives in scripts/tts_jobs_common.sh.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/tts_jobs_common.sh"

# ── Backend config ───────────────────────────────────────────────────────────
# Stage-1 environment: no Docker Space needed. The job runs on the public PyTorch image and pip-installs the
# model's dependencies at job start (torchaudio from the cu128 index: the PyPI wheel is built for another
# CUDA version and refuses to load). The model code is NOT pip-installed: run_eval.py downloads the pinned
# model repo and imports the `hojo_vi` package it ships.
GEN_IMAGE="${GEN_IMAGE:-pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime}"
GEN_PIP_DEPS="${GEN_PIP_DEPS:-transformers==4.57.3 peft==0.19.1 lightning==2.6.6 datasets==5.0.1 numpy==2.2.6 cattrs wandb loguru absl-py sentencepiece safetensors soundfile tqdm}"
# gen FLAVOR (h200) is set centrally in tts_jobs_common.sh for RTFx comparability: don't override.
RUN_EVAL_INJECT="$(inject_run_eval)"

# VOICE_CLONE=true: zero-shot voice cloning + SIM; false (default) = the bundled default voice.
SUPPORTS_VOICE_CLONE=true
# The model reads Vietnamese and English. Only Vietnamese is submitted: the English comes from the base model.
SUPPORTED_LANGUAGES="vi"

# ── Stage 1: TTS generation. MODEL_CFG = "model_id batch_size". ──
# The model revision is pinned in model_revisions.json (scripts/hf_pin).
generate_stage() {
    local _ BATCH_SIZE
    read -r _ BATCH_SIZE <<< "${MODEL_CFG}"
    hf jobs run \
        --flavor "${FLAVOR}" --timeout 1h --secrets HF_TOKEN ${NAMESPACE_ARG} \
        --volume "hf://buckets/${RESULTS_BUCKET}:/results" "${GEN_IMAGE}" \
        bash -c "
            ${RUN_EVAL_INJECT}
            pip install --no-cache-dir -q torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128 &&
            pip install --no-cache-dir -q ${GEN_PIP_DEPS} &&
            cd /app/hojo-tts-vi && python run_eval.py \
                --model_id=${MODEL_ID} \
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

# ── Models: "model_id batch_size" (CLI args override) ────────────────────────
MODEL_CONFIGS=("qnaug/Hojo-TTS-Light-V2-Vietnamese 32")
[[ $# -gt 0 ]] && MODEL_CONFIGS=("$@")

run_pipeline
