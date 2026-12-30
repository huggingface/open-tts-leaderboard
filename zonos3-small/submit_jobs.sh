#!/bin/bash
# HF Jobs TTS eval — ZONOS3-Small backend (generate → transcribe → SIM* → score; *voice-clone only).
# Runs locally; submits HF Jobs. Usage: HF_TOKEN=hf_... bash submit_jobs.sh ["Zyphra/ZONOS3-Small 32" ...]
# Shared orchestration (stages 2/3, injection, logging, scoring) lives in scripts/tts_jobs_common.sh.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/tts_jobs_common.sh"

# ── Backend config ───────────────────────────────────────────────────────────
# Stage-1 image (Dockerfile in zonos3-small/Dockerfile, built as a public Docker Space).
TTS_SPACE="${TTS_SPACE:-Zyphra/evals-zonos3-small}"
# gen FLAVOR (h200) is set centrally in tts_jobs_common.sh for RTFx comparability — don't override.
RUN_EVAL_INJECT="$(inject_run_eval)"
DEFAULT_STAGES="generate transcribe sim utmos komos"   # + KOMOS (Korean MOS): runs on the ko splits only
ZONOS3_PRECISION="${ZONOS3_PRECISION:-nvfp4}"         # nvfp4 (~40 GiB VRAM, matches QAT training) or q8

# VOICE_CLONE=true: zero-shot voice cloning + SIM; false (default) = built-in default voice.
SUPPORTS_VOICE_CLONE=true

# ZONOS3-Small covers 100+ primary speech languages — every language on the Open TTS Leaderboard
# (including Cantonese `yue`, Persian `fa`, Catalan `ca`, Croatian `hr`, and all 43 zyphra-textnorm languages).
SUPPORTED_LANGUAGES=""

# ── Stage 1: TTS generation. MODEL_CFG = "model_id batch_size". ──
generate_stage() {
    local _ BATCH_SIZE
    read -r _ BATCH_SIZE <<< "${MODEL_CFG}"
    hf jobs run \
        --flavor "${FLAVOR}" --timeout 8h --secrets HF_TOKEN ${NAMESPACE_ARG} \
        --volume "hf://buckets/${RESULTS_BUCKET}:/results" "${TTS_IMAGE}" \
        bash -c "
            ${RUN_EVAL_INJECT}
            set -euo pipefail
            cd /app/zonos3-small && python run_eval.py \
                --model_id=${MODEL_ID} \
                --precision=${ZONOS3_PRECISION} \
                --dataset_path=${DATASET_PATH} \
                --dataset=${DATASET} \
                --split=${SPLIT} \
                --language=${ASR_LANG} \
                --device=cuda:0 \
                --batch_size=${BATCH_SIZE} \
                --max_eval_samples=${MAX_EVAL_SAMPLES} \
                ${VOICE_CLONE_FLAG}
            mkdir -p /results
            cp -r results/${MODEL_SAFE} /results/
        "
}

# ── Models: "model_id batch_size" (CLI args override) ────────────────────────
MODEL_CONFIGS=(
    "Zyphra/ZONOS3-Small 64"
)
[[ $# -gt 0 ]] && MODEL_CONFIGS=("$@")

run_pipeline
