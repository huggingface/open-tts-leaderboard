#!/bin/bash
# HF Jobs TTS eval — ZeroTTS backend (generate → transcribe → SIM* → UTMOS (en); *voice-clone only).
# Runs locally; submits HF Jobs. Usage: HF_TOKEN=hf_... [VOICE_CLONE=true] bash submit_jobs.sh ["zeroweight-ai/ZeroTTS" ...]
# Shared orchestration (stages 2/3, injection, logging, scoring) lives in scripts/tts_jobs_common.sh.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/tts_jobs_common.sh"

# ── Backend config ───────────────────────────────────────────────────────────
# No Docker Space: the public PyTorch image below (torch 2.11 / Triton 3.6, CUDA 12.8) already carries torch + Triton (the GPU path runs the
# model as CUDA graphs over Triton kernels), and the zerotts package plus the eval-loop deps are
# pip-installed at job start, pinned to a commit of github.com/zeroweight-ai/ZeroTTS.
GEN_IMAGE="${GEN_IMAGE:-pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime}"
ZEROTTS_COMMIT="${ZEROTTS_COMMIT:-e834b5cd4cc981f637768ff3bc5d6b6e368320f6}"
GEN_PIP_DEPS="${GEN_PIP_DEPS:-'zerotts[torch] @ https://github.com/zeroweight-ai/ZeroTTS/archive/${ZEROTTS_COMMIT}.zip' \
'datasets<4.0' soundfile librosa tqdm nemo_text_processing}"
# gen FLAVOR (h200) is set centrally in tts_jobs_common.sh for RTFx comparability — don't override.
RUN_EVAL_INJECT="$(inject_run_eval)"

# VOICE_CLONE=true: zero-shot cloning from each sample's prompt_audio + SIM; false (default) = the
# preset voice below on every sample.
SUPPORTS_VOICE_CLONE=true
ZEROTTS_VOICE="${ZEROTTS_VOICE:-nhatphong}"
# Utterances generated side by side (ZeroTTS.synthesize_batch, continuous batching); 1 = one at a time.
# 32 is the leaderboard's cap on batch size (README, "Adding a new model").
GEN_BATCH="${GEN_BATCH:-32}"

# Vietnamese model that also reads English (code-switched training data).
SUPPORTED_LANGUAGES="vi en"

# ── Stage 1: TTS generation (batched: GEN_BATCH utterances per CUDA graph replay) ──
generate_stage() {
    hf jobs run \
        --flavor "${FLAVOR}" --timeout "${GEN_TIMEOUT:-8h}" --secrets HF_TOKEN ${NAMESPACE_ARG} \
        --volume "hf://buckets/${RESULTS_BUCKET}:/results" "${GEN_IMAGE}" \
        bash -c "
            ${RUN_EVAL_INJECT}
            pip install --no-cache-dir -q --break-system-packages ${GEN_PIP_DEPS} &&
            cd /app/zerotts && python run_eval.py \
                --model_id=${MODEL_ID} \
                --voice=${ZEROTTS_VOICE} \
                --dataset_path=${DATASET_PATH} \
                --dataset=${DATASET} \
                --split=${SPLIT} \
                --device=cuda:0 \
                --language=${ASR_LANG} \
                --gen_batch=${GEN_BATCH} \
                --max_eval_samples=${MAX_EVAL_SAMPLES} \
                ${VOICE_CLONE_FLAG} &&
            mkdir -p /results &&
            cp -r results/${MODEL_SAFE} /results/
        "
}

# ── Models (CLI args override) ───────────────────────────────────────────────
MODEL_CONFIGS=("zeroweight-ai/ZeroTTS")
[[ $# -gt 0 ]] && MODEL_CONFIGS=("$@")

run_pipeline
