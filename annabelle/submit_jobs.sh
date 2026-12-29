#!/bin/bash
# HF Jobs TTS eval — Annabelle backend (fixed voice → generate → transcribe → utmos → score; no SIM).
# Runs locally; submits HF Jobs. Usage: HF_TOKEN=hf_... bash annabelle/submit_jobs.sh ["opencerebral/Annabelle" ...]
# Shared orchestration (stages 2/3/4, injection, logging, scoring) lives in scripts/tts_jobs_common.sh.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/tts_jobs_common.sh"

# ── Backend config ───────────────────────────────────────────────────────────
# Reuses Kokoro's Docker Space image (torch, transformers, safetensors, misaki[en], espeak-ng, soundfile, datasets).
TTS_SPACE="${TTS_SPACE:-bezzam/evals-kokoro}"
# gen FLAVOR (h200) is set centrally in tts_jobs_common.sh for RTFx comparability — don't override.
DEFAULT_STAGES="generate transcribe utmos"      # no SIM (fixed voice)
RUN_EVAL_INJECT="$(inject_run_eval)"

SUPPORTED_LANGUAGES="en"

# ── Stage 1: TTS generation (Annabelle synthesizes one sample at a time) ─────
generate_stage() {
    hf jobs run \
        --flavor "${FLAVOR}" --timeout 4h --secrets HF_TOKEN ${NAMESPACE_ARG} \
        --volume "hf://buckets/${RESULTS_BUCKET}:/results" "${TTS_IMAGE}" \
        bash -c "
            ${RUN_EVAL_INJECT}
            cd /app/annabelle && python run_eval.py \
                --model_id=${MODEL_ID} \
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
MODEL_CONFIGS=("opencerebral/Annabelle")
[[ $# -gt 0 ]] && MODEL_CONFIGS=("$@")

run_pipeline
