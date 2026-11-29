#!/bin/bash
# HF Jobs TTS eval — tiny-voca-english backend (also oddadmix/micro-voca-english, same code) (fixed voice → generate → transcribe → UTMOS → score;
# no SIM). English. Runs locally; submits HF Jobs.
# Usage: HF_TOKEN=hf_... bash tiny-voca-english/submit_jobs.sh ["oddadmix/tiny-voca-english a000" ...]
# Smoke test: MAX_EVAL_SAMPLES=8 bash tiny-voca-english/submit_jobs.sh
# Shared orchestration (stages 2/3, injection, logging, scoring) lives in scripts/tts_jobs_common.sh.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/tts_jobs_common.sh"

# ── Backend config ───────────────────────────────────────────────────────────
# Stage-1 environment: no Docker Space. GEN_IMAGE and gen_setup live in job_image.sh.
source "${BACKEND_DIR}/job_image.sh"
# onnxruntime intra-op threads (run_eval.py's --threads). 1: the matrices are small, and a fixed count
# keeps RTFx independent of the h200 host's core count.
TINY_VOCA_ENGLISH_THREADS="${TINY_VOCA_ENGLISH_THREADS:-1}"
GEN_TIMEOUT="${GEN_TIMEOUT:-2h}"
# gen FLAVOR (h200) is set centrally in tts_jobs_common.sh for RTFx comparability — don't override.
DEFAULT_STAGES="generate transcribe utmos"       # no SIM (fixed voice)
RUN_EVAL_INJECT="$(inject_run_eval)"

# ── Voice → output suffix ────────────────────────────────────────────────────
# Eight voices share one repo. a000 is the default row; any other voice is a leaderboard variant whose
# MODE_SUFFIX must match the suffix run_eval.py writes (publish with `open_results_pr.py --variant <voice>`).
resolve_mode() {
    local _ VOICE
    read -r _ VOICE <<< "${MODEL_CFG}"
    CLONE="false"; VOICE_CLONE_FLAG=""
    case "${VOICE:-a000}" in
        a000) MODE_SUFFIX="" ;;
        am6|nf2|nm2|sf1|sm3|pf4|pm2) MODE_SUFFIX="_${VOICE}" ;;
        *) echo "tiny-voca-english: unknown voice '${VOICE}' (a000 am6 nf2 nm2 sf1 sm3 pf4 pm2)" >&2; exit 1 ;;
    esac
    true
}

# English only (American English phonemizer, dizione).
SUPPORTED_LANGUAGES="en"

# ── Stage 1: TTS generation ─────────────────────────────────────────────────
# CPU on the host CPU of the h200 flavor; --device=cpu is enforced inside run_eval.py.
generate_stage() {
    local _ VOICE
    read -r _ VOICE <<< "${MODEL_CFG}"
    hf jobs run \
        --flavor "${FLAVOR}" --timeout "${GEN_TIMEOUT}" --secrets HF_TOKEN ${NAMESPACE_ARG} \
        --volume "hf://buckets/${RESULTS_BUCKET}:/results" "${GEN_IMAGE}" \
        bash -c "
            ${RUN_EVAL_INJECT}
            $(gen_setup cpu)
            cd /app/tiny-voca-english && python run_eval.py \
                --model_id=${MODEL_ID} \
                --voice=${VOICE:-a000} \
                --dataset_path=${DATASET_PATH} \
                --dataset=${DATASET} \
                --split=${SPLIT} \
                --device=cpu \
                --threads=${TINY_VOCA_ENGLISH_THREADS} \
                --max_eval_samples=${MAX_EVAL_SAMPLES} &&
            mkdir -p /results &&
            cp -r results/${MODEL_SAFE} /results/
        "
}

# ── Models: "model_id voice" (CLI args override) ────────────────────────────
# One row per model size, default voice. Other voices can be run as variants, e.g.
#   bash tiny-voca-english/submit_jobs.sh "oddadmix/tiny-voca-english nf2"
MODEL_CONFIGS=(
    "oddadmix/tiny-voca-english a000"
    "oddadmix/micro-voca-english a000"
)
[[ $# -gt 0 ]] && MODEL_CONFIGS=("$@")

run_pipeline
