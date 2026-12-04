#!/bin/bash
# HF Jobs TTS eval — tiny-voca-persian backend (fixed voice → generate → transcribe → score; no SIM).
# Persian. Runs locally; submits HF Jobs.
# Usage: HF_TOKEN=hf_... bash tiny-voca-persian/submit_jobs.sh ["oddadmix/tiny-voca-persian fa_female" ...]
# Smoke test: MAX_EVAL_SAMPLES=8 ONLY_LANGS="fa" bash tiny-voca-persian/submit_jobs.sh
# Shared orchestration (stages 2/3, injection, logging, scoring) lives in scripts/tts_jobs_common.sh.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/tts_jobs_common.sh"

# ── Backend config ───────────────────────────────────────────────────────────
# Stage-1 environment: no Docker Space. GEN_IMAGE and gen_setup live in job_image.sh.
source "${BACKEND_DIR}/job_image.sh"
# torch intra-op threads (run_eval.py's --threads). 1: the model is small, and a fixed count keeps RTFx
# independent of the h200 host's core count (as the other tiny-voca backends).
TINY_VOCA_PERSIAN_THREADS="${TINY_VOCA_PERSIAN_THREADS:-1}"
GEN_TIMEOUT="${GEN_TIMEOUT:-3h}"
# gen FLAVOR (h200) is set centrally in tts_jobs_common.sh for RTFx comparability — don't override.
DEFAULT_STAGES="generate transcribe"       # no SIM (fixed voice); UTMOS is English only
RUN_EVAL_INJECT="$(inject_run_eval)"

# ── Voice → output suffix ────────────────────────────────────────────────────
# Two voices share one repo. fa_female is the default row; fa_male is a leaderboard variant whose
# MODE_SUFFIX must match the suffix run_eval.py writes (publish with `open_results_pr.py --variant fa_male`).
resolve_mode() {
    local _ VOICE
    read -r _ VOICE <<< "${MODEL_CFG}"
    CLONE="false"; VOICE_CLONE_FLAG=""
    case "${VOICE:-fa_female}" in
        fa_female) MODE_SUFFIX="" ;;
        fa_male) MODE_SUFFIX="_fa_male" ;;
        *) echo "tiny-voca-persian: unknown voice '${VOICE}' (fa_female fa_male)" >&2; exit 1 ;;
    esac
    true
}

# Persian only.
SUPPORTED_LANGUAGES="fa"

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
            cd /app/tiny-voca-persian && python run_eval.py \
                --model_id=${MODEL_ID} \
                --voice=${VOICE:-fa_female} \
                --dataset_path=${DATASET_PATH} \
                --dataset=${DATASET} \
                --split=${SPLIT} \
                --device=cpu \
                --threads=${TINY_VOCA_PERSIAN_THREADS} \
                --max_eval_samples=${MAX_EVAL_SAMPLES} &&
            mkdir -p /results &&
            cp -r results/${MODEL_SAFE} /results/
        "
}

# ── Models: "model_id voice" (CLI args override) ────────────────────────────
# One row, default voice. The male voice can be run as a variant:
#   bash tiny-voca-persian/submit_jobs.sh "oddadmix/tiny-voca-persian fa_male"
MODEL_CONFIGS=(
    "oddadmix/tiny-voca-persian fa_female"
)
[[ $# -gt 0 ]] && MODEL_CONFIGS=("$@")

run_pipeline
