#!/bin/bash
# One checkpoint per language, fixed voice or, with VOICE_CLONE=true, voice cloning.
# Usage: bash phonon/submit_jobs.sh [model_id ...]
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/tts_jobs_common.sh"

TTS_SPACE="${PHONON_SPACE:-Steveeeeeeen/evals-phonon-040}"
# The Space whose image holds each ptts release the models are evaluated with.
PHONON_083_SPACE="${PHONON_083_SPACE:-bezzam/evals-phonon}"
runtime_space() { case "$1" in 0.4.0) echo "$TTS_SPACE" ;; 0.8.3) echo "$PHONON_083_SPACE" ;; esac; }
RUN_EVAL_INJECT="$(inject_run_eval)"
DEFAULT_STAGES="generate transcribe sim utmos"   # sim runs only when cloning
SUPPORTS_VOICE_CLONE=true
STAGE_RETRIES=0
# Exception to the shared h200 gen flavor: the Q8 ptts runtime is CPU-only (no GPU path), so an
# h200 would sit idle. Its RTFx is therefore a CPU number, not directly comparable with the h200 models.
FLAVOR=cpu-upgrade
PHONON_THREADS="${PHONON_THREADS:-1}"
# Model, the language it speaks (as the datasets name it), the ptts release it runs on; the same
# table as MODELS in run_eval.py, which checks both.
PHONON_MODELS=(
    "gradium/phonon-31m-en en 0.4.0"
    "gradium/phonon-40m-en en 0.4.0"
    "gradium/phonon-6.8m-en en 0.8.3"
    "gradium/phonon-13.3m-en en 0.8.3"
    "gradium/phonon-4.5m-en-9voices en 0.8.3"
    "gradium/phonon-40m-fr fr 0.8.3"
    "gradium/phonon-40m-de de 0.8.3"
    "gradium/phonon-40m-es es 0.4.0"
    "gradium/phonon-40m-pt pt 0.4.0"
    "gradium/phonon-40m-ar ar 0.8.3"
    "gradium/phonon-40m-fi fi 0.8.3"
    "gradium/phonon-40m-hi hi 0.8.3"
    "gradium/phonon-40m-it it 0.8.3"
    "gradium/phonon-40m-ja ja 0.8.3"
    "gradium/phonon-40m-ko ko 0.8.3"
    "gradium/phonon-40m-nl nl 0.8.3"
    "gradium/phonon-40m-no nb 0.8.3"
    "gradium/phonon-40m-pl pl 0.8.3"
    "gradium/phonon-40m-sv sv 0.8.3"
)
# model_field <model> <1: language | 2: runtime>
model_field() {
    local row fields
    for row in "${PHONON_MODELS[@]}"; do
        read -r -a fields <<< "$row"
        [[ "${fields[0]}" != "$1" ]] || { echo "${fields[$2]}"; return; }
    done
}
# Checkpoints whose voices are a condition (NAMED_VOICES in run_eval.py): fixed voice only.
NAMED_VOICE_MODELS=" gradium/phonon-4.5m-en-9voices "
supports_language() {
    [[ "$(model_field "$MODEL_ID" 1)" == "$1" ]] \
        && [[ "$CLONE" != true || "$NAMED_VOICE_MODELS" != *" $MODEL_ID "* ]]
}

generate_stage() {
    local revision="${PHONON_SEED_DATASET_REVISION:-}" runner command
    local image="hf.co/spaces/$(runtime_space "$(model_field "$MODEL_ID" 2)")"
    [[ "$DATASET" != zero_shot ]] || revision="${PHONON_CV3_DATASET_REVISION:-}"
    local args=(--model_id "$MODEL_ID" --dataset_path "$DATASET_PATH"
        --dataset "$DATASET" --split "$SPLIT" --device cpu --threads "$PHONON_THREADS"
        --warmup_steps 2 --max_eval_samples "$MAX_EVAL_SAMPLES" "$VOICE_CLONE_FLAG")
    [[ -z "$revision" ]] || args+=(--dataset_revision "$revision")
    [[ -z "${PHONON_CLONE_VOICES_REVISION:-}" ]] || args+=(--clone_voices_revision "$PHONON_CLONE_VOICES_REVISION")
    printf -v runner '%q ' python3 /app/phonon/run_eval.py "${args[@]}"
    command="set -euo pipefail
        ${RUN_EVAL_INJECT} true || exit 1
        # run_eval.py writes to its own output root (outside Git, mode 0700); a rerun overwrites the bucket copy.
        ${runner} --output_root /tmp/phonon
        mkdir -p '/results/${MODEL_FOLDER}'
        source_model=/tmp/phonon/results/${MODEL_SAFE}
        cp -r \"\$source_model/${DATASET_SAFE}_${DATASET}_${SPLIT}${MODE_SUFFIX}\" '/results/${MODEL_FOLDER}/'
        cp \"\$source_model/$(basename "${BUCKET_MANIFEST%.jsonl}.run.json")\" '${BUCKET_MANIFEST%.jsonl}.run.json'
        cp \"\$source_model/$(basename "$BUCKET_MANIFEST")\" '${BUCKET_MANIFEST}'
    "
    local -a job=(hf jobs run --flavor "$FLAVOR" --timeout 2h --secrets HF_TOKEN)
    [[ -z "$ORG_NAME" ]] || job+=(--namespace "$ORG_NAME")
    "${job[@]}" --volume "hf://buckets/${RESULTS_BUCKET}:/results" "$image" bash -c "$command"
}

MODEL_CONFIGS=()
for row in "${PHONON_MODELS[@]}"; do MODEL_CONFIGS+=("${row%% *}"); done
[[ $# -eq 0 ]] || MODEL_CONFIGS=("$@")

fail() { echo "Phonon: $*" >&2; exit 1; }
for value in "$TTS_SPACE" "$PHONON_083_SPACE" "$RESULTS_BUCKET" "$DEFAULT_DATASET_PATH" "$CV3_EVAL_PATH"; do
    [[ "$value" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]] || fail "Use namespace/name resources."
done
[[ "$PHONON_THREADS" =~ ^[1-8]$ ]] || fail "Use 1–8 CPU threads."
for model in "${MODEL_CONFIGS[@]}"; do
    [[ -n "$(model_field "$model" 1)" ]] || fail "Select a released checkpoint."
done
# Any in-order subset of the four stages.
[[ " ${STAGES:-$DEFAULT_STAGES} " =~ ^\ (generate\ )?(transcribe\ )?(sim\ )?(utmos\ )?$ ]] \
    && [[ -n "${STAGES:-$DEFAULT_STAGES}" ]] || fail "Use an in-order subset of: generate transcribe sim utmos."

run_pipeline
status=0
for pid in "${PIDS[@]}"; do wait "$pid" || status=1; done
exit "$status"
