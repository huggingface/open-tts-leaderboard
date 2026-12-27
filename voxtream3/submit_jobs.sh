#!/bin/bash
# HF Jobs TTS eval — VoXtream3 backend (generate → transcribe → SIM* → UTMOS → score; *voice-clone only).
# Runs locally; submits HF Jobs. Usage: HF_TOKEN=hf_... bash submit_jobs.sh ["herimor/voxtream3 32" ...]
# Shared orchestration (stages 2-4, injection, logging, scoring) lives in scripts/tts_jobs_common.sh.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/tts_jobs_common.sh"

# ── Backend config ───────────────────────────────────────────────────────────
TTS_SPACE="${TTS_SPACE:-herimor/evals-voxtream3}"   # stage-1 image (Dockerfile in the Space: https://huggingface.co/spaces/herimor/evals-voxtream3/blob/main/Dockerfile)
# gen FLAVOR (h200) is set centrally in tts_jobs_common.sh for RTFx comparability — don't override.
RUN_EVAL_INJECT="$(inject_run_eval)"

# ── Voice mode ───────────────────────────────────────────────────────────────
# VoXtream3 is a zero-shot model: it always speaks in the voice of a prompt clip. The toggle picks which:
#   VOICE_CLONE=true   each sample clones its own prompt_audio -> SIM stage runs.
#   VOICE_CLONE=false  (default) one built-in voice per language: for English the example voice of
#                      the voxtream package (assets/audio/english_<VOXTREAM3_VOICE>.flac), for the
#                      others the one the demo offers (herimor/voxtream3-prompts,
#                      <language>/<VOXTREAM3_VOICE>.flac); SIM is skipped.
SUPPORTS_VOICE_CLONE=true
VOXTREAM3_VOICE="${VOXTREAM3_VOICE:-male}"   # male | female; used only when VOICE_CLONE=false
# FIXED_REF_DIR (see tts_jobs_common.sh) replaces the built-in voice with ref_<lang>.wav; the prompt's
# transcript is not used by the model.
PROMPT_REF_WITH_TEXT=false

# ── Languages VoXtream3 covers (model card: 80) ──────────────────────────────
# The split language is passed to the model (--language): it picks the text front end. Listed here
# are the languages of the leaderboard's datasets among the 80; `zh` is the model's Mandarin (`cmn`,
# mapped in run_eval.py). Filipino (`fil`) is not among the 80, so its ZTTS2-Eval Mini split is skipped.
SUPPORTED_LANGUAGES="en zh yue ja ko fr de es it pt ru nl pl cs ro el fi tr ar hi id th vi fa sv da hu uk nb he bg hr sk ca ms"

# A generation job takes minutes (the largest split is generated in about a minute); a hang must
# not burn H200 hours. Lower it for a test run on a small budget, e.g. GEN_TIMEOUT=15m.
GEN_TIMEOUT="${GEN_TIMEOUT:-2h}"

# `hf jobs run` follows the job's log stream, and an API error on the way (e.g. a 502 Bad Gateway)
# ends the client but not the job: the job goes on and writes its results, while the chain sees a
# failed stage. So when the client fails, ask HF for the job's real stage, wait for it, and fetch
# its log.
JOB_POLL_SLEEP="${JOB_POLL_SLEEP:-30}"   # seconds between two looks at a job whose client died

# job_outcome <client output> -> 0 if the job that output names completed on HF, 1 otherwise.
job_outcome() {
    local jid stage misses=0
    jid=$(grep -oE "id: [0-9a-f]{16,}" "$1" 2>/dev/null | head -1 | awk '{print $2}')
    [[ -n "${jid}" ]] || return 1   # no job was created
    echo "── the client of job ${jid} failed; asking HF for the job itself."
    while :; do
        stage=$(hf jobs inspect "${jid}" --format json 2>/dev/null | python3 -c \
            "import sys, json; d = json.load(sys.stdin); d = d[0] if isinstance(d, list) else d; print((d.get('status') or {}).get('stage') or '')" \
            2>/dev/null) || true
        case "${stage}" in
            COMPLETED)
                echo "── job ${jid} completed on HF; its log:"
                hf jobs logs "${jid}" 2>/dev/null || true
                return 0 ;;
            ERROR|CANCELED|CANCELLED|DELETED)
                echo "── job ${jid} ended on HF in stage ${stage}."
                return 1 ;;
            "") misses=$((misses + 1))
                if [[ "${misses}" -ge 10 ]]; then
                    echo "── job ${jid}: HF does not answer; giving up on it."
                    return 1
                fi ;;
            *) misses=0 ;;
        esac
        sleep "${JOB_POLL_SLEEP}"
    done
}

# ── Stage 1: TTS generation. MODEL_CFG = "model_id batch_size". ──
# A minibatch is generated together (voxtream.batch.BatchSpeechGenerator). Mimi decodes frame by
# frame, with its streaming decoder, as the streaming path does.
generate_stage() {
    local _ BATCH_SIZE out rc
    read -r _ BATCH_SIZE <<< "${MODEL_CFG}"
    BATCH_SIZE="${BATCH_SIZE:-32}"   # tolerate a bare "model_id" with no second field
    set_prompt_ref   # FIXED_REF_DIR -> external per-language reference instead of the built-in voice
    out="$(mktemp "${TMPDIR:-/tmp}/voxtream3_gen_XXXXXX")"
    hf jobs run \
        --flavor "${FLAVOR}" --timeout "${GEN_TIMEOUT}" --secrets HF_TOKEN ${NAMESPACE_ARG} \
        --volume "hf://buckets/${RESULTS_BUCKET}:/results" "${TTS_IMAGE}" \
        bash -c "
            ${RUN_EVAL_INJECT}
            cd /app/voxtream3 && python run_eval.py \
                --model_id=${MODEL_ID} \
                --dataset_path=${DATASET_PATH} \
                --dataset=${DATASET} \
                --split=${SPLIT} \
                --language=${ASR_LANG} \
                --voice=${VOXTREAM3_VOICE} \
                --device=cuda:0 \
                --batch_size=${BATCH_SIZE} \
                --max_eval_samples=${MAX_EVAL_SAMPLES} \
                ${VOICE_CLONE_FLAG}${PROMPT_REF_ARGS} &&
            mkdir -p /results &&
            cp -r results/${MODEL_SAFE} /results/
        " 2>&1 | tee "${out}"
    rc=${PIPESTATUS[0]}
    # An image-pull failure is left to run_stage, which submits the job again.
    if [[ "${rc}" -ne 0 ]] && ! _is_transient_job_failure "${out}" && job_outcome "${out}"; then
        rc=0
    fi
    rm -f "${out}"
    return "${rc}"
}

# ── Models: "model_id batch_size" (CLI args override) ────────────────────────
MODEL_CONFIGS=(
    "herimor/voxtream3 32"
)
[[ $# -gt 0 ]] && MODEL_CONFIGS=("$@")

run_pipeline
