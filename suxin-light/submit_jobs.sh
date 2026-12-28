#!/bin/bash
# HF Jobs TTS eval — suxin-light backend (fixed voice → generate → transcribe → UTMOS → score; no
# SIM). Mandarin + English. Runs locally; submits HF Jobs.
# Usage: HF_TOKEN=hf_... bash suxin-light/submit_jobs.sh ["TEQUILA123/suxin-light" ...]
# Smoke test: MAX_EVAL_SAMPLES=8 ONLY_LANGS="en zh" bash suxin-light/submit_jobs.sh
# CPU INT8 4-thread override: SUXIN_DEVICE=cpu bash suxin-light/submit_jobs.sh
# Shared orchestration (stages 2/3, injection, logging, scoring) lives in scripts/tts_jobs_common.sh.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/tts_jobs_common.sh"

# ── Backend config ───────────────────────────────────────────────────────────
# Stage-1 environment: public Docker Space image. GEN_IMAGE and gen_setup live in job_image.sh;
# shared with submit_ttfa_jobs.sh so the TTFA probe uses the same image. Official quality is H200
# GPU (SUXIN_DEVICE=cuda:0); gen_setup then swaps in onnxruntime-gpu. SUXIN_DEVICE=cpu is an
# explicit override (INT8, 4 threads, no GPU pip; Space image already has CPU deps).
source "${BACKEND_DIR}/job_image.sh"
# onnxruntime intra-op threads (run_eval.py's --threads). Quality default is 4. TTFA still passes
# --threads=1 in submit_ttfa_jobs.sh (out of scope). On CUDA the GPU EP does the convs; this still
# caps leftover CPU nodes.
SUXIN_LIGHT_THREADS="${SUXIN_LIGHT_THREADS:-4}"
# Official quality: CUDA EP on the h200 host (flavor set centrally — don't override) with
# SUXIN_GRAPH=auto → fixedT1024, fixed_input_len=256, cudnn_conv_algo_search=EXHAUSTIVE,
# pin TEQUILA123/suxin-light@4a54dea7. The fixedT1024 graph caps each ONNX run at 1024 frames
# (~11.89 s) / 256 phoneme ids; synthesize_long sub-chunks over-budget sentences on that path.
# HEURISTIC stalls ~127 ms/run on H200 Hopper. SUXIN_DEVICE=cpu → INT8, fixed_input_len=0.
SUXIN_DEVICE="${SUXIN_DEVICE:-cuda:0}"
# auto = fixedT1024 ONNX on CUDA, int8-excldec on CPU. Override with fp32, int8, or fixedT1024.
SUXIN_GRAPH="${SUXIN_GRAPH:-auto}"
GEN_TIMEOUT="${GEN_TIMEOUT:-2h}"
DEFAULT_STAGES="generate transcribe utmos"       # no SIM (fixed voice); UTMOS auto-skips non-en
RUN_EVAL_INJECT="$(inject_run_eval)"

# Mandarin + English (pypinyin + espeak-ng mixed frontend). MiniMax yue is skipped.
SUPPORTED_LANGUAGES="zh en"

echo "suxin-light: device=${SUXIN_DEVICE} graph=${SUXIN_GRAPH} threads=${SUXIN_LIGHT_THREADS} image=${GEN_IMAGE}"

# ── Stage 1: TTS generation ─────────────────────────────────────────────────
# Default: CUDA EP on the h200 host, fixedT1024, 4 intra-op threads, fixed_input_len=256,
# EXHAUSTIVE (see run_eval.py). --batch_size=1 is required: the graph's batch dim pads every
# row to the longest audio, and the pad is synthesised speech, not silence (no duration output
# to trim).
generate_stage() {
    hf jobs run \
        --flavor "${FLAVOR}" --timeout "${GEN_TIMEOUT}" --secrets HF_TOKEN ${NAMESPACE_ARG} \
        --volume "hf://buckets/${RESULTS_BUCKET}:/results" "${GEN_IMAGE}" \
        bash -c "
            ${RUN_EVAL_INJECT}
            $(gen_setup "${SUXIN_DEVICE}")
            cd /app/suxin-light && python run_eval.py \
                --model_id=${MODEL_ID} \
                --dataset_path=${DATASET_PATH} \
                --dataset=${DATASET} \
                --split=${SPLIT} \
                --device=${SUXIN_DEVICE} \
                --graph=${SUXIN_GRAPH} \
                --threads=${SUXIN_LIGHT_THREADS} \
                --batch_size=1 \
                --max_eval_samples=${MAX_EVAL_SAMPLES} &&
            mkdir -p /results &&
            cp -r results/${MODEL_SAFE} /results/
        "
}

# ── Models: "model_id" (CLI args override) ───────────────────────────────────
MODEL_CONFIGS=("TEQUILA123/suxin-light")
[[ $# -gt 0 ]] && MODEL_CONFIGS=("$@")

run_pipeline
