#!/bin/bash
# HF Jobs TTS eval — suxin-light backend (fixed voice → generate → transcribe → UTMOS → score; no
# SIM). Mandarin + English. Runs locally; submits HF Jobs.
# Usage: HF_TOKEN=hf_... bash suxin-light/submit_jobs.sh ["TEQUILA123/suxin-light" ...]
# Smoke test: MAX_EVAL_SAMPLES=8 ONLY_LANGS="en zh" bash suxin-light/submit_jobs.sh
# CUDA override: SUXIN_DEVICE=cuda:0 bash suxin-light/submit_jobs.sh
# Shared orchestration (stages 2/3, injection, logging, scoring) lives in scripts/tts_jobs_common.sh.
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/tts_jobs_common.sh"

# ── Backend config ───────────────────────────────────────────────────────────
# Stage-1 environment: public Docker Space image. GEN_IMAGE and gen_setup live in job_image.sh;
# shared with submit_ttfa_jobs.sh so the TTFA probe uses the same image. Official quality is CPU
# INT8 on the h200 host; CPU jobs do not redo apt-get (deps are baked into the Space).
source "${BACKEND_DIR}/job_image.sh"
# onnxruntime intra-op threads (run_eval.py's --threads). Quality default is 4. TTFA still passes
# --threads=1 in submit_ttfa_jobs.sh. On CUDA the GPU EP does the convs; this still caps leftover
# CPU nodes.
SUXIN_LIGHT_THREADS="${SUXIN_LIGHT_THREADS:-4}"
# Official quality: CPU INT8 (CPUExecutionProvider, int8-excldec graph via SUXIN_GRAPH=auto) on the
# h200 host CPU. Flavor stays h200 (set centrally) — don't override. SUXIN_DEVICE=cuda:0 is an
# optional CUDA FP32 override.
SUXIN_DEVICE="${SUXIN_DEVICE:-cpu}"
# auto = fp32 ONNX on CUDA, int8-excldec on CPU. Override with fp32 or int8.
SUXIN_GRAPH="${SUXIN_GRAPH:-auto}"
GEN_TIMEOUT="${GEN_TIMEOUT:-2h}"
DEFAULT_STAGES="generate transcribe utmos"       # no SIM (fixed voice); UTMOS auto-skips non-en
RUN_EVAL_INJECT="$(inject_run_eval)"

# Mandarin + English (pypinyin + espeak-ng mixed frontend). MiniMax yue is skipped.
SUPPORTED_LANGUAGES="zh en"

echo "suxin-light: device=${SUXIN_DEVICE} graph=${SUXIN_GRAPH} threads=${SUXIN_LIGHT_THREADS} image=${GEN_IMAGE}"

# ── Stage 1: TTS generation ─────────────────────────────────────────────────
# Default: CPU EP on the h200 host, INT8 graph, 4 intra-op threads (see run_eval.py).
# --batch_size=1 is required: the graph's batch dim pads every row to the longest audio, and the
# pad is synthesised speech, not silence (no duration output to trim).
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
