#!/usr/bin/env bash
# SPX TTS Mini, E06 FP32. Default to a local plan, even with a logged-in HF CLI.
set +x
umask 077
export HF_ENDPOINT=https://huggingface.co
unset HF_TOKEN SURD_HF_TOKEN HUGGING_FACE_HUB_TOKEN
export STAGE_RETRIES=0
export DRY_RUN="${DRY_RUN:-true}"
case "$DRY_RUN" in
    true) unset SPX_JOBS_TOKEN ;;
    false)
        : "${SPX_INPUT_BUCKET:?Set a private bucket with the prepared runtime and weights}"
        : "${RESULTS_BUCKET:?Set a dedicated results bucket}"
        : "${DATASET_NAMESPACE:?Set the namespace of your private evaluation datasets}"
        [[ ${SPX_ALLOW_PAID:-} == yes ]] || { echo "Paid execution disabled" >&2; exit 2; }
        export HF_TOKEN="${SPX_JOBS_TOKEN:?Use a dedicated Jobs credential}"
        unset SPX_JOBS_TOKEN
        hf jobs run --help 2>&1 | grep -q -- '--volume' || { echo "Upgrade the HF CLI for volumes" >&2; exit 2; }
        python - <<'PYTHON' || exit 2
import os
import re
from huggingface_hub import HfApi

api = HfApi(endpoint="https://huggingface.co")
bucket = os.environ["RESULTS_BUCKET"]
namespace = os.environ["DATASET_NAMESPACE"]
inputs = os.environ["SPX_INPUT_BUCKET"]
if inputs == bucket or not re.fullmatch(r"[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+", inputs):
    raise SystemExit("Use separate private input and result buckets")
if not re.fullmatch(r"[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+", bucket) or not re.fullmatch(r"[a-zA-Z0-9_-]+", namespace):
    raise SystemExit("Invalid namespace or bucket")
if not re.fullmatch(r"[a-zA-Z0-9_-]*", os.getenv("ORG_NAME", "")):
    raise SystemExit("Invalid Jobs namespace")
if api.whoami()["auth"]["accessToken"]["role"] != "fineGrained":
    raise SystemExit("Use a fine-grained Jobs token")
if api.bucket_info(inputs).private is not True:
    raise SystemExit("Private input bucket required")
if api.bucket_info(bucket).private is not True:
    raise SystemExit("Private results bucket required")
for name in ("seed_tts_eval", "cv3_eval"):
    if api.dataset_info(f"{namespace}/{name}").private is not True:
        raise SystemExit("Private evaluation datasets required")
PYTHON
        ;;
    *) echo "DRY_RUN must be true or false" >&2; exit 2 ;;
esac
unset DATASET_PATH CV3_EVAL_PATH DATASET_CONFIGS SPACE
unset ZTTS2_EVAL_MINI_PATH GRADIUM_EVAL_PATH MINIMAX_EVAL_PATH
VOICE_CLONE=false
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/tts_jobs_common.sh"

# Only the local CLI authenticates. Jobs receive mounted data, never the submitter token.
SCORER_SECRETS=()
SUPPORTED_LANGUAGES="en zh"
DEFAULT_STAGES="generate transcribe utmos"
MODEL_CONFIGS=("SurdAI/spx-tts-mini")
if (( $# > 1 )) || [[ $# == 1 && "$1" != "${MODEL_CONFIGS[0]}" ]]; then
    echo "Only SurdAI/spx-tts-mini is supported." >&2
    exit 2
fi
GEN_IMAGE="pytorch/pytorch:2.10.0-cuda12.8-cudnn9-devel"
RUN_EVAL_INJECT="$(inject_run_eval)"

generate_stage() {
    local limit=5m
    if [[ "${MAX_EVAL_SAMPLES}" == 8 ]]; then
        limit=4m
    elif [[ "${DATASET_NAME}" == seed_tts ]]; then
        limit=7m
        [[ "${ASR_LANG}" == zh ]] && limit=9m
    fi
    hf jobs run --flavor "${FLAVOR}" --timeout "${limit}" ${NAMESPACE_ARG} \
        --volume "hf://buckets/${SPX_INPUT_BUCKET}:/model:ro" \
        --volume "hf://datasets/${DATASET_PATH}:/dataset:ro" \
        --env SPX_MODEL_DIR=/model --env JOBS=8 --env HF_HUB_DISABLE_TELEMETRY=1 \
        --volume "hf://buckets/${RESULTS_BUCKET}:/results" "${GEN_IMAGE}" \
        bash -c "
            set -e
            ${RUN_EVAL_INJECT}
            python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name())' &&
            python -m pip install -q --disable-pip-version-check --no-cache-dir --target=/tmp/spx-deps 'cmake>=3.20,<4' 'datasets>=3.6,<5' \
                'huggingface_hub>=0.34,<2' 'safetensors>=0.5,<1' numpy==2.2.6 soundfile==0.12.1 tqdm &&
            export PYTHONPATH=/tmp/spx-deps:\${PYTHONPATH} PATH=/tmp/spx-deps/bin:\${PATH} &&
            cd /app/spx-tts-mini &&
            mkdir -p \"\${2%/*}\" && ln -s /dataset \"\$2\" &&
            python run_eval.py --model_id=\"\$1\" --dataset_path=\"\$2\" --dataset=\"\$3\" \
                --split=\"\$4\" --language=\"\$5\" --device=cuda:0 --max_eval_samples=\"\$6\" &&
            cp -r results/${MODEL_SAFE} /results/
        " spx-tts-mini "${MODEL_ID}" "${DATASET_PATH}" "${DATASET}" "${SPLIT}" "${ASR_LANG}" "${MAX_EVAL_SAMPLES}"
}

run_pipeline
