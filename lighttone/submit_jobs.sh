#!/usr/bin/env bash
# Fixed voices only. Use DRY_RUN=true before submitting HF Jobs.
set -eo pipefail
if [[ "${DRY_RUN:-false}" != true && ( -z "${RESULTS_BUCKET:-}" || -z "${HF_TOKEN:-}" ) ]];then
  echo 'Provide your own RESULTS_BUCKET and HF_TOKEN for a paid evaluation.' >&2
  exit 2
fi
if [[ "$(uname -s)" == Darwin ]] && command -v gbase64 >/dev/null; then
  base64() { gbase64 "$@"; }
fi
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/tts_jobs_common.sh"
GEN_IMAGE="pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime"
GEN_PIP_DEPS="num2words==0.5.14 numpy==1.26.4 datasets==3.6.0 soundfile==0.13.1 onnxruntime-gpu==1.23.2 onnx==1.17.0 protobuf==6.32.1 g2pk2==0.0.3 nltk==3.9.2 jamo==0.4.1 python-mecab-ko==1.3.7 python-mecab-ko-dic==2.1.1.post2 inflect==7.5.0 phonemizer==3.3.0 espeakng-loader==0.2.4 pyopenjtalk-plus==0.4.1.post11 huggingface_hub==0.36.0 pyarrow==19.0.1 setuptools==80.9.0"
SUPPORTED_LANGUAGES="en ko ja"
SUPPORTS_VOICE_CLONE=false
RUN_EVAL_INJECT="$(inject_run_eval) $(inject_cmd_gz "${BACKEND_DIR}/batch_engine.py" /app/lighttone/batch_engine.py) $(inject_cmd_gz "${BACKEND_DIR}/english.py" /app/lighttone/english.py)"
generate_stage() {
    hf jobs run \
        --flavor "${FLAVOR}" --timeout 2h --secrets HF_TOKEN ${NAMESPACE_ARG} \
        --volume "hf://buckets/${RESULTS_BUCKET}:/results" "${GEN_IMAGE}" \
        bash -c "
            ${RUN_EVAL_INJECT}
            export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_DISABLE_XET=1 &&
            python -m pip install --disable-pip-version-check --no-cache-dir -q ${GEN_PIP_DEPS} &&
            cd /app/lighttone && python run_eval.py \
                --model_id=${MODEL_ID} \
                --dataset_path=${DATASET_PATH} \
                --dataset=${DATASET} \
                --split=${SPLIT} \
                --device=cuda:0 \
                --max_eval_samples=${MAX_EVAL_SAMPLES} &&
            cp -r results/${MODEL_SAFE} /results/
        "
}
MODEL_CONFIGS=("LightTone/LightTone-TTS-v3.2-Nano")
run_pipeline
