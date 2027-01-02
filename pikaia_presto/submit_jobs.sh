#!/bin/bash
# Stage 1 for the English voice-cloning track. Use the shared scoring stages.
# Preview with DRY_RUN=true bash pikaia_presto/submit_jobs.sh.
VOICE_CLONE=true
ONLY_LANGS=en
ONLY_DATASETS="${ONLY_DATASETS:-seed_tts cv3 minimax ztts2_mini_clean higgs_ml}"
HF_PIN_STRICT=true
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/tts_jobs_common.sh" || exit 1
SUPPORTED_LANGUAGES=en
SUPPORTS_VOICE_CLONE=true
MODEL_CONFIGS=("pikaia-ai/Pikaia-Presto-310M 32")
if [[ "$DRY_RUN" != true ]]; then
    python3 - "$REPO_ROOT/model_revisions.json" "${MODEL_CONFIGS[0]%% *}" <<'PY' || exit 1
import json, re, sys
with open(sys.argv[1]) as f:
    if not re.fullmatch("[0-9a-f]{40}", json.load(f).get(sys.argv[2], "")):
        sys.exit("Pin the approved model revision in model_revisions.json first.")
PY
fi
# PyTorch 2.13.0, CUDA 13, Python 3.12. Use torchaudio 2.11 as in the H200 run.
GEN_IMAGE='pytorch/pytorch@sha256:db80a41f8428644cebcb3d75b0b62df334ab6c0e75785951eb25f48bfbd42407'
AUDIO='https://download-r2.pytorch.org/whl/cu130/torchaudio-2.11.0%2Bcu130-cp312-cp312-manylinux_2_28_x86_64.whl#sha256=3fba988f4301fe13547fe5e99c76d9ae36a27e19ded82eeffed9d2456e12edef'
RUN_EVAL_INJECT="$(inject_run_eval)"
generate_stage() {
    hf jobs run \
        --flavor "${FLAVOR}" --timeout 30m --secrets HF_TOKEN ${NAMESPACE_ARG} \
        --volume "hf://buckets/${RESULTS_BUCKET}:/results" "${GEN_IMAGE}" \
        bash -c "
            ${RUN_EVAL_INJECT}
            cd /app/pikaia_presto &&
            python -m pip install -q --no-cache-dir numpy==2.4.6 scipy==1.18.1 safetensors==0.8.0 nltk==3.10.4 soundfile==0.14.0 g2p-en==2.1.0 inflect==7.6.0 einops==0.8.2 pyarrow==24.0.0 requests pyyaml 'huggingface-hub>=1.5,<2' 'setuptools<81' 'datasets>=4,<6' tqdm &&
            python -m pip install -q --no-cache-dir --no-deps --force-reinstall '${AUDIO}' vocos==0.1.0 encodec==0.1.1 &&
            OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0 \
            python run_eval.py --model_id='${MODEL_ID}' --voice_clone --batch_size=32 \
                --dataset_path='${DATASET_PATH}' --dataset='${DATASET}' --split='${SPLIT}' \
                --device=cuda:0 --max_eval_samples='${MAX_EVAL_SAMPLES}' &&
            mkdir -p /results && cp -r results/${MODEL_SAFE} /results/
        "
}
run_pipeline
