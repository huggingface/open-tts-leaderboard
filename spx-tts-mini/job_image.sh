# Shared dependencies for E06 FP32 quality and latency jobs.
GEN_IMAGE="pytorch/pytorch:2.10.0-cuda12.8-cudnn9-devel"

spx_install() {
    cat <<'INSTALL'
python -m pip install -q --disable-pip-version-check --no-cache-dir --target=/tmp/spx-deps \
    'cmake>=3.20,<4' 'datasets>=3.6,<5' 'huggingface_hub>=0.34,<2' \
    'safetensors>=0.5,<1' numpy==2.2.6 soundfile==0.12.1 tqdm &&
export PYTHONPATH=/tmp/spx-deps:${PYTHONPATH} PATH=/tmp/spx-deps/bin:${PATH} &&
INSTALL
}

# The generic TTFA launcher injects the probe but not the model revision map.
gen_setup() {
    inject_cmd_gz "${REPO_ROOT}/model_revisions.json" /app/hf_pin/model_revisions.json
    spx_install
}
