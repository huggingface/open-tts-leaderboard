# Shared by full evaluations and the CPU streaming probe.
# Installs the patched Turkish-enabled neutts v2 Linux x86_64 wheel directly from the pinned
# ekremcet/neutts-mini-1-tr model repo (no Docker Space needed).
GEN_IMAGE="${GEN_IMAGE:-python:3.12}"
NEUTTS_TR_MODEL_ID="${NEUTTS_TR_MODEL_ID:-ekremcet/neutts-mini-1-tr}"
NEUTTS_TR_WHEEL="${NEUTTS_TR_WHEEL:-wheels/neutts-2.0.0-py3-none-linux_x86_64.whl}"

gen_setup() {
    echo "pip install -q huggingface_hub==2.8.0 datasets==5.2.0 tqdm==4.70.2 numpy==2.2.6 soundfile==0.13.1 &&"
    # Quality jobs already include the pin in inject_run_eval (before gen_setup runs).
    if [[ -n "${TTFA_INJECT:-}" ]]; then
        echo "${HF_PIN_INJECT}"
    fi
    echo "python -c \"import subprocess, sys; from huggingface_hub import hf_hub_download; whl = hf_hub_download('${NEUTTS_TR_MODEL_ID}', '${NEUTTS_TR_WHEEL}'); subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', whl])\" &&"
}
