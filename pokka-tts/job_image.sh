# Shared by full CUDA evaluations and GPU/CPU streaming probes (no Docker Space needed).
# Uses the published prebuilt manylinux pokka-tts wheel (native Rust CUDA via libcuda.so.1 + CPU SIMD).
GEN_IMAGE="${GEN_IMAGE:-python:3.12}"
POKKA_VERSION="${POKKA_VERSION:-1.0.5}"

gen_setup() {
    echo "pip install --no-cache-dir -q 'pokka-tts[cjk]==${POKKA_VERSION}' datasets==3.6.0 tqdm==4.70.2 'huggingface_hub>=0.25' &&"
    # Quality jobs already include the pin in inject_run_eval.
    if [[ -n "${TTFA_INJECT:-}" ]]; then
        echo "${HF_PIN_INJECT}"
    fi
}
