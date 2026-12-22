# Shared by full evaluations and the CPU streaming probe.
GEN_IMAGE="python:3.12"
gen_setup() {
    echo "pip install -q neutts==2.0.0 datasets==5.2.0 tqdm==4.70.2 huggingface_hub==2.8.0 &&"
    # Quality jobs already include the pin in inject_run_eval.
    if [[ -n "${TTFA_INJECT:-}" ]]; then
        echo "${HF_PIN_INJECT}"
    fi
}
