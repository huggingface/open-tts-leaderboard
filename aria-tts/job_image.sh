# Stage-1 environment for the aria-tts backend, sourced by aria-tts/submit_jobs.sh. Defines
# GEN_IMAGE and gen_setup.
#
# No Docker Space needed. Aria (https://huggingface.co/manueldona/aria-tts) is a 6.1 M-parameter
# Italian TTS model trained from scratch at 24 kHz with a pure-Python MIT phonemizer (no eSpeak NG)
# and a differentiable source-filter synthesizer (DDSP, no neural vocoder). Runs on CPU.
GEN_IMAGE="${GEN_IMAGE:-python:3.12-slim}"

# Pin the aria package commit on GitHub (manuel-ds/aria-tts main).
ARIA_TTS_COMMIT="${ARIA_TTS_COMMIT:-48e5b426b42eedbbce0b85a76d9b9f2415b80a68}"

# gen_setup <device> -> `... &&` install snippet for the job body. CPU only: device is not used.
# Torch (CPU wheel) goes in first from the CPU index; then the pinned leaderboard stack and the
# aria package (--no-deps, as its pyproject pins newer local torch/hf-hub minimums).
gen_setup() {
    cat <<INSTALL
pip install --no-cache-dir -q --index-url https://download.pytorch.org/whl/cpu torch==2.8.0+cpu &&
pip install --no-cache-dir -q \
    numpy==2.4.2 soundfile==0.13.1 datasets==3.6.0 tqdm==4.70.1 huggingface_hub==0.36.2 \
    safetensors==0.8.0 &&
pip install --no-cache-dir -q --no-deps \
    "https://github.com/manuel-ds/aria-tts/archive/${ARIA_TTS_COMMIT}.tar.gz" &&
INSTALL
}
