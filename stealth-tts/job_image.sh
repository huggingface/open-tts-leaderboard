# Stage-1 environment for the stealth-tts backend, sourced by stealth-tts/submit_jobs.sh (eval) and
# submit_ttfa_jobs.sh (TTFA probe), so both measure the same install. Defines GEN_IMAGE and gen_setup.
#
# No Docker Space needed. torch (CPU wheel) only reads the checkpoint and builds two fixed matrices; inference is
# the model repo's prebuilt Linux C++ kernels. Every package pinned to the versions of the submitted local run.
GEN_IMAGE="${GEN_IMAGE:-python:3.12}"
GEN_PIP_DEPS="${GEN_PIP_DEPS:-numpy==2.5.5 scipy==1.18.1 safetensors==0.8.0 threadpoolctl==3.8.0 datasets==3.6.0 \
soundfile==0.14.0 tqdm==4.70.2 huggingface_hub==1.33.0 verbalis==0.1.1}"

# gen_setup <device> -> `... &&` install snippet for the job body. CPU only: the device is not used.
gen_setup() {
    echo "pip install --no-cache-dir -q --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu &&
          pip install --no-cache-dir -q ${GEN_PIP_DEPS} &&"
}
