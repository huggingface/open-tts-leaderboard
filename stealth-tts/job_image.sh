# Stage-1 environment for the stealth-tts backend, sourced by stealth-tts/submit_jobs.sh (eval) and
# submit_ttfa_jobs.sh (TTFA probe), so both measure the same install. Defines GEN_IMAGE and gen_setup.
#
# No Docker Space needed. The job uses the public python:3.12 image and pip-installs the pinned
# stealth-tts package at job start. Weights are downloaded from the model repo at the revision
# pinned in run_eval.py. torch is the CPU wheel: the package uses it only to read the checkpoint.
GEN_IMAGE="${GEN_IMAGE:-python:3.12}"
STEALTH_TTS_VERSION="${STEALTH_TTS_VERSION:-0.1.0}"   # https://pypi.org/project/stealth-tts/0.1.0/
# Every package pinned (the versions the submitted local run used), so eval and TTFA jobs on different days
# install the same numerics.
GEN_PIP_DEPS="${GEN_PIP_DEPS:-stealth-tts==${STEALTH_TTS_VERSION} numpy==2.5.5 scipy==1.18.1 safetensors==0.8.0 \
threadpoolctl==3.8.0 datasets==3.6.0 soundfile==0.14.0 tqdm==4.70.2 huggingface_hub==1.33.0 verbalis==0.1.1}"

# gen_setup <device> -> `... &&` install snippet for the job body. CPU only: the device is not used.
gen_setup() {
    echo "pip install --no-cache-dir -q --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu &&
          pip install --no-cache-dir -q ${GEN_PIP_DEPS} &&"
}
