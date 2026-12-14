# Stage-1 environment for the NC-TTS backend, sourced by nc-tts/submit_jobs.sh (eval) and
# submit_ttfa_jobs.sh (TTFA probe). Defines GEN_IMAGE and gen_setup.
#
# No Docker Space needed: runs on the public PyTorch image (CUDA 12.8 / Python 3.11) and
# pip-installs the lightweight runtime deps plus neural-concat-tts (--no-deps, pinned to a
# GitHub commit) without touching the image's preinstalled CUDA PyTorch.
GEN_IMAGE="${GEN_IMAGE:-pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime}"
NC_TTS_COMMIT="${NC_TTS_COMMIT:-0588ed97ff6ab1a0d94d7a876536b203757739d8}"
GEN_PIP_DEPS="${GEN_PIP_DEPS:-soundfile pyyaml cmudict huggingface-hub 'brotli>=1.1.0' g2p-en 'datasets<4.0' tqdm}"

# gen_setup <device> -> `... &&` install snippet for the job body.
# Cap BLAS/OpenMP threads to 1 and disable Intel OpenMP spin-wait (KMP_BLOCKTIME=0):
# conda MKL/libiomp5 in the PyTorch image otherwise spin-waits 200 ms per tiny Viterbi
# join matmul inside cgroup-capped containers.
gen_setup() {
    cat <<INSTALL
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 KMP_BLOCKTIME=0 && \
pip install --no-cache-dir -q ${GEN_PIP_DEPS} && \
pip install --no-cache-dir -q --no-deps \
    'neural-concat-tts @ https://github.com/KarlHajal/neural-concat-tts/archive/${NC_TTS_COMMIT}.zip' &&
INSTALL
}
