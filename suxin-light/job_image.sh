# Stage-1 environment for the suxin-light backend, sourced by suxin-light/submit_jobs.sh (eval) and
# submit_ttfa_jobs.sh (TTFA probe), so both measure the same install. Defines GEN_IMAGE and
# gen_setup.
#
# Official method 1: public Docker Space image with the CPU quality-path deps already baked in
# (espeak-ng, libsndfile1, piper-tts's CPU onnxruntime, pypinyin, datasets). CPU jobs must not redo
# apt-get / pip at start. The Space may be paused; the image stays pullable.
#   Space: https://huggingface.co/spaces/TEQUILA123/evals-suxin-light
#   Image: hf.co/spaces/TEQUILA123/evals-suxin-light
#   Dockerfile copy (how the Space was built): suxin-light/Dockerfile
# Do NOT install onnxruntime-gpu in the Space: the CPU path must keep piper-tts's CPU onnxruntime.
#
# Weights and the in-repo ``suxin_tts`` package still come from the model repo at the pinned
# revision in run_eval.py. English G2P: piper-tts → espeak-ng (GPL-3.0). Chinese G2P is pypinyin.
GEN_IMAGE="${GEN_IMAGE:-hf.co/spaces/TEQUILA123/evals-suxin-light}"

# CUDA override only (SUXIN_DEVICE=cuda:0 / TTFA_DEVICE=cuda). 1.23 is the last ORT line built for
# CUDA 12 + cuDNN 9; 1.24+ needs CUDA 13 (see paradee-v1.3/job_image.sh). -U nvidia-cudnn-cu12:
# the image's own cuDNN can fail in ORT 1.23's cuDNN frontend on some convs. run_eval.py calls
# ort.preload_dlls() so the wheel is on the loader path.
GEN_GPU_DEPS="${GEN_GPU_DEPS:-onnxruntime-gpu==1.23.2 nvidia-cudnn-cu12}"

# gen_setup <device> → `... &&` install snippet for the job body.
# CPU (official quality + official TTFA): no-op; deps are already in the Space image.
# CUDA: uninstall the CPU onnxruntime wheel and install onnxruntime-gpu (no apt-get).
gen_setup() {
    if [[ "$1" == cpu ]]; then
        echo "true &&"
        return
    fi
    echo "pip uninstall -y -q onnxruntime && pip install --no-cache-dir -q -U ${GEN_GPU_DEPS} &&"
}
