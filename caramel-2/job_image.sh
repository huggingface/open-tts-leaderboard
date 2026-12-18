# Stage-1 environment for the Caramel-2 backend, sourced by caramel-2/submit_jobs.sh. Defines GEN_IMAGE and
# gen_setup. No Docker Space needed.
#
# Caramel-2 is written in MLX (built for Apple silicon). MLX also ships Linux wheels; `mlx[cuda12]` runs it on an
# NVIDIA GPU. It compiles some kernels at run time, which needs the CUDA headers ("Can not find locations of CUDA
# headers" on a plain Python image), so the job uses a PyTorch *devel* image (CUDA 12.8 toolkit, glibc 2.35 as the
# wheel needs). torch itself is unused. The model's authors have only tested Macs.
# ffmpeg is needed too: caramel.py's mastering step round-trips the audio through it when it is installed.
GEN_IMAGE="${GEN_IMAGE:-pytorch/pytorch:2.7.1-cuda12.8-cudnn9-devel}"
MLX_EXTRA="${MLX_EXTRA:-cuda12}"      # cuda12, cuda13 or cpu
# Versions of caramel-2's requirements.txt (huggingface_hub is left to `datasets`).
GEN_PIP_DEPS="${GEN_PIP_DEPS:-\"mlx[${MLX_EXTRA}]==0.32.5\" tokenizers==0.22.2 numpy==2.2.6 scipy==1.15.3 \
soundfile==0.13.1 pyloudnorm==0.2.0 datasets==5.2.0 tqdm==4.70.2}"

# gen_setup <device> -> `... &&` install snippet for the job body. The device is not used: MLX picks the GPU.
gen_setup() {
    echo "export CUDA_HOME=/usr/local/cuda && apt-get update -qq && apt-get install -y -qq ffmpeg >/dev/null && pip install --no-cache-dir -q ${GEN_PIP_DEPS} &&"
}
