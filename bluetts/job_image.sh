# Stage-1 environment for the BlueTTS backend, sourced by bluetts/submit_jobs.sh (eval) and submit_ttfa_jobs.sh
# (TTFA probe), so both measure the same install. Defines GEN_IMAGE and gen_setup.
#
# No Docker Space needed: `blue-onnx` (Python 3.12+) installs from prebuilt wheels, without PyTorch. On a GPU its CPU
# onnxruntime is swapped for onnxruntime-gpu, as the package documents; the `cuda` and `cudnn` extras bring the
# CUDA 12 and cuDNN 9 libraries, which run_eval.py loads with onnxruntime.preload_dlls(). 1.26 is the last release
# built for CUDA 12 (1.27+ needs CUDA 13 and a matching driver).
GEN_IMAGE="${GEN_IMAGE:-python:3.12-slim}"
GEN_PIP_DEPS="${GEN_PIP_DEPS:-blue-onnx==3.1.0 onnxruntime==1.29.0 renikud-plus==0.6.0 numpy==2.5.5 huggingface_hub==2.8.0 \
datasets==3.6.0 librosa==1.0.1 soundfile==0.14.0 tqdm==4.70.2}"   # librosa: datasets<4 decodes the cloning prompts with it
GEN_GPU_DEPS="${GEN_GPU_DEPS:-'onnxruntime-gpu[cuda,cudnn]==1.26.0'}"

# gen_setup <device> → `... &&` install snippet for the job body. A cpu device keeps the package's own onnxruntime.
gen_setup() {
    local setup="pip install --no-cache-dir -q ${GEN_PIP_DEPS} &&"
    [[ "$1" == cpu ]] || setup="${setup} pip uninstall -y -q onnxruntime && pip install --no-cache-dir -q ${GEN_GPU_DEPS} &&"
    echo "${setup}"
}
