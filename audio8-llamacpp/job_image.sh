# Only the Air TTFA target uses this build. Stock llama-server lacks /audio8/stream.
# https://github.com/Edge0-AI/Audio8_TTS/blob/0f8c4fade0cb14e38fbf737d0488553f16a0d658/guides/llama-cpp.md
if [[ "$TTFA_DEVICE" == cpu ]]; then
    GEN_IMAGE=ubuntu:24.04
    # On busy cpu-upgrade hosts, four or eight OpenMP threads spent much of
    # the probe waiting to run. Two completed both controls with less contention.
    TTFA_CPU_THREADS="${TTFA_CPU_THREADS:-2}"
    # Full generation checks EOS and measures batch-1 RTFx on every row. This can
    # exceed the launcher's 8h default on cpu-upgrade. Keep explicit limits.
    TTFA_TIMEOUT="${TTFA_TIMEOUT:-24h}"
else
    GEN_IMAGE=nvidia/cuda:12.8.1-devel-ubuntu24.04
fi

gen_setup() {
    local cuda=""
    if [[ "$1" != cpu ]]; then
        cuda="-DGGML_CUDA=ON -DAUDIO8_CODEC_CUDA=ON -DGGML_CUDA_FORCE_CUBLAS=ON -DCMAKE_CUDA_ARCHITECTURES=native"
    fi
    cat <<SETUP
set -e
apt-get update -qq
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
    ca-certificates git build-essential cmake ninja-build python3-venv
python3 -m venv /opt/air
export PATH=/opt/air/bin:/app/build/bin:\$PATH
pip install -q --no-cache-dir datasets==3.6.0 huggingface_hub==0.36.0 requests==2.32.5 numpy==2.5.5 pyarrow==26.0.1
cd /app
git init -q edge
git -C edge fetch --depth 1 https://github.com/Edge0-AI/Audio8_TTS.git 0f8c4fade0cb14e38fbf737d0488553f16a0d658
git -C edge checkout FETCH_HEAD -- llama_cpp
git init -q llama.cpp
git -C llama.cpp fetch --depth 1 https://github.com/ggml-org/llama.cpp.git d854d98bae598388ecea1ed84396587e5edc326d
git -C llama.cpp checkout -q FETCH_HEAD
python edge/llama_cpp/prepare.py --source llama.cpp
cmake -S llama.cpp -B build -G Ninja -C edge/llama_cpp/cmake/common.cmake \
    -DGGML_NATIVE=ON -DGGML_OPENMP=ON -DAUDIO8_CODEC_OPENMP=ON ${cuda}
cmake --build build --parallel 8 --target llama-server
SETUP
}
