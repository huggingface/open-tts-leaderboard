# Stage-1 environment for the Voxi Lite backend, sourced by voxi-lite/submit_jobs.sh. Defines GEN_IMAGE and gen_setup.
#
# No Docker Space needed: Voxi Lite runs on CPU, so the job uses the public slim Python image and pip-installs the
# pinned packages at job start. Weights, runtime and text front end all come from the model repo at the revision pinned
# in run_eval.py. The versions are those of the release's own requirements.txt (Python 3.11), without its server and
# test packages.
GEN_IMAGE="${GEN_IMAGE:-python:3.11-slim}"

# gen_setup <device> → `... &&` install snippet for the job body. CPU only: the device is not used.
# One pip call, so the CPU torch wheel is not replaced. The first line holds the shared stage-1 deps; pyarrow and pandas
# are pinned because newer pyarrow needs numpy 2, and the release is tested with numpy 1.26.
gen_setup() {
    cat <<INSTALL
pip install --no-cache-dir -q --extra-index-url https://download.pytorch.org/whl/cpu \
    datasets==3.6.0 pyarrow==18.1.0 pandas==2.2.3 tqdm==4.70.2 huggingface_hub==2.8.0 soundfile==0.14.0 \
    torch==2.15.0+cpu transformers==5.22.2 safetensors==0.8.0 sentencepiece==0.2.3 numpy==1.26.4 scipy==1.17.1 \
    onnxruntime==1.31.1 threadpoolctl==3.8.0 'misaki[en]==0.9.4' espeakng-loader==0.2.4 phonemizer-fork==3.3.2 \
    spacy==3.7.5 num2words==0.5.14 kokoro==0.9.4 loguru==0.7.3 \
    'en_core_web_sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.7.1/en_core_web_sm-3.7.1-py3-none-any.whl' &&
INSTALL
}
