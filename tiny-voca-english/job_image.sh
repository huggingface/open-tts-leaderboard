# Stage-1 environment for the tiny-voca-english backend, sourced by tiny-voca-english/submit_jobs.sh.
# Defines GEN_IMAGE and gen_setup.
#
# No Docker Space needed. tiny-voca-english is a 4.5 M model whose inference is an ONNX graph that runs
# on CPU (apache-2.0), so the job uses the public slim Python image and pip-installs the pinned packages
# at job start. The weights (onnx/model.onnx + onnx/model.json), the phonemizer code (code/dizione/, the
# vendored dizione the model card documents) and its data (phonemizer/) all come from the model repo at
# the revision pinned in run_eval.py. dizione is pure Python + NumPy, so no espeak-ng, no git, no torch.
GEN_IMAGE="${GEN_IMAGE:-python:3.12-slim}"

# gen_setup <device> → `... &&` install snippet for the job body. CPU only: the device is not used.
# onnxruntime runs the model; the rest are the shared stage-1 deps (versions as tiny-voca-arabic).
gen_setup() {
    cat <<INSTALL
pip install --no-cache-dir -q \
    numpy==2.4.2 soundfile==0.13.1 datasets==3.6.0 tqdm==4.70.1 huggingface_hub==0.36.2 \
    onnxruntime==1.20.1 &&
INSTALL
}
