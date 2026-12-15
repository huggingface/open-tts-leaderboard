# Stage-1 environment for the Kaji TTS backend, sourced by kaji_tts/submit_jobs.sh. Defines GEN_IMAGE and gen_setup.
#
# No Docker Space needed: Kaji TTS is a 1.19 M model whose inference is one ONNX graph on CPU plus a pure-Python
# front end (NumPy only), so the job uses the public slim Python image and pip-installs the pinned packages at job
# start. Model, loader and front end all come from the model repo at the revision pinned in run_eval.py.
GEN_IMAGE="${GEN_IMAGE:-python:3.12-slim}"

# gen_setup <device> → `... &&` install snippet for the job body. CPU only: the device is not used.
# onnxruntime runs the model; the rest are the shared stage-1 deps.
gen_setup() {
    cat <<INSTALL
pip install --no-cache-dir -q \
    numpy==2.4.2 soundfile==0.13.1 datasets==3.6.0 tqdm==4.70.1 huggingface_hub==0.36.2 \
    onnxruntime==1.20.1 &&
INSTALL
}
