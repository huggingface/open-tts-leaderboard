# Stage-1 environment for the wilga backend, sourced by wilga/submit_jobs.sh.
# Defines GEN_IMAGE and gen_setup.
#
# No Docker Space needed. Wilga (lion-ai/wilga) is a 5.95M-parameter Polish and English TTS whose
# inference is an ONNX graph running on CPU (neural iSTFT vocoder, 24 kHz) with its own pure-Python +
# NumPy front ends bundled in the `wilga` PyPI package (no eSpeak, no git, no torch).
GEN_IMAGE="${GEN_IMAGE:-python:3.12-slim}"

# gen_setup <device> -> `... &&` install snippet for the job body. CPU only: the device is not used.
gen_setup() {
    cat <<INSTALL
pip install --no-cache-dir -q \
    wilga==0.3.0 onnxruntime==1.20.1 numpy==2.4.2 soundfile==0.13.1 datasets==3.6.0 tqdm==4.70.1 \
    huggingface_hub==0.36.2 &&
INSTALL
}
