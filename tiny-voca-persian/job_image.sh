# Stage-1 environment for the tiny-voca-persian backend, sourced by tiny-voca-persian/submit_jobs.sh.
# Defines GEN_IMAGE and gen_setup.
#
# No Docker Space needed. tiny-voca-persian is a 4.5 M PyTorch model (apache-2.0) that runs on CPU, so the
# job uses the public slim Python image and pip-installs the pinned packages at job start. The checkpoint
# (tiny-voca-persian.pt) and the inference code with its Persian front end (code/tiny_voca/) come from the
# model repo at the revision pinned in run_eval.py. The front end's grapheme-to-phoneme step is
# mehdi-hf/persian-g2p-tiny (a small ByT5, MIT), pinned in run_eval.py and run with transformers on CPU.
GEN_IMAGE="${GEN_IMAGE:-python:3.12-slim}"

# gen_setup <device> → `... &&` install snippet for the job body. CPU only: the device is not used.
# torch (CPU wheel) runs the model; transformers runs the G2P; the rest are the shared stage-1 deps.
# huggingface_hub 2.x because transformers 5 needs it (as sanotts/job_image.sh).
gen_setup() {
    cat <<INSTALL
pip install --no-cache-dir -q --index-url https://download.pytorch.org/whl/cpu torch==2.8.0+cpu &&
pip install --no-cache-dir -q \
    numpy==2.4.2 soundfile==0.13.1 datasets==3.6.0 tqdm==4.70.1 huggingface_hub==2.4.0 \
    transformers==5.19.0 &&
INSTALL
}
