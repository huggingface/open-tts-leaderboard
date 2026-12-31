# Stage-1 environment for the tiny-voca-urdu backend, sourced by tiny-voca-urdu/submit_jobs.sh.
# Defines GEN_IMAGE and gen_setup.
#
# No Docker Space needed. tiny-voca-urdu is a 4.5 M PyTorch model (apache-2.0) that runs on CPU, so the
# job uses the public slim Python image and pip-installs the pinned packages at job start. The checkpoint
# (tiny-voca-urdu-v2.pt) and the inference code with its Urdu front end (code/tiny_voca/) come from the
# model repo at the revision pinned in run_eval.py. The front end phonemizes with eSpeak NG's Urdu voice
# (GPL-3.0) from the espeakng-loader wheel, which bundles the library and its data, so no apt install is
# needed and the phonemes do not depend on the image's system packages. 0.2.4 is the version the model was
# trained with.
GEN_IMAGE="${GEN_IMAGE:-python:3.12-slim}"

# gen_setup <device> → `... &&` install snippet for the job body. CPU only: the device is not used.
# torch (CPU wheel) runs the model; espeakng-loader is the front end's eSpeak NG; the rest are the shared
# stage-1 deps.
gen_setup() {
    cat <<INSTALL
pip install --no-cache-dir -q --index-url https://download.pytorch.org/whl/cpu torch==2.8.0+cpu &&
pip install --no-cache-dir -q \
    numpy==2.4.2 soundfile==0.13.1 datasets==3.6.0 tqdm==4.70.1 huggingface_hub==0.36.2 \
    espeakng-loader==0.2.4 &&
INSTALL
}
