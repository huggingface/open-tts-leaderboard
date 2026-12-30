# The public wheel includes the C engine, English front end and packed weights.
GEN_IMAGE="${GEN_IMAGE:-python:3.12-slim}"
GEN_PIP_DEPS="${GEN_PIP_DEPS:-kanti-tts==1.0.1 numpy==2.5.4 datasets==3.6.0 soundfile==0.14.0 tqdm==4.70.1 huggingface_hub==2.4.0}"

gen_setup() {
    echo "pip install --no-cache-dir -q ${GEN_PIP_DEPS} &&"
}
