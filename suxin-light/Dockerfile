# Copy of https://huggingface.co/spaces/TEQUILA123/evals-suxin-light/blob/main/Dockerfile
# for reviewers. HF Jobs pull the already-built Space image
# (hf.co/spaces/TEQUILA123/evals-suxin-light); they do not rebuild this file.
#
# Open TTS Leaderboard stage-1 image for suxin-light CPU quality (INT8 + CPU EP).
# Matches suxin-light/job_image.sh's CPU path so HF Jobs do not redo apt-get/pip at start.
# Do NOT install onnxruntime-gpu here: the CPU path must keep piper-tts's CPU onnxruntime.
FROM pytorch/pytorch:2.7.1-cuda12.8-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1

# Retry apt: HF Space builders sometimes get 503s from Ubuntu archives (seen on espeak-ng/libsonic0).
# espeak-ng: system fallback for English G2P (MixedFrontend prefers piper-tts's bundled data).
# libsndfile1: soundfile wav writing in run_eval.py.
RUN set -eux; \
    printf 'Acquire::Retries "8";\nAcquire::http::Timeout "30";\nAcquire::https::Timeout "30";\n' \
        > /etc/apt/apt.conf.d/80-retries; \
    ok=0; \
    for i in 1 2 3 4 5 6; do \
        if apt-get update \
            && apt-get install -y --no-install-recommends --fix-missing espeak-ng libsndfile1; then \
            ok=1; break; \
        fi; \
        echo "apt attempt $i failed; sleeping before retry"; \
        sleep $((15 * i)); \
    done; \
    test "$ok" = 1; \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU quality-path pip deps (soundfile, datasets, tqdm, huggingface_hub, pypinyin, piper-tts).
# piper-tts pulls CPU onnxruntime.
RUN pip install --no-cache-dir \
        soundfile \
        datasets==3.6.0 \
        tqdm \
        huggingface_hub \
        pypinyin==0.55.0 \
        piper-tts==1.8.0

# Fail the BUILD (not a job) if the CPU install is broken. Also assert we did not end up
# with only a GPU wheel: CPUExecutionProvider must be available.
RUN python -c "\
import soundfile, datasets, tqdm, huggingface_hub, pypinyin, piper; \
import onnxruntime as ort; \
p = ort.get_available_providers(); \
print('onnxruntime', ort.__version__, 'providers', p); \
assert 'CPUExecutionProvider' in p, p; \
print('ok')"

# Copy the Space repo (eval scripts are injected at runtime by submit_jobs.sh).
COPY . /app

ENTRYPOINT ["bash"]

# Keep-alive CMD so the Space runtime stays healthy; `hf jobs run` overrides it.
EXPOSE 7860
CMD ["-c", "python3 -m http.server 7860"]
