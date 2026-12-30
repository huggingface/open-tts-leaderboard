#!/usr/bin/env bash
# SPX TTS Mini, E06 FP32. Default to a local plan, even with a logged-in HF CLI.
set +x
set -e
umask 077
export HF_ENDPOINT=https://huggingface.co
unset HF_TOKEN SURD_HF_TOKEN HUGGING_FACE_HUB_TOKEN
export STAGE_RETRIES=0
export DRY_RUN="${DRY_RUN:-true}"
case "$DRY_RUN" in
    true) unset SPX_JOBS_TOKEN ;;
    false)
        : "${RESULTS_BUCKET:?Set a dedicated results bucket}"
        : "${DATASET_NAMESPACE:?Set the namespace of your private evaluation datasets}"
        [[ ${SPX_ALLOW_PAID:-} == yes ]] || { echo "Paid execution disabled" >&2; exit 2; }
        export HF_TOKEN="${SPX_JOBS_TOKEN:?Use a dedicated Jobs credential}"
        unset SPX_JOBS_TOKEN
        hf jobs run --help 2>&1 | grep -q -- '--volume' || { echo "Upgrade the HF CLI for volumes" >&2; exit 2; }
        revisions=$(python - <<'PYTHON'
import os
import re
from huggingface_hub import HfApi

api = HfApi(endpoint="https://huggingface.co")
bucket = os.environ["RESULTS_BUCKET"]
namespace = os.environ["DATASET_NAMESPACE"]
if not re.fullmatch(r"[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+", bucket) or not re.fullmatch(r"[a-zA-Z0-9_-]+", namespace):
    raise SystemExit("Invalid namespace or bucket")
if not re.fullmatch(r"[a-zA-Z0-9_-]*", os.getenv("ORG_NAME", "")):
    raise SystemExit("Invalid Jobs namespace")
if api.whoami()["auth"]["accessToken"]["role"] != "fineGrained":
    raise SystemExit("Use a fine-grained Jobs token")
if api.bucket_info(bucket).private is not True:
    raise SystemExit("Private results bucket required")
if next(iter(api.list_bucket_tree(bucket)), None) is not None:
    raise SystemExit("Use a fresh empty results bucket for each run")
pins = []
for name in ("seed_tts_eval", "cv3_eval"):
    info = api.dataset_info(f"{namespace}/{name}")
    if info.private is not True or not re.fullmatch("[0-9a-f]{40}", info.sha or ""):
        raise SystemExit("Private evaluation datasets with pinned revisions required")
    pins.append(info.sha)
print(*pins)
PYTHON
        ) || exit 2
        read -r seed_rev cv3_rev <<< "$revisions"
        echo "Seed-TTS revision: $seed_rev, CV3 revision: $cv3_rev"
        ;;
    *) echo "DRY_RUN must be true or false" >&2; exit 2 ;;
esac
unset DATASET_PATH CV3_EVAL_PATH DATASET_CONFIGS SPACE
unset ZTTS2_EVAL_MINI_PATH GRADIUM_EVAL_PATH MINIMAX_EVAL_PATH
VOICE_CLONE=false
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/scripts/tts_jobs_common.sh"

# Only the local CLI authenticates. Jobs receive mounted data, never the submitter token.
SCORER_SECRETS=()
SCORER_TIMEOUT=8m
MAX_PARALLEL_CHAINS=4
SUPPORTED_LANGUAGES="en zh"
DEFAULT_STAGES="generate transcribe utmos"
if [[ ${STAGES:-$DEFAULT_STAGES} != "$DEFAULT_STAGES" ]]; then
    echo "Use the complete generation, transcription and UTMOS pipeline." >&2
    exit 2
fi
MODEL_CONFIGS=("SurdAI/spx-tts-mini")
if (( $# > 1 )) || [[ $# == 1 && "$1" != "${MODEL_CONFIGS[0]}" ]]; then
    echo "Only SurdAI/spx-tts-mini is supported." >&2
    exit 2
fi
source "${BACKEND_DIR}/job_image.sh"
RUN_EVAL_INJECT="$(inject_run_eval)"

generate_stage() {
    local limit=4m source="${DATASET_PATH}"
    case "$DATASET_NAME" in
        seed_tts) source+="@${seed_rev}" ;;
        cv3) source+="@${cv3_rev}" ;;
    esac
    if [[ "${MAX_EVAL_SAMPLES}" == 8 ]]; then
        limit=4m
    elif [[ "${DATASET_NAME}" == seed_tts ]]; then
        limit=6m
        [[ "${ASR_LANG}" == zh ]] && limit=7m
    fi
    hf jobs run --flavor "${FLAVOR}" --timeout "${limit}" ${NAMESPACE_ARG} \
        --volume "hf://datasets/${source}:/dataset:ro" \
        --env JOBS=8 --env HF_HUB_DISABLE_TELEMETRY=1 \
        --volume "hf://buckets/${RESULTS_BUCKET}:/results" "${GEN_IMAGE}" \
        bash -c "
            set -e
            ${RUN_EVAL_INJECT}
            python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name())' &&
            $(spx_install)
            cd /app/spx-tts-mini &&
            mkdir -p \"\${2%/*}\" && ln -s /dataset \"\$2\" &&
            python run_eval.py --model_id=\"\$1\" --dataset_path=\"\$2\" --dataset=\"\$3\" \
                --split=\"\$4\" --language=\"\$5\" --device=cuda:0 --max_eval_samples=\"\$6\" &&
            cp -r results/${MODEL_SAFE} /results/
        " spx-tts-mini "${MODEL_ID}" "${DATASET_PATH}" "${DATASET}" "${SPLIT}" "${ASR_LANG}" "${MAX_EVAL_SAMPLES}"
}

# Validate the whole requested run before emitting any composite score.
score_verified_manifests() {
    PYTHONPATH="${REPO_ROOT}" python - "./results/${MODEL_FOLDER}" "${MODEL_ID}" \
        "${MAX_EVAL_SAMPLES}" "${ONLY_LANGS:-en zh}" "${ONLY_DATASETS}" "${MANIFEST_NAMES[@]}" <<'PYTHON'
import contextlib
import io
import json
import math
from pathlib import Path
import sys

from normalizer.eval_utils import score_results

root, model, cap, languages, subset, *names = sys.argv[1:]
root = Path(root).resolve()
counts = {
    "seed_tts_eval_tts": {"zh": 2020, "en": 1088},
    "cv3_eval_zero_shot": {"zh": 500, "en": 500},
    "minimax_eval_tts": {"zh": 100, "en": 100},
    "ztts2_eval_mini_clean": {"zh": 95, "en": 53},
    "gradium-hard-sentences-202610_tts": {"en": 500},
}
expected = {f"-{key}_{lang}.jsonl": n for key, sizes in counts.items()
            for lang, n in sizes.items() if lang in languages.split()}
groups = {}
for name in names:
    suffix, = [s for s in expected if name.endswith(s)]
    total = expected.pop(suffix)
    target = min(total, int(cap)) if int(cap) > 0 else total
    rows = [json.loads(line) for line in (root / name).read_text().splitlines()]
    paths = {r["audio_filepath"] for r in rows}
    if len(rows) != target or len(paths) != target:
        raise ValueError(f"{name}: expected {target} distinct audio entries")
    for row in rows:
        if not row["text"] or not row["asr_model"] or not isinstance(row["pred_text"], str):
            raise ValueError(f"{name}: missing transcription fields")
        if any(not math.isfinite(row[k]) or row[k] <= 0 for k in ("time", "duration")):
            raise ValueError(f"{name}: invalid timing")
    lang = Path(name).stem.rsplit("_", 1)[1]
    if lang == "en":
        scores = json.loads((root / f"UTMOS_{Path(name).stem}.json").read_text())["scores"]
        if scores.keys() != paths or not all(map(math.isfinite, scores.values())):
            raise ValueError(f"{name}: incomplete UTMOS results")
    groups.setdefault(lang, []).append(name)
if not groups or (not subset and expected):
    raise ValueError(f"Incomplete evaluation: {sorted(expected)}")
report = io.StringIO()
with contextlib.redirect_stdout(report):
    for lang, files in groups.items():
        _, results = score_results(str(root), model, language=lang, manifests=files)
        if len(results) != len(files) or not all(math.isfinite(r["wer"]) for r in results.values()):
            raise ValueError(f"Incomplete scoring for {lang}")
print(report.getvalue(), end="")
PYTHON
}

run_pipeline
