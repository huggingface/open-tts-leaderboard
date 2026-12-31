# Open TTS Leaderboard

This repository contains the code for the Open TTS Leaderboard. The leaderboard is a Gradio Space that allows users to compare TTS models on a variety of datasets. The leaderboard is hosted at [hf-audio/open_tts_leaderboard](https://huggingface.co/spaces/hf-audio/open_tts_leaderboard).

[Hugging Face Jobs](https://huggingface.co/docs/hub/en/jobs) are used to launch evaluations in a reproducible manner. Each model family contains its own model folder with the necessary scripts for launching the evaluation.

The following datasets are used in the Open TTS Leaderboard:
1. [Seed TTS Eval](https://github.com/BytedanceSpeech/seed-tts-eval) (`tts` config): `en` (English) and `zh` (Chinese).
2. [CV3 Eval](https://github.com/QwenAudio/CV3-Eval): `en`, `zh`, `fr` (French), `es` (Spanish), `ja` (Japanese), `ko` (Korean), `it` (Italian), `de` (German), and `ru` (Russian) (`zero_shot` config, 500 samples per language).
3. [MiniMax Multilingual](https://huggingface.co/datasets/MiniMaxAI/TTS-Multilingual-Test-Set) (`tts` config): 100 samples x 24 languages. (Thai is scored with CER; Ukrainian is not supported by ASR)
4. [Neyshekar](https://huggingface.co/datasets/shekar-ai/Neyshekar) (`tts` config): `fa` (Persian), from its predefined test split (2,098 samples), scored with CER. A `tts_validation` config, from its validation split, is reserved for development. See the [dataset card](https://huggingface.co/datasets/hf-audio/neyshekar_eval) for how prompts and targets are paired.
5. [ZTTS2-Eval](https://github.com/Zyphra/ZTTS2-Eval) Mini ([Zyphra/ztts2_eval_mini](https://huggingface.co/datasets/Zyphra/ztts2_eval_mini), public): the benchmark's coreset panels, run and reported as two datasets: `clean` (`ztts2_mini_clean`: FLEURS-R, 35 languages, 3,500 items) and `in_the_wild` (`ztts2_mini_itw`: VoxBlink2, 20 languages, 1,919 items). In-The-Wild is wired in but opt-in, as it is not on the leaderboard yet. Transcribed with Whisper-large-v3 for languages it introduces: `fil` (Tagalog), `sv`, `da`, `hu`, `uk`, `nb`, `he`, `bg`, `hr`, `sk`, `ca` and `ms`, plus Polish, Czech, Finnish and Greek. Romanian and Persian use OmniASR. The remaining languages use Qwen3-ASR.
6. [Gradium TTS Hard Sentences](https://huggingface.co/datasets/gradium/tts-hard-sentences-202610) (`tts` config): `en`, `fr`, `es`, `pt` (Portuguese), and `de` (500 samples per language, text only so no voice cloning), redistributed publicly (CC BY 4.0) as [hf-audio/gradium-hard-sentences-202610](https://huggingface.co/datasets/hf-audio/gradium-hard-sentences-202610) with each sentence's structured entities extracted (`entities`, `entity_spans`; see `scripts/prepare_gradium_eval.py`).
7. [Higgs-Multilingual-Eval](https://github.com/boson-ai/Higgs-Multilingual-Eval) (`tts` config): 100 voice-cloning samples x 110 languages, one split per language. The 36 languages that the datasets above cover are transcribed as they are there (Qwen3-ASR, OmniASR for Romanian and Persian, or Whisper-large-v3 for Polish, Czech, Finnish, Greek and the twelve listed under ZTTS2-Eval Mini); the other 74 are transcribed with [Omnilingual ASR](https://huggingface.co/hf-audio/omniasr-llm-7b-v2). Burmese (`my`), Khmer (`km`) and Umbundu (`umb`, where ASR and reference split words differently) are scored with CER; Kikamba (`kam`) is scored with tilde vowels folded to plain ones. Voice cloning on all 110 languages; with a fixed voice (`VOICE_CLONE` not `true`) only the 74 languages no other dataset covers run, plus the 18 that only one or two other datasets cover (bg ca cs da el fa fi fil he hr hu ms nb ro sk sv uk yue), so that each language has at least three fixed-voice splits.

While human preference is the ultimate decider, **arenas cannot scale to keep up with the pace of TTS releases**. To this end, we use objective metrics to evaluate models on complementary aspects of performance:

1. **Intelligibility**: word/character error rate (WER and CER) between the target text and the generated audio's transcript, using [Qwen3 ASR](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf) (top ranking open-source model on the [Open ASR Leaderboard](https://huggingface.co/spaces/hf-audio/open_asr_leaderboard)) or Whisper and OmniASR according to the language (see the transcription stage below).
2. **Speed**: inverse real-time factor (RTFx) for batched offline inference on an H200 GPU, and time-to-first-audio (TTFA) for quantifying streaming batch size 1 latency on an A100 GPU and CPU.
3. **Speaker similarity** by computing the cosine similarity (SIM) between [WavLM speaker embeddings](https://huggingface.co/bezzam/wavlm_large_finetune_seed_tts_eval) of the generated audio and the reference clip. Note that not all models support voice cloning, so those models are omitted from this evaluation.
4. **Naturalness**: predicted MOS (1-5) with [UTMOS22 strong](https://github.com/tarepan/SpeechMOS) (UTMOS). UTMOS22 is trained on English only, so it is reported for `en` only. An optional [KOMOS](https://github.com/upskyy/komos) pilot reports Korean predicted MOS for `ko`.

By relying on objective metrics **evaluating a model drops from a couple weeks (for collecting votes) to a couple hours** ⚡

Our intention with this leaderboard is for it to be **shaped by the community**; we want to hear your feedback so the evaluations stay relevant and insightful.

## Table of contents

- [Setup for running evaluations](#setup-for-running-evaluations)
- [Batch evaluation (main tab)](#batch-evaluation-main-tab)
  - [Publishing results](#publishing-results)
- [Example costs](#example-costs)
- [Adding a new model](#adding-a-new-model)
- [Time-to-first audio (streaming) evaluation](#time-to-first-audio-streaming-evaluation)
- [Citation](#citation)

## Setup for running evaluations

#### 1. Hugging Face account:
- Create an account at https://huggingface.co/ and add credits for HF Jobs: https://huggingface.co/settings/billing
- Create a [WRITE token](https://huggingface.co/settings/tokens/new?tokenType=write) and add it as an environment variable
```bash
echo 'export HF_TOKEN="your_token_here"' >> ~/.bashrc
source ~/.bashrc
# double-check it got added
tail -n 3 ~/.bashrc
```
- Create a Storage Bucket to store results: https://huggingface.co/new-bucket

#### 2. Create a virtual environment for launching HF Jobs:
```
# Clone the repository
git clone git@github.com:ebezzam/open-tts-leaderboard.git
cd open-tts-leaderboard

# Create environment, e.g. with conda
conda create -n tts_leaderboard python=3.12 -y
conda activate tts_leaderboard
(tts_leaderboard) pip install -r requirements.txt
```

#### 3. Prepare the (private) datasets

Unfortunately the licenses of [Seed TTS](https://github.com/BytedanceSpeech/seed-tts-eval) and [CV3](https://github.com/QwenAudio/CV3-Eval) do not allow us to redistribute the datasets. However, the following scripts can be used to make personal (private) copies so that they are compatible with our evaluation scripts.
```
# seed tts eval
# -- download
(tts_leaderboard) pip install gdown
(tts_leaderboard) gdown 1GlSjVfSHkW3-leKKBlfrjuuTGqQ_xaLP -O seedtts_testset.tar
(tts_leaderboard) tar -xf seedtts_testset.tar
# -- upload to your account on HF
(tts_leaderboard) python scripts/prepare_seed_tts_eval.py YOUR_USERNAME/seed_tts_eval

# cv3 eval
# -- download
(tts_leaderboard) git clone git@github.com:QwenAudio/CV3-Eval.git
# -- upload to your account on HF
(tts_leaderboard) python scripts/prepare_cv3_eval.py YOUR_USERNAME/cv3_eval
```
Keep the repo names (`seed_tts_eval`, `cv3_eval`) as above, so that `DATASET_NAMESPACE=YOUR_USERNAME` points every job at your copies.

The [MiniMax](https://huggingface.co/datasets/MiniMaxAI/TTS-Multilingual-Test-Set) test set is CC BY-SA 4.0, so it is redistributed publicly as [hf-audio/minimax_eval](https://huggingface.co/datasets/hf-audio/minimax_eval) and jobs use it by default (`MINIMAX_EVAL_PATH`); no copy of your own is needed.

Likewise, [Neyshekar](https://huggingface.co/datasets/shekar-ai/Neyshekar) (Persian) is CC0 1.0, so it is redistributed publicly as [hf-audio/neyshekar_eval](https://huggingface.co/datasets/hf-audio/neyshekar_eval) and jobs use it by default (`NEYSHEKAR_EVAL_PATH`).

[ZTTS2-Eval](https://github.com/Zyphra/ZTTS2-Eval) Mini is public as [Zyphra/ztts2_eval_mini](https://huggingface.co/datasets/Zyphra/ztts2_eval_mini) and jobs use it by default (`ZTTS2_EVAL_MINI_PATH`). It is built with `python scripts/prepare_ztts2_eval_mini.py --ztts2-root <ZTTS2-Eval checkout>` (the prompt audio comes from ZTTS2-Eval's `scripts/prep/download_data.py`). Its In-The-Wild part is CC-BY-NC-SA-4.0 (non-commercial).

[Higgs-Multilingual-Eval](https://huggingface.co/datasets/bosonai/Higgs-Multilingual-Eval) is CC BY-SA 4.0, so it is redistributed publicly as [hf-audio/higgs_multilingual_eval](https://huggingface.co/datasets/hf-audio/higgs_multilingual_eval) and jobs use it by default (`HIGGS_ML_EVAL_PATH`). It is built with `python scripts/prepare_higgs_multilingual_eval.py`. A copy under another namespace must keep the repo name, which selects the ASR of each language.


#### 4. Smoke test

A quick smoke test (Transformers backend, single model, 8 samples of the English datasets) can verify that your setup is working:

```bash
DATASET_NAMESPACE="YOUR_USERNAME" \
RESULTS_BUCKET="YOUR_USERNAME/your_bucket_name" \
MAX_EVAL_SAMPLES=8 ONLY_LANGS="en" \
bash transformers/submit_jobs.sh "facebook/seamless-m4t-v2-large 32 "

### EXAMPLE OUTPUT
********************************************************************************
Results per dataset:
********************************************************************************
facebook/seamless-m4t-v2-large | hf-audio-cv3_eval_zero_shot_en: WER = 4.55 %, RTFx = 23.01
facebook/seamless-m4t-v2-large | hf-audio-seed_tts_eval_tts_en: WER = 0.00 %, RTFx = 19.46

********************************************************************************
Composite Results:
********************************************************************************
facebook/seamless-m4t-v2-large: WER = 2.27 %
facebook/seamless-m4t-v2-large: RTFx = 21.19
********************************************************************************
```


## Batch evaluation (main tab)

Each model family has its own folder (e.g. [kokoro/](kokoro/), [voxcpm2/](voxcpm2/), [transformers/](transformers/)) with a `submit_jobs.sh` that is run **locally** and submits HF Jobs to HF servers. The orchestration shared by all backends lives in [scripts/tts_jobs_common.sh](scripts/tts_jobs_common.sh).

For each (model, dataset split) pair, the pipeline runs four sequential HF Jobs (three if the model is not voice cloning), followed by scoring on your machine. An opt-in `komos` job can also score Korean audio. The splits of a model run in parallel; models run one after another.

```mermaid
flowchart LR
    subgraph local["<big><b>Your machine</b></big>"]
        submit["&lt;backend&gt;/submit_jobs.sh"]
        score["<b>4. Score</b><br/>WER/CER · RTFx · SIM"]
    end

    subgraph jobs["<big><b>HF Jobs (per model × split)</b></big>"]
        gen["<b>1. Generate</b><br/>&lt;backend&gt;/run_eval.py · H200"]
        asr["<b>2. Transcribe</b><br/>Qwen3-ASR / Whisper / OmniASR · L4"]
        sim["<b>3. Speaker similarity</b><br/>WavLM-SV · L4"]
        utmos["<b>4. UTMOS</b><br/>UTMOS22 · L4"]
        komos["<b>Optional: KOMOS</b><br/>Korean MOS · L4"]
    end

    ds[("Private datasets<br/>seed_tts_eval / cv3_eval")]
    bucket[("RESULTS_BUCKET<br/>wavs + JSONL manifests")]

    submit --> gen --> asr -->|voice cloning only| sim --> utmos
    asr --> utmos
    asr -->|optional, Korean only| komos
    ds --> gen
    gen -->|wavs + manifest| bucket
    asr <-->|pred_text| bucket
    sim <-->|sim| bucket
    utmos -->|UTMOS_*.json| bucket
    komos -->|KOMOS_*.json| bucket
    bucket -->|manifests only| score
```

1. **Generate** (`generate`): the backend's `run_eval.py` synthesizes every sample of the split and writes the wavs plus a JSONL manifest to `RESULTS_BUCKET`, in a folder per model.
2. **Transcribe** (`transcribe`): [transformers/transcribe.py](transformers/transcribe.py) transcribes the wavs with [Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B-hf), using the split's language as a hint. Polish, Czech, Finnish and Greek go to Whisper-large-v3 instead, on every dataset, because Qwen3-ASR misrecognizes them far more often (`WHISPER_LANGS` in the script). Romanian and Persian use `--asr_profile omniasr` across all datasets. Other ZTTS2-Eval Mini splits use `--asr_profile ztts2` instead (Whisper-large-v3 or Qwen3-ASR per language, as ZTTS2-Eval). Higgs-Multilingual-Eval uses the same recognizer as other benchmarks for languages they cover, and `--asr_profile omniasr` ([Omnilingual ASR](https://huggingface.co/hf-audio/omniasr-llm-7b-v2), at most 8 clips per batch to fit a 24 GB GPU) for the rest.
3. **Speaker similarity** (`sim`, voice cloning only): [transformers/score_similarity.py](transformers/score_similarity.py) compares each generated clip with its reference prompt, using the [Seed TTS Eval](https://github.com/BytedanceSpeech/seed-tts-eval#metrics) speaker-verification model (WavLM-large + ECAPA-TDNN, mirrored [here](https://huggingface.co/bezzam/wavlm_large_finetune_seed_tts_eval)).
4. **UTMOS** (`utmos`, `UTMOS_LANGS` only): [transformers/score_utmos.py](transformers/score_utmos.py) predicts a MOS for each wav with UTMOS22 strong.
5. **KOMOS** (`komos`, optional, Korean only): [transformers/score_komos.py](transformers/score_komos.py) scores Korean audio with `komos==0.0.2` and a pinned checkpoint in an isolated environment.
6. **Score** (on your machine): the model's manifests are synced to `./results/<model>` and scored per language:
   - **WER** after text normalization (CER for `zh`, `ja`, `ko`, `th`, `fa`; in Korean a Latin word is one CER token, as in ZTTS2-Eval; Arabic vowel marks and letter variants such as أ/إ/ا or ة/ه are folded, as in ZTTS2-Eval), pooled over the split (total errors / total reference words) with each utterance's errors capped at its reference length, so one runaway or hallucinated clip counts as at most 100% WER. In `en`, `fr`, `es`, `pt` and `de`, a written date, amount, code, time or range is scored against whichever of its correct readings is closest to the transcript (`normalizer/readings.py`). For integer ranges and multi-part software versions, score explicit separators as words. For example, “twenty twenty-five” for “20-25” loses one word (“to”), and “one two three” for “1.2.3” loses two dots. After expanding separators, folding hyphens and aligning compound words, the reference word count sets the row weight and error cap. Choosing an alternative reading leaves both unchanged. For English ISO dates, “2026-12-01” accepts “December first, 2026” and “the first of December, 2026” but rejects “January twelfth, 2026”. Ambiguous slash dates such as “12/01/2026” allow either interpretation.
   - **RTFx**: total audio duration divided by total generation time, measured in stage 1
   - **SIM**: mean speaker similarity, for voice cloning only
   - **UTMOS**: mean predicted MOS
   - **KOMOS**: Korean-only mean over successfully scored files, with coverage and model provenance; no composite average

The stages are separate jobs because the TTS, ASR and speaker-similarity models have conflicting dependencies: stage 1 uses the backend's own image (usually a Docker Space, or a public registry image such as `pytorch/pytorch`), and stages 2-4 share [bezzam/evals](https://huggingface.co/spaces/bezzam/evals).

| Stage | Flavor | Hardware |
|---|---|---|
| 1. Generate | `h200` | 1x Nvidia H200 (141 GB) |
| 2. Transcribe | `l4x1` | 1x Nvidia L4 (24 GB) |
| 3. Speaker similarity | `l4x1` | 1x Nvidia L4 (24 GB) |
| 4. UTMOS | `l4x1` | 1x Nvidia L4 (24 GB) |
| Optional KOMOS | `l4x1` | 1x Nvidia L4 (24 GB); CPU supported via the local CLI |

RTFx is measured in stage 1, so every model is generated on the **same** flavor (`h200`); don't override `FLAVOR` in a backend. See the [HF Jobs documentation](https://huggingface.co/docs/huggingface_hub/main/en/guides/jobs#select-the-hardware) for pricing.

All outputs are written to the bucket set by `RESULTS_BUCKET` (default: the official [hf-audio/tts_leaderboard_h200](https://huggingface.co/buckets/hf-audio/tts_leaderboard_h200)).

Useful environment variables (see [scripts/tts_jobs_common.sh](scripts/tts_jobs_common.sh) for all of them):

| Variable | Default | Purpose |
|---|---|---|
| `DATASET_NAMESPACE` | `hf-audio` | Namespace holding your private `seed_tts_eval` / `cv3_eval` copies |
| `RESULTS_BUCKET` | `hf-audio/tts_leaderboard_h200` | Bucket the jobs write to |
| `MAX_EVAL_SAMPLES` | `-1` (all) | Cap samples per split, e.g. `8` for a smoke test |
| `ONLY_DATASETS` | (all but the opt-in `ztts2_mini_itw`) | Only run these of the backend's datasets (naming `ztts2_mini_itw` includes it), by [registry](#datasets-and-languages) name (`seed_tts cv3 minimax neyshekar ztts2_mini_clean ztts2_mini_itw gradium higgs_ml`) or repo name (`ztts2_eval_mini` = both ZTTS2 panels), e.g. `"minimax"` |
| `ONLY_LANGS` | (all) | Only run the splits in these languages, e.g. `"en zh"` |
| `DRY_RUN` | `false` | Print the (model, split) combos a run would submit, without submitting anything |
| `STAGES` | `generate transcribe sim utmos` | Subset of stages, e.g. `"transcribe sim"` to re-score existing wavs. Add the optional `komos` stage to score Korean (`ko`) outputs |
| `VOICE_CLONE` | `false` | Clone the prompt speaker (backends that support both modes) |
| `ASR_OVERWRITE` / `SIM_OVERWRITE` | `false` | Recompute `pred_text` / `sim` instead of resuming. SIM is always recomputed when `generate` runs; set `SIM_OVERWRITE=true` only to re-score existing audio with `STAGES="sim"` |
| `ORG_NAME` | (none) | Run the jobs under an organization's namespace |
| `ZTTS2_EVAL_MINI_PATH` | `Zyphra/ztts2_eval_mini` | ZTTS2-Eval Mini dataset repo (public) |
| `HIGGS_ML_EVAL_PATH` | `hf-audio/higgs_multilingual_eval` | Higgs-Multilingual-Eval dataset repo (public) |

Examples:
```bash
# all configured models + splits of a backend
bash kokoro/submit_jobs.sh

# only MiniMax German and French; DRY_RUN=true lists the splits without submitting
ONLY_DATASETS=minimax ONLY_LANGS="de fr" DRY_RUN=true bash voxcpm2/submit_jobs.sh

# a specific model (overrides the backend's MODEL_CONFIGS; format is backend-specific)
VOICE_CLONE=true bash transformers/submit_jobs.sh "vibevoice/VibeVoice-1.5B-hf 32 512"

# re-score a local copy of the manifests, e.g. for one language
python scripts/score_model.py --model_id hexgrad/Kokoro-82M --language en
```

To investigate a split's score, add `--utterance_jsonl audit.jsonl` to `score_model.py`. Choose a new file outside the results directory so future runs only discover input manifests. The report contains normalized text, so treat it like the source transcripts.

Each row names the selected manifest relative to the results directory and its one-based line number. It shows the tokens sent to the headline WER or CER alignment, the raw insertion, deletion and substitution counts, and the capped errors and reference weight used in scoring. Within one manifest, divide the sum of `capped_errors` by the sum of `reference_length` and multiply by 100 to recover the percentage (zero for zero total weight). Use the recorded weight even when an alternative reading has a different number of tokens.

Job logs are written to `<backend>/job_logs/`. Live status is at https://huggingface.co/settings/jobs.

#### Datasets and languages

The datasets and their splits are defined once, in the registry in [scripts/tts_jobs_common.sh](scripts/tts_jobs_common.sh) (`dataset_repo` / `dataset_splits`). A backend only lists the languages its model speaks:
```bash
SUPPORTED_LANGUAGES="en zh fr de es"           # default (empty): every language
```
`run_pipeline` runs every split of every dataset whose language is in `SUPPORTED_LANGUAGES`, and skips the rest. A backend that must leave a whole dataset out can set `DATASETS` (default: every dataset in the registry), e.g. `DATASETS="seed_tts cv3 minimax"`. A backend whose rule depends on the model or the mode (e.g. one checkpoint per language, or languages only in voice-cloning mode) overrides `supports_language()` instead, calling `language_supported` for the `SUPPORTED_LANGUAGES` check: see [zonos3-mini/submit_jobs.sh](zonos3-mini/submit_jobs.sh) or [transformers/submit_jobs.sh](transformers/submit_jobs.sh).

To add a dataset, add it to `DATASET_NAMES`, `dataset_repo` and `dataset_splits` in the registry; to add a language to an existing dataset, add the split to `dataset_splits`. Either way every backend that supports the language picks it up, with no change to the backends (check with `DRY_RUN=true`).

#### Pinned model revisions

Every job downloads the models at the commit pinned in [model_revisions.json](model_revisions.json). To maintain the list:
```bash
python scripts/pin_revisions.py                    # pin new models (MODEL_CONFIGS, scorers) at their current main
python scripts/pin_revisions.py --add org/name     # e.g. a repo logged as UNPINNED
python scripts/pin_revisions.py --check            # pinned repos whose main moved, with the new commits
python scripts/pin_revisions.py --bump org/name    # re-pin after reviewing those commits
```

#### Publishing results

The leaderboard reads its CSVs from [hf-audio/tts_leaderboard_results](https://huggingface.co/datasets/hf-audio/tts_leaderboard_results) (private dataset). [scripts/open_results_pr.py](scripts/open_results_pr.py) scores the bucket manifests the same way as above and opens a PR on that repo with the model's rows. Without `--open_pr` it is a dry run:
```bash
python scripts/open_results_pr.py --model_id openbmb/VoxCPM2 \
    --license apache-2.0 --voice_cloning yes --batch_inference no \
    --num_languages 9 --model_size_b 0.5 --transformers no --open_pr
```

A new versions entry should be set in the HF space code [here](https://huggingface.co/spaces/hf-audio/open_tts_leaderboard/blob/main/leaderboard_data.py#L50).


## Example costs

Full runs on 11 combos (Seed-TTS `en`/`zh` + CV3 `en`/`zh`/`fr`/`es`/`de`/`it`/`ja`/`ko`/`ru`), in October 2026, counting job running time only:

- `facebook/seamless-m4t-v2-large`: Transformers backend, default voice (no SIM), batch size 32
- `k2-fsa/OmniVoice`: voice cloning (`VOICE_CLONE=true`), batch size 32

| Stage | Seamless | OmniVoice (voice cloning) |
|---|---|---|
| 1. Generate (`h200`, $5.00/h) | 11 jobs, 12 min: $1.01 | 11 jobs, 49 min: $4.09 |
| 2. Transcribe (`l4x1`, $0.80/h) | 11 jobs, 25 min: $0.34 | 11 jobs, 26 min: $0.34 |
| 3. Speaker similarity (`l4x1`, $0.80/h) | — | 11 jobs, 43 min: $0.57 |
| 4. UTMOS (`l4x1`, $0.80/h, English only) | 2 jobs, 3 min: $0.04 | 2 jobs, 4 min: $0.05 |
| **Total** | **≈ $1.40** | **≈ $5.05** |

Seamless is fast and batched, so most of each of its generation jobs (~1 min per combo) is image and model loading; OmniVoice takes ~4 min per combo (~8 min for Seed-TTS `zh`, the largest split). Stage 1 scales with the model's speed: a slower model, or one that generates one sample at a time, can cost 10-100x more there. Stages 2-4 scale with the amount of audio, so they stay roughly constant.


## Adding a new model

> [!TIP]
> **Let your coding agent do the heavy lifting!** Ask it to:
> - make a new folder to evaluate the new model, linking it to a documentation page with usage
> - use batch inference if possible, with max batch size of 32
> - implement the TTFA probe if the model supports streaming
> - (if you give it permission to your HF account) make a Docker Space to run the model via HF Jobs, taking inspiration from one of the existing configurations [here](https://huggingface.co/collections/bezzam/tts-eval), or skip the Space if a public registry image plus a few `pip install`s is enough

1. **Create the environment image.** Create a **public** [Docker Space](https://huggingface.co/new-space?sdk=docker) (HF Jobs can't pull private ones), e.g. `YOUR_USERNAME/evals-<backend>`, whose `Dockerfile` installs the model's dependencies. It only needs the Dockerfile; the eval scripts are injected at runtime. See the existing Spaces [here](https://huggingface.co/collections/bezzam/tts-eval). Models that run with `transformers` can instead be added to the [transformers/](transformers/) backend.

   **No Space needed for light dependencies.** If an existing public image on a Docker registry (e.g. `pytorch/pytorch` on Docker Hub) already has the heavy dependencies, skip the Space: pass that image to `hf jobs run` and `pip install` the remaining packages at the start of the job command. [indic-tiny-tts/submit_jobs.sh](indic-tiny-tts/submit_jobs.sh) is an example (`GEN_IMAGE` + `GEN_PIP_DEPS`). To also run the [TTFA probe](#time-to-first-audio-streaming-evaluation) without a Space, put the image and the install in `<backend>/job_image.sh` (`GEN_IMAGE` + `gen_setup <device>`), source it from `submit_jobs.sh`, and leave the Space field of the `TTFA_TARGETS` entry empty: see [paradee-v1.3/job_image.sh](paradee-v1.3/job_image.sh). Use a Space when the install is slow or fragile (compiled extensions, system packages, pinned forks), so every job doesn't redo it.
2. **Write `<backend>/run_eval.py`**, which evaluates one dataset split. The shared helpers in [scripts/run_eval_utils.py](scripts/run_eval_utils.py) handle the parts common to every backend, so the script mostly contains the model-specific code. It should:
   - synthesize the `text` column, cloning from `prompt_audio` / `prompt_text` when `--voice_clone` is set (off by default)
   - time generation only, after `--warmup_steps` untimed warm-up batches (default 2), so RTFx is fair
   - write the wavs and a manifest with the shared helpers
   - optionally support `--ttfa_probe N` so the model can be included in the [TTFA evaluation](#time-to-first-audio-streaming-evaluation)

   [kokoro/run_eval.py](kokoro/run_eval.py) is a short fixed-voice example, and [voxcpm2/run_eval.py](voxcpm2/run_eval.py) is a voice-cloning example.
3. **Write `<backend>/submit_jobs.sh`**, which sources [scripts/tts_jobs_common.sh](scripts/tts_jobs_common.sh) and then:
   - sets `TTS_SPACE` (your Docker Space), or its own registry image if it doesn't use a Space, and `RUN_EVAL_INJECT="$(inject_run_eval)"`
   - defines `generate_stage()`, the `hf jobs run` command for stage 1
   - sets `SUPPORTS_VOICE_CLONE=true` if the model can clone
   - sets `SUPPORTED_LANGUAGES`, the model card's languages (see [Datasets and languages](#datasets-and-languages))
   - sets `MODEL_CONFIGS`, then calls `run_pipeline`
4. **Pin the model**: `python scripts/pin_revisions.py` adds the new model ids to [model_revisions.json](model_revisions.json) (see [Pinned model revisions](#pinned-model-revisions)).
5. **Smoke test**: check the splits with `DRY_RUN=true bash <backend>/submit_jobs.sh`, run `MAX_EVAL_SAMPLES=8 ONLY_LANGS="en" bash <backend>/submit_jobs.sh`, then run the full evaluation.
6. **Open a PR** on this repository with the new backend folder, using the [pull request template](.github/pull_request_template.md). Include the scores printed at the end of the run. A maintainer will then publish the results to the leaderboard with `scripts/open_results_pr.py`.


## Time-to-first audio (streaming) evaluation

Time-to-first-audio (TTFA) measures how long a caller waits before it has audio it can start playing:
- models that stream: time from the request to the first audio chunk
- models that don't stream: time from the request until generation finishes, because playback can't start any earlier

[submit_ttfa_jobs.sh](submit_ttfa_jobs.sh) launches one HF Job per entry in `TTFA_TARGETS`. Each job runs the backend's own `run_eval.py` with `--ttfa_probe`, so it measures the same code path as the main eval. Every model uses the same settings so the numbers are comparable:
- **batch size 1**, because TTFA is a per-request latency
- **the full split** of **CV3-Eval `zero_shot/en`** (500 samples). The first 3 are discarded as warm-up, and TTFA is reported as p50, p90 and p95.
- **no voice cloning** (`VOICE_CLONE=false`): each model uses its own default voice
- **`a100-large`** (1x Nvidia A100, 80 GB) for GPU, and **`cpu-upgrade`** (8 vCPU, 32 GB) with `TTFA_DEVICE=cpu`.

```mermaid
flowchart LR
    subgraph local["<big><b>Your machine</b></big>"]
        submit["<b>1. Submit</b><br/>submit_ttfa_jobs.sh"]
        summary["<b>4. Summary</b><br/>printed from job logs"]
        publish["<b>5. Publish</b><br/>scripts/open_results_pr.py"]
    end

    subgraph job["<big><b>HF Job (per target)</b></big>"]
        server["<b>2. Start server</b><br/>vLLM / SGLang backends only"]
        probe["<b>3. Probe</b><br/>&lt;backend&gt;/run_eval.py --ttfa_probe<br/>batch size 1 · A100 or CPU"]
    end

    ds[("cv3_eval<br/>zero_shot/en · 500 samples")]
    bucket[("RESULTS_BUCKET<br/>JSON sidecar")]
    lb[("hf-audio/tts_leaderboard_results<br/>streaming CSV")]

    submit --> server -->|ready| probe
    submit -.->|in-process backends| probe
    ds --> probe
    probe -->|JSON sidecar| bucket
    probe -->|job log| summary
    bucket --> publish -->|PR| lb
```

The probe only writes a small JSON file to the model's bucket folder (no wavs or manifests), so it is safe to run for models that already have results. GPU, CPU and alternative-engine results are kept side by side.

```bash
# all targets in TTFA_TARGETS
bash submit_ttfa_jobs.sh
# selected backends / labels / model ids
bash submit_ttfa_jobs.sh kokoro breeze-tts
# on CPU
TTFA_DEVICE=cpu bash submit_ttfa_jobs.sh kokoro
```

To add a model, implement `--ttfa_probe` in its `run_eval.py` (see [scripts/ttfa_probe.py](scripts/ttfa_probe.py)) and add it to `TTFA_TARGETS` in [submit_ttfa_jobs.sh](submit_ttfa_jobs.sh).

The leaderboard reports the p50 and p95 TTFA and the batch-1 RTFx (`python scripts/open_results_pr.py --model_id <model> --targets streaming`). **Batch-1 RTFx is not the leaderboard RTFx**, which is measured at each backend's real batch size.


## Miscellaneous

#### Normalizer changes

After a normalization change, existing JSONL manifests can be rescored without rerunning generation or ASR: manifests store the raw `text` and `pred_text`, and normalization is applied at scoring time.

```bash
# dry run over every row of every benchmark file
python scripts/rescore_all.py

# some models / benchmarks only, keeping the updated CSVs locally for inspection
python scripts/rescore_all.py --models k2-fsa/OmniVoice openbmb/VoxCPM2 --targets cv3 \\
    --out_dir /tmp/rescored

# re-use results already synced locally, and open the PR
python scripts/rescore_all.py --skip_sync --open_pr
```

Normalizer tests: `python -m unittest discover tests` (from the repository root).


## Citation 

If you use the Open TTS Leaderboard, please cite it along with the benchmarks it evaluates on:

```bibtex
@misc{open_tts_leaderboard,
    title={Open TTS Leaderboard},
    author={Bezzam, Eric and others},
    year={2026},
    url={https://huggingface.co/spaces/hf-audio/open_tts_leaderboard},
}

@article{anastassiou2024seedtts,
  title   = {Seed-TTS: A Family of High-Quality Versatile Speech Generation Models},
  author  = {Anastassiou, Philip and others},
  journal = {arXiv preprint arXiv:2406.02430},
  year    = {2024}
}

@article{du2025cosyvoice3,
  title   = {CosyVoice 3: Towards In-the-wild Speech Generation via Scaling-up and Post-training},
  author  = {Du, Zhihao and others},
  journal = {arXiv preprint arXiv:2505.17589},
  year    = {2025}
}

@misc{ztts2eval,
  title={{ZTTS2-Eval}: A Multilingual, In-the-Wild Zero-Shot TTS Benchmark},
  author={Zyphra},
  year={2026},
  howpublished={\url{https://github.com/Zyphra/ZTTS2-Eval}},
}

@misc{higgs_multilingual_2026,
  title     = {{Higgs-Multilingual}: An Open Benchmark for Zero-Shot Voice Cloning in 110 Languages},
  author    = {Mackey, Jonah and Bai, Ke and Manku, Ruskin Raj and Zhao, Xiling and Zhou, Huapeng and
               Yu, Hao and Adelani, David Ifeoluwa and Aubry, Murdock and Meng, Silin and Li, Mu and
               Smola, Alex},
  year      = {2026},
  publisher = {Boson AI},
  url       = {https://github.com/boson-ai/Higgs-Multilingual-Eval},
}
```
