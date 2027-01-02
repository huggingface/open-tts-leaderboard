# Pikaia-Presto-310M

[Pikaia-Presto-310M](https://huggingface.co/pikaia-ai/Pikaia-Presto-310M) is an English TTS model for noncommercial research. The model accepts a text and a single voice reference. It needs no prompt transcript. A batch does one acoustic forward pass, then decodes a full 24 kHz waveform per item. This backend implements the English voice-cloning track, including speaker similarity scoring.

The shared job launcher pins the Hub revision. Before import the backend checks the inference source and asset manifest. The model verifies its own checkpoint and downloads checksum-verified NLTK resources during setup. The generation image is a public PyTorch container with the same torchaudio wheel used in the H200 experiments.

From the leaderboard checkout, list the five English splits without launching jobs.

```bash
DRY_RUN=true bash pikaia_presto/submit_jobs.sh
```

Follow the [leaderboard setup](../README.md) for HF Jobs, the private Seed-TTS and CV3 copies, and a private results bucket. The two commands below submit paid jobs. Use separate output buckets for smoke and full runs. Only publish aggregate results.

```bash
MAX_EVAL_SAMPLES=8 ONLY_LANGS=en bash pikaia_presto/submit_jobs.sh
ONLY_LANGS=en bash pikaia_presto/submit_jobs.sh
```

Timing uses the model's device-synchronized wall clock from text processing through reference enrollment, duration planning, synthesis, vocoding and host PCM. It excludes setup, warm-up, prompt file decoding, disk writes and scoring. The first two batches warm up the model. The timed pass starts at the first item, uses batches of at most 32, and keeps the first output for every request. For similarity scoring the manifest points to the full prompt. The model uses up to its first 15 seconds.

For a local check with the dependencies from the model card plus datasets and tqdm, run the following with an authorized split. Use the unmodified model snapshot as the local directory. CPU runs are for correctness only.

```bash
PYTHONPATH=scripts python pikaia_presto/run_eval.py --device cpu \
  --local_model /path/to/presto --dataset_path YOUR_NAMESPACE/cv3_eval \
  --dataset zero_shot --split en --max_eval_samples 8
```
