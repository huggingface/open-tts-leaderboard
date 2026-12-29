# LightTone TTS v3.2 Nano

[Model card](https://huggingface.co/LightTone/LightTone-TTS-v3.2-Nano) · [Usage](https://huggingface.co/LightTone/LightTone-TTS-v3.2-Nano/blob/main/USAGE.md) · [Voice credits](https://huggingface.co/LightTone/LightTone-TTS-v3.2-Nano/blob/main/VOICES.md)

This backend evaluates four-step synthesis at 44.1 kHz, CFG 1.0 and speed 1.0 with ONNX Runtime CUDA in FP32. The public model accepts precomputed voice profiles. The evaluation uses a fixed voice per target language. It does not enroll the speaker of each benchmark prompt, compute speaker similarity or implement streaming TTFA.

| Target | Fixed profile | Reference language |
| --- | --- | --- |
| English | [ja-f](https://huggingface.co/LightTone/LightTone-TTS-v3.2-Nano/blob/main/voices/ja-f.ltv) | Japanese |
| Japanese | [en-m](https://huggingface.co/LightTone/LightTone-TTS-v3.2-Nano/blob/main/voices/en-m.ltv) | English |
| Korean | [stuart_bell](https://huggingface.co/LightTone/LightTone-TTS-v3.2-Nano/blob/main/voices/stuart_bell.ltv) | English |

Eight profiles were compared using 24 separate development sentences per language. We used lowest normalized error, breaking ties by predicted MOS where available, then native language and preset order. Eight additional sentences per language served as a check. No leaderboard prompt was used to select a voice. The profiles stay fixed across datasets, with the same seed rule for all items.

## Text processing

The adapter calls the published phonemizer. Before English phonemization, [english.py](english.py) expands numeric dates, clock times, monetary amounts, phone numbers, numbered identifiers and ranges. Ambiguous numeric dates use US month-first order. These rules were developed after observing errors on a previous evaluation, including dates pronounced with literal separators. They apply to all English input and take no dataset name, row ID or ASR output. The reported English results are from a complete rerun across all five datasets.

If the Korean frontend rejects a symbol, the adapter spells capitalized initialisms, expands common metric units after numbers and reads remaining Latin words with English pronunciation. It concatenates segments in order. The original text is always preserved in the manifest for scoring.

## Inference and timing

The backend adapts the pinned ONNX graphs in memory. It gathers duration-aligned text features per utterance, supplies the true frame mask to the acoustic model and preserves the batch dimension in the decoder. It trims each waveform to its predicted frame count. No model parameters are trained at evaluation time.

The default batch size of 32 was selected on a separate set of 96 development prompts. Timing includes text processing, synthesis, decoding, CUDA synchronization and transfer to the host. Each row receives its share of the measured batch time. Korean pronunciation uses up to six CPU processes. Model and profile loading and the two default warm-up batches are excluded. No synthesized audio or input sequences are cached between batches.

## Reproduction

Follow the [upstream instructions](https://github.com/huggingface/open-tts-leaderboard#adding-a-new-model) for the private Seed-TTS and CV3 datasets, access token and results bucket. All model assets are available from the pinned public model repository. The generation image is the public PyTorch CUDA image specified in [submit_jobs.sh](submit_jobs.sh).

Use the following checks from the repository root before launching jobs.

```bash
python -m pip install num2words==0.5.14
python -m unittest discover -s lighttone
DRY_RUN=true bash lighttone/submit_jobs.sh
```

Set `HF_TOKEN`, `DATASET_NAMESPACE` and `RESULTS_BUCKET`. Run the smoke test and full evaluation in separate empty buckets. Both commands launch paid jobs. The second includes the optional Korean MOS stage.

```bash
MAX_EVAL_SAMPLES=8 ONLY_LANGS=en bash lighttone/submit_jobs.sh
STAGES="generate transcribe sim utmos komos" bash lighttone/submit_jobs.sh
```
