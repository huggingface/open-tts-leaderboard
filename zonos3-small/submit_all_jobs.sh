#!/bin/bash
# Every ZONOS3-Small job: the full eval with the default voice, then with voice cloning (sequential),
# in parallel with the TTFA probe on H200 (ZONOS3-Small's CuTe DSL kernels require NVIDIA Hopper sm_90a).
# Usage: HF_TOKEN=hf_... bash zonos3-small/submit_all_jobs.sh
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

{
    bash zonos3-small/submit_jobs.sh                              # default voice, no SIM
    VOICE_CLONE=true bash zonos3-small/submit_jobs.sh             # zero-shot voice cloning + SIM
} &
TTFA_FLAVOR=h200 bash submit_ttfa_jobs.sh zonos3-small &          # TTFA on H200 (Hopper sm_90a required)
wait
