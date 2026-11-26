#!/bin/bash
# Counterfactual training data with Llama-3.3-70B on NYU Cloud Bursting (Bram's tasks 1 and 2).
# Submit from $WORK (the folder holding repo/), after prep_cf.sh has finished. Two jobs:
#     sbatch repo/cluster/burst/generate_cf.sbatch                                   # ACI-Bench only -> cf_aci_*
#     SOURCES=aci,mts,medsynth TAG=cf sbatch repo/cluster/burst/generate_cf.sbatch   # all three -> cf_*
# The first gives Aryan training data in a few hours. The second has about 23,500 rewrites (an
# estimate of 15 to 30 GPU hours): resubmit the same command until the log ends with ALL_DONE.
# Needs a Hugging Face token whose account has accepted the Llama 3.3 licence:
#     huggingface-cli login     (once, on the login node; the token stays in $HF_HOME)
# Every job resumes from runs/cf/cache.jsonl (shared, so the ACI rewrites are reused by the second job).
#SBATCH --job-name=cf_gen
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=cf_%j.out
set -e
# --- settings: change these for your own scratch space ---
WORK=${WORK:-$SCRATCH/checker}
ENV=${ENV:-$SCRATCH/envs/cnc}
CONDA_SH=${CONDA_SH:-$SCRATCH/miniforge/etc/profile.d/conda.sh}
MODEL=${MODEL:-meta-llama/Llama-3.3-70B-Instruct}
SOURCES=${SOURCES:-aci}
TAG=${TAG:-cf_aci}
export HF_HOME=${HF_HOME:-$SCRATCH/.cache/huggingface}
# ----------------------------------------------------------
cd "$WORK/repo"
source "$CONDA_SH"; conda activate "$ENV"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1           # weights were downloaded by prep_cf.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
test -f data/raw/medsynth/MedSynth_huggingface_final.csv || { echo "run scripts/fetch_data.sh first"; exit 1; }

echo "=== SMOKE: 1 visit per source, own cache"; date
python -m notecheck.counterfactual --model "$MODEL" --sources "$SOURCES" --limit-visits 1 --per-type 1 \
  --cache runs/cf/smoke_cache.jsonl --out-dir runs/cf/smoke
head -c 3000 runs/cf/smoke/cf_transcripts.jsonl | python -c "import sys,json
for l in sys.stdin:
    try: t=json.loads(l)
    except Exception: break
    print(t['template'], '|', t['original_turn'][:200]); print('   ->', [x['text'] for x in t['turns'] if x['text']!=t['original_turn']][:1])" || true

echo "=== FULL: $SOURCES -> data/train/${TAG}_*"; date
python -m notecheck.counterfactual --model "$MODEL" --sources "$SOURCES" --tag "$TAG" \
  --cache runs/cf/cache.jsonl --out-dir data/train
date; echo ALL_DONE
