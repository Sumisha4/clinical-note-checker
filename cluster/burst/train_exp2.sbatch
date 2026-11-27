#!/bin/bash
# Experiment 2 on NYU Cloud Bursting: train the checker on data/train/cf_aci_* with and without
# neutral edits (one variant per GPU, side by side), score both on the development set, and write
# the dev report against the pilot checker and MiniCheck. Submit from $WORK, see README.md.
# Needs data/train/cf_aci_* (counterfactual-generator branch) in $WORK/repo.
#SBATCH --job-name=ckpt_exp2
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=08:00:00
#SBATCH --requeue
#SBATCH --output=exp2_%j.out
set -e
# --- settings: change these for your own scratch space ---
WORK=${WORK:-$SCRATCH/checker}
ENV=${ENV:-$SCRATCH/envs/cnc}
CONDA_SH=${CONDA_SH:-$SCRATCH/miniforge/etc/profile.d/conda.sh}
export HF_HOME=${HF_HOME:-$SCRATCH/.cache/huggingface}
# ----------------------------------------------------------
cd "$WORK/repo"
source "$CONDA_SH"; conda activate "$ENV"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONPATH=.
nvidia-smi --query-gpu=name,memory.total --format=csv
TR=data/train/cf_aci_transcripts.jsonl
# the variant without neutral edits: the same statements minus error_type == "neutral"
python -c "
import json
rows=[l for l in open('data/train/cf_aci_statements.jsonl') if json.loads(l)['error_type']!='neutral']
open('data/train/cf_aci_noneutral_statements.jsonl','w').writelines(rows); print(len(rows),'statements without neutral')"
train() { # gpu name statements; resumes from the last checkpoint after a requeue
  [ -f runs/checker/$2/checker_config.json ] && { echo "$2 already trained"; return; }
  CUDA_VISIBLE_DEVICES=$1 python -m notecheck.checker.train --statements $3 --transcripts $TR --out runs/checker/$2 > runs/train_$2.log 2>&1
}
score() { # gpu name
  CUDA_VISIBLE_DEVICES=$1 python -m notecheck.baselines.run --system checker --adapter runs/checker/$2/adapter \
    --statements data/dev/dev_statements.jsonl --transcripts data/dev/dev_transcripts.jsonl --out runs/dev/checker_$2.jsonl --resume > runs/score_$2.log 2>&1
}
mkdir -p runs/dev
echo "=== TRAIN both variants"; date
train 0 cf_aci data/train/cf_aci_statements.jsonl & P1=$!
train 1 cf_aci_noneutral data/train/cf_aci_noneutral_statements.jsonl & P2=$!
wait $P1; wait $P2
grep -h "held-out detection\|saved adapter" runs/train_cf_aci.log runs/train_cf_aci_noneutral.log
echo "=== DEV SCORING"; date
score 0 cf_aci & P1=$!; score 1 cf_aci_noneutral & P2=$!
wait $P1; wait $P2
python -m notecheck.dev_eval --scores runs/dev/checker_cf_aci.jsonl --scores runs/dev/checker_cf_aci_noneutral.jsonl \
  --scores results/dev/checker_pilot.jsonl --scores results/dev/minicheck_dev.jsonl --out runs/dev/checker_exp2_report.json
date; echo ALL_DONE
