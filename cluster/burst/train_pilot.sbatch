#!/bin/bash
# Pilot checker on NYU Cloud Bursting: debug run, full pilot run, dev scoring, dev report.
# Submit from $WORK (the folder holding repo/ and prep_train.log), see README.md.
#SBATCH --job-name=ckpt_pilot
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=05:00:00
#SBATCH --requeue
#SBATCH --output=train_%j.out
set -e
# --- settings: change these for your own scratch space ---
WORK=${WORK:-$SCRATCH/checker}            # holds repo/ (a copy of this repository) and prep_train.log
ENV=${ENV:-$SCRATCH/envs/cnc}             # conda env with torch, transformers, peft, bitsandbytes
CONDA_SH=${CONDA_SH:-$SCRATCH/miniforge/etc/profile.d/conda.sh}
export HF_HOME=${HF_HOME:-$SCRATCH/.cache/huggingface}
# ----------------------------------------------------------
cd "$WORK/repo"
until grep -q PREP_TRAIN_DONE ../prep_train.log; do sleep 30; done
source "$CONDA_SH"; conda activate "$ENV"
# one of the two GPUs is enough; the partition only offers nodes with two
export HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=0 PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
ST=data/train/pilot_statements.jsonl; TR=data/train/pilot_transcripts.jsonl
echo "=== DEBUG RUN"; date
python -m notecheck.checker.train --statements $ST --transcripts $TR --out runs/checker/debug --max-steps 20 --limit 64
echo "=== FULL PILOT RUN"; date
# resumes from the last checkpoint when the job is requeued
[ -f runs/checker/pilot/checker_config.json ] || python -m notecheck.checker.train --statements $ST --transcripts $TR --out runs/checker/pilot
echo "=== DEV SCORING"; date
python -m notecheck.baselines.run --system checker --adapter runs/checker/pilot/adapter \
  --statements data/dev/dev_statements.jsonl --transcripts data/dev/dev_transcripts.jsonl --out runs/dev/checker_pilot.jsonl --resume
python -m notecheck.dev_eval --scores runs/dev/checker_pilot.jsonl --scores results/dev/minicheck_dev.jsonl --out runs/dev/checker_pilot_report.json
date; echo ALL_DONE
