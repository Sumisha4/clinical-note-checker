#!/bin/bash
# Shortcut probe (experiment 3): the neutral paraphrases of the 280 probe sentences, with the
# generator's rewriting model, prompt and checks (notecheck/probe.py). Up to 8 tries per sentence:
# 280 to about 1,700 rewrites. The cache keeps finished ones, so a rerun after a timeout resumes.
# Run after prep_cf.sh (same environment, same downloaded weights), from $WORK:
#     sbatch repo/cluster/burst/probe.sbatch
# Then commit data/probe/ (probe_statements.jsonl, probe_transcripts.jsonl, probe_counts.json).
#SBATCH --job-name=probe
#SBATCH --account=cs_gy_6643-2026fa
#SBATCH --partition=c24m170-a100-2
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=24
#SBATCH --mem=160G
#SBATCH --time=03:00:00
#SBATCH --output=probe_%j.out
set -e
WORK=${WORK:-$SCRATCH/checker}
ENV=${ENV:-$SCRATCH/envs/cnc}
CONDA_SH=${CONDA_SH:-$SCRATCH/miniforge/etc/profile.d/conda.sh}
MODEL=${MODEL:-meta-llama/Llama-3.3-70B-Instruct}
export HF_HOME=${HF_HOME:-$SCRATCH/.cache/huggingface}
cd "$WORK/repo"
source "$CONDA_SH"; conda activate "$ENV"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
test -f data/raw/aci-bench/data/challenge_data/valid.csv || { echo "run scripts/fetch_data.sh first"; exit 1; }
python -m notecheck.probe --model "$MODEL" --cache runs/probe/cache.jsonl
python -m pytest -q tests/test_probe.py
echo PROBE_DONE
