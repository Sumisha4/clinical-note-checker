# CPU smoke test of training and scoring with Qwen3-0.6B (no GPU, no 4-bit). Run from $WORK.
set -ex
source "${CONDA_SH:-$SCRATCH/miniforge/etc/profile.d/conda.sh}"; conda activate "${ENV:-$SCRATCH/envs/cnc}"
export HF_HOME=${HF_HOME:-$SCRATCH/.cache/huggingface} PYTHONUNBUFFERED=1
cd repo
rm -rf runs/checker/smoke runs/dev/checker_smoke.jsonl
python -m notecheck.checker.train --statements data/train/pilot_statements.jsonl --transcripts data/train/pilot_transcripts.jsonl \
  --out runs/checker/smoke --base-model Qwen/Qwen3-0.6B --no-4bit --max-steps 2 --limit 4 --grad-accum 1 --score-batch 2
python -m notecheck.baselines.run --system checker --adapter runs/checker/smoke/adapter --no-4bit \
  --statements data/dev/dev_statements.jsonl --transcripts data/dev/dev_transcripts.jsonl --out runs/dev/checker_smoke.jsonl --limit 1
head -3 runs/dev/checker_smoke.jsonl
echo SMOKE_DONE
