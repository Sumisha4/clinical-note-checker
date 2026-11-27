# Training the checker on NYU Cloud Bursting

Scripts used to train and score the pilot checker (`results/dev/checker_pilot*`). Account
`cs_gy_6643-2026fa`. Paths default to `$SCRATCH`; override `WORK`, `ENV`, `CONDA_SH` or `HF_HOME`
if your layout differs.

Layout under `$WORK` (default `$SCRATCH/checker`):

    $WORK/repo/            a copy of this repository
    $WORK/prep_train.sh    copied from here
    $WORK/train_pilot.sbatch

Steps:

1. Create a conda env at `$ENV` with torch (CUDA), transformers and the repo requirements.
2. `cd $WORK && bash prep_train.sh > prep_train.log 2>&1` installs peft, bitsandbytes and
   accelerate, downloads Qwen3-8B and runs the tests. It ends with `PREP_TRAIN_DONE`.
3. Optional: `bash smoke.sh` runs training and scoring on CPU with Qwen3-0.6B.
4. Submit the training job:

       cd $WORK && env -i HOME=$HOME PATH=/usr/bin:/bin USER=$USER \
           bash -lc "sbatch --export=NONE train_pilot.sbatch"

   Submitting straight from a Jupyter terminal leaves the job held with "user env retrieval
   failed"; the clean environment above avoids that.
5. Copy `runs/dev/checker_pilot.jsonl`, `runs/dev/checker_pilot_report.json` and
   `runs/checker/pilot/checker_config.json` into `results/dev/` to record them.

Things to know about the cluster:

- The 1×A100 partition (`c12m85-a100-1`) nodes did not boot; `c24m170-a100-2` works and needs
  `--gres=gpu:2` (the job uses one).
- GPU jobs were cancelled by root about 26 minutes after starting. `--requeue` plus the trainer's
  checkpoints every 50 steps let a resubmitted job continue; the pilot took five submissions.
  Dev scoring uses `--resume`, so it also continues.
- One pilot epoch (2,943 examples, batch 1 × 16 accumulation, 184 steps) takes about 55 minutes of
  A100-40GB time at roughly 17 s per step.
