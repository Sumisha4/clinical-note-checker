# One-time setup before train_pilot.sbatch. Run from $WORK with: bash prep_train.sh > prep_train.log 2>&1
set -ex
source "${CONDA_SH:-$SCRATCH/miniforge/etc/profile.d/conda.sh}"; conda activate "${ENV:-$SCRATCH/envs/cnc}"
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-$SCRATCH/.cache/pip} HF_HOME=${HF_HOME:-$SCRATCH/.cache/huggingface}
pip install peft bitsandbytes accelerate
python -c "import torch, transformers, peft, bitsandbytes, accelerate; print(\"VERSIONS torch\", torch.__version__, \"transformers\", transformers.__version__, \"peft\", peft.__version__, \"bnb\", bitsandbytes.__version__)"
python -c "from huggingface_hub import snapshot_download as s; print(s(\"Qwen/Qwen3-8B\"))"
cd repo && python -m pytest -q
echo PREP_TRAIN_DONE
