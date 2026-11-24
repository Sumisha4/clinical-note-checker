# One-time setup before generate_cf.sbatch, on the login node, from $WORK:
#     huggingface-cli login            # an account that has accepted the Llama 3.3 licence
#     bash repo/cluster/burst/prep_cf.sh > prep_cf.log 2>&1
# Downloads about 140 GB of Llama-3.3-70B weights into $HF_HOME (scratch, not home).
set -ex
source "${CONDA_SH:-$SCRATCH/miniforge/etc/profile.d/conda.sh}"; conda activate "${ENV:-$SCRATCH/envs/cnc}"
export PIP_CACHE_DIR=${PIP_CACHE_DIR:-$SCRATCH/.cache/pip} HF_HOME=${HF_HOME:-$SCRATCH/.cache/huggingface}
pip install transformers accelerate bitsandbytes
python -c "from huggingface_hub import snapshot_download as s; print(s('${MODEL:-meta-llama/Llama-3.3-70B-Instruct}', allow_patterns=['*.json','*.safetensors','tokenizer*']))"
cd repo && bash scripts/fetch_data.sh && python -m pytest -q tests/test_counterfactual.py tests/test_train_sources.py
echo PREP_CF_DONE
