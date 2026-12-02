#!/bin/bash
#SBATCH -p C
#SBATCH -w c04
#SBATCH --gres=gpu:h200:1
#SBATCH -c 10
#SBATCH --mem=200G
#SBATCH -t 1-00:00:00
#SBATCH -o logs/bench/%x_%j.log
# todo.md §3: sbatch -J lat_<modelo> latency_opt.sbatch <args de latency_opt.py>
C1_ROOT=${C1_ROOT:-$SLURM_SUBMIT_DIR}                  # raíz del repositorio (sbatch se lanza desde ella)
export C1_ROOT C1_SCRATCH=${C1_SCRATCH:-$C1_ROOT/scratch}
source "${C1_CONDA:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate c1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME=$C1_SCRATCH/hf_home HF_DATASETS_CACHE=$C1_SCRATCH/hf_home/datasets
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
cd "$C1_ROOT/bench"
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader -i ${CUDA_VISIBLE_DEVICES:-0})"
python latency_opt.py "$@"
