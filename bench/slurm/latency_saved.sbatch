#!/bin/bash
# Latencia diferida en c04 (H200) de los modelos guardados en c03 (latency_saved.py; después fill_latency.py).
#SBATCH -p C
#SBATCH -w c04
#SBATCH --gres=gpu:1
#SBATCH -c 10
#SBATCH --mem=240G
#SBATCH -t 12:00:00
#SBATCH -o logs/bench/%x_%j.log
# Uso: sbatch -J lat_saved slurm/latency_saved.sbatch [--env <conda env>] [args de latency_saved.py...]
C1_ENV=c1
if [ "$1" = "--env" ]; then C1_ENV=$2; shift 2; fi
C1_ROOT=${C1_ROOT:-$SLURM_SUBMIT_DIR}                  # raíz del repositorio (sbatch se lanza desde ella)
export C1_ROOT C1_SCRATCH=${C1_SCRATCH:-$C1_ROOT/scratch}
source "${C1_CONDA:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate $C1_ENV
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME=$C1_SCRATCH/hf_home TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
cd "$C1_ROOT/bench"
echo "host=$(hostname) gpu=$CUDA_VISIBLE_DEVICES $(nvidia-smi --query-gpu=name --format=csv,noheader -i ${CUDA_VISIBLE_DEVICES:-0})"
python latency_saved.py --env $C1_ENV "$@" && python fill_latency.py | head -3
