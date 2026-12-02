#!/bin/bash
#SBATCH -p C
#SBATCH -w c04
#SBATCH --gres=gpu:h200:1
#SBATCH -c 10
#SBATCH --mem=200G
#SBATCH -t 1-00:00:00
#SBATCH -o /home/jmiravet/Grover/survey/logs/bench/%x_%j.log
# todo.md §3: sbatch -J lat_<modelo> latency_opt.sbatch <args de latency_opt.py>
source /home/jmiravet/miniconda3/etc/profile.d/conda.sh
conda activate c1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME=/scratch/grover/hf_home HF_DATASETS_CACHE=/scratch/grover/hf_home/datasets
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
cd /home/jmiravet/Grover/survey/bench
echo "host=$(hostname) gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader -i ${CUDA_VISIBLE_DEVICES:-0})"
python latency_opt.py "$@"
