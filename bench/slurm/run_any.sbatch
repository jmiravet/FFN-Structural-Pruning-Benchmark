#!/bin/bash
# Igual que run_one.sbatch pero en c03 (H100) o c04 (H200), el primero libre. Usar con run.py --latency-gpu H200.
#SBATCH -p C
#SBATCH -x c00,c01,c02
#SBATCH --gres=gpu:1
#SBATCH -c 10
#SBATCH --mem=240G
#SBATCH -t 1-00:00:00
#SBATCH -o logs/bench/%x_%j.log
# Uso: sbatch -J <nombre> run_one.sbatch [--env <conda env>] <args de run.py...>
# (el entorno va como argumento: --export=... hace fallar la recuperación del entorno de usuario en c04)
C1_ENV=c1
if [ "$1" = "--env" ]; then C1_ENV=$2; shift 2; fi
C1_ROOT=${C1_ROOT:-$SLURM_SUBMIT_DIR}                  # raíz del repositorio (sbatch se lanza desde ella)
export C1_ROOT C1_SCRATCH=${C1_SCRATCH:-$C1_ROOT/scratch}
source "${C1_CONDA:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate $C1_ENV
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export HF_HOME=$C1_SCRATCH/hf_home HF_DATASETS_CACHE=$C1_SCRATCH/hf_home/datasets
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
# PruneNet en Qwen3-8B: device-side assert reproducible en el episodio 12 en modo asíncrono que desaparece con
# lanzamientos síncronos (tests/diag_prunenet.py): carrera entre streams en la SVD. Solo afecta a la velocidad.
case " $* " in *" --method prunenet "*) export CUDA_LAUNCH_BLOCKING=1 ;; esac
cd "$C1_ROOT/bench"
echo "host=$(hostname) gpu=$CUDA_VISIBLE_DEVICES $(nvidia-smi --query-gpu=name --format=csv,noheader -i ${CUDA_VISIBLE_DEVICES:-0})"
python run.py "$@"
