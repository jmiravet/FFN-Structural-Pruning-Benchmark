#!/bin/bash
#SBATCH -J dl_ckpt
#SBATCH -p C
#SBATCH -w c00
#SBATCH -n 1
#SBATCH -c 2
#SBATCH --mem=4G
#SBATCH -t 2-00:00:00
#SBATCH -o logs/dl_ckpt_%j.log
C1_ROOT=${C1_ROOT:-$SLURM_SUBMIT_DIR}                  # raíz del repositorio (sbatch se lanza desde ella)
C1_SCRATCH=${C1_SCRATCH:-$C1_ROOT/scratch}
# Modelos que faltan -> checkpoints/<modelo>, sin Xet (se colgaba) y con reintentos.
# Orden: primero los que pide C1.
cd "$C1_ROOT" || exit 1
export HF_HUB_DISABLE_XET=1
HF=${HF:-hf}                                         # CLI de huggingface_hub
get(){ for i in 1 2 3 4 5; do
    timeout 4h $HF download "$1" --include "*.json" --include "*.safetensors" --include "*.model" --include "*.txt" \
      --exclude "original/*" --local-dir "checkpoints/$(basename $1)" >/dev/null 2>&1 && { echo "$(date +%H:%M) OK $1"; return; }
    echo "$(date +%H:%M) retry $i $1"; sleep 30; done; echo "$(date +%H:%M) FAIL $1"; }
for m in meta-llama/Llama-2-7b-hf meta-llama/Llama-3.1-8B google/gemma-2-2b meta-llama/Llama-3.2-1B \
         meta-llama/Llama-3.2-3B meta-llama/Meta-Llama-3-8B nvidia/Llama-3.1-Minitron-4B-Width-Base; do get $m; done
echo DONE
