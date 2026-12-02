#!/bin/bash
#SBATCH -J dl_datasets
#SBATCH -p C
#SBATCH -w c04
#SBATCH -n 1
#SBATCH -c 2
#SBATCH --mem=4G
#SBATCH -t 04:00:00
#SBATCH -o logs/dl_datasets_%j.log
C1_ROOT=${C1_ROOT:-$SLURM_SUBMIT_DIR}                  # raíz del repositorio (sbatch se lanza desde ella)
C1_SCRATCH=${C1_SCRATCH:-$C1_ROOT/scratch}
# Datasets de descargar.md §2 -> $C1_SCRATCH (disco local de c04)
HF=${HF:-hf}                                         # CLI de huggingface_hub
D=$C1_SCRATCH
mkdir -p $D/eval $D/ptb && cd $D || exit 1
echo "host=$(hostname) dest=$D"
dl(){ $HF download --repo-type dataset "$@" >/dev/null && echo "OK $1" || echo "FAIL $1"; }

dl Salesforce/wikitext --include "wikitext-2-raw-v1/*" --local-dir wikitext
dl EleutherAI/wikitext_document_level --include "wikitext-2-raw-v1/*" --local-dir wikitext_document_level
dl allenai/c4 --include "en/c4-train.00000-of-01024.json.gz" --include "en/c4-validation.00000-of-00008.json.gz" --local-dir c4
for s in train valid test; do
  curl -sfL "https://raw.githubusercontent.com/wojzaremba/lstm/master/data/ptb.$s.txt" -o ptb/ptb.$s.txt \
    && echo "OK ptb.$s" || echo "FAIL ptb.$s"; done

dl tatsu-lab/alpaca --local-dir alpaca
dl yahma/alpaca-cleaned --local-dir alpaca-cleaned

dl aps/super_glue --include "boolq/*" --local-dir eval/super_glue_boolq
for r in baber/piqa Rowan/hellaswag allenai/winogrande allenai/ai2_arc \
         allenai/openbookqa EleutherAI/lambada_openai cais/mmlu; do
  dl $r --local-dir eval/$(basename $r); done
du -sh $D/*
echo DONE
