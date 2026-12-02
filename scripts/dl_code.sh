#!/bin/bash
C1_ROOT=${C1_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
# Repos de código de descargar.md §1 -> models/{bibliotecas,metodos,benchmarks}, 6 clones en paralelo
cd "$C1_ROOT" || exit 1
mkdir -p models/bibliotecas models/metodos models/benchmarks
clone(){ d="$1/$(echo $2 | tr / _)"; git -C "$d" rev-parse HEAD >/dev/null 2>&1 && { echo "SKIP $2"; return; }
  rm -rf "$d"; git clone -q --depth 1 "https://github.com/$2" "$d" 2>/dev/null && echo "OK $2" || echo "FAIL $2"; }
export -f clone
{
for r in VainF/Torch-Pruning NVIDIA/Model-Optimizer intel/neural-compressor \
         openvinotoolkit/nncf amd/Quark deepspeedai/DeepSpeed microsoft/nni \
         huggingface/nn_pruning peremartra/optipfair; do echo "models/bibliotecas $r"; done
for r in horseee/LLM-Pruner CASIA-IVA-Lab/FLAP microsoft/TransformerCompression \
         locuslab/wanda IST-DASLab/sparsegpt Qualcomm-AI-research/llm-surgeon \
         mazumder-lab/OSSCAR princeton-nlp/LLM-Shearing princeton-nlp/CoFiPruning \
         WoosukKwon/retraining-free-pruning ldery/Bonsai \
         Qi-Le1/Probe_Pruning wyxscir/CFSP c2d-usp/Efficient-LLMs-with-AMP \
         shawnricecake/search-llm aim-uofa/LoRAPrune iDEA-iSAIL-Lab-UIUC/NIRVANA \
         Coello-dev/Putri ZiY-Wang/GRASPrune WhatAboutMyStar/LLM_ACTIVATION \
         peremartra/llama-glu-expansion-pruning \
         MrGGLS/BlockPruner Nota-NetsPresso/shortened-llm jiwonsong-dev/SLEB fmk345/TRSP \
         thunlp/MoEfication FMInference/DejaVu \
         nanguoyu/model-folding-universal osaukh/folding_as_projection friendshipkim/neuron-merging \
         gstoica27/ZipIt SempraETY/Pruning-via-Merging LCS2-IIITD/PruneNet \
         hahnyuan/ASVD4LLM AIoT-MLSys-Lab/SVD-LLM TUDa-HWAI/Basis_Sharing wangqinsi1/Dobi-SVD; do
  echo "models/metodos $r"; done
for r in EleutherAI/lm-evaluation-harness EIT-NLP/LLM-Pruning \
         ZIB-IOL/Free-Lunch-in-LLM-Compression VITA-Group/llm-kick \
         ModelTC/LightCompress hrcheng1066/awesome-pruning; do echo "models/benchmarks $r"; done
} | xargs -P 6 -L 1 bash -c 'clone "$0" "$1"'
echo DONE
