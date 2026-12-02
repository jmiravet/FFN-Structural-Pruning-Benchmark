#!/bin/bash
# Entorno para repos atados a transformers <4.48 con clases de modelo propias (solo Llama):
# mismo torch y lm-eval que `c1` para que la evaluación sea idéntica.
set -e
source /home/jmiravet/miniconda3/etc/profile.d/conda.sh
conda create -y -q -n c1_t445 python=3.11
conda activate c1_t445
export PIP_DEFAULT_TIMEOUT=300
pip install -q torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
pip install -q transformers==4.45.1 accelerate==0.34.2 datasets==3.0.1 peft==0.13.0 lm-eval==0.4.8 \
    safetensors sentencepiece protobuf tiktoken scipy scikit-learn pandas matplotlib einops tqdm fire evaluate \
    ml_collections "numpy<2" "pyarrow<18"
python -c "from importlib.metadata import version; import torch, transformers; print('OK', torch.__version__, transformers.__version__, version('lm_eval'))"
pip freeze > /home/jmiravet/Grover/survey/bench/env/c1_t445.freeze.txt
