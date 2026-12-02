#!/bin/bash
# Entorno para repos atados a transformers <4.48 con clases de modelo propias (solo Llama):
# mismo torch y lm-eval que `c1` para que la evaluación sea idéntica.
set -e
source /home/jmiravet/miniconda3/etc/profile.d/conda.sh
conda create -y -q -n c1_legacy python=3.11
conda activate c1_legacy
export PIP_DEFAULT_TIMEOUT=300
pip install -q torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
pip install -q transformers==4.37.2 accelerate==0.27.2 datasets==2.18.0 peft==0.10.0 lm-eval==0.4.8 \
    safetensors sentencepiece protobuf tiktoken scipy scikit-learn pandas matplotlib einops tqdm fire evaluate \
    ml_collections "numpy<2" "pyarrow<18" "bitsandbytes>=0.45.5,<0.46"
python -c "from importlib.metadata import version; import torch, transformers; print('OK', torch.__version__, transformers.__version__, version('lm_eval'))"
pip freeze > /home/jmiravet/Grover/survey/bench/env/c1_legacy.freeze.txt
