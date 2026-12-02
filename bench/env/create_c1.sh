#!/bin/bash
# Entorno principal del benchmark: evaluación común + la mayoría de métodos.
set -e
source /home/jmiravet/miniconda3/etc/profile.d/conda.sh
conda create -y -q -n c1 python=3.11
conda activate c1
export PIP_DEFAULT_TIMEOUT=300
pip install -q torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
pip install -q transformers==4.51.3 accelerate==1.6.0 datasets==3.5.0 peft==0.15.2 lm-eval==0.4.8 \
    safetensors sentencepiece protobuf tiktoken scipy scikit-learn pandas matplotlib einops tqdm \
    huggingface_hub==0.30.2 evaluate fire
python -c "from importlib.metadata import version; import torch, transformers, lm_eval, peft; print('OK', torch.__version__, transformers.__version__, version("lm_eval"), peft.__version__)"
pip freeze > /home/jmiravet/Grover/survey/bench/env/c1.freeze.txt
