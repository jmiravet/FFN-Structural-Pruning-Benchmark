#!/bin/bash
C1_ROOT=${C1_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
# Pesos de HF de descargar.md §3 -> checkpoints/<modelo>
# Uso: dl_checkpoints.sh open | gated
cd "$C1_ROOT" || exit 1
HF=${HF:-hf}                                         # CLI de huggingface_hub
get(){ $HF download "$1" --include "*.json" --include "*.safetensors" --include "*.model" --include "*.txt" \
         --local-dir "checkpoints/$(basename $1)" >/dev/null && echo "OK $1" || echo "FAIL $1"; }
case "$1" in
  open)  M="EleutherAI/pythia-410m Qwen/Qwen2.5-0.5B Qwen/Qwen3-0.6B Qwen/Qwen2.5-7B Qwen/Qwen3-8B
            mistralai/Mistral-7B-v0.1 nvidia/Llama-3.1-Minitron-4B-Width-Base" ;;
  gated) M="meta-llama/Llama-3.1-8B meta-llama/Meta-Llama-3-8B meta-llama/Llama-2-7b-hf
            meta-llama/Llama-3.2-1B meta-llama/Llama-3.2-3B google/gemma-2-2b" ;;
  *) echo "uso: $0 open|gated"; exit 1 ;;
esac
for m in $M; do get $m; done
echo DONE
