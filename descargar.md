# Qué descargar en el servidor

**Criterio:** solo código oficial de los autores o de bibliotecas populares; los métodos sin repositorio oficial no aparecen. Todos los comandos se ejecutan desde la raíz `survey/` y reproducen la estructura que describe [survey.md](survey.md). Las URLs y los IDs se comprobaron el 2026-10-08.

**Requisitos:** `git`, `curl` y `huggingface_hub` ≥ 1.0 (CLI `hf`), que se instala con `pip install -U huggingface_hub`.

**Espacio aproximado:**

| Bloque | Tamaño |
|---|---|
| Repos de código | ~1.8 GB |
| Datasets | ~0.7 GB |
| Modelos abiertos | ~57 GB |
| Modelos gated | ~60 GB |

```bash
cd survey
mkdir -p methods/bibliotecas methods/metodos benchmarks datasets/eval models
```

---

## 1. Código (`methods/`, `benchmarks/`)

Clones superficiales (`--depth 1`). Quita `--depth 1` si necesitas el historial o etiquetas concretas.

```bash
clone(){ git clone --depth 1 "https://github.com/$2" "$1/$(echo $2 | tr / _)"; }

# Bibliotecas generales
for r in VainF/Torch-Pruning NVIDIA/Model-Optimizer intel/neural-compressor \
         openvinotoolkit/nncf amd/Quark deepspeedai/DeepSpeed microsoft/nni \
         huggingface/nn_pruning peremartra/optipfair; do
  clone methods/bibliotecas $r; done

# Implementaciones oficiales de métodos
for r in horseee/LLM-Pruner CASIA-IVA-Lab/FLAP microsoft/TransformerCompression \
         locuslab/wanda IST-DASLab/sparsegpt Qualcomm-AI-research/llm-surgeon \
         mazumder-lab/OSSCAR princeton-nlp/LLM-Shearing princeton-nlp/CoFiPruning \
         WoosukKwon/retraining-free-pruning ldery/Bonsai \
         Qi-Le1/Probe_Pruning wyxscir/CFSP c2d-usp/Efficient-LLMs-with-AMP \
         shawnricecake/search-llm aim-uofa/LoRAPrune iDEA-iSAIL-Lab-UIUC/NIRVANA \
         Coello-dev/Putri ZiY-Wang/GRASPrune WhatAboutMyStar/LLM_ACTIVATION \
         peremartra/llama-glu-expansion-pruning \
         MrGGLS/BlockPruner Nota-NetsPresso/shortened-llm jiwonsong-dev/SLEB fmk345/TRSP \
         thunlp/MoEfication FMInference/DejaVu; do
  clone methods/metodos $r; done

# Fusión, absorción y bajo rango (guía C1: Model Folding = núcleo; Neuron Merging y Cut Less Fold More = lectura obligatoria)
for r in nanguoyu/model-folding-universal osaukh/folding_as_projection friendshipkim/neuron-merging \
         gstoica27/ZipIt SempraETY/Pruning-via-Merging LCS2-IIITD/PruneNet \
         hahnyuan/ASVD4LLM AIoT-MLSys-Lab/SVD-LLM TUDa-HWAI/Basis_Sharing wangqinsi1/Dobi-SVD; do
  clone methods/metodos $r; done

# Evaluación y benchmarks
for r in EleutherAI/lm-evaluation-harness EIT-NLP/LLM-Pruning \
         ZIB-IOL/Free-Lunch-in-LLM-Compression VITA-Group/llm-kick \
         ModelTC/LightCompress hrcheng1066/awesome-pruning; do
  clone benchmarks $r; done
```

| Destino | Repos | Notas |
|---|---|---|
| `methods/bibliotecas/` | 9 | Para poda FFN en LLMs, lo prioritario es Torch-Pruning, Model-Optimizer (Minitron), Quark (OSSCAR), neural-compressor y optipfair. NNI y nn_pruning están **archivados** |
| `methods/metodos/` | 37 | El núcleo de C1 está en FLAP, OSSCAR y model-folding-universal. Otras *baselines* habituales: LLM-Pruner, TransformerCompression (SliceGPT), wanda (Wanda-sp) y LLM-Shearing. SlimGPT, Olica, FANG y LILA quedan excluidos por no tener código oficial |
| `benchmarks/` | 6 | `lm-evaluation-harness` es obligatorio; C1 pide fijar la versión (`git -C benchmarks/EleutherAI_lm-evaluation-harness checkout <tag>` y anotarla). `EIT-NLP/LLM-Pruning` (PruningInferSim) mide el speedup real |

**Omitidos a propósito:**

| Repo | Motivo |
|---|---|
| `IST-DASLab/ZipLM` | Solo tiene README, sin código |
| `NVlabs/Minitron` | Solo README; el método está en `NVIDIA/Model-Optimizer` |
| `horseee/llama-pruning` | Archivado; lo sustituye `horseee/LLM-Pruner` |
| `sramshetty/ShortGPT` | Implementación no oficial |
| `ZhengaoLi/DISP-LLM-…` | Implementación de alguien que no es autor del paper |
| `microsoft/only_train_once` | El código de LoRAShear no se ha publicado |

**PyTorch** (`torch.nn.utils.prune`, `torch.ao.pruning._experimental.pruner`) viene incluido con la instalación de `torch`, así que no hay que clonarlo.

---

## 2. Datasets (`datasets/`)

Son públicos y no hace falta iniciar sesión. Los `dataset_path` coinciden con los que usan los repos (C4) y lm-eval.

```bash
dl(){ hf download --repo-type dataset "$@"; }

# Calibración y perplejidad
dl Salesforce/wikitext --include "wikitext-2-raw-v1/*" --local-dir datasets/wikitext
dl EleutherAI/wikitext_document_level --include "wikitext-2-raw-v1/*" --local-dir datasets/wikitext_document_level
dl allenai/c4 --include "en/c4-train.00000-of-01024.json.gz" "en/c4-validation.00000-of-00008.json.gz" --local-dir datasets/c4
mkdir -p datasets/ptb && for s in train valid test; do
  curl -sL "https://raw.githubusercontent.com/wojzaremba/lstm/master/data/ptb.$s.txt" -o datasets/ptb/ptb.$s.txt; done

# Recuperación post-poda (LoRA)
dl tatsu-lab/alpaca --local-dir datasets/alpaca
dl yahma/alpaca-cleaned --local-dir datasets/alpaca-cleaned

# Tareas zero-shot / few-shot (lm-eval)
dl aps/super_glue --include "boolq/*" --local-dir datasets/eval/super_glue_boolq
for r in baber/piqa Rowan/hellaswag allenai/winogrande allenai/ai2_arc \
         allenai/openbookqa EleutherAI/lambada_openai cais/mmlu; do
  dl $r --local-dir datasets/eval/$(basename $r); done
```

| Dataset | Uso | Tamaño |
|---|---|---|
| WikiText-2, C4 (1 shard train + 1 val), PTB | Calibración (128 muestras) y PPL | ~320 MB |
| Alpaca / Alpaca-cleaned | Recuperación con LoRA (LLM-Pruner, LoRAPrune) | ~70 MB |
| BoolQ, PIQA, HellaSwag, WinoGrande, ARC-e/c, OBQA, LAMBADA, MMLU | Evaluación | ~330 MB |

> **Alternativa:** lm-eval descarga las tareas por sí mismo en `HF_HOME`. Descargarlas aquí solo hace falta si el servidor no tiene salida a Internet en los nodos de cómputo. En ese caso, ejecuta `lm_eval` con `HF_DATASETS_OFFLINE=1` tras precargar la caché (`HF_HOME`). Las carpetas `--local-dir` no se usan como caché automáticamente.

---

## 3. Modelos (`models/`)

Solo se descargan pesos `safetensors`, configuración y tokenizer, sin `.bin` ni `original/`.

```bash
get(){ hf download "$1" --include "*.json" "*.safetensors" "*.model" "*.txt" --local-dir "models/$(basename $1)"; }
```

### 3.1 Abiertos (no requieren login)

```bash
for m in EleutherAI/pythia-410m Qwen/Qwen2.5-0.5B Qwen/Qwen3-0.6B Qwen/Qwen2.5-7B Qwen/Qwen3-8B \
         mistralai/Mistral-7B-v0.1 nvidia/Llama-3.1-Minitron-4B-Width-Base; do get $m; done
```

| Modelo | Uso | ~GB |
|---|---|---|
| Pythia-410M | Depuración de métricas y adaptadores GELU (guía C1) | 0.9 |
| Qwen2.5-0.5B, Qwen3-0.6B | Desarrollo y depuración | 1 + 1.5 |
| Qwen2.5-7B, Qwen3-8B | Evaluación principal | 15 + 16 |
| Mistral-7B-v0.1 | Baseline clásica | 14.5 |
| Llama-3.1-Minitron-4B-Width-Base | Referencia de un modelo ya podado en anchura (Minitron) | 9 |

### 3.2 Gated (hay que aceptar la licencia en la web de HF con tu cuenta)

1. Acepta la licencia en la página de cada modelo: `huggingface.co/<repo>`.
2. Inicia sesión en el servidor con `hf auth login`, o exporta `HF_TOKEN=...`.

```bash
for m in meta-llama/Llama-3.1-8B meta-llama/Meta-Llama-3-8B meta-llama/Llama-2-7b-hf \
         meta-llama/Llama-3.2-1B meta-llama/Llama-3.2-3B google/gemma-2-2b; do get $m; done
```

| Modelo | Por qué | ~GB |
|---|---|---|
| Llama-3.1-8B | **C1: confirmación al 75 % de anchura FFN** | 16 |
| Meta-Llama-3-8B | Muy usado en 2024–2025 (SlimLLM, Olica, NIRVANA…) | 16 |
| Llama-2-7b-hf | **C1: modelo principal** (mayor cobertura de implementaciones) | 13.5 |
| Llama-3.2-1B / 3B | Width Pruning Dichotomy; relación directa con la poda de Meta | 2.5 + 6.5 |
| gemma-2-2b | Arquitectura GLU alternativa | 5 |

---

## 4. Papers

Los PDFs ya están en local en `papers/` y no hace falta descargarlos en el servidor. La lista completa, con sus IDs de arXiv, está en [survey.md](survey.md).
