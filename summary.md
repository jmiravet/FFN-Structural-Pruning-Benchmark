# Survey de poda estructural de LLMs con evaluación: resumen para la redacción del paper

Estado a fecha **2026-11-12**: la campaña ha terminado (todas las ejecuciones planificadas tienen resultado salvo
LoRAPrune, no válido). Este documento resume todo lo necesario para escribir el paper: alcance, protocolo,
métodos, modelos, datasets, métricas, adaptaciones y resultados. Las conclusiones siguen **PENDIENTES** (§10).

Fuentes en el repositorio (`/home/jmiravet/Grover/survey/`):
- `survey.md`: inventario de la literatura (artículos, código, bibliotecas, benchmarks, datasets, modelos, excluidos).
- `bench/METHODS.md`: estado de integración de cada método y adaptaciones.
- `bench/CAMPAIGN.md`: diario de la campaña (fallos, correcciones, decisiones).
- `bench/runs_backup/<modelo>/<modo>/<método>/r<ratio>_s0/results.json`: resultados crudos por ejecución.
- `bench/report.py`: genera `bench/results/` (CSV, tablas Markdown y figuras calidad-parámetros y calidad-latencia).
- `bench/summary_tables.py`: regenera las tablas de la sección 8 de este documento.

---

## 1. Cifras globales

| Concepto | Cantidad | Detalle |
|---|---|---|
| Métodos de poda evaluados | **31 válidos** (32 integrados) | LoRAPrune integrado pero sin resultado válido (diverge, §7) |
| Referencia | 1 | modelo denso por cada modelo |
| Modelos | **6** de 5 familias | Llama-2-7B, Qwen2.5-7B, Qwen3-8B, Mistral-7B-v0.1, Gemma-2-2B, Pythia-410M |
| Datasets de evaluación | **11** | 3 de perplejidad + 7 zero-shot + MMLU 5-shot |
| Datasets auxiliares | 2 | C4-train (calibración y validación), Alpaca-cleaned (recuperación LoRA) |
| Grupos de métricas | 4 | lenguaje, tareas, sistema, coste de compresión |
| Ratios de poda | 4 | 20, 30, 40 y 50 % |
| Tablas | 3 | nativa, solo FFN, recuperación LoRA |
| Ejecuciones planificadas | ≈ 890 | 498 nativas (incluye los 6 densos), 392 solo FFN; 104 de las nativas con LoRA |
| Semillas | 1 | semilla 0 (la variabilidad se cuantifica con IC95 % bootstrap por ventana en la PPL y stderr en las tareas) |

Código de evaluación propio en `bench/c1bench/` (datos, carga de modelos, métricas, LoRA). Hardware: dos nodos, c04 con 4× NVIDIA H200 NVL (141 GB) y c03 con 4× NVIDIA H100 (NVL 94 GB y PCIe 80 GB); una GPU
por ejecución (LLM Surgeon usa 2). Toda la latencia y la memoria pico se miden en H200 (§7, §8). Software:
torch 2.7.1, lm-eval 0.4.8 (la misma evaluación para todos); transformers 4.51.3 salvo los métodos cuyo código
exige otra versión (4.37.2 Bonsai/Dobi-SVD, 4.45.1 Basis Sharing, 4.46.3 LoRAPrune).

---

## 2. Criterio de inclusión de métodos

1. El método aparece en el inventario del survey (`survey.md` §1) y tiene **código público oficial** de los autores
   o integrado en una biblioteca popular por sus autores.
2. El código poda un **LLM decoder** (los métodos solo para BERT, CNN o ViT quedan fuera).
3. Una ejecución (un modelo, un ratio) tarda **menos de 2 días** en una H200 (umbral de 1 día ampliado a 2 días el
   2026-10-26 para incluir Dobi-SVD, LoRAPrune y LLM Surgeon).
4. Se respeta la receta original del método (hiperparámetros, criterio, calibración). Los cambios necesarios para que
   funcione en el benchmark están documentados y marcados `[C1]` en los parches (`bench/patches/`).

### Métodos excluidos de la evaluación (y motivo)

| Método | Motivo |
|---|---|
| Minitron (poda, sin destilación) | Integración lista, pero bloqueada: el apptainer del clúster no arranca (`libsubid.so.4`) |
| TRSP | Código publicado no ejecutable (`pdb.set_trace()` en el bucle, variables sin definir, solo OPT) |
| Search for Efficient LLMs | Publicación incompleta (compensación sin aplicar, materialización sin poda de cabezas) |
| Probe Pruning | Poda dinámica por lote: no produce un modelo podado estático |
| Sheared LLaMA | Requiere ~50 B tokens de entrenamiento (> 2 días) |
| Cut Less, Fold More | Código solo para CNN/ViT/CLIP |
| Movement / Block Pruning, CoFi, Kwon et al. | Código solo BERT con ajuste por tarea |
| MoEfication | Convierte el FFN en MoE (no poda); código T5/BERT |
| Deja Vu | Esparsidad dinámica con predictores entrenados; solo OPT |
| Neuron Merging, ZipIt! | Código solo CNN |
| SlimGPT, SlimLLM, Olica, FASP, MoDeGPT, FANG, COMPACT, DDP, SNIPER, LILA, DOTResize, ZipLM, LoRAShear, DISP-LLM, ShortGPT, … | Sin código oficial público (lista completa en `survey.md` §6) |

---

## 3. Métodos evaluados (31 + LoRAPrune no válido)

Columnas: familia; tablas en las que participa; si usa calibración; si es un método de recuperación («Rec.», entra
en la tabla LoRA); modelos (si no se indica, los 6, salvo las excepciones de la nota).

| # | Método | Sección survey | Familia | Tablas | Calib. | Rec. | Modelos | Código |
|---|---|---|---|---|---|---|---|---|
| 1 | Magnitud (control) | §7 | eliminación | FFN | No | — | 6 | propio |
| 2 | Magnitud + LS (control) | §7 | eliminación + mínimos cuadrados (ridge, λ en validación) | FFN | Sí | — | 6 | propio |
| 3 | Aleatorio (control de cordura) | — | control | FFN | No | — | 6 | propio |
| 4 | FLAP | §1.2 | eliminación + compensación con bias | nativa*, FFN | Sí | — | 6 | oficial |
| 5 | Wanda-sp | §1.2 | eliminación | nativa*, FFN | Sí | — | 6 | oficial (repo FLAP) |
| 6 | Mag-sp | §1.2 | eliminación | nativa*, FFN | No | — | 6 | oficial (repo FLAP) |
| 7 | LLM-Pruner | §1.2 | eliminación (Taylor, grupos de dependencias) | nativa, FFN, LoRA | Sí | Sí | 6 | oficial |
| 8 | OSSCAR | §1.2 | eliminación + reconstrucción combinatoria | nativa*, FFN | Sí | — | 6 | oficial (driver OPT portado) |
| 9 | DepGraph (Torch-Pruning) | §1.1 | eliminación | nativa, FFN | No | — | 6 | biblioteca oficial |
| 10 | Model Folding | §1.6 | fusión (k-means de neuronas) | FFN | No | — | 6 | oficial |
| 11 | SliceGPT | §1.2 | proyección de la dimensión oculta | nativa | Sí | — | 5 (no Gemma-2) | oficial |
| 12 | Wanda (no estructurada) | §1.2* | máscara no estructurada | nativa | Sí | — | 6 | oficial |
| 13 | SparseGPT (no estructurada) | §1.2* | máscara no estructurada | nativa | Sí | — | 6 | oficial |
| 14 | SLEB | §1.5 | profundidad (bloques) | nativa | Sí | — | 6 | oficial |
| 15 | Shortened LLaMA (PPL) | §1.5 | profundidad (bloques) | nativa, LoRA | Sí | Sí | 6 | oficial |
| 16 | BlockPruner | §1.5 | profundidad (sub-bloques MHA/MLP) | nativa | Sí | — | 6 | oficial |
| 17 | CFSP | §1.2 | eliminación coarse-to-fine | nativa, FFN, LoRA | Sí | Sí | 6 | oficial |
| 18 | AMP | §1.2 | eliminación (proyección de activaciones) | nativa*, FFN, LoRA* | Sí | Sí | 6 | oficial |
| 19 | GRASPrune | §1.4 | eliminación (FFN + grupos KV, puertas globales) | nativa | Sí | — | 6 | oficial |
| 20 | PPM (Width Pruning Dichotomy) | §1.4 | eliminación | nativa, FFN | No | — | 6 | biblioteca del autor (optipfair) |
| 21 | SVD-LLM | §1.6 | bajo rango | nativa | Sí | — | 6 | oficial |
| 22 | ASVD | §1.6 | bajo rango | nativa | Sí | — | 6 | oficial |
| 23 | Bonsai | §1.2 | eliminación (perturbación forward) | nativa | Sí | — | Llama-2 | oficial (solo Llama MHA) |
| 24 | NIRVANA | §1.4 | eliminación (saliencia NTK) | nativa, FFN, LoRA | Sí | Sí | 6 | oficial |
| 25 | PruneNet | §1.6 | eliminación (política RL sin datos) | nativa, FFN | No | — | 6 | oficial |
| 26 | MKA | §1.6 | fusión de capas | nativa | Sí | — | 6 | oficial (bug corregido) |
| 27 | Putri | §1.4 | eliminación + actualización de pesos | nativa, FFN | Sí | — | Llama-2, Qwen3 | oficial |
| 28 | Functional Networks | §1.4 | eliminación (ICA de activaciones) | nativa, FFN | Sí | — | 6 | oficial (notebook) |
| 29 | Basis Sharing | §1.6 | bajo rango (bases compartidas) | nativa | Sí | — | Llama-2 | oficial |
| 30 | Dobi-SVD | §1.6 | bajo rango (truncamiento diferenciable) | nativa | Sí | — | Llama-2 | oficial |
| 31 | LLM Surgeon | §1.2 | máscara de filas/columnas (curvatura KFAC) | nativa | Sí | — | 6 | oficial |
| — | LoRAPrune | §1.3 | eliminación durante el ajuste LoRA | nativa | Sí | — | Llama-2 | oficial — **NO VÁLIDO** (§7) |

\* Modo nativo solo en modelos con atención MHA (Llama-2-7B y Pythia-410M): estos métodos podan q/k/v con la misma
máscara de cabezas y su código no admite GQA. En Qwen2.5, Qwen3, Mistral y Gemma-2 solo entran en la tabla FFN.

Métodos limitados a Llama-2 por su código: Bonsai (modelo Llama propio del repo), Basis Sharing (configuraciones
oficiales solo Llama), Dobi-SVD (Llama-2), LoRAPrune (constante de 32 cabezas). Putri: Llama-2 y Qwen3.

Cobertura por modelo: Llama-2-7B 31 métodos; Qwen3-8B 28; Qwen2.5-7B, Mistral-7B y Pythia-410M 27; Gemma-2-2B 26.

Familias para el análisis (según la guía C1): eliminación de neuronas/cabezas; eliminación con compensación o
reconstrucción (FLAP, OSSCAR, Magnitud+LS, Putri); fusión (Model Folding, MKA); proyección (SliceGPT); bajo rango
(SVD-LLM, ASVD, Basis Sharing, Dobi-SVD); profundidad (SLEB, Shortened LLaMA, BlockPruner); no estructurada como
referencia de calidad sin ganancia real (Wanda, SparseGPT, LLM Surgeon con máscaras).

---

### 3.1 Descripción y procedencia de cada método

Para cada método: artículo (título, arXiv y venue), qué hace tal como se ejecuta aquí, y código usado (repo y
commit exactos, que también se guardan en `info.repo_rev` de cada `results.json`). Los PDF están en `papers/`.
Venues: las marcadas con ◦ vienen de `survey.md` y no se han verificado con el PDF; el resto aparece en la
cabecera del PDF o en los metadatos de arXiv. Repos: `https://github.com/<repo>`.

| Método | Artículo | arXiv | Venue | Qué hace (criterio y operación) | Código usado @ commit |
|---|---|---|---|---|---|
| Magnitud | control de la guía C1 | — | — | norma L2 de las filas gate/up y la columna down de cada neurona FFN; se eliminan las de menor norma | propio (`bench/methods/magnitude.py`) |
| Magnitud + LS | control de la guía C1 | — | — | la misma selección que Magnitud, más un reajuste ridge de down_proj por bloque (λ por capa elegido en validación) | propio (`bench/methods/magnitude_ls.py`) |
| Aleatorio | control de cordura | — | — | neuronas FFN elegidas al azar (semilla 0) | propio (`bench/methods/random_ffn.py`) |
| FLAP | Fluctuation-based Adaptive Structured Pruning for Large Language Models | 2312.11983 | AAAI 2024 | fluctuación de las activaciones de entrada ponderada por los pesos (WIFV), reparto adaptativo global entre capas y módulos (AL-AM) y compensación con bias de la salida eliminada | CASIA-IVA-Lab/FLAP @ 3bb57db |
| Wanda-sp | definido como baseline en el artículo de FLAP (variante estructurada de Wanda) | 2312.11983 | AAAI 2024 | \|W\|·‖X‖ agregado por neurona o cabeza | CASIA-IVA-Lab/FLAP @ 3bb57db (implementación de los autores de FLAP) |
| Mag-sp | baseline del artículo de FLAP | 2312.11983 | AAAI 2024 | norma de las columnas de down_proj/o_proj | CASIA-IVA-Lab/FLAP @ 3bb57db |
| LLM-Pruner | LLM-Pruner: On the Structural Pruning of Large Language Models | 2305.11627 | NeurIPS 2023 | grupos de dependencias e importancia de Taylor de primer orden (param_first); recuperación con LoRA | horseee/LLM-Pruner @ 128a07d |
| OSSCAR | OSSCAR: One-Shot Structured Pruning in Vision and Language Models with Combinatorial Optimization | 2403.12983 | ICML 2024 ◦ | optimización combinatoria local de la reconstrucción por capa (OSSCAR_fastprune) con reajuste LS de los pesos | mazumder-lab/OSSCAR @ 0bd7887 |
| DepGraph | DepGraph: Towards Any Structural Pruning | 2301.12900 | CVPR 2023 ◦ | grafo de dependencias y magnitud L2 por grupo (ejemplo LLM de Torch-Pruning) | VainF/Torch-Pruning @ e80127d |
| Model Folding | Forget the Data and Fine-Tuning! Just Fold the Network to Compress | 2502.10216 | ICLR 2025 | clustering (k-means/aglomerativo) de neuronas FFN y plegado (promedio en la entrada, suma en la salida), sin datos | nanguoyu/model-folding-universal @ 498714a |
| SliceGPT | SliceGPT: Compress Large Language Models by Deleting Rows and Columns | 2401.15024 | ICLR 2024 | rotación PCA por bloque (invariancia computacional) y recorte de filas/columnas de la dimensión oculta | microsoft/TransformerCompression @ 183cd92 |
| Wanda | A Simple and Effective Pruning Approach for Large Language Models | 2306.11695 | ICLR 2024 | \|W\|·‖X‖ por fila de salida, máscara no estructurada | locuslab/wanda @ 8e8fc87 |
| SparseGPT | SparseGPT: Massive Language Models Can Be Accurately Pruned in One-Shot | 2301.00774 | ICML 2023 ◦ | OBS por capas con reconstrucción (blocksize 128, percdamp 0,01), máscara no estructurada | la implementación de SparseGPT incluida en locuslab/wanda @ 8e8fc87 (repo oficial: IST-DASLab/sparsegpt) |
| SLEB | SLEB: Streamlining LLMs through Redundancy Verification and Elimination of Transformer Blocks | 2402.09025 | ICML 2024 | eliminación voraz del bloque cuya ausencia menos sube la NLL de calibración | jiwonsong-dev/SLEB @ d07129a |
| Shortened LLaMA | Shortened LLaMA: Depth Pruning for Large Language Models with Comparison of Retraining Methods | 2402.02834 | preprint | importancia de bloque = PPL al quitarlo (10 × 128 tokens), heurística «+» (se conservan los 4 primeros y los 2 últimos bloques); recuperación con LoRA | Nota-NetsPresso/shortened-llm @ 4031a92 |
| BlockPruner | BlockPruner: Fine-grained Pruning for Large Language Models | 2406.10594 | ACL Findings 2025 | eliminación voraz de sub-bloques MHA/MLP por la PPL de calibración | MrGGLS/BlockPruner @ 8210707 |
| CFSP | CFSP: An Efficient Structured Pruning Framework for LLMs with Coarse-to-Fine Activation Information | 2409.13199 | COLING 2025 | importancia angular de bloque para el reparto y métrica local de pesos y activaciones (coarse-to-fine) | wyxscir/CFSP @ b2d5b13 |
| AMP | Efficient LLMs with AMP: Attention Heads and MLP Pruning | 2504.21174 | IJCNN 2025 | importancia por proyección de activaciones (cabezas: L1 de la salida por cabeza; neuronas: \|act\| media) | c2d-usp/Efficient-LLMs-with-AMP @ 38d9312 |
| GRASPrune | GRASPrune: Global Gating for Budgeted Structured Pruning of Large Language Models | 2604.19398 | ACL 2026 | puertas globales con presupuesto (STE proyectado) sobre neuronas FFN y grupos KV, más reescalado de compensación | ZiY-Wang/GRASPrune @ 666f4f0 |
| PPM | Fragile Knowledge, Robust Instruction-Following: The Width Pruning Dichotomy in Llama-3.2 | 2512.22671 | preprint | Peak-to-Peak Magnitude de gate/up (MAW), sin datos | peremartra/optipfair @ eff530b (biblioteca del autor; repo del artículo: peremartra/llama-glu-expansion-pruning) |
| SVD-LLM | SVD-LLM: Truncation-aware Singular Value Decomposition for Large Language Model Compression | 2403.07378 | ICLR 2025 | blanqueo por Cholesky de XᵀX y truncamiento SVD consciente de la pérdida | AIoT-MLSys-Lab/SVD-LLM @ 7538cca |
| ASVD | ASVD: Activation-aware Singular Value Decomposition for Compressing Large Language Models | 2312.05821 | preprint | SVD escalada por activaciones y rango por capa con sensibilidad y búsqueda binaria | hahnyuan/ASVD4LLM @ 8630427 |
| Bonsai | Everybody Prune Now: Structured Pruning of LLMs with only Forward Passes | 2402.05406 | preprint | solo pasadas forward: regresión de la PPL de 200 submodelos por ronda | ldery/Bonsai @ 2f911d7 |
| NIRVANA | NIRVANA: Structured Pruning Reimagined for Large Language Model Compression | 2509.14230 | COLM 2026 | saliencia inspirada en NTK (\|∇·W\| del logit máximo) y reparto analítico atención/MLP (γ) | iDEA-iSAIL-Lab-UIUC/NIRVANA @ 7234aea |
| PruneNet | You Only Prune Once: Designing Calibration-Free Model Compression with Policy Learning | 2501.15296 | ICLR 2025 | política aprendida (RL) sobre las filas de gate_proj, recompensa espectral, sin datos | LCS2-IIITD/PruneNet @ 0b67c44 |
| MKA | Pruning via Merging: Compressing LLMs via Manifold Alignment Based Layer Merging | 2406.16330 | preprint | similitud de capas por manifold learning (difusión + NPIB) y fusión ponderada de capas adyacentes | SempraETY/Pruning-via-Merging @ 3b60b00 (con corrección de bug, §6) |
| Putri | Prune, Update and Trim: Robust Structured Pruning for Large Language Models | 2605.18331 | preprint | poda secuencial de neuronas FFN con actualización de los pesos restantes y recorte de atención | Coello-dev/Putri @ a840e31 |
| Functional Networks | Pruning Large Language Models by Identifying and Preserving Functional Networks | 2508.05239 | preprint | redes funcionales por ICA (CanICA) sobre las activaciones del MLP; se conservan sus neuronas clave | WhatAboutMyStar/LLM_ACTIVATION @ 0038e49 |
| Basis Sharing | Basis Sharing: Cross-Layer Parameter Sharing for Large Language Model Compression | 2410.03765 | ICLR 2025 ◦ | SVD con bases compartidas entre grupos de capas y coeficientes por capa | TUDa-HWAI/Basis_Sharing @ 1c021b6 |
| Dobi-SVD | Dobi-SVD: Differentiable SVD for LLM Compression and Some New Perspectives | 2502.02723 | ICLR 2025 | truncamiento diferenciable de activaciones (20 épocas) y actualización de pesos por IPCA | wangqinsi1/Dobi-SVD @ 220ab55 (tarball, sin .git) |
| LLM Surgeon | The LLM Surgeon | 2312.17244 | ICLR 2024 ◦ | OBS con curvatura Kronecker (KFAC) re-estimada en 40 disparos; elimina filas y columnas y actualiza los pesos restantes | Qualcomm-AI-research/llm-surgeon @ 7267344 |
| LoRAPrune (no válido) | LoRAPrune: Structured Pruning Meets Low-Rank Parameter-Efficient Fine-Tuning | 2305.18403 | ACL Findings 2024 | importancia de cabezas y neuronas con los gradientes de LoRA; poda iterativa durante 2 épocas en LaMini-instruction | aim-uofa/LoRAPrune @ 4da5272 |

Commits completos (40 caracteres) en `info.repo_rev` de cada `results.json`. Los cambios a cada repo están en
`bench/patches/<repo>.patch` y la cabecera de `bench/methods/<método>.py` explica cada uno.

---

## 4. Modelos

Todos se descargaron de Hugging Face (`hf download`, solo safetensors, configuración y tokenizer; `descargar.md` §3)
en octubre de 2026, desde la rama `main`. No se registró el hash de la revisión. Se cargan en BF16.

| Modelo | ID en Hugging Face | Artículo (arXiv) | Licencia | Tipo |
|---|---|---|---|---|
| Llama-2-7B | `meta-llama/Llama-2-7b-hf` (gated) | Llama 2: Open Foundation and Fine-Tuned Chat Models (2307.09288) | Llama 2 Community License | base |
| Qwen2.5-7B | `Qwen/Qwen2.5-7B` | Qwen2.5 Technical Report (2412.15115) | Apache-2.0 | base |
| Qwen3-8B | `Qwen/Qwen3-8B` | Qwen3 Technical Report (2505.09388) | Apache-2.0 | **post-entrenado** (el checkpoint publicado como `Qwen3-8B`, con chat template y modo thinking; no es `Qwen3-8B-Base`) |
| Mistral-7B-v0.1 | `mistralai/Mistral-7B-v0.1` | Mistral 7B (2310.06825) | Apache-2.0 | base |
| Gemma-2-2B | `google/gemma-2-2b` (gated) | Gemma 2: Improving Open Language Models at a Practical Size (2408.00118) | Gemma Terms of Use | base |
| Pythia-410M | `EleutherAI/pythia-410m` | Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling (2304.01373) | Apache-2.0 | base |

Toda la evaluación usa log-verosimilitud sin chat template, igual para los 6 modelos. Hay que indicar en el paper
que Qwen3-8B es el checkpoint post-entrenado.

| Modelo | Familia | Parámetros | Atención | FFN | Notas de arquitectura | Estado |
|---|---|---|---|---|---|---|
| Llama-2-7B | Llama | 6,74 B | MHA 32 cabezas | GLU (SwiGLU), 11 008 | modelo principal de la guía C1 | terminado |
| Qwen2.5-7B | Qwen | 7,6 B | GQA | GLU, 18 944 | sesgos en q/k/v | terminado |
| Qwen3-8B | Qwen | 8,2 B | GQA | GLU, 12 288 | q_norm/k_norm | terminado |
| Mistral-7B-v0.1 | Mistral | 7,2 B | GQA | GLU, 14 336 | ventana deslizante | terminado |
| Gemma-2-2B | Gemma | 2,6 B | GQA, head_dim 256 | GLU (GeGLU), 9 216 | normas "sandwich", softcapping, embeddings escalados y atados; ~25 % de parámetros en embeddings | terminado |
| Pythia-410M | GPT-NeoX | 0,41 B | MHA | **GELU con sesgo**, 4 096 | residuo paralelo, LayerNorm con sesgo, RoPE parcial 25 %, QKV fusionada; ~25 % en embeddings | terminado |

Pythia aporta el caso no GLU que pide la guía C1. Llama-3.1-8B se descartó
a propósito ("ya hay muchos Llama").

---

## 5. Protocolo de evaluación

### 5.1 Datos

| Uso | Dataset | Detalle |
|---|---|---|
| Calibración | C4-train (shard 00000) | 128 documentos, ventana aleatoria de 2048 tokens por documento (semilla 0) |
| Validación (hiperparámetros, p. ej. λ de Magnitud+LS) | C4-train | 128 documentos disjuntos de la calibración |
| Perplejidad | WikiText-2 test, C4-validation (256 × 2048), PTB test | protocolo SparseGPT/Wanda, ventanas de 2048 sin solape |
| Zero-shot | BoolQ, PIQA, HellaSwag, WinoGrande, ARC-easy, ARC-challenge, OpenBookQA | lm-eval 0.4.8, tareas locales fijadas (sufijo `_c1`) |
| Conocimiento | MMLU | 5-shot |
| Recuperación LoRA | Alpaca-cleaned | receta de LLM-Pruner (§5.4) |

#### Procedencia de los datasets

Descargados de Hugging Face (`hf download --repo-type dataset`, `descargar.md` §2) salvo PTB. Las tareas se evalúan
con copias exactas de las de lm-eval 0.4.8 (commit `d6de81643928d653435c431bae19945d41d32520`), que leen los
parquet locales (`bench/tasks/make_tasks.py`). Solo cambian la ruta y el nombre (sufijo `_c1`); prompts, métricas y
splits son los originales.

| Dataset | Fuente | Revisión HF | Split / ficheros usados | Artículo |
|---|---|---|---|---|
| WikiText-2 raw | `Salesforce/wikitext` (`wikitext-2-raw-v1`) | b08601e | test | Merity et al., Pointer Sentinel Mixture Models (1609.07843) |
| C4 (en) | `allenai/c4` | 1588ec4 | `c4-train.00000-of-01024` (calibración y validación), `c4-validation.00000-of-00008` (PPL) | Raffel et al., T5 (1910.10683) |
| PTB | `wojzaremba/lstm` (GitHub, `data/ptb.test.txt`) | — | test (frases unidas con espacio, como `ptb_text_only`) | Marcus et al. 1993 |
| Alpaca-cleaned | `yahma/alpaca-cleaned` | 12567ca | todo (2000 ejemplos para validación) | Taori et al. 2023 (Stanford Alpaca), versión limpiada |
| LaMini-instruction (solo LoRAPrune) | `MBZUAI/LaMini-instruction` | — | receta de LoRAPrune | Wu et al. 2023 (2304.14402) |
| BoolQ | `aps/super_glue` (`boolq`) | 3de24cf | validation | Clark et al. 2019 (1905.10044) |
| PIQA | `baber/piqa` | 142f6d7 | validation | Bisk et al. 2020 (1911.11641) |
| HellaSwag | `Rowan/hellaswag` | 218ec52 | validation | Zellers et al. 2019 (1905.07830) |
| WinoGrande | `allenai/winogrande` (`winogrande_xl`) | 01e7417 | validation | Sakaguchi et al. 2020 (1907.10641) |
| ARC-Easy / ARC-Challenge | `allenai/ai2_arc` | 210d026 | test | Clark et al. 2018 (1803.05457) |
| OpenBookQA | `allenai/openbookqa` | 388097e | test | Mihaylov et al. 2018 (1809.02789) |
| MMLU | `cais/mmlu` | c30699e | test (57 materias), 5-shot del split dev | Hendrycks et al. 2021 (2009.03300) |

Revisiones HF: los primeros 7 caracteres del commit registrado en la caché de descarga de c04.

Gemma-2 necesita BOS al principio de cada secuencia: el modelo denso da PPL WikiText-2 68,9 sin BOS y 8,72 con BOS.
Por eso en Gemma-2 todas las ventanas (calibración, validación, PPL) y los cortes internos de LLM-Pruner, NIRVANA,
Shortened LLaMA y GRASPrune empiezan por BOS; lm-eval ya lo añade. En el resto la diferencia es < 1,5 % (Llama-2
5,47 → 5,50; Mistral 5,25 → 5,33; Pythia 16,56 → 16,84) y se mantiene el protocolo estándar sin BOS por ventana.

### 5.2 Ratios y tablas

- **Tabla 1, configuración nativa:** cada método poda lo que poda en su artículo (FFN, cabezas, dimensión oculta,
  capas, rango, máscaras) hasta eliminar el 20/30/40/50 % de los **parámetros totales** (embeddings incluidos). Las
  tablas dan también el % sin embeddings. En Pythia-410M y Gemma-2-2B los embeddings son ~25 % del modelo, así que
  un 30 % total equivale a ~40 % de los parámetros de los bloques.
- **Tabla 2, solo FFN:** se eliminan el 20/30/40/50 % de las neuronas intermedias del FFN de cada capa (ancho
  uniforme redondeado a múltiplo de 128). Atención y embeddings intactos. Aísla el criterio de selección de neuronas.
- **Tabla 3, recuperación LoRA:** los métodos «Rec.» (LLM-Pruner, Shortened LLaMA, CFSP, AMP, NIRVANA) en modo
  nativo, seguidos de LoRA con la misma receta.
- Wanda, SparseGPT y LLM Surgeon producen máscaras: reducen parámetros efectivos pero no memoria ni latencia.

### 5.3 Métricas

| Grupo | Métricas |
|---|---|
| Lenguaje | NLL y PPL en WikiText-2, C4 y PTB; IC95 % bootstrap por ventana; ΔNLL respecto al denso con su IC95 % |
| Tareas | acc y acc_norm de las 8 tareas (métrica principal: acc en BoolQ, WinoGrande, ARC-e y MMLU; acc_norm en PIQA, HellaSwag, ARC-c, OBQA); media zero-shot de las 7 tareas |
| Sistema | parámetros (total, FFN, sin embeddings), % eliminado, bytes almacenados, memoria pico (secuencia 2048, lote 1), latencia de prefill y de decode por separado (lotes 1 y 8, entrada 512 y 2048, salida 128, 10 calentamientos, 30 repeticiones sincronizadas, mediana y p25/p75) |
| Coste de compresión | tiempo de compresión y memoria GPU pico del método |

### 5.4 Receta LoRA (de LLM-Pruner)

Alpaca-cleaned, 2000 ejemplos de validación, r = 8, α = 16, dropout 0,05, las 7 proyecciones lineales, lr 1e-4,
lote 64 (micro 4), 2 épocas, cutoff 256, warmup 100, sin pérdida sobre el prompt, evaluación cada 100 pasos y
mejor checkpoint. Único cambio: BF16 en lugar de FP16 (la misma precisión que el resto del benchmark).

---

## 6. Adaptaciones para una comparación justa

Principio: el criterio de selección y la receta de cada método no cambian; solo se adapta lo que el código original
tiene fijado para una arquitectura concreta. Todos los cambios a repos externos están en `bench/patches/` y marcados
`[C1]`; en Llama-2 y Qwen no cambian el resultado.

**Generales**
- Qwen3 (q_norm/k_norm): LLM-Pruner usa un pruner no-op para esas normas (si no, la atención no se poda); DepGraph
  las sustituye por Identity durante la búsqueda; SliceGPT las excluye de la fusión.
- CFSP: arccos acotado a [-1, 1] (el original da NaN en Qwen3-8B).
- Putri: `percdamp 0.01` solo en las capas cuyo Cholesky falla (Qwen3).
- Functional Networks: SVD con backend MAGMA y, en Qwen2.5-7B, U por eigh(XXᵀ) en FP64 (misma descomposición).
- PruneNet: modelo de acción en FP32, SVD con MAGMA, muestreo multinomial con argsort (índices idénticos) y NaN de
  la política sustituidos por cero solo donde aparecen.
- MKA: **bug del código original corregido** (la fusión de capas no se aplicaba); calibración con C4 en lugar del
  test de MMLU (evita fuga de datos de evaluación).
- OSSCAR: driver OPT del repo portado a Llama/Qwen; el solver no cambia.
- Ratio nativo de FLAP, Wanda-sp, Mag-sp y OSSCAR: sus repos aplican el ratio a los bloques (sin embeddings); se
  convierte a % del total (×1,04 en Llama-2, ×1,3 en Gemma-2-2B y Pythia-410M), como el resto de métodos.
  Las 16 ejecuciones nativas de Llama-2 de estos métodos se repiten con la conversión.
- DepGraph nativo en Gemma-2 y Pythia: el grafo de dependencias se traza sin RoPE (con él, Torch-Pruning no
  termina); el RoPE solo mezcla dimensiones dentro de cada cabeza y no se poda head_dim, así que el grafo es el mismo.
- SVD-LLM: LowRankLinear en lugar de SVD_LlamaAttention (misma factorización).
- LLM Surgeon: 2 GPU por ejecución (KFAC no cabe en una H200); `ratio` = esparsidad de las lineales.
- Dobi-SVD: reutiliza el entrenamiento terminado al fallar el actualizador de pesos por un nombre de directorio.

**Gemma-2-2B**
- Atención eager (SDPA ignora el softcapping de logits).
- Los bucles capa a capa reciben `cache_position` (las capas de ventana deslizante lo necesitan).
- Latencia de decode con una caché híbrida reservada para prompt + salida (como `generate()`); la caché por defecto de Gemma-2 solo cabe el prompt.
- BOS en cada ventana (§5.1).
- BlockPruner aplica las dos normas de cada sub-bloque; DepGraph conserva `hidden_size` (escala de los embeddings);
  GRASPrune usa su rama de envoltorio; LLM Surgeon reconoce las clases Mistral/Gemma-2.
- SliceGPT no aplicable: las normas posteriores a cada sub-bloque rompen la invariancia computacional.

**Pythia-410M (GPT-NeoX, FFN GELU)**
- Vista exacta "estilo Llama" (`bench/c1bench/neox.py`): q/k/v/o separadas y up/down, mismos tensores; logits y
  generación idénticos al original (`tests/test_neox_view.py`, Δ máx. 5e-6).
- GLU → GELU: donde el método usa gate y up se usa up (con su sesgo): LLM-Pruner, DepGraph, AMP, NIRVANA, CFSP,
  PPM, Model Folding (descriptor [fila up | sesgo | columna down]), FLAP/Wanda-sp/Mag-sp, GRASPrune.
- Constantes de Llama generalizadas: head_dim 128 en FLAP (Pythia 64); coste de 3 matrices por neurona en
  NIRVANA/GRASPrune → 2; los sesgos de q/k/v y up se recortan con sus filas; la compensación de FLAP se suma al
  sesgo existente.
- Ramas no GLU ya presentes en los repos: PruneNet (Phi), LLM Surgeon (OPT), SliceGPT (bloque paralelo de Phi-2).

---

## 7. Incidencias que deben constar en el paper

- **LoRAPrune — sin resultado válido.** En las 4 proporciones el entrenamiento diverge (pérdida ~0,78 → ~3e11,
  pesos NaN). En FP16 diverge entre el 5 % y el 25 % de la primera época; en BF16, justo al empezar la poda
  progresiva (época 0,2–0,25 de 2). La norma del gradiente ya es ~3e5 desde el primer paso. La causa raíz no se
  ha aislado. Figura en `results.json` con `status: "diverged"`.
- **SliceGPT no aplicable a Gemma-2** (invariancia computacional rota por las normas sandwich).
- **Métodos solo MHA** (FLAP, Wanda-sp, Mag-sp, OSSCAR, AMP en modo nativo): solo Llama-2 y Pythia.
- **Métodos solo Llama-2** por su código: Bonsai, Basis Sharing, Dobi-SVD (y LoRAPrune).
- **Máscaras sin ganancia de sistema:** Wanda, SparseGPT y LLM Surgeon.
- **Ratio nativo y embeddings** (§5.2): Gemma-2-2B y Pythia-410M pierden más de los bloques al mismo ratio.
- **Pythia: los criterios de magnitud de activación fallan con GELU con sesgo (confirmado en la campaña).** Quitar
  neuronas GELU con sesgo desplaza el residuo, porque su activación media no es nula; AMP y Wanda-sp conservan las
  neuronas "siempre activas" y quedan muy por debajo de la poda aleatoria. Solo FFN al 30 %, PPL WikiText-2: AMP
  20 848, Wanda-sp 1 608, aleatoria 387, OSSCAR (con reconstrucción) 27,5; con el reajuste LS común se recuperan
  (AMP 137, Wanda-sp 33,2, aleatoria 29,1). Diagnóstico aislado en `tests/diag_pythia_dc.py`. Es un comportamiento
  real, no un fallo de la adaptación.
- **Magnitud y Mag-sp colapsan en algunos modelos:** eliminan neuronas de activación masiva (comportamiento real,
  `tests/diag_magsp.py`).

---

## 8. Resultados disponibles

Leyenda: valores de la ejecución con semilla 0; **PENDIENTE** = aún no ejecutado o en cola/ejecución;
**NO VÁLIDO** = ejecución terminada sin resultado utilizable (motivo en §7). Las accuracies se dan en %. «mem.
pico» = memoria GPU pico en inferencia (secuencia 2048, lote 1); «prefill» y «decode» con lote 1 y entrada 512
(medianas); «compresión h» = tiempo del método (incluye la búsqueda).
Los IC95 %, ΔNLL, acc/acc_norm de cada tarea, las demás configuraciones de latencia y los bytes almacenados están en
los `results.json` y en `bench/results/all_runs.csv`.

Recuento: 1002 filas con resultado, 0 PENDIENTE y 4 NO VÁLIDO (LoRAPrune en Llama-2; las filas del denso se repiten
en cada tabla). Campaña terminada el 2026-11-12.

### Estado por modelo

| Modelo | Tabla 1 nativa (hechas / total) | Tabla 2 solo FFN | Tabla 3 LoRA | Denso |
|---|---|---|---|---|
| llama2-7b | 108 / 112 (4 no válidas: LoRAPrune) | 68 / 68 | 20 / 20 | hecho |
| qwen2.5-7b | 72 / 72 | 64 / 64 | 16 / 16 | hecho |
| qwen3-8b | 76 / 76 | 68 / 68 | 16 / 16 | hecho |
| mistral-7b | 72 / 72 | 64 / 64 | 16 / 16 | hecho |
| gemma2-2b | 68 / 68 | 64 / 64 | 16 / 16 | hecho |
| pythia-410m | 92 / 92 | 64 / 64 | 20 / 20 | hecho |

Hardware: la calidad (PPL, zero-shot, MMLU) de parte de las ejecuciones se obtuvo en c03 (H100) y el resto en c04
(H200); la latencia y la memoria pico de todas las filas se midieron en c04 (H200). Para las ejecuciones de c03 el
modelo comprimido se guardó y se midió después en c04 (latencia diferida, `bench/latency_saved.py`; el campo
`latency_from_cache` del results.json lo indica). Véase §7.

#### Tabla 1 — configuración nativa — llama2-7b

| método | ratio | % elim. total | % elim. sin emb. | % elim. FFN | PPL Wiki2 | PPL C4 | PPL PTB | boolq | piqa | hellaswag | winogrande | arc_easy | arc_challenge | openbookqa | media ZS | MMLU | mem. pico GB | prefill ms | decode ms/tok | compresión h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | 0 | 0.0 | 0.0 | 0.0 | 5.47 | 7.27 | 32.92 | 77.8 | 78.8 | 76.0 | 69.2 | 76.3 | 46.2 | 44.0 | 66.9 | 45.7 | 13.7 | 19.8 | 10.37 | 0.00 |
| amp | 20 % | 20.3 | 21.2 | 20.8 | 10.64 | 10.59 | 54.17 | 71.0 | 74.1 | 69.5 | 64.2 | 69.8 | 41.6 | 40.2 | 61.5 | 28.9 | 10.9 | 31.7 | 10.31 | 0.01 |
| amp | 30 % | 30.0 | 31.2 | 31.2 | 20.15 | 15.30 | 121.09 | 60.2 | 70.9 | 61.5 | 55.6 | 62.5 | 36.5 | 34.4 | 54.5 | 24.8 | 9.6 | 26.6 | 11.92 | 0.01 |
| amp | 40 % | 39.7 | 41.3 | 41.6 | 43.81 | 28.06 | 425.90 | 59.1 | 64.3 | 46.8 | 51.5 | 49.1 | 30.4 | 31.8 | 47.6 | 23.6 | 8.3 | 25.2 | 10.99 | 0.01 |
| amp | 50 % | 50.4 | 52.4 | 52.0 | 361.30 | 137.17 | 778.18 | 41.6 | 53.8 | 29.4 | 49.2 | 30.6 | 25.9 | 27.4 | 36.8 | 23.9 | 6.9 | 35.4 | 10.32 | 0.01 |
| asvd | 20 % | 20.0 | 20.8 | 8.3 | 25.98 | 27.34 | 398.65 | 57.6 | 66.5 | 48.1 | 57.9 | 50.5 | 27.3 | 33.2 | 48.7 | 26.8 | 11.0 | 36.6 | 11.68 | 1.00 |
| asvd | 30 % | 30.0 | 31.2 | 19.5 | 704.81 | 520.23 | 2594.07 | 42.1 | 51.1 | 28.6 | 49.0 | 28.5 | 24.2 | 25.2 | 35.5 | 24.1 | 9.7 | 43.2 | 12.59 | 0.02 |
| asvd | 40 % | 40.0 | 41.6 | 32.9 | 3.65e+04 | 5.5e+04 | 4.56e+04 | 45.3 | 50.6 | 26.4 | 50.0 | 25.3 | 27.4 | 22.8 | 35.4 | 23.5 | 8.3 | 51.6 | 12.19 | 0.02 |
| asvd | 50 % | 50.0 | 52.1 | 48.1 | 3.32e+04 | 3.19e+04 | 2.77e+04 | 42.8 | 50.2 | 26.4 | 51.1 | 25.3 | 28.5 | 24.6 | 35.5 | 25.5 | 7.0 | 43.5 | 11.98 | 0.02 |
| basis_sharing | 20 % | 19.2 | 20.0 | 11.7 | 13.27 | 13.01 | 126.08 | 65.5 | 72.7 | 59.6 | 65.7 | 60.9 | 32.6 | 36.8 | 56.3 | 28.9 | 11.3 | 38.8 | 14.06 | 0.32 |
| basis_sharing | 30 % | 28.8 | 30.0 | 22.7 | 24.35 | 18.10 | 262.14 | 66.4 | 68.7 | 51.9 | 62.3 | 54.4 | 28.2 | 35.0 | 52.4 | 27.2 | 10.0 | 74.4 | 12.98 | 0.32 |
| basis_sharing | 40 % | 38.5 | 40.0 | 33.7 | 51.45 | 30.41 | 477.90 | 63.0 | 63.1 | 42.4 | 58.6 | 44.7 | 23.2 | 32.0 | 46.7 | 26.4 | 8.8 | 35.8 | 14.57 | 0.32 |
| basis_sharing | 50 % | 48.1 | 50.0 | 44.8 | 140.20 | 62.44 | 1070.07 | 61.8 | 58.0 | 34.1 | 54.2 | 36.2 | 22.7 | 29.4 | 42.3 | 24.3 | 7.5 | 40.5 | 14.52 | 0.32 |
| blockpruner | 20 % | 21.0 | 21.8 | 12.5 | 12.30 | 11.62 | 69.70 | 55.8 | 75.0 | 64.7 | 59.9 | 65.4 | 36.2 | 37.6 | 56.4 | 25.9 | 10.9 | 14.4 | 7.17 | 0.00 |
| blockpruner | 30 % | 30.0 | 31.2 | 25.0 | 17.70 | 16.18 | 97.11 | 48.0 | 71.5 | 56.1 | 55.9 | 56.7 | 31.0 | 32.2 | 50.2 | 24.9 | 9.7 | 13.2 | 6.61 | 0.00 |
| blockpruner | 40 % | 41.0 | 42.7 | 37.5 | 42.15 | 33.13 | 224.01 | 50.5 | 62.8 | 45.5 | 55.3 | 44.7 | 28.8 | 31.0 | 45.5 | 24.9 | 8.2 | 10.9 | 5.56 | 0.00 |
| blockpruner | 50 % | 50.0 | 52.1 | 50.0 | 93.79 | 69.40 | 376.97 | 41.7 | 56.4 | 37.1 | 51.3 | 36.4 | 25.5 | 28.0 | 39.5 | 26.3 | 7.0 | 9.6 | 4.97 | 3.26 |
| bonsai | 20 % | 19.2 | 20.0 | 24.6 | 8.69 | 9.91 | 41.45 | 68.1 | 76.3 | 70.4 | 65.9 | 70.8 | 41.9 | 38.2 | 61.7 | 34.2 | 12.4 | 60.3 | 36.76 | 1.62 |
| bonsai | 30 % | 28.8 | 30.0 | 35.2 | 13.65 | 12.81 | 58.59 | 66.2 | 73.4 | 65.8 | 63.0 | 64.3 | 38.2 | 38.2 | 58.5 | 28.4 | 11.0 | 55.4 | 36.64 | 2.38 |
| bonsai | 40 % | 38.4 | 40.0 | 45.5 | 23.50 | 19.26 | 325.56 | 61.1 | 64.1 | 53.6 | 52.2 | 50.3 | 29.4 | 30.0 | 48.7 | 24.2 | 9.7 | 52.7 | 33.72 | 3.05 |
| bonsai | 50 % | 50.0 | 52.0 | 57.6 | 54.00 | 42.68 | 712.99 | 59.8 | 59.8 | 39.0 | 51.3 | 37.5 | 26.5 | 27.4 | 43.0 | 24.1 | 8.0 | 44.1 | 30.61 | 3.92 |
| cfsp | 20 % | 20.0 | 20.8 | 31.1 | 7.72 | 10.17 | 45.89 | 72.1 | 74.5 | 70.2 | 67.2 | 69.9 | 41.2 | 40.8 | 62.3 | 42.2 | 11.0 | 17.9 | 10.69 | 0.01 |
| cfsp | 30 % | 29.9 | 31.2 | 46.6 | 10.53 | 13.65 | 63.93 | 67.2 | 69.8 | 61.9 | 63.6 | 57.9 | 36.3 | 37.6 | 56.3 | 36.5 | 9.7 | 16.7 | 10.65 | 0.01 |
| cfsp | 40 % | 40.0 | 41.7 | 62.3 | 18.72 | 22.90 | 128.92 | 62.3 | 63.7 | 48.4 | 60.1 | 44.4 | 29.9 | 34.2 | 49.0 | 26.6 | 8.3 | 15.7 | 10.39 | 0.01 |
| cfsp | 50 % | 50.0 | 52.0 | 77.8 | 55.21 | 61.29 | 564.96 | 60.5 | 56.6 | 33.6 | 52.3 | 31.4 | 24.8 | 28.0 | 41.0 | 22.9 | 7.0 | 15.0 | 10.35 | 0.01 |
| depgraph | 20 % | 20.9 | 21.3 | 20.8 | 5865.82 | 8232.24 | 1.89e+04 | 58.0 | 50.3 | 26.6 | 47.9 | 27.4 | 25.3 | 24.0 | 37.1 | 25.3 | 10.9 | 43.5 | 10.90 | 0.00 |
| depgraph | 30 % | 30.8 | 31.3 | 30.8 | 1.16e+04 | 1.35e+04 | 2.01e+04 | 44.6 | 50.5 | 26.7 | 47.9 | 25.9 | 25.9 | 25.4 | 35.3 | 23.9 | 9.5 | 32.1 | 10.08 | 0.00 |
| depgraph | 40 % | 40.7 | 41.4 | 40.9 | 1.46e+04 | 1.17e+04 | 2.2e+04 | 52.2 | 48.7 | 25.6 | 51.0 | 25.5 | 28.8 | 27.6 | 37.0 | 25.5 | 8.2 | 37.5 | 9.58 | 0.00 |
| depgraph | 50 % | 50.7 | 51.6 | 51.3 | 9864.86 | 1.37e+04 | 1.15e+04 | 42.4 | 50.0 | 26.3 | 50.4 | 25.8 | 27.7 | 25.4 | 35.4 | 25.1 | 6.8 | 23.3 | 10.37 | 0.00 |
| dobi_svd | 20 % | 18.0 | 18.8 | 19.3 | 19.63 | 16.86 | 964.40 | 60.7 | 67.4 | 52.8 | 61.7 | 54.8 | 28.8 | 35.0 | 51.6 | 26.5 | 11.6 | 36.8 | 16.21 | 14.63 |
| dobi_svd | 30 % | 29.0 | 30.2 | 30.3 | 33.85 | 25.61 | 311.45 | 62.3 | 62.4 | 41.4 | 57.2 | 44.0 | 25.0 | 30.8 | 46.2 | 25.2 | 10.1 | 33.4 | 14.18 | 10.20 |
| dobi_svd | 40 % | 39.4 | 41.0 | 41.1 | 54.28 | 34.61 | 870.49 | 59.2 | 57.2 | 37.3 | 54.1 | 38.8 | 25.9 | 30.0 | 43.2 | 24.3 | 8.7 | 30.5 | 13.16 | 7.06 |
| dobi_svd | 50 % | 49.8 | 51.8 | 49.3 | 100.96 | 51.60 | 2207.53 | 54.7 | 55.1 | 32.3 | 53.6 | 32.8 | 23.0 | 28.2 | 40.0 | 25.4 | 7.3 | 28.0 | 13.99 | 5.06 |
| flap | 20 % | 20.0 | 20.8 | 30.6 | 7.98 | 10.49 | 46.65 | 70.6 | 74.7 | 68.2 | 66.7 | 67.3 | 37.3 | 39.8 | 60.6 | 37.4 | 11.1 | 32.0 | 10.65 | 0.00 |
| flap | 30 % | 30.0 | 31.2 | 44.4 | 10.81 | 13.36 | 61.65 | 67.6 | 71.4 | 61.3 | 64.2 | 58.6 | 33.9 | 35.4 | 56.1 | 31.8 | 9.7 | 27.8 | 10.67 | 0.00 |
| flap | 40 % | 40.0 | 41.6 | 54.9 | 19.79 | 18.08 | 109.73 | 66.4 | 67.6 | 53.7 | 62.1 | 49.3 | 29.6 | 34.0 | 51.8 | 25.9 | 8.4 | 27.4 | 10.69 | 0.00 |
| flap | 50 % | 50.0 | 52.0 | 61.4 | 50.55 | 26.71 | 352.07 | 56.8 | 64.1 | 45.8 | 55.8 | 44.9 | 26.9 | 32.4 | 46.7 | 23.0 | 7.0 | 22.2 | 10.80 | 0.00 |
| functional_networks | 20 % | 20.0 | 20.8 | 31.1 | 9.09 | 12.53 | 64.18 | 65.0 | 73.2 | 63.0 | 64.6 | 63.2 | 35.5 | 35.6 | 57.2 | 31.3 | 11.1 | 31.0 | 10.54 | 1.19 |
| functional_networks | 30 % | 30.0 | 31.2 | 46.7 | 16.20 | 21.93 | 123.05 | 62.2 | 66.1 | 49.5 | 60.2 | 48.5 | 27.5 | 32.0 | 49.4 | 28.4 | 9.7 | 30.6 | 10.78 | 1.21 |
| functional_networks | 40 % | 40.0 | 41.6 | 62.3 | 174.32 | 111.88 | 431.01 | 59.3 | 57.1 | 34.3 | 54.2 | 32.9 | 25.1 | 25.6 | 41.2 | 25.6 | 8.4 | 23.0 | 10.35 | 1.18 |
| functional_networks | 50 % | 50.0 | 52.0 | 77.8 | 7106.65 | 5254.35 | 1.01e+04 | 43.1 | 50.2 | 26.7 | 50.0 | 26.9 | 26.6 | 25.8 | 35.6 | 26.7 | 7.0 | 17.6 | 10.35 | 1.17 |
| grasprune | 20 % | 20.0 | 20.8 | 21.7 | 9.58 | 10.63 | 53.06 | 67.6 | 74.4 | 65.7 | 63.4 | 68.0 | 33.8 | 41.6 | 59.2 | 27.8 | 11.0 | 39.0 | 10.07 | 0.06 |
| grasprune | 30 % | 30.0 | 31.2 | 32.9 | 10.56 | 12.86 | 44.79 | 62.3 | 71.1 | 58.9 | 59.9 | 63.1 | 33.8 | 34.6 | 54.8 | 25.4 | 9.7 | 34.6 | 11.03 | 0.06 |
| grasprune | 40 % | 40.0 | 41.6 | 43.1 | 17.04 | 16.35 | 96.18 | 40.9 | 66.9 | 49.2 | 55.2 | 52.4 | 26.9 | 33.2 | 46.4 | 25.6 | 8.3 | 31.6 | 10.41 | 0.05 |
| grasprune | 50 % | 50.0 | 52.0 | 52.7 | 24.76 | 21.61 | 103.00 | 62.0 | 61.9 | 41.8 | 50.2 | 45.3 | 24.9 | 28.6 | 45.0 | 24.8 | 7.0 | 27.7 | 10.48 | 0.05 |
| llm_pruner | 20 % | 19.8 | 20.6 | 20.8 | 16.14 | 12.17 | 79.91 | 66.7 | 74.7 | 68.2 | 61.9 | 69.5 | 41.2 | 39.8 | 60.3 | 27.2 | 11.1 | 25.1 | 10.46 | 0.00 |
| llm_pruner | 30 % | 29.8 | 31.0 | 31.2 | 31.37 | 17.21 | 121.68 | 65.0 | 72.6 | 59.0 | 55.9 | 64.2 | 35.2 | 37.0 | 55.6 | 23.0 | 9.7 | 24.0 | 10.25 | 0.00 |
| llm_pruner | 40 % | 39.7 | 41.3 | 41.6 | 66.52 | 27.95 | 211.39 | 62.9 | 68.0 | 47.3 | 52.2 | 52.8 | 29.9 | 34.6 | 49.7 | 23.0 | 8.4 | 34.0 | 10.45 | 0.00 |
| llm_pruner | 50 % | 49.6 | 51.6 | 52.0 | 169.96 | 84.75 | 622.08 | 55.6 | 60.9 | 35.1 | 51.6 | 38.5 | 26.1 | 26.8 | 42.1 | 22.9 | 7.1 | 27.1 | 10.04 | 0.00 |
| llm_surgeon | 20 % | 0.0 | 0.0 | 0.0 | 9.55 | 9.55 | 64.93 | 76.9 | 77.1 | 70.9 | 65.3 | 72.2 | 41.6 | 41.6 | 63.6 | 38.6 | 26.7 | 19.7 | 11.35 | 9.41 |
| llm_surgeon | 30 % | 0.0 | 0.0 | 0.0 | 20.54 | 13.21 | 168.72 | 67.0 | 72.9 | 59.4 | 56.8 | 64.0 | 34.5 | 39.0 | 56.2 | 26.0 | 26.7 | 19.7 | 11.35 | 9.37 |
| llm_surgeon | 40 % | 0.0 | 0.0 | 0.0 | 29.24 | 18.36 | 264.65 | 62.9 | 68.9 | 50.6 | 53.7 | 54.9 | 29.3 | 36.0 | 50.9 | 23.7 | 26.7 | 19.7 | 11.35 | 9.35 |
| llm_surgeon | 50 % | 0.0 | 0.0 | 0.0 | 43.83 | 26.59 | 308.08 | 62.0 | 64.4 | 41.7 | 53.3 | 46.1 | 26.1 | 31.2 | 46.4 | 24.3 | 26.7 | 19.7 | 11.35 | 9.40 |
| loraprune | 20 % | NO VÁLIDO (diverged) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| loraprune | 30 % | NO VÁLIDO (diverged) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| loraprune | 40 % | NO VÁLIDO (diverged) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| loraprune | 50 % | NO VÁLIDO (diverged) |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| mag_sp | 20 % | 17.5 | 18.2 | 18.2 | 2.7e+04 | 1.78e+04 | 2.8e+04 | 42.9 | 49.9 | 26.1 | 50.8 | 26.5 | 28.0 | 27.6 | 36.0 | 25.0 | 11.4 | 42.8 | 10.46 | 0.00 |
| mag_sp | 30 % | 25.5 | 26.6 | 26.5 | 5.5e+04 | 4.95e+04 | 4.49e+04 | 49.6 | 50.5 | 26.3 | 49.7 | 25.3 | 27.6 | 24.2 | 36.2 | 25.0 | 10.4 | 35.8 | 10.37 | 0.00 |
| mag_sp | 40 % | 34.9 | 36.3 | 34.9 | 5.55e+04 | 4.39e+04 | 2.55e+04 | 44.6 | 51.4 | 26.0 | 51.0 | 24.7 | 26.4 | 27.6 | 35.9 | 26.4 | 9.1 | 36.7 | 10.36 | 0.00 |
| mag_sp | 50 % | 44.4 | 46.2 | 45.1 | 4.05e+04 | 4.06e+04 | 5.03e+04 | 49.2 | 50.0 | 26.1 | 50.4 | 25.9 | 28.5 | 26.4 | 36.6 | 24.7 | 7.8 | 33.0 | 10.32 | 0.00 |
| mka | 20 % | 21.0 | 21.9 | 21.9 | 280.10 | 483.56 | 1332.92 | 69.1 | 66.8 | 52.1 | 59.2 | 54.9 | 36.6 | 36.0 | 53.5 | 44.4 | 10.9 | 15.9 | 9.89 | 0.01 |
| mka | 30 % | 30.0 | 31.2 | 31.2 | 544.44 | 919.37 | 1679.46 | 67.8 | 61.5 | 46.0 | 58.8 | 47.8 | 32.2 | 35.6 | 50.0 | 41.3 | 9.7 | 13.9 | 7.41 | 0.01 |
| mka | 40 % | 39.0 | 40.6 | 40.6 | 1080.49 | 1673.61 | 2661.55 | 62.2 | 58.6 | 42.2 | 58.7 | 40.4 | 31.7 | 34.2 | 46.9 | 38.5 | 8.5 | 11.9 | 6.10 | 0.01 |
| mka | 50 % | 51.1 | 53.1 | 53.1 | 6897.87 | 6434.79 | 1.41e+04 | 62.2 | 52.7 | 32.8 | 53.0 | 28.5 | 29.2 | 28.2 | 40.9 | 28.6 | 6.8 | 9.5 | 4.99 | 0.01 |
| nirvana | 20 % | 20.3 | 21.1 | 21.2 | 624.36 | 320.88 | 790.58 | 52.7 | 51.2 | 26.3 | 49.6 | 25.9 | 27.3 | 24.6 | 36.8 | 23.3 | 11.0 | 18.1 | 10.64 | 0.00 |
| nirvana | 30 % | 30.3 | 31.6 | 31.8 | 2433.86 | 876.20 | 2782.43 | 47.9 | 49.6 | 26.0 | 48.8 | 25.4 | 28.3 | 25.6 | 35.9 | 23.3 | 9.7 | 16.8 | 10.40 | 0.00 |
| nirvana | 40 % | 40.4 | 42.1 | 42.3 | 3007.47 | 602.47 | 2627.47 | 39.7 | 50.5 | 25.7 | 49.6 | 25.5 | 27.2 | 24.0 | 34.6 | 22.9 | 8.3 | 15.3 | 11.03 | 0.00 |
| nirvana | 50 % | 50.6 | 52.7 | 52.9 | 4254.24 | 686.55 | 2987.88 | 38.9 | 49.9 | 25.9 | 48.6 | 25.0 | 29.2 | 28.2 | 35.1 | 23.0 | 6.9 | 14.0 | 10.66 | 0.00 |
| osscar | 20 % | 20.3 | 21.2 | 20.8 | 8.14 | 9.77 | 42.31 | 73.8 | 76.6 | 71.1 | 68.2 | 72.6 | 42.3 | 42.6 | 63.9 | 35.8 | 11.1 | 57.9 | 10.33 | 0.05 |
| osscar | 30 % | 30.0 | 31.2 | 31.2 | 13.58 | 12.74 | 63.75 | 67.7 | 73.7 | 64.0 | 63.7 | 68.0 | 35.9 | 41.2 | 59.2 | 31.6 | 9.7 | 45.6 | 10.43 | 0.05 |
| osscar | 40 % | 40.7 | 42.3 | 41.6 | 22.47 | 17.42 | 116.97 | 63.0 | 66.8 | 52.1 | 58.1 | 57.1 | 30.5 | 34.4 | 51.7 | 28.2 | 8.2 | 24.9 | 10.40 | 0.04 |
| osscar | 50 % | 50.4 | 52.4 | 52.0 | 40.65 | 27.25 | 178.69 | 61.8 | 55.1 | 38.0 | 51.6 | 35.3 | 26.0 | 26.4 | 42.0 | 26.7 | 6.9 | 35.4 | 10.32 | 0.06 |
| ppm | 20 % | 20.2 | 21.0 | 31.4 | 10.30 | 14.92 | 280.75 | 63.0 | 71.6 | 62.6 | 60.2 | 60.4 | 33.9 | 35.0 | 55.3 | 31.1 | 11.0 | 18.1 | 10.58 | 0.00 |
| ppm | 30 % | 30.6 | 31.9 | 47.7 | 30.98 | 45.63 | 829.79 | 49.8 | 62.3 | 41.3 | 56.6 | 45.0 | 26.7 | 30.4 | 44.6 | 26.9 | 9.6 | 16.9 | 10.50 | 0.00 |
| ppm | 40 % | 40.3 | 42.0 | 62.8 | 114.01 | 184.15 | 1655.51 | 50.6 | 56.0 | 31.0 | 52.7 | 32.9 | 22.9 | 24.6 | 38.7 | 26.5 | 8.3 | 15.9 | 10.58 | 0.00 |
| ppm | 50 % | 50.0 | 52.1 | 77.9 | 926.05 | 868.73 | 4032.20 | 38.3 | 51.5 | 27.4 | 49.1 | 26.8 | 27.0 | 23.0 | 34.7 | 24.2 | 7.0 | 14.8 | 10.58 | 0.00 |
| prunenet | 20 % | 20.0 | 20.8 | 31.1 | 59.16 | 51.59 | 1097.41 | 46.1 | 69.1 | 52.3 | 56.6 | 51.7 | 32.3 | 30.4 | 48.4 | 27.1 | 11.0 | 27.4 | 10.22 | 1.31 |
| prunenet | 30 % | 30.0 | 31.2 | 46.7 | 545.01 | 543.92 | 4049.98 | 55.3 | 54.9 | 34.4 | 51.9 | 31.8 | 25.6 | 22.0 | 39.4 | 25.6 | 9.7 | 25.8 | 10.78 | 1.81 |
| prunenet | 40 % | 40.0 | 41.6 | 62.3 | 9225.22 | 1.01e+04 | 1.06e+04 | 41.9 | 49.9 | 26.3 | 49.6 | 25.5 | 28.1 | 24.2 | 35.1 | 25.4 | 8.3 | 32.8 | 10.60 | 2.31 |
| prunenet | 50 % | 50.0 | 52.0 | 77.8 | 1.38e+04 | 1.09e+04 | 8625.67 | 38.4 | 51.0 | 26.2 | 46.5 | 27.0 | 27.6 | 26.2 | 34.7 | 25.5 | 7.0 | 25.6 | 10.01 | 0.83 |
| putri | 20 % | 20.0 | 20.8 | 24.9 | 30.83 | 17.92 | 178.09 | 64.2 | 68.0 | 62.0 | 52.7 | 56.8 | 30.9 | 31.4 | 52.3 | 25.7 | 11.0 | 45.5 | 10.84 | 0.29 |
| putri | 30 % | 30.0 | 31.2 | 35.8 | 66.31 | 30.67 | 311.10 | 58.8 | 53.9 | 51.9 | 51.8 | 32.4 | 27.9 | 29.8 | 43.8 | 25.5 | 9.7 | 25.8 | 10.21 | 0.25 |
| putri | 40 % | 40.0 | 41.6 | 46.8 | 311.15 | 55.30 | 296.99 | 56.1 | 52.8 | 33.1 | 49.6 | 27.8 | 26.1 | 27.6 | 39.0 | 25.5 | 8.3 | 23.8 | 10.82 | 0.28 |
| putri | 50 % | 50.0 | 52.0 | 57.7 | 149.35 | 67.33 | 660.30 | 61.3 | 55.4 | 31.7 | 50.3 | 32.6 | 22.3 | 28.0 | 40.2 | 24.0 | 7.0 | 21.5 | 10.54 | 0.31 |
| shortened_llm | 20 % | 21.0 | 21.9 | 21.9 | 10.46 | 14.40 | 75.18 | 57.3 | 74.1 | 59.8 | 53.4 | 59.8 | 32.4 | 34.6 | 53.1 | 24.4 | 10.9 | 15.9 | 9.89 | 0.00 |
| shortened_llm | 30 % | 30.0 | 31.2 | 31.2 | 15.00 | 17.44 | 102.96 | 47.5 | 69.6 | 51.5 | 51.8 | 56.6 | 30.3 | 32.6 | 48.6 | 25.8 | 9.7 | 13.9 | 7.41 | 0.00 |
| shortened_llm | 40 % | 39.0 | 40.6 | 40.6 | 32.50 | 31.70 | 174.33 | 38.3 | 64.0 | 44.6 | 52.8 | 44.9 | 27.9 | 33.0 | 43.6 | 24.9 | 8.5 | 11.9 | 6.10 | 0.00 |
| shortened_llm | 50 % | 51.1 | 53.1 | 53.1 | 136.52 | 179.15 | 1014.53 | 37.9 | 58.8 | 32.5 | 52.2 | 32.6 | 24.7 | 29.6 | 38.3 | 23.5 | 6.8 | 9.5 | 4.99 | 0.00 |
| sleb | 20 % | 21.0 | 21.9 | 21.9 | 8.97 | 11.27 | 59.82 | 59.6 | 74.1 | 62.5 | 58.6 | 65.2 | 34.9 | 36.4 | 55.9 | 26.5 | 10.9 | 15.9 | 9.89 | 0.00 |
| sleb | 30 % | 30.0 | 31.2 | 31.2 | 13.07 | 15.68 | 83.02 | 51.9 | 70.0 | 53.8 | 53.7 | 58.7 | 29.9 | 34.8 | 50.4 | 25.0 | 9.7 | 13.9 | 7.41 | 0.00 |
| sleb | 40 % | 39.0 | 40.6 | 40.6 | 26.42 | 25.51 | 157.63 | 38.8 | 65.4 | 43.6 | 51.2 | 47.2 | 28.1 | 30.0 | 43.5 | 25.9 | 8.5 | 11.9 | 6.10 | 0.00 |
| sleb | 50 % | 51.1 | 53.1 | 53.1 | 170.32 | 93.36 | 685.09 | 50.8 | 55.6 | 33.3 | 50.3 | 33.5 | 25.7 | 26.4 | 39.4 | 25.9 | 6.8 | 9.5 | 4.99 | 0.73 |
| slicegpt | 20 % | 19.8 | 20.0 | 28.4 | 24.04 | 15.11 | 81.07 | 70.9 | 69.6 | 58.7 | 65.3 | 59.0 | 32.8 | 35.8 | 56.0 | 30.5 | 11.0 | 18.9 | 12.07 | 0.12 |
| slicegpt | 30 % | 29.8 | 30.2 | 36.7 | 39.61 | 22.53 | 105.19 | 67.1 | 64.5 | 49.7 | 64.9 | 47.6 | 28.8 | 32.2 | 50.7 | 27.6 | 9.7 | 16.3 | 10.45 | 0.12 |
| slicegpt | 40 % | 39.5 | 40.2 | 45.0 | 59.62 | 35.00 | 194.52 | 64.5 | 58.2 | 40.5 | 59.9 | 39.0 | 25.8 | 28.4 | 45.2 | 25.9 | 8.4 | 16.1 | 11.15 | 0.12 |
| slicegpt | 50 % | 49.5 | 50.4 | 53.7 | 98.71 | 55.21 | 330.39 | 62.2 | 53.8 | 33.4 | 55.0 | 31.8 | 23.5 | 24.8 | 40.6 | 25.2 | 7.0 | 14.1 | 10.14 | 0.11 |
| sparsegpt | 20 % | 0.0 | 0.0 | 0.0 | 5.61 | 7.43 | 34.27 | 77.9 | 78.7 | 76.4 | 69.8 | 76.2 | 46.2 | 45.0 | 67.2 | 44.2 | 13.7 | 19.8 | 10.37 | 0.06 |
| sparsegpt | 30 % | 0.0 | 0.0 | 0.0 | 5.78 | 7.67 | 36.82 | 77.0 | 78.5 | 76.0 | 69.7 | 75.3 | 46.4 | 44.6 | 66.8 | 44.8 | 13.7 | 19.8 | 10.37 | 0.06 |
| sparsegpt | 40 % | 0.0 | 0.0 | 0.0 | 6.11 | 8.14 | 47.73 | 77.4 | 78.2 | 74.4 | 70.0 | 73.9 | 44.9 | 44.0 | 66.1 | 42.5 | 13.7 | 19.8 | 10.37 | 0.06 |
| sparsegpt | 50 % | 0.0 | 0.0 | 0.0 | 6.99 | 9.23 | 95.84 | 74.9 | 76.7 | 70.9 | 68.8 | 71.3 | 42.4 | 41.2 | 63.7 | 36.8 | 13.7 | 19.8 | 10.37 | 0.06 |
| svd_llm | 20 % | 20.0 | 20.8 | 20.8 | 14.81 | 14.38 | 199.84 | 64.3 | 70.9 | 57.7 | 62.5 | 58.5 | 32.3 | 38.2 | 54.9 | 28.8 | 11.0 | 74.3 | 12.16 | 0.10 |
| svd_llm | 30 % | 30.0 | 31.2 | 31.2 | 28.91 | 21.35 | 386.92 | 65.3 | 66.0 | 48.4 | 59.5 | 51.1 | 27.0 | 34.6 | 50.3 | 27.5 | 9.7 | 51.0 | 12.87 | 0.10 |
| svd_llm | 40 % | 40.0 | 41.6 | 41.6 | 67.42 | 40.44 | 980.71 | 62.0 | 59.9 | 38.7 | 57.1 | 41.5 | 23.6 | 31.8 | 44.9 | 25.1 | 8.3 | 45.3 | 11.68 | 0.10 |
| svd_llm | 50 % | 50.0 | 52.0 | 52.0 | 212.59 | 100.05 | 3787.55 | 47.6 | 55.6 | 30.7 | 51.6 | 31.2 | 22.5 | 27.8 | 38.2 | 25.3 | 7.0 | 22.7 | 12.80 | 0.10 |
| wanda | 20 % | 0.0 | 0.0 | 0.0 | 5.59 | 7.41 | 33.72 | 77.6 | 79.1 | 76.5 | 70.6 | 76.2 | 46.8 | 44.8 | 67.4 | 44.1 | 13.7 | 19.8 | 10.37 | 0.01 |
| wanda | 30 % | 0.0 | 0.0 | 0.0 | 5.74 | 7.63 | 34.64 | 77.2 | 78.2 | 76.0 | 70.2 | 76.5 | 46.8 | 43.4 | 66.9 | 43.4 | 13.7 | 19.8 | 10.37 | 0.01 |
| wanda | 40 % | 0.0 | 0.0 | 0.0 | 6.08 | 8.11 | 38.10 | 76.3 | 79.2 | 74.5 | 69.2 | 75.1 | 45.5 | 44.8 | 66.4 | 38.3 | 13.7 | 19.8 | 10.37 | 0.01 |
| wanda | 50 % | 0.0 | 0.0 | 0.0 | 6.93 | 9.25 | 48.11 | 76.1 | 76.9 | 70.8 | 68.8 | 72.3 | 42.5 | 43.4 | 64.4 | 33.1 | 13.7 | 19.8 | 10.37 | 0.01 |
| wanda_sp | 20 % | 19.3 | 20.1 | 20.8 | 9.84 | 10.01 | 41.35 | 70.2 | 76.6 | 71.9 | 64.6 | 69.8 | 41.7 | 40.2 | 62.1 | 32.2 | 11.1 | 31.7 | 10.31 | 0.01 |
| wanda_sp | 30 % | 29.0 | 30.2 | 31.2 | 13.90 | 12.97 | 103.97 | 64.6 | 72.5 | 63.4 | 58.3 | 62.9 | 37.8 | 34.2 | 56.2 | 27.3 | 10.0 | 26.6 | 10.84 | 0.01 |
| wanda_sp | 40 % | 39.7 | 41.3 | 41.6 | 23.74 | 24.48 | 479.50 | 61.3 | 62.4 | 38.4 | 50.1 | 46.5 | 27.0 | 27.0 | 44.7 | 26.0 | 8.4 | 43.5 | 10.51 | 0.01 |
| wanda_sp | 50 % | 49.3 | 51.3 | 52.0 | 62.12 | 58.48 | 328.98 | 55.6 | 53.9 | 28.6 | 51.5 | 28.9 | 22.6 | 26.4 | 38.2 | 24.7 | 7.1 | 22.0 | 10.36 | 0.01 |

#### Tabla 1 — configuración nativa — qwen2.5-7b

| método | ratio | % elim. total | % elim. sin emb. | % elim. FFN | PPL Wiki2 | PPL C4 | PPL PTB | boolq | piqa | hellaswag | winogrande | arc_easy | arc_challenge | openbookqa | media ZS | MMLU | mem. pico GB | prefill ms | decode ms/tok | compresión h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | 0 | 0.0 | 0.0 | 0.0 | 6.85 | 11.89 | 12.79 | 84.6 | 79.7 | 79.0 | 72.8 | 80.4 | 51.3 | 47.2 | 70.7 | 74.2 | 15.9 | 19.2 | 10.73 | 0.00 |
| asvd | 20 % | 19.9 | 23.2 | 18.9 | 38.21 | 48.16 | 61.85 | 65.7 | 72.4 | 57.7 | 59.7 | 68.6 | 38.9 | 40.8 | 57.7 | 32.9 | 12.9 | 42.0 | 14.31 | 0.84 |
| asvd | 30 % | 30.0 | 35.0 | 31.8 | 261.43 | 298.65 | 288.99 | 58.3 | 55.7 | 30.3 | 49.8 | 34.2 | 21.6 | 24.0 | 39.1 | 27.6 | 11.4 | 37.4 | 12.49 | 0.02 |
| asvd | 40 % | 40.1 | 46.8 | 45.0 | 1172.13 | 1016.54 | 1749.68 | 38.2 | 53.0 | 28.1 | 51.6 | 28.2 | 22.4 | 25.6 | 35.3 | 23.9 | 9.8 | 40.0 | 11.91 | 0.01 |
| asvd | 50 % | 50.0 | 58.3 | 58.1 | 5542.01 | 4021.80 | 6672.19 | 37.8 | 50.7 | 26.3 | 50.7 | 26.3 | 25.3 | 28.6 | 35.1 | 23.3 | 8.3 | 43.2 | 11.84 | 0.01 |
| blockpruner | 20 % | 20.3 | 23.7 | 21.4 | 15.33 | 21.56 | 30.53 | 52.7 | 71.4 | 59.3 | 55.3 | 66.1 | 38.0 | 38.8 | 54.5 | 31.9 | 12.8 | 13.9 | 7.10 | 0.00 |
| blockpruner | 30 % | 32.5 | 38.0 | 35.7 | 34.52 | 40.57 | 60.24 | 58.0 | 64.0 | 44.9 | 52.1 | 52.5 | 26.9 | 32.8 | 47.3 | 25.8 | 10.9 | 11.6 | 5.56 | 0.00 |
| blockpruner | 40 % | 40.6 | 47.3 | 46.4 | 66.66 | 65.69 | 108.34 | 53.0 | 57.9 | 36.7 | 50.3 | 44.9 | 24.1 | 26.8 | 42.0 | 25.8 | 9.7 | 10.4 | 5.29 | 0.00 |
| blockpruner | 50 % | 52.4 | 61.2 | 60.7 | 368.13 | 316.65 | 489.67 | 50.8 | 55.4 | 30.2 | 49.5 | 32.7 | 23.3 | 23.8 | 38.0 | 25.0 | 7.9 | 8.1 | 4.15 | 3.67 |
| cfsp | 20 % | 20.0 | 23.3 | 26.7 | 10.02 | 15.43 | 15.90 | 77.9 | 74.7 | 68.0 | 67.9 | 69.1 | 39.2 | 39.2 | 62.3 | 58.7 | 12.9 | 16.7 | 10.72 | 0.01 |
| cfsp | 30 % | 30.0 | 35.0 | 40.1 | 13.12 | 19.36 | 19.63 | 67.6 | 69.7 | 57.2 | 62.3 | 60.6 | 32.4 | 36.0 | 55.1 | 41.8 | 11.3 | 15.3 | 10.58 | 0.01 |
| cfsp | 40 % | 40.0 | 46.7 | 53.4 | 18.70 | 26.51 | 27.06 | 62.5 | 63.8 | 46.3 | 56.9 | 50.0 | 27.3 | 28.4 | 47.9 | 27.6 | 9.8 | 14.5 | 10.64 | 0.01 |
| cfsp | 50 % | 50.0 | 58.3 | 66.7 | 31.34 | 40.41 | 42.10 | 62.5 | 60.7 | 39.0 | 53.3 | 43.1 | 23.5 | 28.4 | 44.4 | 25.5 | 8.3 | 13.0 | 10.64 | 0.01 |
| depgraph | 20 % | 21.2 | 22.7 | 22.7 | 1.98e+06 | 8.56e+05 | 1.88e+06 | 51.5 | 50.9 | 26.4 | 48.8 | 25.9 | 28.5 | 29.8 | 37.4 | 26.0 | 12.7 | 33.1 | 10.40 | 0.00 |
| depgraph | 30 % | 31.1 | 33.3 | 32.5 | 3.28e+05 | 4.63e+05 | 8.04e+05 | 46.9 | 50.2 | 25.9 | 48.5 | 25.5 | 25.5 | 27.4 | 35.7 | 25.9 | 11.2 | 16.2 | 10.48 | 0.00 |
| depgraph | 40 % | 41.0 | 43.7 | 43.7 | 3.61e+06 | 3.57e+06 | 4.71e+06 | 62.2 | 50.4 | 26.7 | 49.8 | 25.4 | 27.5 | 28.4 | 38.6 | 22.9 | 9.7 | 25.9 | 10.20 | 0.00 |
| depgraph | 50 % | 50.9 | 54.1 | 53.6 | 1.71e+05 | 1.83e+05 | 1.54e+05 | 38.4 | 50.8 | 26.1 | 49.9 | 26.5 | 27.2 | 30.8 | 35.7 | 25.1 | 8.1 | 13.8 | 10.35 | 0.00 |
| functional_networks | 20 % | 20.0 | 23.3 | 26.7 | 12.11 | 20.18 | 20.97 | 63.8 | 71.5 | 60.7 | 64.9 | 66.1 | 37.2 | 32.8 | 56.7 | 51.5 | 12.9 | 39.4 | 11.37 | 7.24 |
| functional_networks | 30 % | 30.0 | 35.0 | 40.1 | 21.04 | 34.92 | 35.26 | 62.7 | 65.9 | 47.8 | 59.9 | 54.5 | 30.1 | 29.6 | 50.1 | 35.9 | 11.4 | 28.2 | 11.86 | 7.22 |
| functional_networks | 40 % | 40.0 | 46.7 | 53.4 | 44.73 | 73.41 | 77.57 | 60.0 | 61.4 | 38.3 | 52.5 | 41.8 | 26.1 | 28.2 | 44.1 | 25.8 | 9.8 | 26.0 | 10.90 | 6.24 |
| functional_networks | 50 % | 50.0 | 58.4 | 66.8 | 133.77 | 176.96 | 302.24 | 49.6 | 57.1 | 31.0 | 52.6 | 32.1 | 23.3 | 25.8 | 38.8 | 24.4 | 8.3 | 20.2 | 11.16 | 10.61 |
| grasprune | 20 % | 20.0 | 23.3 | 23.4 | 11.62 | 17.88 | 21.60 | 64.2 | 74.6 | 63.8 | 64.2 | 71.0 | 42.3 | 38.6 | 59.8 | 53.1 | 12.9 | 49.7 | 10.37 | 0.06 |
| grasprune | 30 % | 30.0 | 35.0 | 35.9 | 18.58 | 25.63 | 34.90 | 61.0 | 68.7 | 53.8 | 60.1 | 61.7 | 32.8 | 33.6 | 53.1 | 26.5 | 11.4 | 40.3 | 10.86 | 0.06 |
| grasprune | 40 % | 40.0 | 46.7 | 48.1 | 21.96 | 28.99 | 38.05 | 62.3 | 65.8 | 47.4 | 55.7 | 55.7 | 28.6 | 31.0 | 49.5 | 28.4 | 9.9 | 38.9 | 10.61 | 0.06 |
| grasprune | 50 % | 50.0 | 58.3 | 60.8 | 30.97 | 39.37 | 66.31 | 57.5 | 60.2 | 39.3 | 53.9 | 47.1 | 24.5 | 29.0 | 44.5 | 24.8 | 8.3 | 30.1 | 10.61 | 0.05 |
| llm_pruner | 20 % | 19.6 | 22.9 | 23.3 | 13.67 | 20.44 | 23.54 | 64.1 | 72.4 | 58.9 | 55.6 | 68.0 | 36.4 | 36.0 | 55.9 | 39.2 | 13.0 | 28.5 | 10.14 | 0.00 |
| llm_pruner | 30 % | 28.3 | 33.1 | 35.0 | 20.94 | 29.61 | 33.99 | 63.7 | 68.0 | 48.4 | 51.5 | 57.2 | 28.6 | 30.4 | 49.7 | 28.6 | 11.6 | 25.3 | 10.25 | 0.00 |
| llm_pruner | 40 % | 39.2 | 45.8 | 46.7 | 69.74 | 84.49 | 136.35 | 61.7 | 63.3 | 37.5 | 50.3 | 45.3 | 26.3 | 26.0 | 44.3 | 25.8 | 10.0 | 14.1 | 10.64 | 0.00 |
| llm_pruner | 50 % | 47.9 | 56.0 | 58.4 | 135.99 | 157.33 | 283.61 | 61.3 | 57.3 | 32.3 | 50.8 | 39.0 | 23.9 | 27.4 | 41.7 | 25.6 | 8.7 | 18.1 | 10.25 | 0.00 |
| llm_surgeon | 20 % | 0.0 | 0.0 | 0.0 | 9.03 | 13.76 | 15.17 | 80.0 | 78.6 | 75.2 | 70.5 | 77.2 | 50.5 | 43.6 | 67.9 | 60.2 | 29.0 | 19.3 | 10.64 | 15.15 |
| llm_surgeon | 30 % | 0.0 | 0.0 | 0.0 | 12.98 | 16.38 | 24.31 | 77.2 | 74.5 | 68.5 | 68.7 | 68.8 | 40.5 | 40.0 | 62.6 | 32.5 | 29.0 | 19.3 | 10.64 | 14.71 |
| llm_surgeon | 40 % | 0.0 | 0.0 | 0.0 | 17.95 | 20.99 | 31.27 | 71.1 | 68.4 | 58.6 | 63.5 | 60.4 | 32.8 | 35.2 | 55.7 | 25.0 | 29.0 | 19.3 | 10.64 | 14.58 |
| llm_surgeon | 50 % | 0.0 | 0.0 | 0.0 | 24.61 | 26.63 | 42.50 | 53.9 | 65.7 | 48.5 | 54.4 | 51.8 | 29.4 | 32.4 | 48.0 | 25.7 | 29.0 | 19.3 | 10.64 | 14.28 |
| mka | 20 % | 21.4 | 25.0 | 25.0 | 1.46e+05 | 6.63e+04 | 1.88e+06 | 62.6 | 59.2 | 40.2 | 56.5 | 35.2 | 31.8 | 33.2 | 45.5 | 31.8 | 12.6 | 14.6 | 7.94 | 0.01 |
| mka | 30 % | 30.6 | 35.7 | 35.7 | 1.01e+06 | 3.85e+05 | 2.98e+06 | 61.3 | 54.1 | 32.2 | 51.6 | 29.7 | 27.1 | 30.8 | 41.0 | 23.0 | 11.2 | 12.7 | 6.85 | 0.01 |
| mka | 40 % | 39.8 | 46.4 | 46.4 | 1.04e+06 | 5.79e+05 | 2.73e+06 | 62.1 | 53.3 | 30.5 | 50.8 | 29.3 | 27.6 | 30.0 | 40.5 | 22.9 | 9.8 | 10.9 | 5.99 | 0.01 |
| mka | 50 % | 49.0 | 57.1 | 57.1 | 1.02e+06 | 6.1e+05 | 3.38e+06 | 57.2 | 53.4 | 28.7 | 49.5 | 27.7 | 27.1 | 28.8 | 38.9 | 22.9 | 8.4 | 8.9 | 4.70 | 0.01 |
| nirvana | 20 % | 20.1 | 23.5 | 23.5 | 56.38 | 105.19 | 96.92 | 46.9 | 64.0 | 48.5 | 52.6 | 58.3 | 37.7 | 31.4 | 48.5 | 27.3 | 12.9 | 16.8 | 10.84 | 0.00 |
| nirvana | 30 % | 30.0 | 35.0 | 35.1 | 217.23 | 386.96 | 459.59 | 46.1 | 54.0 | 29.3 | 53.0 | 39.1 | 25.9 | 28.0 | 39.4 | 23.2 | 11.4 | 15.7 | 10.78 | 0.00 |
| nirvana | 40 % | 40.4 | 47.2 | 47.3 | 644.71 | 694.27 | 821.26 | 40.7 | 51.6 | 26.2 | 49.6 | 29.5 | 23.6 | 27.2 | 35.5 | 22.9 | 9.8 | 14.5 | 10.92 | 0.00 |
| nirvana | 50 % | 49.7 | 58.0 | 58.4 | 2186.30 | 1312.54 | 1705.70 | 42.8 | 52.7 | 25.9 | 48.9 | 26.8 | 24.7 | 26.8 | 35.5 | 23.1 | 8.4 | 13.1 | 10.60 | 0.00 |
| ppm | 20 % | 20.2 | 23.6 | 27.0 | 18.71 | 27.10 | 37.13 | 75.2 | 72.6 | 60.1 | 61.7 | 68.2 | 39.7 | 37.8 | 59.3 | 57.0 | 12.8 | 16.8 | 10.29 | 0.00 |
| ppm | 30 % | 30.4 | 35.4 | 40.5 | 34.75 | 52.54 | 67.26 | 67.7 | 66.2 | 45.6 | 54.4 | 60.1 | 34.4 | 33.8 | 51.7 | 43.3 | 11.3 | 15.2 | 10.54 | 0.00 |
| ppm | 40 % | 40.5 | 47.2 | 54.1 | 83.15 | 124.34 | 131.95 | 60.1 | 59.6 | 34.1 | 48.3 | 43.2 | 24.3 | 29.4 | 42.7 | 30.7 | 9.7 | 14.4 | 10.22 | 0.00 |
| ppm | 50 % | 50.1 | 58.5 | 66.9 | 189.33 | 276.23 | 281.24 | 48.3 | 54.5 | 30.7 | 49.9 | 32.5 | 22.0 | 26.2 | 37.7 | 24.9 | 8.3 | 12.9 | 10.48 | 0.00 |
| prunenet | 20 % | 20.0 | 23.3 | 26.7 | 16.20 | 24.07 | 26.51 | 62.2 | 72.5 | 62.1 | 62.4 | 68.4 | 42.6 | 37.8 | 58.3 | 51.5 | 12.9 | 47.9 | 24.92 | 1.23 |
| prunenet | 30 % | 30.0 | 35.0 | 40.1 | 63.49 | 83.92 | 111.67 | 62.4 | 61.6 | 42.3 | 53.9 | 46.1 | 31.1 | 29.4 | 46.7 | 34.3 | 11.4 | 68.4 | 24.98 | 2.30 |
| prunenet | 40 % | 40.0 | 46.7 | 53.4 | 357.55 | 346.73 | 574.14 | 58.1 | 54.0 | 30.9 | 49.8 | 32.2 | 24.6 | 28.0 | 39.7 | 26.0 | 9.8 | 61.5 | 24.95 | 2.96 |
| prunenet | 50 % | 50.0 | 58.4 | 66.8 | 3847.31 | 3001.95 | 4433.18 | 42.0 | 51.7 | 27.5 | 50.1 | 27.1 | 24.7 | 27.6 | 35.8 | 24.7 | 8.3 | 50.9 | 23.42 | 1.60 |
| shortened_llm | 20 % | 21.4 | 25.0 | 25.0 | 11.69 | 18.35 | 22.47 | 45.0 | 73.7 | 58.9 | 51.8 | 68.2 | 34.7 | 37.2 | 52.8 | 29.1 | 12.6 | 14.6 | 7.94 | 0.00 |
| shortened_llm | 30 % | 30.6 | 35.7 | 35.7 | 21.55 | 30.19 | 46.24 | 56.0 | 67.8 | 47.7 | 52.6 | 61.3 | 29.2 | 33.4 | 49.7 | 25.4 | 11.2 | 12.7 | 6.85 | 0.00 |
| shortened_llm | 40 % | 39.8 | 46.4 | 46.4 | 66.15 | 72.37 | 100.84 | 60.0 | 61.6 | 35.9 | 52.1 | 47.3 | 24.7 | 27.6 | 44.2 | 25.2 | 9.8 | 10.9 | 5.99 | 0.00 |
| shortened_llm | 50 % | 49.0 | 57.1 | 57.1 | 273.92 | 237.44 | 374.79 | 40.0 | 56.3 | 29.5 | 48.9 | 34.5 | 22.8 | 26.8 | 37.0 | 23.1 | 8.4 | 8.9 | 4.70 | 0.00 |
| sleb | 20 % | 21.4 | 25.0 | 25.0 | 12.29 | 18.70 | 25.44 | 49.2 | 73.0 | 59.5 | 54.2 | 71.2 | 37.6 | 39.0 | 54.8 | 30.5 | 12.6 | 14.6 | 7.94 | 0.00 |
| sleb | 30 % | 30.6 | 35.7 | 35.7 | 17.82 | 25.29 | 33.73 | 50.4 | 69.2 | 49.7 | 51.7 | 62.9 | 28.8 | 34.0 | 49.5 | 25.8 | 11.2 | 12.7 | 6.85 | 0.00 |
| sleb | 40 % | 39.8 | 46.4 | 46.4 | 35.70 | 48.77 | 65.91 | 42.1 | 61.2 | 39.1 | 51.8 | 48.5 | 23.5 | 27.6 | 42.0 | 26.0 | 9.8 | 10.9 | 5.99 | 0.00 |
| sleb | 50 % | 49.0 | 57.1 | 57.1 | 269.80 | 192.68 | 295.01 | 47.6 | 53.7 | 30.4 | 50.0 | 32.8 | 21.7 | 26.6 | 37.5 | 26.5 | 8.4 | 8.9 | 4.70 | 0.57 |
| slicegpt | 20 % | 19.8 | 20.8 | 26.7 | 14.98 | 20.44 | 25.22 | 76.5 | 70.8 | 55.9 | 64.6 | 61.6 | 31.1 | 35.6 | 56.6 | 30.0 | 12.9 | 17.3 | 10.81 | 0.10 |
| slicegpt | 30 % | 29.6 | 31.5 | 36.0 | 23.66 | 29.34 | 44.13 | 65.6 | 63.5 | 42.0 | 58.6 | 48.6 | 26.0 | 30.0 | 47.8 | 25.9 | 11.4 | 16.2 | 10.51 | 0.10 |
| slicegpt | 40 % | 39.5 | 42.2 | 45.4 | 34.50 | 41.35 | 64.98 | 61.5 | 59.1 | 35.0 | 54.8 | 39.4 | 23.5 | 26.0 | 42.7 | 25.6 | 9.9 | 14.5 | 10.14 | 0.09 |
| slicegpt | 50 % | 49.4 | 53.0 | 55.1 | 53.16 | 58.65 | 99.83 | 60.8 | 56.3 | 31.1 | 51.6 | 32.4 | 21.2 | 25.4 | 39.8 | 25.0 | 8.4 | 13.5 | 11.36 | 0.10 |
| sparsegpt | 20 % | 0.0 | 0.0 | 0.0 | 6.92 | 11.96 | 12.87 | 84.4 | 79.9 | 78.8 | 72.9 | 80.2 | 49.9 | 46.2 | 70.3 | 73.9 | 15.9 | 19.2 | 10.73 | 0.07 |
| sparsegpt | 30 % | 0.0 | 0.0 | 0.0 | 7.09 | 12.14 | 13.09 | 84.7 | 79.4 | 77.8 | 72.7 | 79.7 | 50.0 | 45.4 | 69.9 | 73.3 | 15.9 | 19.2 | 10.73 | 0.07 |
| sparsegpt | 40 % | 0.0 | 0.0 | 0.0 | 7.51 | 12.59 | 13.75 | 84.4 | 79.2 | 76.3 | 73.0 | 78.2 | 49.1 | 43.8 | 69.2 | 71.5 | 15.9 | 19.2 | 10.73 | 0.07 |
| sparsegpt | 50 % | 0.0 | 0.0 | 0.0 | 8.46 | 13.62 | 15.51 | 82.7 | 78.0 | 73.2 | 70.7 | 76.9 | 48.4 | 43.4 | 67.6 | 67.6 | 15.9 | 19.2 | 10.73 | 0.07 |
| svd_llm | 20 % | 20.0 | 23.4 | 23.4 | 29.80 | 24.68 | 40.52 | 71.6 | 70.1 | 54.6 | 64.6 | 61.4 | 31.6 | 32.8 | 55.2 | 39.8 | 12.9 | 45.7 | 11.68 | 0.09 |
| svd_llm | 30 % | 30.0 | 35.0 | 35.0 | 73.28 | 48.10 | 98.08 | 65.4 | 61.4 | 40.5 | 58.4 | 44.5 | 24.9 | 26.2 | 45.9 | 27.8 | 11.4 | 38.4 | 11.82 | 0.09 |
| svd_llm | 40 % | 40.0 | 46.7 | 46.7 | 209.18 | 129.04 | 326.66 | 38.6 | 55.6 | 31.8 | 52.2 | 33.3 | 21.8 | 25.8 | 37.0 | 25.4 | 9.8 | 35.5 | 11.92 | 0.09 |
| svd_llm | 50 % | 50.0 | 58.4 | 58.4 | 637.31 | 317.54 | 1080.70 | 37.8 | 52.1 | 27.8 | 47.4 | 29.0 | 23.5 | 26.0 | 34.8 | 24.9 | 8.3 | 44.1 | 11.62 | 0.09 |
| wanda | 20 % | 0.0 | 0.0 | 0.0 | 6.92 | 11.96 | 12.88 | 84.7 | 80.0 | 78.6 | 72.9 | 79.9 | 49.2 | 46.0 | 70.2 | 73.7 | 15.9 | 19.2 | 10.73 | 0.01 |
| wanda | 30 % | 0.0 | 0.0 | 0.0 | 7.10 | 12.17 | 13.13 | 84.6 | 79.6 | 77.7 | 72.5 | 79.5 | 50.3 | 45.4 | 69.9 | 73.2 | 15.9 | 19.2 | 10.73 | 0.01 |
| wanda | 40 % | 0.0 | 0.0 | 0.0 | 7.53 | 12.72 | 13.87 | 84.3 | 78.8 | 75.8 | 71.7 | 76.7 | 48.5 | 44.8 | 68.7 | 71.4 | 15.9 | 19.2 | 10.73 | 0.01 |
| wanda | 50 % | 0.0 | 0.0 | 0.0 | 8.62 | 14.24 | 15.82 | 84.2 | 77.6 | 71.5 | 69.1 | 75.8 | 45.0 | 41.0 | 66.3 | 67.0 | 15.9 | 19.2 | 10.73 | 0.01 |

#### Tabla 1 — configuración nativa — qwen3-8b

| método | ratio | % elim. total | % elim. sin emb. | % elim. FFN | PPL Wiki2 | PPL C4 | PPL PTB | boolq | piqa | hellaswag | winogrande | arc_easy | arc_challenge | openbookqa | media ZS | MMLU | mem. pico GB | prefill ms | decode ms/tok | compresión h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | 0 | 0.0 | 0.0 | 0.0 | 9.73 | 15.43 | 17.17 | 86.6 | 77.7 | 74.9 | 68.0 | 83.4 | 56.6 | 41.8 | 69.9 | 74.9 | 17.1 | 24.8 | 16.60 | 0.00 |
| asvd | 20 % | 20.0 | 23.6 | 18.1 | 33.58 | 47.10 | 69.75 | 62.2 | 69.5 | 51.8 | 54.7 | 60.9 | 35.8 | 31.8 | 52.4 | 33.8 | 13.8 | 48.9 | 17.74 | 1.29 |
| asvd | 30 % | 30.0 | 35.4 | 30.6 | 251.88 | 261.63 | 753.13 | 46.6 | 58.5 | 31.8 | 49.6 | 35.1 | 24.5 | 28.8 | 39.3 | 25.0 | 12.2 | 49.6 | 18.38 | 0.02 |
| asvd | 40 % | 40.0 | 47.1 | 44.1 | 866.03 | 788.46 | 1797.10 | 51.9 | 51.7 | 27.5 | 49.6 | 28.1 | 22.4 | 26.8 | 36.9 | 25.4 | 10.6 | 44.5 | 21.14 | 0.02 |
| asvd | 50 % | 50.0 | 58.9 | 58.6 | 9e+04 | 7.95e+04 | 3.71e+05 | 43.0 | 51.7 | 27.1 | 51.1 | 26.2 | 25.7 | 26.6 | 35.9 | 24.1 | 8.9 | 40.6 | 19.04 | 0.01 |
| blockpruner | 20 % | 21.4 | 25.2 | 22.2 | 21.23 | 27.38 | 37.07 | 73.3 | 71.2 | 59.0 | 55.6 | 65.0 | 40.8 | 35.0 | 57.1 | 41.8 | 13.5 | 18.1 | 10.88 | 0.00 |
| blockpruner | 30 % | 30.3 | 35.7 | 33.3 | 41.21 | 46.17 | 62.91 | 56.4 | 66.9 | 48.3 | 51.6 | 57.3 | 33.4 | 33.0 | 49.6 | 28.3 | 12.1 | 15.5 | 9.38 | 0.00 |
| blockpruner | 40 % | 40.3 | 47.5 | 44.4 | 136.10 | 136.67 | 193.11 | 61.4 | 59.3 | 34.3 | 49.7 | 41.2 | 23.9 | 28.8 | 42.7 | 26.2 | 10.5 | 12.5 | 7.34 | 0.00 |
| blockpruner | 50 % | 50.2 | 59.2 | 55.6 | 990.04 | 675.00 | 776.33 | 58.6 | 54.3 | 27.8 | 52.3 | 36.4 | 24.4 | 29.2 | 40.4 | 23.5 | 8.8 | 9.7 | 5.36 | 6.92 |
| cfsp | 20 % | 20.0 | 23.6 | 30.1 | 13.48 | 19.92 | 20.65 | 67.3 | 71.2 | 64.7 | 65.4 | 65.1 | 35.8 | 36.2 | 58.0 | 61.7 | 13.8 | 22.3 | 16.32 | 0.01 |
| cfsp | 30 % | 30.0 | 35.4 | 45.2 | 17.87 | 25.66 | 27.10 | 62.2 | 66.4 | 53.4 | 61.6 | 52.9 | 28.2 | 31.8 | 50.9 | 50.4 | 12.1 | 21.1 | 16.28 | 0.01 |
| cfsp | 40 % | 40.0 | 47.2 | 60.3 | 32.18 | 39.19 | 39.76 | 62.0 | 62.3 | 42.5 | 57.4 | 43.9 | 23.6 | 28.2 | 45.7 | 34.4 | 10.5 | 19.9 | 16.06 | 0.01 |
| cfsp | 50 % | 50.0 | 59.0 | 75.4 | 299.41 | 205.48 | 385.44 | 48.8 | 56.2 | 31.5 | 49.4 | 33.4 | 21.9 | 26.0 | 38.2 | 24.1 | 8.9 | 18.6 | 16.38 | 0.01 |
| depgraph | 20 % | 23.1 | 25.0 | 23.6 | 1.81e+05 | 1.75e+05 | 2.35e+05 | 37.8 | 50.9 | 25.9 | 48.5 | 24.7 | 26.5 | 28.2 | 34.7 | 26.8 | 13.3 | 45.9 | 14.53 | 0.00 |
| depgraph | 30 % | 32.9 | 35.3 | 35.2 | 2.22e+05 | 2.01e+05 | 2.28e+05 | 37.8 | 51.5 | 26.6 | 49.4 | 26.2 | 27.0 | 29.2 | 35.4 | 26.7 | 11.7 | 20.9 | 15.69 | 0.00 |
| depgraph | 40 % | 40.2 | 42.9 | 43.8 | 2.04e+05 | 1.71e+05 | 1.81e+05 | 37.8 | 50.4 | 26.2 | 51.2 | 25.4 | 26.7 | 28.6 | 35.2 | 26.3 | 10.5 | 19.8 | 16.05 | 0.00 |
| depgraph | 50 % | 52.5 | 56.0 | 54.9 | 1.81e+05 | 2.07e+05 | 3.4e+05 | 37.8 | 50.9 | 26.8 | 48.3 | 25.6 | 25.2 | 29.0 | 34.8 | 25.3 | 8.5 | 31.2 | 14.83 | 0.01 |
| functional_networks | 20 % | 20.0 | 23.6 | 30.1 | 22.27 | 30.44 | 36.95 | 71.7 | 66.2 | 51.6 | 58.9 | 56.2 | 31.8 | 31.4 | 52.5 | 43.9 | 13.8 | 40.7 | 15.49 | 1.76 |
| functional_networks | 30 % | 30.0 | 35.4 | 45.2 | 57.52 | 66.03 | 87.29 | 62.4 | 60.2 | 38.5 | 53.7 | 42.1 | 24.9 | 28.8 | 44.4 | 27.3 | 12.2 | 31.9 | 16.69 | 1.90 |
| functional_networks | 40 % | 40.0 | 47.2 | 60.3 | 271.06 | 215.26 | 433.23 | 40.0 | 54.8 | 30.1 | 50.7 | 31.0 | 23.5 | 28.6 | 37.0 | 25.1 | 10.5 | 28.6 | 16.66 | 1.85 |
| functional_networks | 50 % | 50.0 | 59.0 | 75.3 | 6788.20 | 4204.74 | 5693.80 | 38.3 | 52.0 | 26.2 | 51.2 | 26.9 | 26.5 | 26.0 | 35.3 | 23.6 | 8.9 | 22.7 | 15.20 | 1.79 |
| grasprune | 20 % | 20.0 | 23.6 | 24.5 | 13.57 | 19.87 | 25.16 | 74.0 | 71.5 | 61.1 | 64.0 | 70.0 | 40.3 | 39.4 | 60.0 | 49.4 | 13.8 | 51.2 | 16.01 | 0.08 |
| grasprune | 30 % | 30.0 | 35.4 | 36.9 | 17.50 | 24.95 | 31.42 | 71.5 | 68.8 | 52.4 | 58.2 | 62.7 | 32.9 | 33.2 | 54.3 | 36.4 | 12.2 | 43.7 | 17.07 | 0.07 |
| grasprune | 40 % | 40.0 | 47.2 | 49.9 | 25.14 | 32.32 | 47.40 | 63.4 | 66.1 | 44.5 | 55.2 | 54.9 | 29.1 | 30.6 | 49.1 | 25.6 | 10.6 | 38.2 | 17.04 | 0.07 |
| grasprune | 50 % | 50.0 | 58.9 | 62.7 | 33.76 | 42.41 | 60.65 | 52.6 | 61.6 | 37.2 | 52.2 | 47.2 | 25.1 | 30.0 | 43.7 | 26.1 | 8.9 | 31.9 | 17.04 | 0.07 |
| llm_pruner | 20 % | 19.5 | 23.0 | 23.6 | 18.52 | 27.45 | 35.02 | 71.7 | 69.9 | 51.6 | 54.8 | 64.9 | 33.5 | 33.4 | 54.3 | 37.5 | 13.9 | 36.0 | 15.78 | 0.00 |
| llm_pruner | 30 % | 29.2 | 34.5 | 35.4 | 42.00 | 55.14 | 77.83 | 44.0 | 64.5 | 39.7 | 52.5 | 52.1 | 24.6 | 29.4 | 43.8 | 26.8 | 12.3 | 46.8 | 16.06 | 0.00 |
| llm_pruner | 40 % | 39.0 | 46.0 | 47.2 | 138.17 | 147.70 | 904.13 | 39.1 | 57.7 | 31.1 | 50.6 | 36.9 | 22.1 | 26.8 | 37.8 | 25.3 | 10.7 | 26.2 | 15.61 | 0.00 |
| llm_pruner | 50 % | 48.7 | 57.5 | 59.0 | 424.89 | 395.59 | 776.64 | 40.4 | 52.2 | 27.9 | 50.0 | 30.7 | 21.4 | 24.2 | 35.3 | 23.0 | 9.2 | 32.4 | 15.36 | 0.00 |
| llm_surgeon | 20 % | 0.0 | 0.0 | 0.0 | 18.37 | 19.15 | 30.95 | 84.9 | 76.8 | 70.5 | 66.6 | 77.9 | 52.7 | 40.8 | 67.2 | 70.3 | 31.0 | 24.9 | 16.98 | 11.44 |
| llm_surgeon | 30 % | 0.0 | 0.0 | 0.0 | 32.41 | 24.75 | 45.26 | 84.9 | 72.2 | 60.6 | 64.5 | 65.5 | 38.2 | 36.4 | 60.3 | 63.2 | 31.0 | 24.9 | 16.98 | 11.21 |
| llm_surgeon | 40 % | 0.0 | 0.0 | 0.0 | 51.52 | 35.39 | 77.19 | 64.5 | 65.6 | 46.6 | 58.3 | 48.3 | 27.6 | 29.8 | 48.7 | 41.5 | 31.0 | 24.9 | 16.98 | 11.09 |
| llm_surgeon | 50 % | 0.0 | 0.0 | 0.0 | 82.22 | 59.35 | 130.58 | 40.9 | 61.2 | 37.4 | 53.0 | 40.9 | 24.0 | 26.8 | 40.6 | 27.6 | 31.0 | 24.9 | 16.98 | 11.12 |
| mka | 20 % | 18.8 | 22.2 | 22.2 | 1.75e+04 | 9393.77 | 3.46e+04 | 67.4 | 62.8 | 44.0 | 62.1 | 55.6 | 39.8 | 36.2 | 52.5 | 74.1 | 14.0 | 19.7 | 12.30 | 0.01 |
| mka | 30 % | 30.6 | 36.1 | 36.1 | 1.24e+05 | 5.3e+04 | 2.48e+05 | 62.2 | 59.5 | 37.1 | 58.5 | 36.1 | 33.4 | 33.0 | 45.7 | 23.2 | 12.0 | 16.3 | 10.54 | 0.01 |
| mka | 40 % | 40.0 | 47.2 | 47.2 | 5.4e+05 | 2.09e+05 | 1.08e+06 | 62.2 | 56.5 | 32.5 | 54.5 | 30.7 | 30.7 | 31.6 | 42.7 | 23.0 | 10.5 | 13.8 | 8.39 | 0.01 |
| mka | 50 % | 49.5 | 58.3 | 58.3 | 3.4e+05 | 2.17e+05 | 1.13e+06 | 62.2 | 55.8 | 29.1 | 49.3 | 28.8 | 26.2 | 32.4 | 40.5 | 23.1 | 9.0 | 11.2 | 7.53 | 0.01 |
| nirvana | 20 % | 20.3 | 23.9 | 23.7 | 40.73 | 55.81 | 109.51 | 53.9 | 63.1 | 39.2 | 50.6 | 54.5 | 28.3 | 28.0 | 45.4 | 30.6 | 13.8 | 22.4 | 16.14 | 0.00 |
| nirvana | 30 % | 30.0 | 35.3 | 35.4 | 202.68 | 230.06 | 382.88 | 51.2 | 56.3 | 27.9 | 52.6 | 36.4 | 20.8 | 26.0 | 38.7 | 23.5 | 12.2 | 21.1 | 16.57 | 0.00 |
| nirvana | 40 % | 39.9 | 47.0 | 47.3 | 772.70 | 713.58 | 867.07 | 60.4 | 52.4 | 26.1 | 50.6 | 29.6 | 23.0 | 26.4 | 38.4 | 23.1 | 10.6 | 19.4 | 16.44 | 0.00 |
| nirvana | 50 % | 49.5 | 58.4 | 59.1 | 1316.21 | 1172.51 | 2115.38 | 60.6 | 52.5 | 26.3 | 51.1 | 27.0 | 24.7 | 24.2 | 38.1 | 22.9 | 9.0 | 19.7 | 18.45 | 0.00 |
| ppm | 20 % | 20.0 | 23.6 | 30.2 | 28.86 | 47.85 | 78.44 | 69.8 | 67.8 | 51.7 | 56.8 | 63.5 | 36.9 | 33.8 | 54.4 | 53.7 | 13.8 | 22.4 | 17.48 | 0.00 |
| ppm | 30 % | 30.4 | 35.9 | 45.8 | 98.23 | 136.53 | 186.73 | 39.0 | 59.0 | 33.4 | 51.0 | 49.4 | 25.4 | 29.6 | 41.0 | 34.5 | 12.1 | 21.2 | 16.01 | 0.00 |
| ppm | 40 % | 40.1 | 47.3 | 60.4 | 382.57 | 382.41 | 427.11 | 41.1 | 54.1 | 29.2 | 47.7 | 34.1 | 20.6 | 28.0 | 36.4 | 26.9 | 10.5 | 20.2 | 16.08 | 0.00 |
| ppm | 50 % | 50.5 | 59.5 | 76.0 | 1234.49 | 1466.98 | 921.34 | 37.8 | 53.0 | 27.5 | 50.2 | 28.2 | 22.6 | 27.8 | 35.3 | 25.2 | 8.8 | 18.5 | 16.12 | 0.00 |
| prunenet | 20 % | 20.0 | 23.6 | 30.1 | 46.39 | 53.03 | 62.62 | 58.4 | 65.1 | 45.3 | 54.4 | 54.7 | 30.7 | 29.4 | 48.3 | 30.3 | 13.9 | 22.7 | 16.42 | 0.81 |
| prunenet | 30 % | 30.0 | 35.4 | 45.2 | 258.39 | 230.79 | 298.92 | 56.9 | 55.7 | 32.2 | 49.6 | 38.3 | 23.4 | 26.0 | 40.3 | 27.1 | 12.1 | 52.9 | 15.96 | 0.90 |
| prunenet | 40 % | 40.0 | 47.2 | 60.3 | 1.47e+04 | 1.67e+04 | 1.51e+04 | 55.3 | 51.6 | 26.7 | 51.3 | 26.4 | 24.7 | 28.6 | 37.8 | 24.8 | 10.5 | 44.6 | 15.99 | 1.01 |
| prunenet | 50 % | 50.0 | 59.0 | 75.3 | 1.76e+06 | 3.56e+06 | 1.78e+06 | 38.8 | 53.1 | 25.5 | 49.2 | 25.6 | 25.3 | 26.8 | 34.9 | 23.7 | 8.9 | 50.3 | 36.22 | 2.06 |
| putri | 20 % | 20.0 | 23.6 | 29.4 | 12.59 | 18.09 | 19.30 | 77.7 | 74.5 | 66.7 | 68.9 | 67.3 | 40.2 | 37.8 | 61.9 | 53.2 | 13.8 | 22.1 | 16.20 | 0.10 |
| putri | 30 % | 30.0 | 35.4 | 42.9 | 16.30 | 22.43 | 23.36 | 64.4 | 69.7 | 57.0 | 66.1 | 56.3 | 30.9 | 33.4 | 54.0 | 34.2 | 12.2 | 31.1 | 16.00 | 0.12 |
| putri | 40 % | 40.0 | 47.2 | 55.6 | 26.97 | 33.18 | 42.42 | 62.3 | 62.1 | 45.0 | 56.4 | 45.3 | 25.7 | 30.4 | 46.8 | 28.6 | 10.5 | 43.5 | 15.96 | 0.16 |
| putri | 50 % | 50.0 | 59.0 | 67.6 | 49.44 | 53.04 | 81.01 | 61.2 | 58.4 | 36.4 | 54.9 | 36.0 | 22.6 | 25.2 | 42.1 | 27.3 | 8.9 | 24.4 | 15.64 | 0.14 |
| shortened_llm | 20 % | 18.8 | 22.2 | 22.2 | 184.75 | 94.63 | 97.92 | 45.9 | 62.0 | 35.3 | 53.0 | 56.6 | 28.4 | 32.4 | 44.8 | 23.3 | 14.0 | 19.7 | 12.30 | 0.00 |
| shortened_llm | 30 % | 30.6 | 36.1 | 36.1 | 155.27 | 181.87 | 235.86 | 44.0 | 56.9 | 32.6 | 51.1 | 38.9 | 22.2 | 26.6 | 38.9 | 23.6 | 12.0 | 16.3 | 10.54 | 0.00 |
| shortened_llm | 40 % | 40.0 | 47.2 | 47.2 | 331.55 | 267.72 | 304.72 | 60.2 | 54.8 | 30.4 | 50.7 | 34.6 | 22.7 | 27.6 | 40.2 | 24.8 | 10.5 | 13.8 | 8.39 | 0.00 |
| shortened_llm | 50 % | 49.5 | 58.3 | 58.3 | 1.56e+04 | 1.33e+04 | 1.92e+04 | 38.3 | 53.9 | 27.6 | 49.1 | 31.7 | 24.2 | 26.2 | 35.9 | 23.0 | 9.0 | 11.2 | 7.53 | 0.00 |
| sleb | 20 % | 18.8 | 22.2 | 22.2 | 16.50 | 23.97 | 30.95 | 68.2 | 72.1 | 58.1 | 57.0 | 70.5 | 40.4 | 37.0 | 57.6 | 48.7 | 14.0 | 19.7 | 12.30 | 0.00 |
| sleb | 30 % | 30.6 | 36.1 | 36.1 | 41.48 | 47.87 | 61.19 | 48.0 | 62.7 | 40.9 | 50.9 | 48.7 | 26.9 | 31.4 | 44.2 | 29.4 | 12.0 | 16.3 | 10.54 | 0.00 |
| sleb | 40 % | 40.0 | 47.2 | 47.2 | 126.92 | 140.73 | 150.09 | 38.5 | 57.3 | 33.3 | 51.1 | 37.5 | 24.2 | 26.6 | 38.4 | 24.5 | 10.5 | 13.8 | 8.39 | 0.00 |
| sleb | 50 % | 49.5 | 58.3 | 58.3 | 838.73 | 631.59 | 548.02 | 38.4 | 53.8 | 29.9 | 50.7 | 32.4 | 24.3 | 28.8 | 36.9 | 24.5 | 9.0 | 11.2 | 7.53 | 1.17 |
| slicegpt | 20 % | 19.7 | 20.6 | 29.2 | 23.01 | 24.96 | 35.56 | 79.8 | 70.2 | 55.4 | 65.9 | 60.9 | 34.0 | 34.6 | 57.2 | 38.0 | 13.8 | 23.2 | 16.66 | 0.14 |
| slicegpt | 30 % | 29.7 | 31.6 | 38.1 | 34.76 | 33.42 | 56.28 | 72.6 | 63.2 | 45.3 | 61.8 | 48.2 | 27.6 | 30.4 | 49.9 | 28.7 | 12.2 | 21.6 | 17.98 | 0.14 |
| slicegpt | 40 % | 39.7 | 42.5 | 47.2 | 53.47 | 46.16 | 87.78 | 66.5 | 59.0 | 36.7 | 55.2 | 38.7 | 23.6 | 27.8 | 43.9 | 25.5 | 10.6 | 19.7 | 15.67 | 0.13 |
| slicegpt | 50 % | 49.6 | 53.3 | 56.5 | 93.52 | 69.40 | 143.29 | 52.0 | 56.2 | 30.9 | 52.2 | 33.3 | 21.6 | 25.0 | 38.8 | 25.1 | 8.9 | 18.5 | 17.46 | 0.13 |
| sparsegpt | 20 % | 0.0 | 0.0 | 0.0 | 9.73 | 15.50 | 17.25 | 86.8 | 77.6 | 74.9 | 68.0 | 83.1 | 56.6 | 43.2 | 70.0 | 74.9 | 17.1 | 24.8 | 16.60 | 0.07 |
| sparsegpt | 30 % | 0.0 | 0.0 | 0.0 | 9.83 | 15.75 | 17.55 | 86.3 | 78.8 | 74.3 | 69.3 | 82.8 | 56.8 | 42.0 | 70.1 | 73.8 | 17.1 | 24.8 | 16.60 | 0.07 |
| sparsegpt | 40 % | 0.0 | 0.0 | 0.0 | 10.36 | 16.39 | 18.21 | 85.9 | 78.0 | 72.6 | 69.7 | 82.2 | 57.3 | 40.4 | 69.5 | 72.1 | 17.1 | 24.8 | 16.60 | 0.07 |
| sparsegpt | 50 % | 0.0 | 0.0 | 0.0 | 11.58 | 17.71 | 19.71 | 85.7 | 76.7 | 69.9 | 70.8 | 80.3 | 55.1 | 39.2 | 68.2 | 69.4 | 17.1 | 24.8 | 16.60 | 0.07 |
| svd_llm | 20 % | 20.0 | 23.6 | 23.6 | 28.73 | 25.58 | 33.67 | 76.1 | 71.8 | 59.0 | 65.9 | 68.6 | 40.4 | 35.8 | 59.7 | 47.2 | 13.8 | 75.2 | 18.28 | 0.10 |
| svd_llm | 30 % | 30.0 | 35.4 | 35.4 | 70.38 | 43.49 | 85.30 | 67.9 | 64.4 | 44.3 | 56.7 | 49.5 | 28.1 | 29.2 | 48.6 | 29.7 | 12.2 | 68.9 | 19.09 | 0.10 |
| svd_llm | 40 % | 40.0 | 47.2 | 47.2 | 201.75 | 100.00 | 229.82 | 61.5 | 57.4 | 32.9 | 53.4 | 33.0 | 23.5 | 26.6 | 41.2 | 25.7 | 10.6 | 42.6 | 19.43 | 0.10 |
| svd_llm | 50 % | 50.0 | 59.0 | 59.0 | 946.75 | 365.92 | 1372.07 | 39.9 | 53.1 | 29.1 | 49.9 | 29.1 | 21.4 | 25.0 | 35.4 | 25.7 | 8.9 | 31.3 | 20.80 | 0.10 |
| wanda | 20 % | 0.0 | 0.0 | 0.0 | 9.75 | 15.52 | 17.33 | 86.7 | 77.9 | 74.4 | 68.6 | 83.6 | 55.9 | 42.2 | 69.9 | 75.0 | 17.1 | 24.8 | 16.60 | 0.01 |
| wanda | 30 % | 0.0 | 0.0 | 0.0 | 9.90 | 15.77 | 17.63 | 86.3 | 77.7 | 73.7 | 68.6 | 82.9 | 56.5 | 41.2 | 69.6 | 74.0 | 17.1 | 24.8 | 16.60 | 0.01 |
| wanda | 40 % | 0.0 | 0.0 | 0.0 | 10.25 | 16.42 | 18.33 | 86.7 | 77.2 | 71.7 | 69.3 | 81.8 | 55.6 | 40.6 | 69.0 | 72.3 | 17.1 | 24.8 | 16.60 | 0.01 |
| wanda | 50 % | 0.0 | 0.0 | 0.0 | 11.36 | 18.20 | 20.45 | 84.9 | 75.7 | 66.8 | 69.5 | 79.8 | 51.7 | 39.0 | 66.8 | 67.2 | 17.1 | 24.8 | 16.60 | 0.01 |

#### Tabla 1 — configuración nativa — mistral-7b

| método | ratio | % elim. total | % elim. sin emb. | % elim. FFN | PPL Wiki2 | PPL C4 | PPL PTB | boolq | piqa | hellaswag | winogrande | arc_easy | arc_challenge | openbookqa | media ZS | MMLU | mem. pico GB | prefill ms | decode ms/tok | compresión h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | 0 | 0.0 | 0.0 | 0.0 | 5.25 | 8.38 | 36.71 | 83.8 | 82.2 | 81.1 | 73.7 | 80.8 | 53.8 | 43.8 | 71.3 | 62.5 | 14.8 | 20.9 | 11.55 | 0.00 |
| asvd | 20 % | 20.0 | 20.8 | 13.8 | 20.53 | 26.71 | 288.65 | 65.5 | 68.0 | 48.6 | 57.1 | 58.6 | 28.5 | 34.0 | 51.5 | 27.8 | 11.9 | 45.3 | 13.15 | 1.43 |
| asvd | 30 % | 30.0 | 31.2 | 25.1 | 228.79 | 272.00 | 1302.00 | 62.1 | 55.3 | 28.8 | 51.6 | 32.1 | 23.0 | 27.2 | 40.0 | 25.1 | 10.5 | 47.6 | 13.50 | 0.02 |
| asvd | 40 % | 40.0 | 41.6 | 37.3 | 6064.77 | 5469.39 | 7878.03 | 60.3 | 49.8 | 26.3 | 51.5 | 26.2 | 27.8 | 25.6 | 38.2 | 24.0 | 9.0 | 43.0 | 13.56 | 0.02 |
| asvd | 50 % | 50.1 | 52.0 | 50.1 | 2.53e+04 | 2.28e+04 | 2.09e+04 | 62.0 | 51.2 | 25.7 | 50.5 | 26.4 | 30.2 | 26.6 | 38.9 | 23.1 | 7.5 | 35.9 | 13.74 | 0.02 |
| blockpruner | 20 % | 20.9 | 21.6 | 15.6 | 15.15 | 14.54 | 119.33 | 59.3 | 74.6 | 67.3 | 64.2 | 68.0 | 37.1 | 38.0 | 58.4 | 30.8 | 11.7 | 15.0 | 7.36 | 3.78 |
| blockpruner | 30 % | 31.7 | 32.9 | 28.1 | 28.80 | 25.00 | 216.91 | 43.6 | 68.6 | 56.1 | 58.2 | 53.0 | 32.1 | 32.8 | 49.2 | 25.6 | 10.2 | 13.0 | 6.45 | 4.26 |
| blockpruner | 40 % | 40.2 | 41.7 | 37.5 | 68.40 | 49.93 | 409.46 | 47.5 | 60.6 | 42.5 | 52.4 | 40.1 | 27.3 | 27.8 | 42.6 | 24.1 | 8.9 | 11.3 | 5.57 | 3.91 |
| blockpruner | 50 % | 50.5 | 52.4 | 50.0 | 278.44 | 133.49 | 1082.26 | 38.3 | 55.1 | 34.9 | 50.2 | 32.0 | 25.9 | 28.4 | 37.8 | 24.8 | 7.4 | 9.6 | 5.09 | 0.51 |
| cfsp | 20 % | 20.0 | 20.8 | 25.7 | 7.58 | 10.92 | 45.48 | 76.9 | 75.2 | 70.1 | 67.5 | 70.4 | 41.9 | 38.8 | 63.0 | 55.0 | 11.9 | 18.0 | 11.73 | 0.01 |
| cfsp | 30 % | 29.9 | 31.1 | 38.4 | 9.95 | 13.80 | 56.19 | 73.1 | 70.1 | 59.8 | 63.9 | 61.1 | 35.3 | 35.2 | 56.9 | 50.1 | 10.5 | 17.0 | 11.78 | 0.01 |
| cfsp | 40 % | 40.0 | 41.5 | 51.3 | 14.43 | 19.80 | 75.81 | 62.2 | 63.4 | 48.4 | 61.3 | 49.6 | 28.0 | 32.0 | 49.3 | 40.8 | 9.0 | 15.9 | 11.81 | 0.01 |
| cfsp | 50 % | 50.0 | 51.9 | 64.3 | 25.23 | 31.96 | 117.72 | 62.2 | 59.3 | 39.4 | 56.4 | 39.7 | 25.9 | 30.0 | 44.7 | 27.2 | 7.5 | 14.7 | 11.73 | 0.01 |
| depgraph | 20 % | 23.2 | 23.6 | 22.2 | 3.37e+04 | 2.97e+04 | 2.74e+04 | 41.1 | 49.8 | 26.2 | 48.7 | 27.1 | 29.8 | 25.4 | 35.4 | 25.5 | 11.5 | 44.0 | 10.76 | 0.00 |
| depgraph | 30 % | 33.0 | 33.6 | 33.3 | 4.41e+04 | 4.35e+04 | 3.9e+04 | 40.7 | 50.7 | 26.1 | 48.5 | 25.6 | 30.3 | 26.2 | 35.5 | 23.7 | 10.0 | 17.0 | 11.67 | 0.01 |
| depgraph | 40 % | 42.4 | 43.0 | 43.8 | 5.13e+04 | 5.55e+04 | 4.82e+04 | 42.7 | 50.5 | 26.0 | 50.1 | 25.0 | 29.9 | 27.2 | 35.9 | 24.3 | 8.7 | 15.3 | 11.60 | 0.00 |
| depgraph | 50 % | 52.5 | 53.4 | 52.1 | 3.94e+04 | 4e+04 | 4.52e+04 | 42.9 | 51.6 | 26.2 | 49.8 | 25.8 | 28.8 | 29.8 | 36.4 | 25.3 | 7.1 | 26.7 | 11.17 | 0.01 |
| functional_networks | 20 % | 20.0 | 20.8 | 25.7 | 9.28 | 13.67 | 79.79 | 64.2 | 74.0 | 63.1 | 67.5 | 64.6 | 35.8 | 35.2 | 57.8 | 42.8 | 11.9 | 39.1 | 11.59 | 3.54 |
| functional_networks | 30 % | 30.0 | 31.1 | 38.5 | 16.10 | 23.94 | 157.72 | 63.5 | 68.1 | 48.9 | 60.8 | 53.2 | 28.6 | 30.6 | 50.5 | 28.4 | 10.4 | 30.6 | 11.62 | 3.49 |
| functional_networks | 40 % | 40.0 | 41.5 | 51.4 | 39.69 | 53.14 | 350.08 | 51.1 | 60.1 | 38.9 | 56.4 | 38.8 | 24.2 | 29.6 | 42.7 | 25.8 | 9.0 | 27.2 | 11.54 | 3.54 |
| functional_networks | 50 % | 50.0 | 51.9 | 64.2 | 1844.46 | 1787.47 | 6621.91 | 43.1 | 54.7 | 29.6 | 50.9 | 30.0 | 24.7 | 27.2 | 37.2 | 24.1 | 7.5 | 22.1 | 12.28 | 3.86 |
| grasprune | 20 % | 20.0 | 20.8 | 20.9 | 8.18 | 11.80 | 59.97 | 74.7 | 76.2 | 71.0 | 67.6 | 67.3 | 38.1 | 40.4 | 62.2 | 37.9 | 11.9 | 46.3 | 11.60 | 0.07 |
| grasprune | 30 % | 30.0 | 31.1 | 32.8 | 10.78 | 14.59 | 64.24 | 52.9 | 72.1 | 61.9 | 64.9 | 62.0 | 33.3 | 35.6 | 54.7 | 27.6 | 10.4 | 47.3 | 11.58 | 0.07 |
| grasprune | 40 % | 40.0 | 41.5 | 42.6 | 14.78 | 17.37 | 159.04 | 55.8 | 67.5 | 54.9 | 56.9 | 52.6 | 28.2 | 34.2 | 50.0 | 26.1 | 8.9 | 38.8 | 11.66 | 0.07 |
| grasprune | 50 % | 50.0 | 51.9 | 52.6 | 20.58 | 22.16 | 220.00 | 62.3 | 65.5 | 46.2 | 52.9 | 46.6 | 27.4 | 33.0 | 47.7 | 24.8 | 7.5 | 30.2 | 12.20 | 0.07 |
| llm_pruner | 20 % | 19.9 | 20.7 | 20.8 | 10.47 | 13.99 | 76.22 | 62.2 | 75.0 | 58.5 | 56.8 | 67.2 | 35.9 | 34.4 | 55.7 | 34.8 | 11.9 | 30.4 | 11.64 | 0.00 |
| llm_pruner | 30 % | 29.9 | 31.0 | 31.1 | 18.89 | 24.10 | 138.61 | 62.1 | 67.1 | 42.5 | 53.4 | 52.3 | 27.1 | 29.2 | 47.7 | 26.8 | 10.5 | 49.4 | 11.63 | 0.00 |
| llm_pruner | 40 % | 39.8 | 41.3 | 41.5 | 35.59 | 44.93 | 224.58 | 61.8 | 62.7 | 34.5 | 52.4 | 42.7 | 25.0 | 27.2 | 43.8 | 23.6 | 9.0 | 23.2 | 11.51 | 0.00 |
| llm_pruner | 50 % | 49.8 | 51.7 | 51.9 | 73.27 | 80.56 | 436.28 | 41.0 | 57.7 | 30.0 | 49.4 | 34.3 | 23.9 | 26.6 | 37.6 | 23.5 | 7.6 | 20.5 | 11.45 | 0.00 |
| llm_surgeon | 20 % | 0.0 | 0.0 | 0.0 | 10.28 | 11.41 | 69.34 | 80.6 | 78.1 | 73.1 | 68.6 | 74.5 | 43.3 | 41.4 | 65.7 | 43.0 | 28.8 | 20.9 | 11.64 | 12.11 |
| llm_surgeon | 30 % | 0.0 | 0.0 | 0.0 | 14.46 | 14.21 | 84.43 | 65.2 | 73.7 | 63.8 | 58.4 | 66.2 | 37.1 | 37.2 | 57.4 | 24.5 | 28.8 | 20.9 | 11.20 | 11.76 |
| llm_surgeon | 40 % | 0.0 | 0.0 | 0.0 | 19.82 | 18.17 | 109.32 | 40.4 | 67.4 | 50.2 | 53.1 | 54.5 | 27.6 | 31.4 | 46.4 | 25.0 | 28.8 | 20.9 | 11.64 | 11.98 |
| llm_surgeon | 50 % | 0.0 | 0.0 | 0.0 | 27.39 | 25.59 | 151.01 | 61.3 | 61.4 | 40.7 | 52.4 | 43.1 | 23.1 | 28.4 | 44.3 | 25.1 | 28.8 | 20.9 | 11.64 | 11.78 |
| mka | 20 % | 21.1 | 21.9 | 21.9 | 442.81 | 343.08 | 929.29 | 63.1 | 66.5 | 49.6 | 62.7 | 53.3 | 38.3 | 34.4 | 52.6 | 58.8 | 11.7 | 16.4 | 9.28 | 0.01 |
| mka | 30 % | 30.1 | 31.2 | 31.2 | 944.00 | 602.03 | 1449.62 | 62.2 | 63.0 | 44.2 | 61.8 | 46.8 | 35.8 | 33.8 | 49.7 | 57.7 | 10.4 | 14.5 | 8.18 | 0.01 |
| mka | 40 % | 39.2 | 40.6 | 40.6 | 2233.60 | 1301.71 | 3361.72 | 62.2 | 57.7 | 38.5 | 61.6 | 39.1 | 34.2 | 33.6 | 46.7 | 27.6 | 9.1 | 12.6 | 7.13 | 0.01 |
| mka | 50 % | 51.2 | 53.1 | 53.1 | 7265.32 | 4434.04 | 9798.81 | 62.2 | 54.4 | 33.6 | 54.6 | 30.0 | 30.8 | 30.2 | 42.2 | 24.7 | 7.3 | 10.0 | 5.67 | 0.02 |
| nirvana | 20 % | 20.3 | 21.1 | 21.1 | 32.72 | 96.03 | 277.90 | 37.9 | 59.2 | 34.0 | 51.2 | 38.1 | 23.0 | 26.6 | 38.6 | 23.3 | 11.8 | 18.3 | 11.93 | 0.00 |
| nirvana | 30 % | 30.2 | 31.3 | 31.4 | 75.36 | 142.79 | 414.01 | 37.9 | 54.1 | 28.6 | 49.4 | 31.8 | 22.8 | 24.6 | 35.6 | 23.8 | 10.4 | 16.9 | 11.82 | 0.00 |
| nirvana | 40 % | 40.0 | 41.5 | 41.5 | 213.29 | 230.68 | 690.88 | 37.9 | 52.7 | 26.5 | 49.6 | 27.8 | 23.4 | 25.2 | 34.7 | 23.1 | 9.0 | 15.8 | 11.83 | 0.00 |
| nirvana | 50 % | 50.1 | 52.0 | 52.1 | 318.69 | 331.24 | 892.25 | 37.8 | 51.6 | 25.7 | 50.4 | 28.2 | 25.2 | 23.8 | 34.7 | 22.9 | 7.5 | 14.4 | 11.89 | 0.00 |
| ppm | 20 % | 20.2 | 20.9 | 25.9 | 9.00 | 12.63 | 74.22 | 69.6 | 77.1 | 70.7 | 68.7 | 71.8 | 40.8 | 40.0 | 62.7 | 42.2 | 11.9 | 17.9 | 11.78 | 0.01 |
| ppm | 30 % | 30.6 | 31.7 | 39.3 | 14.20 | 20.62 | 143.60 | 65.5 | 71.9 | 57.9 | 63.4 | 62.4 | 35.4 | 34.0 | 55.8 | 31.4 | 10.3 | 17.1 | 11.84 | 0.00 |
| ppm | 40 % | 40.3 | 41.8 | 51.8 | 27.65 | 44.46 | 255.84 | 62.3 | 65.5 | 41.1 | 55.5 | 46.7 | 26.6 | 29.4 | 46.7 | 24.7 | 8.8 | 16.0 | 11.72 | 0.00 |
| ppm | 50 % | 50.0 | 51.9 | 64.3 | 66.95 | 97.33 | 468.81 | 61.8 | 55.7 | 31.3 | 50.7 | 33.8 | 22.9 | 26.6 | 40.4 | 25.3 | 7.4 | 14.7 | 11.77 | 0.00 |
| prunenet | 20 % | 20.0 | 20.8 | 25.7 | 494.77 | 584.57 | 1545.78 | 67.1 | 73.6 | 59.0 | 65.1 | 66.6 | 40.8 | 31.6 | 57.7 | 31.3 | 11.9 | 32.8 | 11.31 | 1.11 |
| prunenet | 30 % | 30.0 | 31.1 | 38.5 | 61.70 | 67.14 | 1691.23 | 43.5 | 62.7 | 46.5 | 54.6 | 46.8 | 28.8 | 30.0 | 44.7 | 26.0 | 10.3 | 31.3 | 11.43 | 1.00 |
| prunenet | 40 % | 40.0 | 41.5 | 51.4 | 1151.44 | 1351.36 | 5129.46 | 38.0 | 51.7 | 29.5 | 47.4 | 27.5 | 27.0 | 27.2 | 35.5 | 23.0 | 8.9 | 44.7 | 11.42 | 0.91 |
| prunenet | 50 % | 50.0 | 51.9 | 64.2 | 1.13e+04 | 1.18e+04 | 2e+04 | 39.9 | 50.5 | 26.5 | 51.6 | 26.3 | 27.6 | 27.4 | 35.7 | 23.7 | 7.5 | 53.8 | 25.57 | 0.51 |
| shortened_llm | 20 % | 21.1 | 21.9 | 21.9 | 14.97 | 19.79 | 135.70 | 54.0 | 72.1 | 55.6 | 54.6 | 55.8 | 29.8 | 33.2 | 50.7 | 25.1 | 11.7 | 16.4 | 9.28 | 0.00 |
| shortened_llm | 30 % | 30.1 | 31.2 | 31.2 | 71.89 | 71.81 | 424.98 | 44.1 | 60.1 | 42.6 | 50.7 | 39.0 | 27.8 | 29.4 | 42.0 | 25.0 | 10.4 | 14.5 | 8.18 | 0.00 |
| shortened_llm | 40 % | 39.2 | 40.6 | 40.6 | 762.50 | 474.23 | 1571.72 | 46.9 | 54.4 | 33.1 | 50.3 | 29.6 | 26.1 | 26.0 | 38.1 | 24.3 | 9.1 | 12.6 | 7.13 | 0.00 |
| shortened_llm | 50 % | 51.2 | 53.1 | 53.1 | 5053.69 | 5081.55 | 7072.71 | 47.8 | 52.2 | 29.2 | 51.1 | 27.7 | 27.9 | 25.2 | 37.3 | 24.1 | 7.3 | 10.0 | 5.67 | 0.00 |
| sleb | 20 % | 21.1 | 21.9 | 21.9 | 9.14 | 13.15 | 73.56 | 74.4 | 75.2 | 66.3 | 65.2 | 66.8 | 38.7 | 35.0 | 60.2 | 37.7 | 11.7 | 16.4 | 9.28 | 0.00 |
| sleb | 30 % | 30.1 | 31.2 | 31.2 | 15.45 | 18.61 | 129.75 | 60.0 | 71.2 | 58.4 | 58.2 | 57.0 | 32.8 | 31.4 | 52.7 | 25.5 | 10.4 | 14.5 | 8.18 | 0.00 |
| sleb | 40 % | 39.2 | 40.6 | 40.6 | 32.87 | 33.02 | 245.45 | 46.1 | 63.8 | 47.2 | 52.6 | 43.1 | 28.5 | 32.2 | 44.8 | 25.0 | 9.1 | 12.6 | 7.13 | 0.00 |
| sleb | 50 % | 51.2 | 53.1 | 53.1 | 238.00 | 180.04 | 1215.24 | 38.1 | 56.3 | 35.6 | 54.5 | 30.3 | 26.9 | 27.4 | 38.4 | 23.8 | 7.3 | 10.0 | 5.67 | 0.94 |
| slicegpt | 20 % | 19.7 | 19.9 | 27.8 | 15.26 | 16.44 | 73.60 | 78.3 | 67.5 | 57.2 | 66.1 | 57.7 | 31.6 | 33.6 | 56.0 | 35.5 | 12.0 | 17.7 | 11.78 | 0.13 |
| slicegpt | 30 % | 29.5 | 30.0 | 36.1 | 27.83 | 24.03 | 108.44 | 69.8 | 60.5 | 44.6 | 62.4 | 43.7 | 26.3 | 29.2 | 48.1 | 27.6 | 10.6 | 17.3 | 11.79 | 0.13 |
| slicegpt | 40 % | 39.6 | 40.3 | 44.8 | 47.03 | 35.57 | 160.23 | 63.0 | 56.0 | 35.6 | 56.3 | 35.9 | 24.6 | 27.8 | 42.7 | 26.2 | 9.1 | 15.5 | 11.41 | 0.12 |
| slicegpt | 50 % | 49.5 | 50.3 | 53.5 | 82.87 | 52.37 | 235.61 | 61.4 | 53.7 | 31.2 | 53.5 | 30.5 | 23.3 | 25.8 | 39.9 | 25.9 | 7.6 | 14.9 | 11.44 | 0.12 |
| sparsegpt | 20 % | 0.0 | 0.0 | 0.0 | 5.29 | 8.44 | 38.62 | 84.0 | 82.1 | 80.8 | 74.6 | 80.1 | 53.8 | 43.4 | 71.2 | 62.2 | 14.8 | 20.9 | 11.55 | 0.08 |
| sparsegpt | 30 % | 0.0 | 0.0 | 0.0 | 5.40 | 8.56 | 40.09 | 83.8 | 81.8 | 80.2 | 73.6 | 79.6 | 52.0 | 44.0 | 70.7 | 61.1 | 14.8 | 20.9 | 11.55 | 0.08 |
| sparsegpt | 40 % | 0.0 | 0.0 | 0.0 | 5.68 | 8.89 | 42.49 | 83.3 | 81.6 | 78.8 | 73.4 | 78.5 | 50.5 | 43.0 | 69.9 | 59.5 | 14.8 | 20.9 | 11.55 | 0.08 |
| sparsegpt | 50 % | 0.0 | 0.0 | 0.0 | 6.47 | 9.76 | 48.33 | 84.1 | 79.3 | 75.4 | 72.5 | 76.5 | 46.1 | 40.8 | 67.8 | 54.0 | 14.8 | 20.9 | 11.55 | 0.08 |
| svd_llm | 20 % | 20.0 | 20.8 | 20.8 | 16.10 | 15.30 | 79.43 | 74.0 | 72.3 | 59.5 | 68.0 | 66.9 | 36.5 | 34.6 | 58.8 | 37.1 | 11.9 | 45.4 | 13.30 | 0.09 |
| svd_llm | 30 % | 30.0 | 31.1 | 31.1 | 33.86 | 24.75 | 138.07 | 66.2 | 67.0 | 48.2 | 62.7 | 55.4 | 28.8 | 30.4 | 51.3 | 27.3 | 10.5 | 40.6 | 13.36 | 0.09 |
| svd_llm | 40 % | 40.0 | 41.5 | 41.5 | 82.13 | 52.20 | 280.05 | 63.3 | 59.1 | 38.0 | 56.7 | 40.3 | 25.3 | 28.6 | 44.5 | 25.7 | 9.0 | 62.5 | 12.90 | 0.09 |
| svd_llm | 50 % | 50.0 | 51.9 | 51.9 | 210.03 | 128.33 | 582.20 | 39.3 | 54.7 | 30.6 | 53.5 | 31.4 | 23.9 | 28.2 | 37.4 | 24.8 | 7.6 | 34.5 | 12.76 | 0.09 |
| wanda | 20 % | 0.0 | 0.0 | 0.0 | 5.29 | 8.43 | 37.75 | 83.6 | 81.8 | 80.9 | 73.6 | 80.0 | 53.9 | 43.6 | 71.0 | 62.3 | 14.8 | 20.9 | 11.55 | 0.01 |
| wanda | 30 % | 0.0 | 0.0 | 0.0 | 5.39 | 8.56 | 39.23 | 83.9 | 81.5 | 80.0 | 73.5 | 79.0 | 52.7 | 43.0 | 70.5 | 61.3 | 14.8 | 20.9 | 11.55 | 0.01 |
| wanda | 40 % | 0.0 | 0.0 | 0.0 | 5.67 | 8.91 | 41.99 | 83.4 | 81.4 | 78.7 | 74.0 | 78.0 | 48.9 | 40.6 | 69.3 | 58.6 | 14.8 | 20.9 | 11.55 | 0.01 |
| wanda | 50 % | 0.0 | 0.0 | 0.0 | 6.55 | 10.00 | 51.66 | 83.4 | 79.4 | 74.1 | 71.0 | 74.8 | 45.0 | 39.2 | 66.7 | 52.5 | 14.8 | 20.9 | 11.55 | 0.01 |

#### Tabla 1 — configuración nativa — gemma2-2b

| método | ratio | % elim. total | % elim. sin emb. | % elim. FFN | PPL Wiki2 | PPL C4 | PPL PTB | boolq | piqa | hellaswag | winogrande | arc_easy | arc_challenge | openbookqa | media ZS | MMLU | mem. pico GB | prefill ms | decode ms/tok | compresión h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | 0 | 0.0 | 0.0 | 0.0 | 8.72 | 13.18 | 22.30 | 72.5 | 79.0 | 73.0 | 68.8 | 80.3 | 50.1 | 41.8 | 66.5 | 53.2 | 7.4 | 17.6 | 16.36 | 0.00 |
| asvd | 20 % | 20.0 | 25.9 | 20.8 | 148.98 | 186.05 | 1010.89 | 56.9 | 61.9 | 35.2 | 50.0 | 44.4 | 25.0 | 28.0 | 43.1 | 25.1 | 6.4 | 25.6 | 18.48 | 0.01 |
| asvd | 30 % | 30.1 | 38.8 | 35.2 | 1.12e+04 | 1.09e+04 | 1.26e+05 | 56.2 | 53.2 | 26.5 | 49.0 | 28.2 | 21.4 | 26.2 | 37.2 | 24.7 | 5.9 | 28.7 | 17.83 | 0.01 |
| asvd | 40 % | 40.0 | 51.6 | 50.2 | 3.77e+07 | 1.66e+07 | 5.7e+06 | 39.4 | 50.8 | 25.8 | 49.4 | 24.9 | 24.6 | 26.4 | 34.5 | 24.8 | 5.3 | 28.9 | 18.73 | 0.01 |
| asvd | 50 % | 26.2 | 60.0 | 60.0 | 1.1e+07 | 5.47e+06 | 8.08e+07 | 49.6 | 50.4 | 25.9 | 50.2 | 25.9 | 26.0 | 27.6 | 36.5 | 23.2 | 6.0 | 31.8 | 17.92 | 0.01 |
| blockpruner | 20 % | 21.4 | 27.6 | 26.9 | 33.54 | 28.22 | 96.34 | 62.1 | 70.4 | 55.6 | 56.9 | 61.2 | 32.9 | 36.2 | 53.6 | 27.6 | 6.3 | 12.9 | 11.57 | 0.00 |
| blockpruner | 30 % | 30.3 | 39.2 | 38.5 | 71.08 | 56.07 | 328.73 | 62.0 | 64.0 | 43.5 | 52.0 | 51.1 | 26.2 | 31.2 | 47.1 | 23.3 | 5.8 | 11.1 | 9.81 | 0.00 |
| blockpruner | 40 % | 40.6 | 52.4 | 53.8 | 369.89 | 182.75 | 1487.55 | 55.2 | 58.9 | 35.6 | 52.2 | 40.0 | 26.2 | 31.0 | 42.7 | 22.9 | 5.2 | 9.8 | 8.64 | 0.00 |
| blockpruner | 50 % | 50.6 | 65.4 | 65.4 | 7072.05 | 2311.53 | 1.08e+04 | 45.1 | 53.4 | 27.9 | 51.2 | 29.3 | 23.7 | 24.8 | 36.5 | 22.9 | 4.7 | 7.2 | 6.05 | 0.00 |
| cfsp | 20 % | 20.0 | 25.8 | 31.5 | 14.93 | 20.96 | 43.95 | 68.1 | 70.8 | 55.2 | 60.0 | 63.3 | 33.8 | 34.6 | 55.1 | 31.8 | 6.3 | 18.3 | 16.99 | 0.00 |
| cfsp | 30 % | 30.1 | 38.8 | 47.4 | 23.32 | 31.50 | 68.75 | 63.1 | 64.7 | 44.9 | 55.2 | 53.9 | 28.3 | 30.2 | 48.6 | 24.9 | 5.8 | 17.8 | 16.56 | 0.00 |
| cfsp | 40 % | 39.9 | 51.6 | 63.0 | 38.99 | 51.17 | 180.90 | 62.5 | 61.1 | 37.8 | 54.3 | 47.1 | 25.3 | 29.6 | 45.4 | 25.3 | 5.3 | 18.2 | 16.94 | 0.00 |
| cfsp | 50 % | 49.9 | 64.5 | 78.8 | 149.12 | 161.85 | 1004.32 | 61.4 | 57.2 | 31.6 | 52.6 | 38.7 | 23.2 | 26.6 | 41.6 | 26.4 | 4.8 | 18.2 | 16.86 | 0.00 |
| depgraph | 20 % | 20.0 | 40.3 | 43.8 | 8.48e+04 | 5.3e+04 | 1.59e+05 | 37.8 | 51.7 | 26.2 | 47.4 | 25.7 | 23.4 | 28.8 | 34.4 | 24.4 | 5.4 | 18.2 | 17.07 | 0.00 |
| depgraph | 30 % | 30.1 | 49.4 | 53.4 | 4.21e+05 | 2.32e+05 | 9.97e+05 | 37.8 | 54.0 | 26.8 | 49.1 | 27.4 | 23.0 | 31.8 | 35.7 | 24.2 | 5.0 | 21.0 | 15.96 | 0.00 |
| depgraph | 40 % | 40.1 | 58.3 | 62.6 | 4.56e+04 | 2.49e+04 | 1.01e+05 | 37.8 | 53.6 | 25.5 | 48.9 | 26.9 | 24.4 | 29.4 | 35.2 | 23.7 | 4.6 | 17.4 | 16.16 | 0.00 |
| depgraph | 50 % | 50.0 | 66.7 | 71.2 | 7.18e+04 | 3.14e+04 | 9.59e+04 | 37.8 | 53.5 | 25.8 | 49.0 | 26.7 | 24.0 | 30.4 | 35.3 | 25.5 | 4.1 | 19.7 | 16.43 | 0.00 |
| functional_networks | 20 % | 20.0 | 25.8 | 31.6 | 21.45 | 31.52 | 63.42 | 62.2 | 68.1 | 51.1 | 56.0 | 59.2 | 30.5 | 33.8 | 51.6 | 27.0 | 6.4 | 19.7 | 16.62 | 0.78 |
| functional_networks | 30 % | 30.0 | 38.7 | 47.4 | 100.49 | 122.75 | 460.17 | 60.8 | 59.9 | 35.3 | 53.0 | 37.0 | 24.7 | 28.4 | 42.7 | 25.5 | 5.8 | 20.0 | 16.57 | 0.78 |
| functional_networks | 40 % | 40.0 | 51.7 | 63.1 | 5841.81 | 3891.83 | 3.22e+04 | 44.8 | 53.8 | 28.8 | 47.8 | 28.3 | 22.9 | 31.0 | 36.8 | 24.8 | 5.3 | 17.9 | 16.21 | 0.67 |
| functional_networks | 50 % | 50.0 | 64.6 | 78.9 | 1.89e+06 | 5.53e+05 | 4.3e+06 | 43.0 | 51.6 | 26.5 | 47.0 | 27.5 | 24.2 | 29.0 | 35.6 | 24.2 | 4.8 | 19.3 | 17.42 | 0.79 |
| grasprune | 20 % | 20.0 | 25.8 | 30.1 | 15.03 | 19.55 | 51.77 | 63.3 | 72.1 | 58.3 | 61.6 | 64.1 | 33.0 | 35.8 | 55.5 | 30.4 | 6.4 | 24.1 | 15.09 | 0.05 |
| grasprune | 30 % | 30.0 | 38.7 | 45.4 | 20.64 | 25.31 | 98.87 | 63.0 | 68.2 | 48.2 | 53.2 | 58.0 | 29.2 | 32.6 | 50.3 | 27.3 | 5.8 | 21.2 | 15.33 | 0.05 |
| grasprune | 40 % | 40.0 | 51.7 | 60.2 | 28.58 | 33.80 | 153.59 | 62.1 | 62.8 | 39.8 | 55.7 | 49.3 | 24.1 | 30.6 | 46.4 | 24.8 | 5.3 | 19.5 | 14.91 | 0.05 |
| grasprune | 50 % | 50.0 | 64.6 | 74.5 | 46.17 | 48.09 | 230.69 | 38.0 | 60.4 | 33.7 | 52.0 | 41.3 | 22.3 | 28.6 | 39.5 | 24.0 | 4.8 | 17.5 | 14.70 | 0.05 |
| llm_pruner | 20 % | 19.1 | 24.6 | 25.8 | 36.61 | 52.69 | 135.07 | 61.6 | 68.3 | 44.3 | 55.3 | 61.2 | 30.4 | 29.4 | 50.1 | 23.7 | 6.4 | 24.9 | 16.38 | 0.00 |
| llm_pruner | 30 % | 30.0 | 38.7 | 38.7 | 575.09 | 590.67 | 5073.57 | 56.2 | 60.1 | 32.5 | 51.7 | 44.4 | 23.0 | 28.8 | 42.4 | 24.1 | 5.8 | 18.0 | 16.21 | 0.00 |
| llm_pruner | 40 % | 38.1 | 49.3 | 51.7 | 2849.71 | 2298.02 | 1.77e+04 | 54.3 | 54.9 | 29.6 | 51.9 | 34.9 | 24.6 | 27.2 | 39.6 | 23.6 | 5.4 | 18.0 | 16.21 | 0.00 |
| llm_pruner | 50 % | 49.0 | 63.3 | 64.6 | 1.27e+06 | 9.35e+05 | 3.23e+06 | 43.9 | 52.5 | 27.4 | 49.6 | 29.2 | 25.3 | 24.4 | 36.0 | 26.7 | 4.8 | 17.7 | 16.06 | 0.00 |
| llm_surgeon | 20 % | 0.0 | 0.0 | 0.0 | 14.29 | 18.46 | 49.10 | 63.9 | 74.3 | 58.7 | 63.1 | 67.8 | 33.4 | 36.0 | 56.7 | 27.6 | 11.5 | 18.8 | 17.55 | 3.69 |
| llm_surgeon | 30 % | 0.0 | 0.0 | 0.0 | 20.90 | 25.16 | 75.16 | 62.8 | 69.6 | 45.4 | 53.9 | 60.3 | 29.0 | 34.6 | 50.8 | 26.1 | 11.5 | 18.8 | 17.55 | 3.63 |
| llm_surgeon | 40 % | 0.0 | 0.0 | 0.0 | 31.97 | 36.84 | 128.44 | 61.9 | 65.0 | 38.1 | 51.2 | 54.4 | 23.1 | 29.0 | 46.1 | 25.1 | 11.5 | 18.8 | 17.55 | 3.64 |
| llm_surgeon | 50 % | 0.0 | 0.0 | 0.0 | 47.47 | 51.86 | 218.10 | 62.1 | 60.6 | 33.2 | 51.1 | 45.3 | 21.8 | 26.0 | 42.9 | 24.9 | 11.5 | 18.8 | 17.55 | 3.71 |
| mka | 20 % | 20.8 | 26.9 | 26.9 | 1.61e+05 | 1.07e+04 | 3.83e+04 | 62.2 | 60.1 | 39.7 | 61.7 | 51.4 | 32.8 | 31.4 | 48.5 | 39.0 | 6.3 | 13.8 | 12.61 | 0.00 |
| mka | 30 % | 29.8 | 38.5 | 38.5 | 6.51e+06 | 2.73e+05 | 1.39e+06 | 62.2 | 51.0 | 30.6 | 55.0 | 33.8 | 24.3 | 29.6 | 40.9 | 25.6 | 5.8 | 11.7 | 10.52 | 0.00 |
| mka | 40 % | 38.7 | 50.0 | 50.0 | 1.51e+08 | 9.48e+06 | 8.92e+07 | 62.2 | 55.4 | 31.0 | 54.3 | 33.2 | 26.0 | 28.8 | 41.6 | 25.0 | 5.3 | 10.0 | 8.86 | 0.00 |
| mka | 50 % | 50.6 | 65.4 | 65.4 | 2.23e+08 | 2.46e+07 | 3.52e+08 | 62.2 | 54.0 | 29.3 | 49.9 | 30.3 | 25.8 | 29.6 | 40.1 | 22.9 | 4.7 | 7.5 | 6.30 | 0.01 |
| nirvana | 20 % | 20.0 | 25.9 | 26.0 | 105.65 | 108.93 | 275.30 | 59.1 | 60.9 | 35.6 | 50.7 | 55.4 | 25.5 | 25.8 | 44.7 | 23.3 | 6.4 | 17.9 | 16.41 | 0.00 |
| nirvana | 30 % | 29.9 | 38.6 | 38.8 | 311.62 | 293.58 | 600.46 | 58.7 | 56.2 | 29.7 | 50.0 | 39.4 | 21.6 | 23.4 | 39.9 | 23.8 | 5.9 | 18.5 | 17.04 | 0.00 |
| nirvana | 40 % | 39.6 | 51.2 | 52.1 | 1079.66 | 740.33 | 2387.02 | 57.8 | 54.5 | 27.8 | 49.2 | 33.5 | 21.1 | 22.6 | 38.1 | 23.0 | 5.4 | 18.3 | 16.74 | 0.00 |
| nirvana | 50 % | 49.3 | 63.7 | 64.8 | 1133.84 | 866.00 | 3057.89 | 38.4 | 53.0 | 27.1 | 51.5 | 31.9 | 21.8 | 26.6 | 35.8 | 22.9 | 4.8 | 18.1 | 16.61 | 0.00 |
| ppm | 20 % | 20.2 | 26.1 | 31.9 | 18.88 | 27.65 | 56.56 | 63.0 | 72.1 | 54.1 | 61.2 | 57.9 | 31.7 | 34.0 | 53.4 | 28.2 | 6.3 | 17.8 | 16.51 | 0.00 |
| ppm | 30 % | 30.8 | 39.8 | 48.6 | 37.26 | 57.93 | 143.37 | 58.7 | 66.8 | 40.7 | 55.5 | 51.3 | 27.5 | 31.0 | 47.4 | 26.4 | 5.8 | 17.7 | 16.50 | 0.00 |
| ppm | 40 % | 40.5 | 52.3 | 63.9 | 112.41 | 194.10 | 413.06 | 62.2 | 59.9 | 32.3 | 51.5 | 42.3 | 23.3 | 27.8 | 42.8 | 24.8 | 5.3 | 17.8 | 16.58 | 0.00 |
| ppm | 50 % | 50.2 | 64.8 | 79.2 | 1909.94 | 2544.26 | 4485.93 | 57.0 | 54.3 | 28.8 | 51.2 | 35.2 | 21.3 | 27.0 | 39.3 | 23.1 | 4.7 | 17.4 | 16.22 | 0.00 |
| prunenet | 20 % | 20.0 | 25.8 | 31.6 | 51.89 | 62.62 | 229.94 | 62.2 | 66.6 | 41.6 | 54.5 | 52.5 | 28.7 | 29.4 | 47.9 | 25.0 | 6.4 | 46.7 | 34.70 | 0.14 |
| prunenet | 30 % | 30.0 | 38.7 | 47.4 | 965.53 | 581.86 | 4202.30 | 47.0 | 55.2 | 30.6 | 51.3 | 35.4 | 24.0 | 29.2 | 38.9 | 23.8 | 5.9 | 25.5 | 16.09 | 0.20 |
| prunenet | 40 % | 40.0 | 51.7 | 63.1 | 1.88e+04 | 1.08e+04 | 3.99e+04 | 45.7 | 52.5 | 26.8 | 47.0 | 27.5 | 22.7 | 28.0 | 35.7 | 23.2 | 5.3 | 49.2 | 34.48 | 0.15 |
| prunenet | 50 % | 50.0 | 64.6 | 78.9 | 3.04e+06 | 2.72e+06 | 4.91e+06 | 43.6 | 49.5 | 26.2 | 49.7 | 26.6 | 24.2 | 30.2 | 35.7 | 24.1 | 4.8 | 17.8 | 16.10 | 0.11 |
| shortened_llm | 20 % | 20.8 | 26.9 | 26.9 | 28.31 | 37.06 | 98.45 | 53.0 | 70.8 | 48.1 | 53.3 | 63.0 | 29.9 | 34.4 | 50.4 | 23.9 | 6.3 | 13.8 | 12.61 | 0.00 |
| shortened_llm | 30 % | 29.8 | 38.5 | 38.5 | 154.88 | 133.28 | 2307.03 | 56.5 | 65.7 | 40.6 | 52.6 | 48.3 | 27.6 | 31.4 | 46.1 | 23.9 | 5.8 | 11.7 | 10.52 | 0.00 |
| shortened_llm | 40 % | 38.7 | 50.0 | 50.0 | 1006.44 | 769.70 | 1.09e+04 | 46.2 | 57.9 | 33.5 | 52.1 | 40.4 | 25.2 | 28.2 | 40.5 | 22.9 | 5.3 | 10.0 | 8.86 | 0.00 |
| shortened_llm | 50 % | 50.6 | 65.4 | 65.4 | 1.98e+07 | 6.51e+07 | 4.04e+07 | 51.7 | 54.7 | 27.9 | 49.7 | 27.9 | 26.6 | 27.4 | 38.0 | 25.6 | 4.7 | 7.5 | 6.30 | 0.00 |
| sleb | 20 % | 20.8 | 26.9 | 26.9 | 20.27 | 25.66 | 65.57 | 62.2 | 71.2 | 51.8 | 52.5 | 63.7 | 30.1 | 36.2 | 52.5 | 25.1 | 6.3 | 13.8 | 12.61 | 0.00 |
| sleb | 30 % | 29.8 | 38.5 | 38.5 | 65.05 | 74.57 | 324.95 | 57.8 | 61.9 | 38.7 | 51.5 | 47.6 | 24.6 | 28.4 | 44.4 | 23.2 | 5.8 | 11.7 | 10.52 | 0.00 |
| sleb | 40 % | 38.7 | 50.0 | 50.0 | 450.50 | 359.20 | 2545.75 | 56.4 | 56.5 | 30.4 | 49.3 | 36.4 | 21.4 | 26.6 | 39.6 | 23.9 | 5.3 | 10.0 | 8.86 | 0.04 |
| sleb | 50 % | 50.6 | 65.4 | 65.4 | 1.88e+04 | 5311.21 | 2.7e+06 | 38.5 | 51.2 | 26.4 | 52.0 | 29.1 | 22.3 | 29.2 | 35.5 | 24.9 | 4.7 | 7.5 | 6.30 | 0.60 |
| sparsegpt | 20 % | 0.0 | 0.0 | 0.0 | 8.83 | 13.32 | 22.68 | 73.0 | 78.9 | 72.8 | 68.7 | 80.3 | 50.0 | 42.8 | 66.7 | 52.7 | 7.4 | 17.6 | 16.36 | 0.03 |
| sparsegpt | 30 % | 0.0 | 0.0 | 0.0 | 9.14 | 13.68 | 23.92 | 75.1 | 78.0 | 71.9 | 69.1 | 79.2 | 48.1 | 41.6 | 66.1 | 51.0 | 7.4 | 17.6 | 16.36 | 0.03 |
| sparsegpt | 40 % | 0.0 | 0.0 | 0.0 | 9.89 | 14.55 | 26.15 | 74.0 | 77.5 | 69.5 | 67.2 | 76.7 | 44.9 | 40.0 | 64.3 | 48.0 | 7.4 | 17.6 | 16.36 | 0.03 |
| sparsegpt | 50 % | 0.0 | 0.0 | 0.0 | 11.65 | 16.76 | 34.95 | 72.6 | 75.5 | 64.7 | 66.9 | 72.0 | 38.7 | 38.8 | 61.3 | 43.0 | 7.4 | 17.6 | 16.36 | 0.03 |
| svd_llm | 20 % | 20.0 | 25.8 | 25.8 | 34.55 | 40.75 | 152.56 | 63.4 | 67.5 | 45.6 | 58.2 | 55.4 | 26.1 | 31.2 | 49.6 | 26.7 | 6.4 | 34.9 | 18.08 | 0.03 |
| svd_llm | 30 % | 30.0 | 38.7 | 38.7 | 96.71 | 88.19 | 504.12 | 61.5 | 59.4 | 34.9 | 53.3 | 44.4 | 22.1 | 28.4 | 43.4 | 25.6 | 5.8 | 30.4 | 18.78 | 0.03 |
| svd_llm | 40 % | 40.0 | 51.7 | 51.7 | 367.12 | 327.73 | 1908.23 | 38.7 | 56.6 | 28.9 | 51.0 | 33.3 | 21.4 | 26.8 | 36.7 | 26.2 | 5.3 | 28.2 | 17.89 | 0.03 |
| svd_llm | 50 % | 50.0 | 64.6 | 64.6 | 1572.00 | 610.31 | 4207.77 | 40.6 | 53.5 | 27.4 | 49.7 | 30.2 | 23.2 | 25.4 | 35.7 | 24.9 | 4.8 | 21.3 | 19.17 | 0.03 |
| wanda | 20 % | 0.0 | 0.0 | 0.0 | 8.82 | 13.29 | 22.76 | 72.9 | 78.6 | 72.4 | 68.5 | 79.6 | 49.1 | 41.8 | 66.1 | 52.4 | 7.4 | 17.6 | 16.36 | 0.00 |
| wanda | 30 % | 0.0 | 0.0 | 0.0 | 9.12 | 13.65 | 23.95 | 75.2 | 78.6 | 72.0 | 68.6 | 79.1 | 47.5 | 41.0 | 66.0 | 51.4 | 7.4 | 17.6 | 16.36 | 0.00 |
| wanda | 40 % | 0.0 | 0.0 | 0.0 | 9.89 | 14.57 | 27.26 | 74.5 | 77.2 | 69.4 | 67.1 | 77.6 | 45.4 | 41.6 | 64.7 | 48.2 | 7.4 | 17.6 | 16.36 | 0.00 |
| wanda | 50 % | 0.0 | 0.0 | 0.0 | 12.05 | 17.50 | 38.36 | 71.0 | 74.9 | 63.4 | 63.7 | 72.9 | 37.3 | 38.6 | 60.2 | 39.4 | 7.4 | 17.6 | 16.36 | 0.01 |

#### Tabla 1 — configuración nativa — pythia-410m

| método | ratio | % elim. total | % elim. sin emb. | % elim. FFN | PPL Wiki2 | PPL C4 | PPL PTB | boolq | piqa | hellaswag | winogrande | arc_easy | arc_challenge | openbookqa | media ZS | MMLU | mem. pico GB | prefill ms | decode ms/tok | compresión h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | 0 | 0.0 | 0.0 | 0.0 | 16.56 | 21.47 | 29.57 | 58.7 | 66.4 | 40.4 | 53.7 | 51.5 | 24.3 | 29.6 | 46.4 | 26.7 | 1.1 | 6.4 | 6.21 | 0.00 |
| amp | 20 % | 19.5 | 26.2 | 26.8 | 2.24e+04 | 8694.54 | 7668.45 | 53.8 | 52.4 | 27.0 | 51.5 | 26.0 | 25.9 | 26.8 | 37.6 | 23.8 | 0.9 | 6.9 | 6.32 | 0.00 |
| amp | 30 % | 29.3 | 39.3 | 40.3 | 2.58e+04 | 1.59e+04 | 1.58e+04 | 39.2 | 52.4 | 26.9 | 50.5 | 27.9 | 26.5 | 27.6 | 35.9 | 22.9 | 0.8 | 6.8 | 6.32 | 0.00 |
| amp | 40 % | 40.6 | 54.5 | 53.6 | 2.37e+04 | 1.14e+04 | 2.1e+04 | 39.8 | 51.4 | 25.9 | 51.2 | 26.1 | 25.2 | 27.6 | 35.3 | 23.5 | 0.7 | 6.8 | 6.28 | 0.00 |
| amp | 50 % | 50.4 | 67.6 | 67.1 | 1.27e+05 | 8.37e+04 | 2.38e+05 | 37.8 | 52.1 | 26.3 | 52.4 | 26.7 | 26.3 | 25.0 | 35.2 | 25.9 | 0.6 | 6.7 | 6.28 | 0.00 |
| asvd | 20 % | 20.1 | 27.0 | 12.9 | 576.05 | 381.86 | 884.14 | 49.1 | 56.3 | 27.7 | 51.9 | 34.2 | 20.7 | 26.0 | 38.0 | 25.6 | 0.9 | 8.6 | 7.74 | 0.00 |
| asvd | 30 % | 30.1 | 40.3 | 31.3 | 2195.25 | 1368.82 | 3429.45 | 38.0 | 52.9 | 26.6 | 53.6 | 30.4 | 21.3 | 28.6 | 35.9 | 25.1 | 0.8 | 8.6 | 7.64 | 0.00 |
| asvd | 40 % | 40.0 | 53.7 | 50.5 | 9345.07 | 6969.10 | 2.11e+04 | 40.2 | 53.5 | 25.9 | 48.8 | 26.9 | 24.7 | 28.2 | 35.4 | 26.8 | 0.7 | 8.7 | 7.71 | 0.00 |
| asvd | 50 % | 51.0 | 59.9 | 59.8 | 2.39e+04 | 2.27e+04 | 1.92e+04 | 37.8 | 51.4 | 26.4 | 51.5 | 26.0 | 25.9 | 28.4 | 35.3 | 22.9 | 0.6 | 8.8 | 7.78 | 0.00 |
| blockpruner | 20 % | 20.7 | 27.8 | 16.7 | 80.38 | 77.02 | 127.50 | 38.9 | 59.1 | 32.9 | 52.3 | 35.5 | 25.8 | 26.6 | 38.7 | 25.5 | 0.9 | 4.1 | 3.91 | 0.00 |
| blockpruner | 30 % | 31.1 | 41.7 | 37.5 | 207.16 | 194.09 | 312.59 | 44.3 | 55.3 | 30.6 | 51.9 | 32.2 | 23.9 | 32.0 | 38.6 | 26.7 | 0.8 | 3.7 | 3.55 | 0.00 |
| blockpruner | 40 % | 40.4 | 54.2 | 50.0 | 830.46 | 653.45 | 973.60 | 44.8 | 52.5 | 27.8 | 50.9 | 28.5 | 23.2 | 27.0 | 36.4 | 26.7 | 0.7 | 3.0 | 2.85 | 0.00 |
| blockpruner | 50 % | 51.8 | 69.4 | 70.8 | 1809.12 | 1567.47 | 2011.11 | 37.8 | 51.6 | 26.4 | 52.0 | 29.0 | 25.5 | 29.0 | 35.9 | 24.0 | 0.6 | 2.5 | 2.35 | 0.57 |
| cfsp | 20 % | 20.0 | 26.8 | 40.2 | 714.15 | 330.67 | 634.06 | 41.2 | 56.3 | 29.2 | 50.2 | 32.1 | 21.8 | 23.4 | 36.3 | 26.0 | 0.9 | 6.5 | 6.32 | 0.00 |
| cfsp | 30 % | 30.1 | 40.3 | 60.5 | 5149.55 | 3076.66 | 9312.80 | 62.2 | 54.0 | 27.3 | 47.6 | 26.8 | 23.5 | 26.4 | 38.3 | 25.3 | 0.8 | 6.5 | 6.33 | 0.00 |
| cfsp | 40 % | 40.1 | 53.7 | 80.6 | 4.24e+04 | 2.66e+04 | 3.82e+04 | 41.1 | 52.3 | 26.3 | 51.1 | 26.3 | 24.7 | 27.8 | 35.7 | 26.3 | 0.7 | 6.6 | 6.27 | 0.00 |
| cfsp | 50 % | 44.9 | 60.2 | 90.4 | 9.79e+04 | 6.23e+04 | 7.83e+04 | 37.8 | 51.6 | 26.7 | 50.4 | 27.6 | 26.4 | 27.6 | 35.4 | 24.1 | 0.7 | 6.6 | 6.34 | 0.00 |
| depgraph | 20 % | 20.6 | 23.4 | 23.4 | 1596.28 | 1274.34 | 1601.63 | 47.3 | 54.0 | 27.0 | 51.0 | 31.8 | 24.6 | 26.2 | 37.4 | 24.0 | 0.9 | 6.5 | 6.34 | 0.00 |
| depgraph | 30 % | 30.1 | 34.0 | 34.0 | 5722.44 | 5425.02 | 5691.76 | 43.9 | 50.0 | 26.2 | 49.8 | 27.9 | 24.5 | 27.8 | 35.7 | 23.4 | 0.8 | 6.7 | 6.46 | 0.00 |
| depgraph | 40 % | 41.4 | 46.6 | 45.3 | 1.17e+04 | 1.05e+04 | 7274.66 | 37.8 | 50.0 | 26.0 | 49.6 | 27.7 | 24.9 | 28.2 | 34.9 | 22.9 | 0.7 | 6.6 | 5.99 | 0.00 |
| depgraph | 50 % | 50.9 | 56.7 | 55.9 | 3.34e+04 | 2.49e+04 | 3.01e+04 | 39.8 | 49.8 | 26.0 | 50.4 | 25.3 | 23.3 | 26.4 | 34.4 | 26.4 | 0.6 | 6.6 | 6.38 | 0.00 |
| flap | 20 % | 20.0 | 26.8 | 21.0 | 79.06 | 67.08 | 226.90 | 60.6 | 59.7 | 31.6 | 55.3 | 36.7 | 23.0 | 23.8 | 41.5 | 24.9 | 0.9 | 6.9 | 6.41 | 0.00 |
| flap | 30 % | 30.0 | 40.3 | 30.1 | 693.37 | 302.32 | 2281.79 | 39.4 | 55.0 | 26.8 | 51.6 | 30.8 | 21.2 | 23.8 | 35.5 | 23.8 | 0.8 | 6.8 | 6.36 | 0.00 |
| flap | 40 % | 40.0 | 53.6 | 46.5 | 2479.66 | 886.93 | 9683.69 | 37.8 | 53.2 | 25.5 | 50.7 | 25.5 | 23.5 | 24.0 | 34.3 | 24.0 | 0.7 | 6.8 | 6.31 | 0.00 |
| flap | 50 % | 50.0 | 67.0 | 65.1 | 4213.39 | 1533.18 | 2.37e+04 | 37.8 | 52.3 | 25.7 | 49.4 | 26.7 | 23.5 | 26.6 | 34.6 | 24.5 | 0.7 | 6.8 | 6.27 | 0.00 |
| functional_networks | 20 % | 20.0 | 26.8 | 40.2 | 439.93 | 282.42 | 556.64 | 38.6 | 57.1 | 29.2 | 52.6 | 31.3 | 21.7 | 24.8 | 36.5 | 23.8 | 0.9 | 6.6 | 6.30 | 0.16 |
| functional_networks | 30 % | 30.0 | 40.2 | 60.4 | 6971.74 | 2801.56 | 4816.02 | 37.8 | 51.9 | 27.0 | 49.0 | 29.8 | 23.6 | 27.4 | 35.2 | 23.1 | 0.8 | 6.7 | 6.27 | 0.16 |
| functional_networks | 40 % | 39.3 | 52.7 | 79.1 | 1.39e+04 | 8052.81 | 1.99e+04 | 37.8 | 52.7 | 26.6 | 49.9 | 28.2 | 24.7 | 28.8 | 35.5 | 23.3 | 0.7 | 6.4 | 6.21 | 0.16 |
| functional_networks | 50 % | 39.3 | 52.7 | 79.1 | 1.39e+04 | 8055.17 | 2e+04 | 37.8 | 52.2 | 26.6 | 48.1 | 28.6 | 25.3 | 28.8 | 35.3 | 23.2 | 0.7 | 6.4 | 6.21 | 0.18 |
| grasprune | 20 % | 20.1 | 26.9 | 21.2 | 39.20 | 40.64 | 67.93 | 60.1 | 61.9 | 32.3 | 51.9 | 40.2 | 22.9 | 25.6 | 42.1 | 24.9 | 0.9 | 6.9 | 6.34 | 0.02 |
| grasprune | 30 % | 30.0 | 40.2 | 35.5 | 65.93 | 59.27 | 99.80 | 61.9 | 58.1 | 30.0 | 51.8 | 39.9 | 23.7 | 25.0 | 41.5 | 25.9 | 0.8 | 6.8 | 6.32 | 0.02 |
| grasprune | 40 % | 40.0 | 53.6 | 46.6 | 106.83 | 83.45 | 150.67 | 47.6 | 56.7 | 27.7 | 50.9 | 35.0 | 22.1 | 25.2 | 37.9 | 23.8 | 0.7 | 6.8 | 6.31 | 0.02 |
| grasprune | 50 % | 50.0 | 67.1 | 61.8 | 160.51 | 127.43 | 212.93 | 59.2 | 57.0 | 27.2 | 51.4 | 31.6 | 22.0 | 25.6 | 39.1 | 26.4 | 0.7 | 6.8 | 6.32 | 0.03 |
| llm_pruner | 20 % | 19.2 | 25.7 | 26.8 | 179.91 | 146.99 | 188.71 | 52.4 | 57.7 | 30.2 | 51.1 | 36.8 | 23.0 | 24.6 | 39.4 | 23.6 | 0.9 | 6.7 | 6.30 | 0.00 |
| llm_pruner | 30 % | 29.3 | 39.3 | 40.2 | 757.69 | 391.26 | 943.20 | 58.1 | 53.7 | 27.7 | 52.3 | 28.9 | 23.0 | 26.4 | 38.6 | 22.9 | 0.8 | 6.6 | 6.34 | 0.00 |
| llm_pruner | 40 % | 39.5 | 52.9 | 53.6 | 4169.50 | 1920.56 | 4585.79 | 51.0 | 53.5 | 26.2 | 49.5 | 28.5 | 23.0 | 25.0 | 36.7 | 22.9 | 0.7 | 6.7 | 6.30 | 0.00 |
| llm_pruner | 50 % | 49.6 | 66.6 | 67.1 | 9465.73 | 3965.53 | 7402.79 | 37.8 | 51.8 | 25.9 | 50.1 | 28.2 | 24.0 | 27.4 | 35.0 | 22.9 | 0.7 | 6.6 | 6.29 | 0.00 |
| llm_surgeon | 20 % | 0.0 | 0.0 | 0.0 | 24.04 | 26.53 | 41.01 | 51.6 | 64.9 | 37.5 | 51.9 | 46.8 | 23.5 | 28.2 | 43.5 | 26.3 | 1.7 | 6.7 | 6.51 | 0.65 |
| llm_surgeon | 30 % | 0.0 | 0.0 | 0.0 | 31.10 | 31.96 | 53.63 | 60.7 | 62.6 | 35.0 | 52.8 | 45.2 | 23.0 | 29.8 | 44.2 | 25.9 | 1.7 | 6.7 | 6.51 | 0.65 |
| llm_surgeon | 40 % | 0.0 | 0.0 | 0.0 | 58.56 | 48.55 | 79.17 | 61.1 | 58.9 | 31.6 | 52.6 | 39.4 | 21.9 | 26.0 | 41.7 | 25.0 | 1.7 | 6.7 | 6.51 | 0.62 |
| llm_surgeon | 50 % | 0.0 | 0.0 | 0.0 | 95.01 | 75.67 | 117.02 | 60.6 | 57.2 | 29.8 | 51.9 | 38.0 | 20.3 | 25.6 | 40.5 | 25.5 | 1.7 | 6.7 | 6.51 | 0.62 |
| mag_sp | 20 % | 18.3 | 24.5 | 25.0 | 3629.55 | 1844.24 | 3383.38 | 40.7 | 53.4 | 26.6 | 50.8 | 29.6 | 24.0 | 22.4 | 35.4 | 22.9 | 0.9 | 6.7 | 6.34 | 0.00 |
| mag_sp | 30 % | 27.8 | 37.3 | 37.7 | 3.65e+04 | 1.48e+04 | 3.2e+04 | 37.8 | 51.4 | 25.9 | 50.1 | 26.0 | 25.3 | 28.4 | 35.0 | 22.9 | 0.8 | 6.8 | 6.33 | 0.00 |
| mag_sp | 40 % | 37.5 | 50.3 | 51.2 | 5.47e+05 | 1.22e+05 | 3.1e+05 | 37.8 | 50.9 | 26.2 | 49.9 | 27.4 | 25.2 | 26.8 | 34.9 | 22.9 | 0.8 | 6.8 | 6.28 | 0.00 |
| mag_sp | 50 % | 47.7 | 64.0 | 65.4 | 4.13e+05 | 5.73e+05 | 6.21e+04 | 37.8 | 50.9 | 26.9 | 49.7 | 26.9 | 23.8 | 28.8 | 35.0 | 23.0 | 0.7 | 6.8 | 6.33 | 0.00 |
| mka | 20 % | 18.6 | 25.0 | 25.0 | 195.50 | 176.65 | 225.08 | 61.7 | 58.7 | 32.1 | 50.9 | 37.4 | 24.5 | 27.6 | 41.8 | 23.1 | 0.9 | 5.0 | 4.91 | 0.00 |
| mka | 30 % | 31.1 | 41.7 | 41.7 | 1348.11 | 732.64 | 1580.77 | 62.2 | 54.6 | 30.0 | 50.4 | 29.9 | 26.6 | 29.0 | 40.4 | 25.6 | 0.8 | 4.0 | 3.82 | 0.00 |
| mka | 40 % | 40.4 | 54.2 | 54.2 | 6250.11 | 2923.97 | 7066.29 | 62.2 | 53.4 | 27.5 | 48.9 | 28.3 | 27.7 | 28.0 | 39.4 | 23.1 | 0.7 | 3.2 | 3.04 | 0.00 |
| mka | 50 % | 49.7 | 66.7 | 66.7 | 1.77e+04 | 6496.27 | 2.43e+04 | 62.2 | 53.0 | 26.4 | 48.9 | 27.9 | 27.5 | 28.0 | 39.1 | 23.0 | 0.7 | 2.4 | 2.31 | 0.00 |
| nirvana | 20 % | 20.6 | 27.6 | 27.6 | 5.38e+04 | 2.56e+04 | 3e+04 | 39.3 | 52.3 | 26.4 | 50.2 | 25.5 | 26.1 | 29.6 | 35.6 | 24.0 | 0.9 | 6.7 | 6.41 | 0.00 |
| nirvana | 30 % | 30.1 | 40.4 | 40.4 | 5.12e+04 | 3.19e+04 | 2.77e+04 | 37.8 | 50.5 | 25.7 | 51.8 | 25.0 | 26.3 | 29.4 | 35.2 | 24.7 | 0.8 | 6.6 | 6.34 | 0.00 |
| nirvana | 40 % | 40.1 | 53.7 | 53.7 | 2.75e+04 | 1.98e+04 | 3.72e+04 | 37.8 | 50.2 | 25.6 | 49.8 | 26.6 | 26.7 | 29.2 | 35.1 | 25.7 | 0.7 | 6.8 | 6.42 | 0.00 |
| nirvana | 50 % | 49.8 | 66.7 | 67.2 | 3.64e+04 | 3.61e+04 | 3.61e+04 | 37.8 | 51.8 | 25.4 | 48.9 | 26.4 | 24.8 | 27.6 | 34.7 | 23.6 | 0.7 | 6.5 | 6.32 | 0.00 |
| osscar | 20 % | 21.1 | 28.3 | 26.8 | 33.16 | 32.96 | 72.07 | 58.8 | 60.4 | 33.5 | 52.3 | 36.0 | 23.5 | 26.2 | 41.5 | 26.1 | 0.9 | 6.8 | 6.25 | 0.00 |
| osscar | 30 % | 30.9 | 41.4 | 40.2 | 51.58 | 50.57 | 110.21 | 58.6 | 58.8 | 30.3 | 52.2 | 36.2 | 23.0 | 23.8 | 40.4 | 26.3 | 0.8 | 6.7 | 6.39 | 0.00 |
| osscar | 40 % | 40.6 | 54.5 | 53.6 | 94.91 | 89.23 | 280.04 | 47.6 | 55.5 | 28.4 | 49.7 | 31.7 | 23.4 | 25.2 | 37.4 | 25.9 | 0.7 | 6.8 | 6.28 | 0.01 |
| osscar | 50 % | 50.4 | 67.6 | 67.0 | 189.39 | 169.91 | 361.29 | 39.1 | 53.6 | 27.7 | 48.1 | 29.7 | 21.8 | 26.2 | 35.2 | 25.5 | 0.6 | 6.8 | 6.27 | 0.01 |
| ppm | 20 % | 20.2 | 27.1 | 40.6 | 7665.26 | 5291.61 | 8884.34 | 37.9 | 51.5 | 26.4 | 50.4 | 27.7 | 24.6 | 26.4 | 35.0 | 23.0 | 0.9 | 6.6 | 6.41 | 0.00 |
| ppm | 30 % | 31.1 | 41.6 | 62.5 | 3.74e+05 | 1.92e+05 | 3.8e+05 | 38.2 | 52.3 | 26.1 | 51.0 | 26.5 | 24.7 | 27.0 | 35.1 | 25.5 | 0.8 | 6.5 | 6.30 | 0.00 |
| ppm | 40 % | 40.4 | 54.1 | 81.2 | 5.11e+05 | 5.55e+05 | 6.29e+05 | 48.2 | 51.9 | 26.1 | 51.4 | 26.2 | 24.3 | 27.0 | 36.4 | 23.8 | 0.7 | 6.6 | 6.38 | 0.00 |
| ppm | 50 % | 45.0 | 60.4 | 90.6 | 2.53e+05 | 2.14e+05 | 1.46e+05 | 59.6 | 52.1 | 26.3 | 49.7 | 26.2 | 26.6 | 29.0 | 38.5 | 23.2 | 0.7 | 6.5 | 6.26 | 0.00 |
| prunenet | 20 % | 20.0 | 26.8 | 40.3 | 3696.41 | 3720.92 | 1.01e+04 | 38.1 | 53.3 | 27.4 | 50.8 | 29.1 | 22.9 | 26.2 | 35.4 | 23.0 | 0.9 | 6.7 | 6.27 | 0.12 |
| prunenet | 30 % | 30.0 | 40.2 | 60.4 | 1.9e+04 | 1.24e+04 | 1.48e+04 | 37.8 | 52.4 | 25.8 | 49.5 | 27.5 | 25.3 | 26.8 | 35.0 | 23.2 | 0.8 | 6.6 | 6.24 | 0.07 |
| prunenet | 40 % | 40.0 | 53.6 | 80.5 | 3.5e+04 | 3.15e+04 | 4.49e+04 | 37.8 | 52.1 | 26.4 | 49.9 | 27.7 | 25.5 | 29.4 | 35.5 | 23.9 | 0.7 | 6.6 | 6.24 | 0.06 |
| prunenet | 50 % | 44.7 | 60.0 | 90.0 | 1.26e+05 | 1.07e+05 | 1.12e+05 | 37.8 | 51.8 | 26.6 | 49.2 | 27.0 | 26.2 | 29.0 | 35.4 | 24.6 | 0.7 | 6.6 | 6.24 | 0.02 |
| shortened_llm | 20 % | 18.6 | 25.0 | 25.0 | 116.13 | 99.71 | 150.91 | 52.2 | 59.1 | 33.0 | 51.9 | 39.6 | 23.3 | 29.8 | 41.3 | 24.5 | 0.9 | 5.0 | 4.91 | 0.00 |
| shortened_llm | 30 % | 31.1 | 41.7 | 41.7 | 1196.93 | 783.76 | 1299.66 | 40.5 | 54.7 | 28.3 | 50.9 | 31.0 | 23.0 | 27.0 | 36.5 | 25.2 | 0.8 | 4.0 | 3.82 | 0.00 |
| shortened_llm | 40 % | 40.4 | 54.2 | 54.2 | 2115.12 | 1654.77 | 3187.70 | 38.3 | 54.0 | 27.4 | 50.0 | 31.0 | 24.3 | 27.2 | 36.0 | 25.6 | 0.7 | 3.2 | 3.04 | 0.00 |
| shortened_llm | 50 % | 49.7 | 66.7 | 66.7 | 5180.26 | 4222.88 | 6672.72 | 37.8 | 52.8 | 25.3 | 50.5 | 26.9 | 25.0 | 28.6 | 35.3 | 25.3 | 0.7 | 2.4 | 2.31 | 0.00 |
| sleb | 20 % | 18.6 | 25.0 | 25.0 | 68.55 | 71.21 | 111.71 | 43.0 | 61.3 | 35.0 | 51.3 | 41.0 | 23.8 | 26.4 | 40.3 | 26.5 | 0.9 | 5.0 | 4.91 | 0.00 |
| sleb | 30 % | 31.1 | 41.7 | 41.7 | 398.37 | 320.76 | 400.06 | 49.5 | 56.5 | 29.8 | 49.3 | 32.7 | 22.5 | 27.4 | 38.2 | 26.1 | 0.8 | 4.0 | 3.82 | 0.00 |
| sleb | 40 % | 40.4 | 54.2 | 54.2 | 1200.94 | 1352.09 | 1314.85 | 41.3 | 54.1 | 27.0 | 49.4 | 27.8 | 24.7 | 30.4 | 36.4 | 26.1 | 0.7 | 3.2 | 3.04 | 0.00 |
| sleb | 50 % | 49.7 | 66.7 | 66.7 | 3006.81 | 2216.08 | 3382.64 | 38.4 | 51.5 | 26.0 | 49.6 | 28.5 | 24.3 | 30.6 | 35.6 | 23.2 | 0.7 | 2.4 | 2.31 | 0.01 |
| slicegpt | 20 % | 19.4 | 21.6 | 26.0 | 111.11 | 62.89 | 164.32 | 59.9 | 59.8 | 33.7 | 50.4 | 42.2 | 23.8 | 25.4 | 42.2 | 24.9 | 0.9 | 8.2 | 8.00 | 0.01 |
| slicegpt | 30 % | 29.8 | 33.5 | 36.7 | 555.74 | 328.87 | 1102.48 | 60.5 | 53.3 | 28.0 | 52.2 | 31.6 | 22.4 | 27.0 | 39.3 | 23.2 | 0.8 | 8.1 | 7.95 | 0.01 |
| slicegpt | 40 % | 39.2 | 44.5 | 46.6 | 873.51 | 500.11 | 1485.61 | 60.2 | 52.9 | 27.7 | 50.4 | 30.1 | 22.8 | 25.2 | 38.5 | 23.2 | 0.7 | 8.1 | 7.95 | 0.01 |
| slicegpt | 50 % | 49.2 | 56.0 | 57.3 | 1351.60 | 750.13 | 1874.87 | 57.7 | 51.7 | 26.9 | 51.2 | 29.2 | 23.9 | 27.4 | 38.3 | 23.0 | 0.7 | 8.1 | 7.78 | 0.01 |
| sparsegpt | 20 % | 0.0 | 0.0 | 0.0 | 19.44 | 23.91 | 35.23 | 55.7 | 65.8 | 39.7 | 53.9 | 49.9 | 24.9 | 28.4 | 45.5 | 26.0 | 1.1 | 6.4 | 6.21 | 0.01 |
| sparsegpt | 30 % | 0.0 | 0.0 | 0.0 | 26.48 | 30.28 | 46.18 | 49.5 | 65.5 | 38.3 | 52.7 | 47.3 | 25.7 | 29.0 | 44.0 | 25.7 | 1.1 | 6.4 | 6.21 | 0.01 |
| sparsegpt | 40 % | 0.0 | 0.0 | 0.0 | 41.00 | 41.62 | 63.87 | 54.1 | 64.4 | 36.1 | 52.8 | 44.4 | 24.7 | 28.0 | 43.5 | 25.5 | 1.1 | 6.4 | 6.21 | 0.01 |
| sparsegpt | 50 % | 0.0 | 0.0 | 0.0 | 74.89 | 73.21 | 109.50 | 58.6 | 59.9 | 33.2 | 50.3 | 40.4 | 23.1 | 27.2 | 41.8 | 24.8 | 1.1 | 6.4 | 6.21 | 0.01 |
| svd_llm | 20 % | 20.0 | 26.9 | 26.9 | 119.96 | 90.31 | 294.18 | 49.1 | 58.2 | 30.4 | 51.5 | 37.9 | 21.6 | 26.0 | 39.2 | 26.0 | 0.9 | 8.7 | 7.72 | 0.01 |
| svd_llm | 30 % | 30.1 | 40.3 | 40.3 | 373.29 | 194.43 | 954.97 | 54.2 | 55.4 | 28.5 | 50.4 | 32.1 | 22.4 | 25.6 | 38.4 | 24.8 | 0.8 | 8.8 | 7.75 | 0.01 |
| svd_llm | 40 % | 40.0 | 53.7 | 53.7 | 1315.65 | 504.01 | 2447.56 | 47.9 | 54.0 | 27.2 | 51.4 | 30.1 | 22.5 | 27.0 | 37.2 | 24.5 | 0.7 | 8.4 | 7.64 | 0.01 |
| svd_llm | 50 % | 50.0 | 67.1 | 67.1 | 4773.55 | 1483.65 | 5266.29 | 38.0 | 51.7 | 26.6 | 50.0 | 28.7 | 22.3 | 25.0 | 34.6 | 25.4 | 0.6 | 8.7 | 8.24 | 0.01 |
| wanda | 20 % | 0.0 | 0.0 | 0.0 | 19.13 | 23.86 | 34.75 | 56.7 | 66.4 | 39.1 | 51.2 | 50.1 | 25.9 | 28.6 | 45.4 | 26.9 | 1.1 | 6.4 | 6.21 | 0.00 |
| wanda | 30 % | 0.0 | 0.0 | 0.0 | 24.60 | 29.50 | 43.70 | 55.8 | 64.6 | 38.1 | 53.3 | 47.6 | 24.7 | 28.2 | 44.6 | 26.4 | 1.1 | 6.4 | 6.21 | 0.00 |
| wanda | 40 % | 0.0 | 0.0 | 0.0 | 40.44 | 43.46 | 67.40 | 58.6 | 63.8 | 36.0 | 53.3 | 44.1 | 26.0 | 29.6 | 44.5 | 26.5 | 1.1 | 6.4 | 6.21 | 0.00 |
| wanda | 50 % | 0.0 | 0.0 | 0.0 | 106.31 | 105.39 | 184.23 | 60.3 | 59.9 | 32.4 | 50.3 | 36.7 | 23.0 | 26.8 | 41.4 | 25.8 | 1.1 | 6.4 | 6.21 | 0.00 |
| wanda_sp | 20 % | 19.5 | 26.2 | 26.8 | 1875.57 | 929.30 | 2843.85 | 37.9 | 54.2 | 27.1 | 51.0 | 28.4 | 22.9 | 26.4 | 35.4 | 24.2 | 0.9 | 6.7 | 6.28 | 0.00 |
| wanda_sp | 30 % | 29.3 | 39.3 | 40.2 | 1.46e+04 | 1.19e+04 | 1.39e+04 | 42.3 | 52.7 | 26.3 | 51.1 | 27.3 | 24.8 | 27.2 | 35.9 | 25.5 | 0.8 | 6.7 | 6.28 | 0.00 |
| wanda_sp | 40 % | 39.1 | 52.4 | 53.6 | 4.23e+04 | 3.49e+04 | 6.05e+04 | 38.0 | 51.3 | 26.5 | 48.5 | 27.1 | 27.2 | 28.6 | 35.3 | 25.5 | 0.7 | 6.6 | 6.26 | 0.00 |
| wanda_sp | 50 % | 48.8 | 65.5 | 67.0 | 6.41e+04 | 5.27e+04 | 7.63e+04 | 37.8 | 51.9 | 26.1 | 49.3 | 26.2 | 24.2 | 26.6 | 34.6 | 25.5 | 0.7 | 6.7 | 6.29 | 0.00 |

#### Tabla 2 — solo FFN — llama2-7b

| método | ratio | % elim. total | % elim. sin emb. | % elim. FFN | PPL Wiki2 | PPL C4 | PPL PTB | boolq | piqa | hellaswag | winogrande | arc_easy | arc_challenge | openbookqa | media ZS | MMLU | mem. pico GB | prefill ms | decode ms/tok | compresión h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | 0 | 0.0 | 0.0 | 0.0 | 5.47 | 7.27 | 32.92 | 77.8 | 78.8 | 76.0 | 69.2 | 76.3 | 46.2 | 44.0 | 66.9 | 45.7 | 13.7 | 19.8 | 10.37 | 0.00 |
| amp | 20 % | 12.7 | 13.2 | 19.8 | 7.13 | 9.06 | 60.48 | 73.1 | 76.3 | 71.8 | 67.6 | 72.1 | 42.7 | 39.4 | 63.3 | 41.0 | 12.0 | 18.8 | 10.09 | 0.00 |
| amp | 30 % | 19.4 | 20.2 | 30.2 | 9.95 | 11.60 | 110.69 | 70.9 | 72.7 | 65.5 | 63.6 | 66.0 | 38.0 | 36.4 | 59.0 | 36.1 | 11.1 | 18.1 | 10.37 | 0.00 |
| amp | 40 % | 25.4 | 26.4 | 39.5 | 14.91 | 16.76 | 213.21 | 67.2 | 67.3 | 55.9 | 63.1 | 56.5 | 33.6 | 31.4 | 53.6 | 31.0 | 10.3 | 17.5 | 10.42 | 0.00 |
| amp | 50 % | 32.1 | 33.4 | 50.0 | 27.42 | 31.99 | 395.96 | 54.2 | 61.7 | 43.8 | 56.4 | 42.1 | 26.9 | 30.8 | 45.1 | 28.0 | 9.4 | 16.8 | 10.51 | 0.00 |
| cfsp | 20 % | 12.7 | 13.2 | 19.8 | 6.63 | 8.67 | 43.79 | 71.7 | 77.8 | 73.3 | 68.2 | 74.0 | 44.0 | 40.8 | 64.3 | 42.6 | 12.0 | 18.8 | 10.09 | 0.01 |
| cfsp | 30 % | 19.4 | 20.2 | 30.2 | 7.89 | 10.14 | 58.33 | 69.5 | 75.6 | 69.7 | 65.4 | 68.9 | 39.8 | 39.8 | 61.3 | 38.7 | 11.1 | 18.1 | 10.37 | 0.01 |
| cfsp | 40 % | 25.4 | 26.4 | 39.5 | 9.99 | 12.30 | 89.91 | 69.2 | 72.5 | 64.9 | 63.7 | 63.1 | 36.3 | 40.2 | 58.6 | 34.5 | 10.3 | 17.5 | 10.42 | 0.01 |
| cfsp | 50 % | 32.1 | 33.4 | 50.0 | 14.63 | 17.00 | 201.47 | 66.9 | 68.8 | 55.9 | 61.8 | 53.2 | 30.8 | 36.0 | 53.3 | 26.8 | 9.4 | 16.8 | 10.51 | 0.01 |
| depgraph | 20 % | 12.7 | 13.2 | 19.8 | 24.88 | 29.97 | 7901.07 | 61.5 | 69.8 | 49.3 | 58.0 | 52.9 | 31.7 | 32.0 | 50.8 | 25.9 | 12.0 | 18.8 | 10.09 | 0.00 |
| depgraph | 30 % | 19.4 | 20.2 | 30.2 | 60.32 | 60.87 | 1.13e+04 | 53.1 | 64.0 | 40.8 | 53.0 | 45.3 | 28.3 | 29.6 | 44.9 | 26.0 | 11.1 | 18.1 | 10.37 | 0.00 |
| depgraph | 40 % | 25.4 | 26.4 | 39.5 | 275.26 | 190.56 | 1.12e+04 | 52.0 | 59.1 | 34.0 | 55.2 | 38.5 | 24.8 | 28.6 | 41.7 | 26.7 | 10.3 | 17.5 | 10.42 | 0.00 |
| depgraph | 50 % | 32.1 | 33.4 | 50.0 | 658.43 | 560.33 | 7848.12 | 46.1 | 53.6 | 29.8 | 50.7 | 29.9 | 26.5 | 24.2 | 37.3 | 25.9 | 9.4 | 16.8 | 10.51 | 0.00 |
| flap | 20 % | 12.7 | 13.2 | 19.8 | 6.67 | 8.71 | 46.48 | 71.6 | 77.9 | 73.4 | 67.9 | 72.3 | 43.8 | 40.4 | 63.9 | 43.0 | 12.0 | 18.8 | 10.95 | 0.00 |
| flap | 30 % | 19.4 | 20.2 | 30.2 | 7.83 | 10.07 | 60.62 | 68.8 | 75.9 | 70.2 | 67.4 | 68.7 | 38.5 | 39.0 | 61.2 | 38.7 | 11.1 | 18.1 | 10.66 | 0.00 |
| flap | 40 % | 25.4 | 26.4 | 39.5 | 9.66 | 11.97 | 97.59 | 68.3 | 72.7 | 66.1 | 65.7 | 63.7 | 35.6 | 38.4 | 58.6 | 35.4 | 10.3 | 17.8 | 10.39 | 0.00 |
| flap | 50 % | 32.1 | 33.4 | 50.0 | 13.43 | 15.74 | 213.43 | 68.0 | 68.0 | 58.3 | 63.6 | 54.9 | 31.1 | 35.0 | 54.1 | 29.6 | 9.4 | 16.8 | 10.57 | 0.00 |
| functional_networks | 20 % | 12.7 | 13.2 | 19.8 | 6.99 | 9.52 | 55.98 | 68.3 | 76.3 | 69.8 | 66.1 | 68.8 | 39.2 | 39.4 | 61.1 | 36.5 | 12.0 | 18.8 | 10.09 | 1.05 |
| functional_networks | 30 % | 19.4 | 20.2 | 30.2 | 9.17 | 12.54 | 108.29 | 65.2 | 72.9 | 63.5 | 62.6 | 62.6 | 33.9 | 36.8 | 56.8 | 32.2 | 11.1 | 18.1 | 10.37 | 1.21 |
| functional_networks | 40 % | 25.4 | 26.4 | 39.5 | 13.27 | 18.25 | 221.48 | 65.0 | 68.8 | 54.2 | 61.2 | 52.8 | 29.7 | 32.0 | 52.0 | 29.0 | 10.3 | 17.5 | 10.42 | 1.18 |
| functional_networks | 50 % | 32.1 | 33.4 | 50.0 | 23.35 | 30.75 | 461.22 | 61.0 | 62.6 | 43.9 | 57.5 | 43.8 | 25.1 | 29.8 | 46.3 | 27.9 | 9.4 | 16.8 | 10.51 | 1.17 |
| llm_pruner | 20 % | 12.7 | 13.2 | 19.8 | 7.61 | 9.85 | 73.79 | 69.6 | 76.4 | 70.3 | 66.0 | 69.5 | 40.4 | 40.4 | 61.8 | 35.4 | 12.0 | 18.8 | 10.09 | 0.00 |
| llm_pruner | 30 % | 19.4 | 20.2 | 30.2 | 11.37 | 13.87 | 173.10 | 67.1 | 73.2 | 64.6 | 63.0 | 64.1 | 36.9 | 36.6 | 57.9 | 29.1 | 11.1 | 18.1 | 10.37 | 0.00 |
| llm_pruner | 40 % | 25.4 | 26.4 | 39.5 | 19.29 | 22.74 | 324.53 | 66.1 | 69.6 | 54.4 | 60.1 | 57.0 | 31.1 | 33.0 | 53.1 | 28.0 | 10.3 | 17.5 | 10.42 | 0.00 |
| llm_pruner | 50 % | 32.1 | 33.4 | 50.0 | 46.34 | 49.35 | 777.62 | 60.6 | 60.7 | 39.4 | 54.2 | 44.0 | 27.1 | 28.0 | 44.9 | 26.8 | 9.4 | 16.8 | 10.51 | 0.00 |
| mag_sp | 20 % | 12.7 | 13.2 | 19.8 | 1.02e+04 | 8942.04 | 1.63e+04 | 58.5 | 53.8 | 28.7 | 47.0 | 28.8 | 25.7 | 25.2 | 38.2 | 26.6 | 12.0 | 18.8 | 10.09 | 0.00 |
| mag_sp | 30 % | 19.4 | 20.2 | 30.2 | 2.33e+04 | 1.94e+04 | 1.54e+04 | 60.4 | 49.7 | 26.7 | 50.0 | 27.2 | 26.8 | 27.2 | 38.3 | 24.9 | 11.1 | 18.1 | 10.37 | 0.00 |
| mag_sp | 40 % | 25.4 | 26.4 | 39.5 | 3.51e+04 | 2.82e+04 | 1.79e+04 | 57.4 | 48.7 | 26.7 | 49.1 | 25.3 | 28.4 | 28.8 | 37.8 | 26.7 | 10.3 | 17.5 | 10.42 | 0.00 |
| mag_sp | 50 % | 32.1 | 33.4 | 50.0 | 3.25e+04 | 2.84e+04 | 2.04e+04 | 53.6 | 50.0 | 26.0 | 49.0 | 26.0 | 28.2 | 27.2 | 37.1 | 26.0 | 9.4 | 16.8 | 10.51 | 0.00 |
| magnitude | 20 % | 12.7 | 13.2 | 19.8 | 25.48 | 30.39 | 7956.97 | 61.3 | 69.7 | 49.4 | 58.1 | 53.5 | 32.3 | 32.2 | 50.9 | 26.4 | 12.0 | 19.0 | 10.24 | 0.00 |
| magnitude | 30 % | 19.4 | 20.2 | 30.2 | 62.27 | 60.64 | 1.09e+04 | 51.7 | 64.4 | 40.3 | 52.6 | 45.4 | 28.9 | 29.6 | 44.7 | 25.7 | 11.1 | 18.1 | 10.37 | 0.00 |
| magnitude | 40 % | 25.4 | 26.4 | 39.5 | 262.06 | 189.51 | 1.08e+04 | 53.5 | 58.4 | 33.7 | 54.8 | 38.5 | 25.1 | 28.0 | 41.7 | 26.7 | 10.3 | 17.5 | 10.53 | 0.00 |
| magnitude | 50 % | 32.1 | 33.4 | 50.0 | 708.63 | 577.54 | 7518.38 | 45.1 | 54.2 | 29.9 | 49.9 | 30.7 | 26.1 | 25.2 | 37.3 | 26.1 | 9.4 | 16.4 | 10.25 | 0.00 |
| magnitude_ls | 20 % | 12.7 | 13.2 | 19.8 | 8.32 | 10.22 | 408.80 | 71.8 | 76.9 | 69.4 | 65.6 | 68.9 | 43.5 | 39.6 | 62.3 | 33.0 | 12.0 | 18.8 | 10.09 | 0.08 |
| magnitude_ls | 30 % | 19.4 | 20.2 | 30.2 | 10.57 | 12.43 | 590.21 | 69.1 | 75.1 | 65.0 | 64.5 | 66.0 | 38.5 | 37.6 | 59.4 | 27.1 | 11.1 | 18.1 | 10.37 | 0.06 |
| magnitude_ls | 40 % | 25.4 | 26.4 | 39.5 | 14.79 | 16.19 | 780.69 | 64.0 | 71.7 | 59.4 | 61.5 | 60.0 | 33.4 | 36.0 | 55.1 | 25.8 | 10.3 | 17.5 | 10.42 | 0.05 |
| magnitude_ls | 50 % | 32.1 | 33.4 | 50.0 | 23.50 | 25.46 | 880.27 | 60.1 | 64.9 | 50.0 | 59.5 | 52.5 | 29.4 | 31.6 | 49.7 | 25.5 | 9.4 | 16.8 | 10.51 | 0.05 |
| model_folding | 20 % | 12.7 | 13.2 | 19.8 | 19.70 | 24.03 | 1.31e+05 | 42.2 | 72.1 | 54.1 | 60.0 | 59.9 | 32.6 | 33.4 | 50.6 | 26.6 | 12.0 | 18.8 | 10.09 | 2.23 |
| model_folding | 30 % | 19.4 | 20.2 | 30.2 | 40.56 | 44.85 | 1.21e+05 | 39.8 | 65.9 | 43.9 | 53.9 | 48.9 | 28.2 | 29.6 | 44.3 | 25.6 | 11.1 | 18.1 | 10.37 | 2.24 |
| model_folding | 40 % | 25.4 | 26.4 | 39.5 | 116.37 | 120.95 | 7.43e+04 | 40.3 | 58.8 | 34.4 | 50.9 | 38.3 | 24.4 | 26.4 | 39.1 | 24.8 | 10.3 | 17.5 | 10.42 | 2.24 |
| model_folding | 50 % | 32.1 | 33.4 | 50.0 | 475.32 | 371.57 | 3.62e+04 | 40.4 | 54.2 | 28.1 | 50.2 | 30.7 | 26.0 | 26.2 | 36.5 | 24.0 | 9.4 | 16.8 | 10.51 | 2.20 |
| nirvana | 20 % | 12.7 | 13.2 | 19.8 | 6.81 | 9.13 | 63.82 | 70.2 | 76.9 | 70.1 | 68.7 | 71.1 | 39.3 | 40.0 | 62.3 | 36.2 | 12.0 | 18.8 | 10.09 | 0.00 |
| nirvana | 30 % | 19.4 | 20.2 | 30.2 | 8.68 | 11.45 | 125.52 | 69.0 | 74.4 | 63.8 | 62.9 | 65.2 | 37.0 | 36.4 | 58.4 | 30.7 | 11.1 | 18.1 | 10.37 | 0.00 |
| nirvana | 40 % | 25.4 | 26.4 | 39.5 | 12.24 | 16.07 | 249.94 | 66.9 | 69.6 | 54.8 | 59.0 | 56.8 | 30.9 | 33.4 | 53.0 | 27.6 | 10.3 | 17.5 | 10.42 | 0.00 |
| nirvana | 50 % | 32.1 | 33.4 | 50.0 | 22.71 | 28.79 | 519.16 | 58.4 | 63.2 | 42.2 | 55.2 | 47.1 | 24.7 | 28.8 | 45.6 | 28.1 | 9.4 | 16.8 | 10.51 | 0.00 |
| osscar | 20 % | 12.7 | 13.2 | 19.8 | 6.86 | 8.78 | 276.81 | 73.5 | 77.5 | 71.9 | 69.1 | 73.3 | 42.1 | 41.0 | 64.1 | 42.3 | 12.0 | 18.8 | 10.09 | 0.03 |
| osscar | 30 % | 19.4 | 20.2 | 30.2 | 8.15 | 10.09 | 164.90 | 71.7 | 75.3 | 68.2 | 67.2 | 69.9 | 39.5 | 40.2 | 61.7 | 39.3 | 11.1 | 18.1 | 10.37 | 0.03 |
| osscar | 40 % | 25.4 | 26.4 | 39.5 | 10.71 | 11.91 | 200.13 | 71.1 | 72.5 | 63.7 | 67.0 | 64.5 | 34.9 | 38.4 | 58.9 | 34.7 | 10.3 | 17.5 | 10.42 | 0.03 |
| osscar | 50 % | 32.1 | 33.4 | 50.0 | 15.32 | 15.47 | 247.68 | 67.8 | 68.7 | 56.4 | 64.3 | 59.3 | 31.2 | 35.6 | 54.8 | 30.1 | 9.4 | 16.8 | 10.51 | 0.04 |
| ppm | 20 % | 12.7 | 13.2 | 19.8 | 7.19 | 10.01 | 113.92 | 71.8 | 75.8 | 69.7 | 64.9 | 68.0 | 38.2 | 38.4 | 61.0 | 36.1 | 12.0 | 18.8 | 10.09 | 0.00 |
| ppm | 30 % | 19.4 | 20.2 | 30.2 | 9.73 | 14.09 | 260.89 | 61.9 | 72.3 | 63.7 | 60.8 | 61.6 | 35.1 | 34.8 | 55.7 | 31.4 | 11.1 | 18.1 | 10.37 | 0.00 |
| ppm | 40 % | 25.4 | 26.4 | 39.5 | 16.52 | 23.84 | 528.82 | 54.7 | 67.5 | 53.1 | 58.3 | 52.8 | 30.0 | 34.0 | 50.1 | 27.2 | 10.3 | 17.5 | 10.42 | 0.00 |
| ppm | 50 % | 32.1 | 33.4 | 50.0 | 37.35 | 56.43 | 910.07 | 48.4 | 61.5 | 38.9 | 53.9 | 41.3 | 26.7 | 30.0 | 43.0 | 26.2 | 9.4 | 16.8 | 10.51 | 0.00 |
| prunenet | 20 % | 12.7 | 13.2 | 19.8 | 15.96 | 14.19 | 306.42 | 69.4 | 74.0 | 64.8 | 62.4 | 62.7 | 33.6 | 34.4 | 57.3 | 32.2 | 12.0 | 18.8 | 10.09 | 1.32 |
| prunenet | 30 % | 19.4 | 20.2 | 30.2 | 54.19 | 47.10 | 784.50 | 47.4 | 69.0 | 54.9 | 55.7 | 51.7 | 31.1 | 30.8 | 48.7 | 28.3 | 11.1 | 18.1 | 10.37 | 2.31 |
| prunenet | 40 % | 25.4 | 26.4 | 39.5 | 171.83 | 183.27 | 1573.73 | 54.0 | 61.4 | 40.9 | 51.0 | 38.9 | 27.0 | 26.6 | 42.8 | 25.8 | 10.3 | 17.5 | 10.42 | 1.83 |
| prunenet | 50 % | 32.1 | 33.4 | 50.0 | 1195.64 | 1022.64 | 4876.74 | 53.8 | 49.5 | 31.3 | 50.5 | 25.6 | 27.4 | 22.2 | 37.2 | 26.0 | 9.4 | 16.8 | 10.51 | 1.80 |
| putri | 20 % | 12.7 | 13.2 | 19.8 | 6.62 | 8.66 | 48.77 | 75.7 | 77.7 | 71.9 | 69.0 | 72.4 | 41.5 | 38.6 | 63.8 | 41.6 | 12.0 | 18.8 | 10.09 | 0.07 |
| putri | 30 % | 19.4 | 20.2 | 30.2 | 8.36 | 10.07 | 53.85 | 73.0 | 75.6 | 67.9 | 68.8 | 68.5 | 39.1 | 37.8 | 61.5 | 38.6 | 11.1 | 18.1 | 10.37 | 0.07 |
| putri | 40 % | 25.4 | 26.4 | 39.5 | 10.57 | 12.26 | 67.87 | 70.0 | 73.6 | 61.6 | 65.4 | 64.6 | 36.4 | 37.4 | 58.4 | 35.3 | 10.3 | 17.5 | 10.42 | 0.07 |
| putri | 50 % | 32.1 | 33.4 | 50.0 | 14.56 | 16.53 | 105.77 | 68.7 | 68.2 | 52.8 | 62.4 | 55.1 | 29.1 | 32.2 | 52.6 | 30.5 | 9.4 | 16.8 | 10.51 | 0.07 |
| random_ffn | 20 % | 12.7 | 13.2 | 19.8 | 8.33 | 10.71 | 139.09 | 62.9 | 75.6 | 67.8 | 64.2 | 67.3 | 39.3 | 35.6 | 59.0 | 35.5 | 12.0 | 18.8 | 10.63 | 0.00 |
| random_ffn | 30 % | 19.4 | 20.2 | 30.2 | 12.90 | 15.25 | 1498.20 | 62.2 | 70.1 | 59.9 | 61.0 | 60.6 | 33.1 | 33.8 | 54.4 | 30.2 | 11.1 | 18.1 | 10.37 | 0.00 |
| random_ffn | 40 % | 25.4 | 26.4 | 39.5 | 28.52 | 29.17 | 910.74 | 62.0 | 64.7 | 46.9 | 57.6 | 46.0 | 26.9 | 29.2 | 47.6 | 27.9 | 10.3 | 17.8 | 10.07 | 0.00 |
| random_ffn | 50 % | 32.1 | 33.4 | 50.0 | 215.02 | 130.51 | 2576.69 | 60.6 | 58.4 | 34.1 | 50.7 | 34.1 | 24.1 | 26.2 | 41.2 | 25.9 | 9.4 | 16.8 | 10.51 | 0.00 |
| wanda_sp | 20 % | 12.7 | 13.2 | 19.8 | 6.84 | 8.81 | 48.18 | 69.6 | 77.3 | 73.7 | 67.8 | 72.1 | 43.8 | 40.0 | 63.5 | 42.4 | 12.0 | 18.8 | 10.09 | 0.01 |
| wanda_sp | 30 % | 19.4 | 20.2 | 30.2 | 8.51 | 10.46 | 68.85 | 67.9 | 75.1 | 70.1 | 67.2 | 68.1 | 39.6 | 40.6 | 61.2 | 37.9 | 11.1 | 18.1 | 10.37 | 0.01 |
| wanda_sp | 40 % | 25.4 | 26.4 | 39.5 | 11.32 | 13.17 | 115.98 | 67.9 | 71.8 | 64.3 | 64.6 | 61.1 | 35.5 | 38.8 | 57.7 | 33.6 | 10.3 | 17.5 | 10.42 | 0.01 |
| wanda_sp | 50 % | 32.1 | 33.4 | 50.0 | 16.59 | 19.04 | 251.35 | 63.7 | 66.6 | 54.0 | 61.1 | 51.4 | 30.6 | 34.4 | 51.7 | 30.5 | 9.4 | 16.8 | 10.51 | 0.00 |

#### Tabla 2 — solo FFN — qwen2.5-7b

| método | ratio | % elim. total | % elim. sin emb. | % elim. FFN | PPL Wiki2 | PPL C4 | PPL PTB | boolq | piqa | hellaswag | winogrande | arc_easy | arc_challenge | openbookqa | media ZS | MMLU | mem. pico GB | prefill ms | decode ms/tok | compresión h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | 0 | 0.0 | 0.0 | 0.0 | 6.85 | 11.89 | 12.79 | 84.6 | 79.7 | 79.0 | 72.8 | 80.4 | 51.3 | 47.2 | 70.7 | 74.2 | 15.9 | 19.2 | 10.73 | 0.00 |
| amp | 20 % | 15.2 | 17.7 | 20.3 | 9.45 | 14.72 | 15.02 | 81.0 | 74.6 | 69.7 | 65.7 | 69.0 | 40.5 | 40.4 | 63.0 | 64.3 | 13.6 | 17.2 | 10.63 | 0.00 |
| amp | 30 % | 22.3 | 26.0 | 29.7 | 11.67 | 17.43 | 17.27 | 75.5 | 71.2 | 61.4 | 63.1 | 59.2 | 35.4 | 37.4 | 57.6 | 58.7 | 12.5 | 16.7 | 10.37 | 0.00 |
| amp | 40 % | 29.9 | 34.8 | 39.9 | 15.78 | 22.22 | 21.33 | 69.4 | 64.9 | 52.2 | 60.1 | 51.2 | 31.3 | 31.2 | 51.5 | 51.1 | 11.4 | 15.2 | 10.61 | 0.00 |
| amp | 50 % | 37.4 | 43.7 | 50.0 | 23.01 | 31.27 | 28.38 | 63.8 | 62.8 | 43.7 | 55.1 | 48.2 | 28.2 | 28.4 | 47.2 | 43.2 | 10.2 | 14.7 | 10.74 | 0.00 |
| cfsp | 20 % | 15.2 | 17.7 | 20.3 | 9.05 | 14.15 | 14.71 | 81.6 | 77.2 | 73.0 | 69.3 | 73.5 | 44.6 | 42.4 | 65.9 | 62.5 | 13.6 | 17.2 | 10.63 | 0.01 |
| cfsp | 30 % | 22.3 | 26.0 | 29.7 | 10.68 | 16.10 | 16.39 | 79.4 | 74.8 | 66.9 | 66.5 | 67.3 | 37.6 | 38.8 | 61.6 | 57.3 | 12.5 | 16.7 | 10.37 | 0.01 |
| cfsp | 40 % | 29.9 | 34.8 | 39.9 | 13.12 | 19.05 | 19.18 | 67.9 | 71.1 | 59.7 | 63.7 | 61.2 | 34.5 | 35.8 | 56.3 | 46.7 | 11.4 | 18.1 | 10.58 | 0.01 |
| cfsp | 50 % | 37.4 | 43.7 | 50.0 | 16.94 | 23.74 | 23.55 | 68.1 | 66.6 | 51.4 | 59.7 | 54.4 | 28.8 | 30.4 | 51.3 | 36.3 | 10.2 | 14.7 | 10.74 | 0.01 |
| depgraph | 20 % | 15.2 | 17.7 | 20.3 | 67.82 | 107.04 | 201.29 | 69.1 | 71.9 | 63.5 | 59.0 | 58.4 | 40.9 | 39.0 | 57.4 | 55.5 | 13.6 | 17.2 | 10.63 | 0.00 |
| depgraph | 30 % | 22.3 | 26.0 | 29.7 | 353.16 | 401.40 | 765.72 | 50.2 | 67.5 | 51.2 | 53.1 | 51.7 | 33.6 | 32.2 | 48.5 | 43.0 | 12.5 | 16.7 | 10.37 | 0.00 |
| depgraph | 40 % | 29.9 | 34.8 | 39.9 | 1193.24 | 1264.57 | 2248.52 | 45.3 | 62.0 | 39.4 | 53.4 | 42.1 | 27.7 | 27.6 | 42.5 | 33.2 | 11.4 | 15.2 | 10.61 | 0.00 |
| depgraph | 50 % | 37.4 | 43.7 | 50.0 | 3096.23 | 2996.82 | 2054.78 | 48.9 | 56.0 | 30.9 | 51.1 | 33.3 | 24.9 | 29.4 | 39.2 | 26.2 | 10.2 | 14.7 | 10.74 | 0.00 |
| flap | 20 % | 15.2 | 17.7 | 20.3 | 9.09 | 14.29 | 15.25 | 82.7 | 78.0 | 71.9 | 68.4 | 73.4 | 45.1 | 42.4 | 66.0 | 65.0 | 13.6 | 17.3 | 10.55 | 0.00 |
| flap | 30 % | 22.3 | 26.0 | 29.7 | 10.86 | 16.46 | 17.95 | 79.4 | 73.9 | 65.7 | 66.0 | 67.8 | 39.8 | 38.4 | 61.6 | 59.3 | 12.5 | 16.6 | 10.52 | 0.00 |
| flap | 40 % | 29.9 | 34.8 | 39.9 | 13.40 | 19.70 | 21.84 | 72.9 | 71.1 | 57.6 | 63.7 | 60.8 | 32.6 | 37.4 | 56.6 | 39.2 | 11.4 | 15.2 | 10.36 | 0.00 |
| flap | 50 % | 37.4 | 43.7 | 50.0 | 17.79 | 25.04 | 28.25 | 63.8 | 66.8 | 49.7 | 61.2 | 54.5 | 27.7 | 32.0 | 50.8 | 33.0 | 10.2 | 14.5 | 10.78 | 0.00 |
| functional_networks | 20 % | 15.2 | 17.7 | 20.3 | 11.28 | 18.44 | 20.12 | 80.9 | 74.6 | 66.7 | 66.5 | 71.4 | 42.8 | 37.8 | 63.0 | 59.4 | 13.6 | 17.2 | 10.63 | 7.34 |
| functional_networks | 30 % | 22.3 | 26.0 | 29.7 | 17.24 | 27.84 | 29.51 | 64.2 | 70.0 | 58.5 | 62.7 | 64.3 | 37.1 | 31.8 | 55.5 | 50.4 | 12.5 | 16.7 | 10.37 | 7.90 |
| functional_networks | 40 % | 29.9 | 34.8 | 39.9 | 33.72 | 53.86 | 53.92 | 63.4 | 64.0 | 48.1 | 58.2 | 54.1 | 32.1 | 30.2 | 50.0 | 37.1 | 11.4 | 15.2 | 10.61 | 8.92 |
| functional_networks | 50 % | 37.4 | 43.7 | 50.0 | 76.56 | 129.48 | 175.71 | 44.7 | 61.5 | 39.6 | 52.6 | 42.8 | 25.7 | 29.2 | 42.3 | 26.6 | 10.2 | 14.7 | 10.74 | 6.31 |
| llm_pruner | 20 % | 15.2 | 17.7 | 20.3 | 9.86 | 15.73 | 16.52 | 75.7 | 75.5 | 67.0 | 61.9 | 75.0 | 46.5 | 39.4 | 63.0 | 62.1 | 13.6 | 17.2 | 10.63 | 0.00 |
| llm_pruner | 30 % | 22.3 | 26.0 | 29.7 | 12.45 | 19.32 | 21.36 | 71.1 | 72.3 | 60.5 | 59.1 | 69.1 | 40.8 | 36.2 | 58.4 | 38.2 | 12.5 | 16.7 | 10.37 | 0.00 |
| llm_pruner | 40 % | 29.9 | 34.8 | 39.9 | 17.74 | 26.86 | 28.92 | 67.6 | 68.9 | 51.4 | 55.1 | 60.9 | 33.5 | 32.8 | 52.9 | 27.9 | 11.4 | 15.2 | 10.61 | 0.00 |
| llm_pruner | 50 % | 37.4 | 43.7 | 50.0 | 30.21 | 44.49 | 49.09 | 62.0 | 64.8 | 43.1 | 52.6 | 52.9 | 26.2 | 29.6 | 47.3 | 32.4 | 10.2 | 14.7 | 10.74 | 0.00 |
| mag_sp | 20 % | 15.2 | 17.7 | 20.3 | 89.92 | 166.22 | 953.80 | 43.7 | 70.8 | 59.5 | 57.1 | 65.3 | 41.8 | 39.8 | 54.0 | 53.7 | 13.6 | 17.2 | 10.63 | 0.00 |
| mag_sp | 30 % | 22.3 | 26.0 | 29.7 | 1032.45 | 1595.98 | 1897.88 | 37.9 | 63.5 | 44.1 | 51.7 | 52.5 | 32.6 | 32.8 | 45.0 | 35.9 | 12.5 | 16.7 | 10.37 | 0.00 |
| mag_sp | 40 % | 29.9 | 34.8 | 39.9 | 2.15e+04 | 1.62e+04 | 2.62e+04 | 38.3 | 56.9 | 33.5 | 51.5 | 41.2 | 26.9 | 29.0 | 39.6 | 26.8 | 11.4 | 15.2 | 10.61 | 0.00 |
| mag_sp | 50 % | 37.4 | 43.7 | 50.0 | 1.8e+05 | 1.69e+05 | 1.79e+05 | 39.6 | 53.6 | 28.7 | 52.7 | 31.9 | 23.8 | 27.0 | 36.8 | 24.0 | 10.2 | 14.7 | 10.74 | 0.00 |
| magnitude | 20 % | 15.2 | 17.7 | 20.3 | 68.82 | 108.13 | 199.44 | 69.9 | 72.6 | 63.6 | 58.7 | 58.7 | 40.1 | 39.6 | 57.6 | 55.5 | 13.6 | 17.2 | 10.63 | 0.00 |
| magnitude | 30 % | 22.3 | 26.0 | 29.7 | 355.09 | 403.11 | 771.47 | 51.1 | 67.1 | 50.8 | 51.9 | 52.0 | 33.0 | 33.2 | 48.4 | 43.1 | 12.5 | 16.7 | 10.37 | 0.00 |
| magnitude | 40 % | 29.9 | 34.8 | 39.9 | 1136.33 | 1251.38 | 2098.00 | 46.3 | 61.5 | 39.8 | 52.8 | 41.4 | 26.8 | 29.0 | 42.5 | 32.5 | 11.4 | 15.2 | 10.61 | 0.00 |
| magnitude | 50 % | 37.4 | 43.7 | 50.0 | 3014.38 | 3135.80 | 2004.28 | 48.3 | 55.6 | 30.8 | 49.1 | 32.7 | 26.4 | 29.8 | 39.0 | 26.2 | 10.2 | 14.7 | 10.74 | 0.00 |
| magnitude_ls | 20 % | 15.2 | 17.7 | 20.3 | 15.00 | 22.25 | 30.89 | 76.7 | 76.6 | 66.5 | 66.1 | 73.3 | 47.3 | 42.6 | 64.2 | 59.3 | 13.6 | 17.2 | 10.63 | 0.12 |
| magnitude_ls | 30 % | 22.3 | 26.0 | 29.7 | 23.42 | 29.68 | 43.79 | 74.2 | 73.8 | 58.9 | 62.0 | 69.9 | 40.4 | 40.2 | 59.9 | 50.5 | 12.5 | 16.7 | 10.37 | 0.10 |
| magnitude_ls | 40 % | 29.9 | 34.8 | 39.9 | 35.40 | 42.65 | 61.43 | 72.1 | 69.1 | 48.9 | 58.6 | 63.2 | 31.7 | 37.4 | 54.4 | 36.2 | 11.4 | 15.2 | 10.61 | 0.09 |
| magnitude_ls | 50 % | 37.4 | 43.7 | 50.0 | 54.45 | 58.17 | 76.70 | 67.8 | 64.0 | 39.9 | 55.6 | 51.1 | 28.5 | 31.4 | 48.3 | 27.6 | 10.2 | 14.7 | 10.74 | 0.07 |
| model_folding | 20 % | 15.2 | 17.7 | 20.3 | 54.80 | 80.94 | 210.43 | 64.9 | 73.7 | 64.8 | 60.0 | 57.6 | 39.1 | 39.8 | 57.1 | 57.4 | 13.6 | 17.2 | 10.63 | 5.72 |
| model_folding | 30 % | 22.3 | 26.0 | 29.7 | 208.63 | 264.95 | 744.05 | 61.5 | 68.8 | 49.8 | 51.5 | 56.7 | 32.1 | 33.4 | 50.5 | 41.9 | 12.5 | 16.7 | 10.37 | 5.68 |
| model_folding | 40 % | 29.9 | 34.8 | 39.9 | 803.52 | 949.55 | 2094.60 | 51.1 | 64.3 | 38.3 | 51.6 | 45.0 | 27.1 | 28.0 | 43.6 | 30.0 | 11.4 | 15.2 | 10.61 | 5.73 |
| model_folding | 50 % | 37.4 | 43.7 | 50.0 | 1317.39 | 1800.80 | 2197.80 | 60.1 | 57.7 | 30.3 | 48.6 | 36.2 | 25.1 | 28.0 | 40.9 | 26.2 | 10.2 | 14.7 | 10.74 | 5.54 |
| nirvana | 20 % | 15.2 | 17.7 | 20.3 | 9.35 | 15.05 | 15.22 | 81.8 | 72.3 | 67.6 | 64.4 | 69.5 | 41.6 | 38.2 | 62.2 | 63.1 | 13.6 | 17.2 | 10.63 | 0.00 |
| nirvana | 30 % | 22.3 | 26.0 | 29.7 | 11.65 | 18.08 | 17.68 | 75.2 | 70.0 | 60.2 | 61.9 | 62.5 | 36.1 | 35.0 | 57.3 | 55.6 | 12.5 | 16.7 | 10.37 | 0.00 |
| nirvana | 40 % | 29.9 | 34.8 | 39.9 | 15.63 | 23.58 | 22.24 | 61.3 | 64.5 | 52.3 | 58.3 | 54.3 | 31.1 | 31.2 | 50.4 | 48.4 | 11.4 | 15.2 | 10.61 | 0.00 |
| nirvana | 50 % | 37.4 | 43.7 | 50.0 | 23.69 | 34.65 | 31.74 | 57.6 | 60.6 | 44.3 | 54.2 | 45.8 | 25.3 | 28.0 | 45.1 | 39.4 | 10.2 | 14.7 | 10.74 | 0.00 |
| osscar | 20 % | 15.2 | 17.7 | 20.3 | 8.97 | 14.08 | 15.13 | 83.0 | 77.7 | 73.4 | 71.9 | 76.8 | 48.5 | 44.4 | 68.0 | 58.6 | 13.6 | 17.2 | 10.63 | 0.07 |
| osscar | 30 % | 22.3 | 26.0 | 29.7 | 10.54 | 15.68 | 17.01 | 79.8 | 74.9 | 67.8 | 69.9 | 67.5 | 39.8 | 41.8 | 63.0 | 50.5 | 12.5 | 16.7 | 10.37 | 0.08 |
| osscar | 40 % | 29.9 | 34.8 | 39.9 | 12.75 | 18.01 | 19.48 | 72.8 | 71.7 | 60.4 | 66.6 | 62.0 | 32.8 | 36.2 | 57.5 | 40.2 | 11.4 | 15.2 | 10.61 | 0.09 |
| osscar | 50 % | 37.4 | 43.7 | 50.0 | 16.23 | 21.66 | 22.59 | 62.3 | 67.8 | 51.8 | 61.9 | 56.9 | 28.0 | 32.6 | 51.6 | 29.7 | 10.2 | 14.7 | 10.74 | 0.10 |
| ppm | 20 % | 15.2 | 17.7 | 20.3 | 14.94 | 21.09 | 26.59 | 70.7 | 75.2 | 66.1 | 62.1 | 71.3 | 43.8 | 41.2 | 61.5 | 63.0 | 13.6 | 17.2 | 10.63 | 0.01 |
| ppm | 30 % | 22.3 | 26.0 | 29.7 | 20.66 | 30.30 | 41.25 | 71.8 | 71.8 | 57.9 | 59.9 | 65.6 | 37.6 | 39.0 | 57.7 | 54.6 | 12.5 | 16.7 | 10.37 | 0.01 |
| ppm | 40 % | 29.9 | 34.8 | 39.9 | 33.52 | 50.72 | 65.81 | 67.7 | 66.3 | 46.4 | 54.2 | 60.1 | 34.1 | 33.0 | 51.7 | 44.1 | 11.4 | 15.2 | 10.61 | 0.00 |
| ppm | 50 % | 37.4 | 43.7 | 50.0 | 62.19 | 94.56 | 105.43 | 62.1 | 62.1 | 36.3 | 52.5 | 51.0 | 26.3 | 32.0 | 46.0 | 35.6 | 10.2 | 14.7 | 10.74 | 0.00 |
| prunenet | 20 % | 15.2 | 17.7 | 20.3 | 11.81 | 18.43 | 20.29 | 69.1 | 76.0 | 67.5 | 65.9 | 69.6 | 45.2 | 41.6 | 62.1 | 55.4 | 13.6 | 17.2 | 10.63 | 1.64 |
| prunenet | 30 % | 22.3 | 26.0 | 29.7 | 19.12 | 27.67 | 33.12 | 62.3 | 72.4 | 59.4 | 59.3 | 65.2 | 40.4 | 37.6 | 56.6 | 40.8 | 12.5 | 16.7 | 10.37 | 2.11 |
| prunenet | 40 % | 29.9 | 34.8 | 39.9 | 66.46 | 82.85 | 113.99 | 62.4 | 62.0 | 43.0 | 54.7 | 46.0 | 31.8 | 28.4 | 46.9 | 34.4 | 11.4 | 15.2 | 10.61 | 2.72 |
| prunenet | 50 % | 37.4 | 43.7 | 50.0 | 225.76 | 221.25 | 353.11 | 60.0 | 56.4 | 34.3 | 50.4 | 36.7 | 25.7 | 26.8 | 41.5 | 26.7 | 10.2 | 14.7 | 10.74 | 2.13 |
| random_ffn | 20 % | 15.2 | 17.7 | 20.3 | 11.76 | 18.63 | 21.76 | 72.3 | 75.0 | 67.9 | 66.0 | 73.0 | 46.8 | 38.0 | 62.7 | 61.3 | 13.6 | 17.2 | 10.63 | 0.00 |
| random_ffn | 30 % | 22.3 | 26.0 | 29.7 | 17.77 | 26.04 | 31.13 | 62.6 | 70.6 | 59.3 | 60.5 | 66.0 | 39.8 | 35.6 | 56.3 | 48.8 | 12.5 | 16.7 | 10.37 | 0.00 |
| random_ffn | 40 % | 29.9 | 34.8 | 39.9 | 38.20 | 53.17 | 70.83 | 62.3 | 64.6 | 49.5 | 56.3 | 55.6 | 32.2 | 28.8 | 49.9 | 41.0 | 11.4 | 15.2 | 10.61 | 0.00 |
| random_ffn | 50 % | 37.4 | 43.7 | 50.0 | 117.44 | 144.52 | 226.21 | 61.9 | 59.5 | 40.1 | 50.0 | 43.6 | 28.0 | 27.4 | 44.4 | 30.2 | 10.2 | 14.7 | 10.74 | 0.00 |
| wanda_sp | 20 % | 15.2 | 17.7 | 20.3 | 9.11 | 14.32 | 14.85 | 82.5 | 78.3 | 73.7 | 67.9 | 73.4 | 44.0 | 43.0 | 66.1 | 65.1 | 13.6 | 17.2 | 10.63 | 0.00 |
| wanda_sp | 30 % | 22.3 | 26.0 | 29.7 | 10.92 | 16.48 | 17.16 | 79.7 | 74.7 | 68.2 | 66.2 | 65.7 | 39.8 | 41.2 | 62.2 | 55.6 | 12.5 | 16.7 | 10.37 | 0.00 |
| wanda_sp | 40 % | 29.9 | 34.8 | 39.9 | 14.42 | 20.01 | 20.93 | 72.2 | 72.0 | 60.8 | 63.5 | 61.7 | 34.7 | 36.0 | 57.3 | 38.2 | 11.4 | 15.2 | 10.61 | 0.00 |
| wanda_sp | 50 % | 37.4 | 43.7 | 50.0 | 20.12 | 25.72 | 27.13 | 65.1 | 68.2 | 53.1 | 57.9 | 53.7 | 29.0 | 31.6 | 51.2 | 32.5 | 10.2 | 14.7 | 10.74 | 0.00 |

#### Tabla 2 — solo FFN — qwen3-8b

| método | ratio | % elim. total | % elim. sin emb. | % elim. FFN | PPL Wiki2 | PPL C4 | PPL PTB | boolq | piqa | hellaswag | winogrande | arc_easy | arc_challenge | openbookqa | media ZS | MMLU | mem. pico GB | prefill ms | decode ms/tok | compresión h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | 0 | 0.0 | 0.0 | 0.0 | 9.73 | 15.43 | 17.17 | 86.6 | 77.7 | 74.9 | 68.0 | 83.4 | 56.6 | 41.8 | 69.9 | 74.9 | 17.1 | 24.8 | 16.60 | 0.00 |
| amp | 20 % | 13.1 | 15.5 | 19.8 | 12.36 | 18.63 | 19.93 | 77.5 | 74.7 | 66.7 | 66.4 | 74.5 | 44.5 | 37.4 | 63.1 | 64.7 | 14.9 | 23.4 | 15.76 | 0.00 |
| amp | 30 % | 20.0 | 23.6 | 30.2 | 14.72 | 21.64 | 22.44 | 67.5 | 70.8 | 58.6 | 63.3 | 64.8 | 35.5 | 33.4 | 56.3 | 56.0 | 13.8 | 22.4 | 17.48 | 0.00 |
| amp | 40 % | 26.3 | 31.0 | 39.6 | 18.74 | 26.99 | 27.54 | 65.1 | 66.7 | 49.1 | 59.4 | 57.8 | 29.7 | 30.2 | 51.2 | 48.4 | 12.8 | 21.9 | 16.27 | 0.00 |
| amp | 50 % | 33.2 | 39.1 | 50.0 | 28.11 | 38.89 | 38.71 | 63.4 | 62.3 | 40.0 | 54.5 | 49.4 | 26.2 | 27.2 | 46.1 | 42.0 | 11.6 | 20.5 | 16.25 | 0.00 |
| cfsp | 20 % | 13.1 | 15.5 | 19.8 | 11.66 | 17.75 | 19.05 | 82.3 | 76.8 | 71.5 | 68.3 | 75.2 | 46.8 | 40.0 | 65.8 | 65.9 | 14.9 | 23.4 | 15.76 | 0.01 |
| cfsp | 30 % | 20.0 | 23.6 | 30.2 | 13.35 | 19.99 | 20.79 | 79.7 | 72.9 | 66.4 | 64.7 | 67.9 | 38.6 | 36.0 | 60.9 | 60.0 | 13.8 | 22.4 | 17.48 | 0.01 |
| cfsp | 40 % | 26.3 | 31.0 | 39.6 | 16.62 | 23.42 | 24.10 | 63.5 | 70.2 | 59.1 | 62.3 | 59.6 | 32.1 | 34.6 | 54.5 | 51.0 | 12.8 | 21.9 | 16.27 | 0.01 |
| cfsp | 50 % | 33.2 | 39.1 | 50.0 | 25.94 | 33.40 | 33.21 | 62.1 | 66.8 | 50.9 | 58.0 | 51.5 | 27.4 | 29.8 | 49.5 | 37.5 | 11.6 | 20.5 | 16.25 | 0.01 |
| depgraph | 20 % | 13.1 | 15.5 | 19.8 | 147.52 | 205.24 | 165.13 | 57.0 | 65.2 | 53.2 | 54.9 | 47.8 | 34.6 | 36.0 | 49.8 | 52.5 | 14.9 | 23.4 | 15.76 | 0.00 |
| depgraph | 30 % | 20.0 | 23.6 | 30.2 | 741.92 | 893.84 | 590.10 | 42.8 | 58.6 | 38.7 | 53.2 | 38.5 | 29.3 | 30.0 | 41.6 | 32.3 | 13.8 | 22.4 | 17.48 | 0.00 |
| depgraph | 40 % | 26.3 | 31.0 | 39.6 | 2455.82 | 3921.77 | 2605.85 | 39.6 | 53.6 | 29.9 | 50.7 | 33.1 | 26.3 | 28.0 | 37.3 | 27.1 | 12.8 | 21.9 | 16.27 | 0.00 |
| depgraph | 50 % | 33.2 | 39.1 | 50.0 | 6105.55 | 8935.17 | 5475.95 | 41.1 | 52.4 | 27.6 | 48.6 | 29.1 | 24.7 | 28.2 | 36.0 | 24.7 | 11.6 | 20.5 | 16.25 | 0.00 |
| flap | 20 % | 13.1 | 15.5 | 19.8 | 12.00 | 18.28 | 19.02 | 82.3 | 76.9 | 70.3 | 68.9 | 77.2 | 47.2 | 40.0 | 66.1 | 66.7 | 14.9 | 23.4 | 16.39 | 0.00 |
| flap | 30 % | 20.0 | 23.6 | 30.2 | 14.52 | 21.52 | 21.95 | 77.4 | 74.2 | 64.6 | 68.2 | 68.8 | 38.3 | 37.0 | 61.2 | 59.7 | 13.8 | 22.5 | 16.42 | 0.00 |
| flap | 40 % | 26.3 | 31.0 | 39.6 | 21.31 | 28.34 | 28.83 | 66.3 | 70.8 | 58.0 | 66.3 | 60.9 | 32.8 | 32.0 | 55.3 | 53.5 | 12.8 | 21.8 | 16.17 | 0.00 |
| flap | 50 % | 33.2 | 39.1 | 50.0 | 33.16 | 36.65 | 40.35 | 62.1 | 66.3 | 49.3 | 61.4 | 51.3 | 28.9 | 30.2 | 49.9 | 31.5 | 11.6 | 20.5 | 16.49 | 0.00 |
| functional_networks | 20 % | 13.1 | 15.5 | 19.8 | 14.85 | 22.18 | 24.17 | 79.0 | 70.8 | 60.9 | 63.5 | 68.7 | 40.3 | 33.8 | 59.6 | 58.0 | 14.9 | 23.4 | 15.76 | 1.87 |
| functional_networks | 30 % | 20.0 | 23.6 | 30.2 | 21.03 | 30.63 | 35.76 | 70.0 | 67.1 | 52.8 | 58.4 | 59.9 | 34.6 | 30.8 | 53.4 | 47.3 | 13.8 | 22.4 | 17.48 | 1.84 |
| functional_networks | 40 % | 26.3 | 31.0 | 39.6 | 37.94 | 53.64 | 71.29 | 62.8 | 62.0 | 43.3 | 54.0 | 46.5 | 27.8 | 27.4 | 46.3 | 35.1 | 12.8 | 21.9 | 16.27 | 1.84 |
| functional_networks | 50 % | 33.2 | 39.1 | 50.0 | 101.60 | 118.90 | 173.23 | 62.3 | 58.3 | 34.0 | 52.6 | 35.5 | 25.0 | 27.0 | 42.1 | 26.7 | 11.6 | 20.5 | 16.25 | 1.83 |
| llm_pruner | 20 % | 13.1 | 15.5 | 19.8 | 13.55 | 20.63 | 22.33 | 68.8 | 72.4 | 61.5 | 62.8 | 72.5 | 43.3 | 37.4 | 59.8 | 62.6 | 14.9 | 23.4 | 15.76 | 0.00 |
| llm_pruner | 30 % | 20.0 | 23.6 | 30.2 | 17.01 | 26.13 | 27.87 | 75.0 | 69.6 | 52.6 | 57.5 | 66.1 | 34.8 | 32.2 | 55.4 | 47.7 | 13.8 | 22.4 | 17.48 | 0.00 |
| llm_pruner | 40 % | 26.3 | 31.0 | 39.6 | 26.39 | 36.80 | 39.93 | 68.4 | 65.2 | 45.2 | 55.5 | 57.1 | 27.5 | 29.8 | 49.8 | 38.8 | 12.8 | 21.9 | 16.27 | 0.00 |
| llm_pruner | 50 % | 33.2 | 39.1 | 50.0 | 46.69 | 63.02 | 71.25 | 57.0 | 59.8 | 37.1 | 52.4 | 46.2 | 23.8 | 27.8 | 43.4 | 30.0 | 11.6 | 20.5 | 16.25 | 0.00 |
| mag_sp | 20 % | 13.1 | 15.5 | 19.8 | 1.19e+08 | 1.88e+09 | 1.43e+08 | 41.7 | 52.4 | 29.7 | 51.7 | 27.7 | 25.0 | 28.8 | 36.7 | 23.1 | 14.9 | 23.4 | 15.76 | 0.00 |
| mag_sp | 30 % | 20.0 | 23.6 | 30.2 | 4.34e+05 | 2.57e+05 | 8.68e+05 | 43.2 | 49.9 | 27.2 | 52.7 | 26.9 | 24.8 | 29.0 | 36.2 | 24.8 | 13.8 | 22.4 | 17.48 | 0.00 |
| mag_sp | 40 % | 26.3 | 31.0 | 39.6 | 1.02e+06 | 1.44e+06 | 1.06e+06 | 38.0 | 49.5 | 26.7 | 50.6 | 26.0 | 25.2 | 26.8 | 34.7 | 25.9 | 12.8 | 21.9 | 16.27 | 0.00 |
| mag_sp | 50 % | 33.2 | 39.1 | 50.0 | 1.24e+09 | 1.18e+09 | 4.24e+08 | 37.8 | 50.2 | 26.5 | 50.3 | 26.1 | 24.8 | 30.2 | 35.1 | 26.2 | 11.6 | 20.5 | 16.25 | 0.00 |
| magnitude | 20 % | 13.1 | 15.5 | 19.8 | 146.98 | 206.93 | 165.95 | 58.7 | 65.4 | 52.8 | 53.0 | 47.9 | 32.4 | 33.6 | 49.1 | 52.7 | 14.9 | 23.4 | 15.76 | 0.00 |
| magnitude | 30 % | 20.0 | 23.6 | 30.2 | 701.13 | 879.95 | 572.96 | 43.1 | 58.5 | 38.6 | 54.5 | 38.0 | 28.7 | 28.2 | 41.4 | 31.9 | 13.8 | 22.4 | 17.48 | 0.00 |
| magnitude | 40 % | 26.3 | 31.0 | 39.6 | 2528.58 | 4161.59 | 2610.62 | 39.1 | 53.5 | 29.8 | 49.8 | 34.1 | 25.5 | 27.6 | 37.1 | 27.8 | 12.8 | 21.4 | 15.72 | 0.00 |
| magnitude | 50 % | 33.2 | 39.1 | 50.0 | 6051.49 | 9002.09 | 5807.69 | 40.4 | 52.7 | 27.4 | 50.2 | 29.3 | 26.5 | 27.2 | 36.2 | 25.3 | 11.6 | 20.5 | 16.25 | 0.00 |
| magnitude_ls | 20 % | 13.1 | 15.5 | 19.8 | 17.93 | 25.54 | 29.62 | 81.0 | 75.1 | 64.0 | 65.4 | 75.2 | 49.0 | 39.0 | 64.1 | 64.4 | 14.9 | 23.4 | 15.76 | 0.09 |
| magnitude_ls | 30 % | 20.0 | 23.6 | 30.2 | 26.29 | 32.70 | 38.43 | 76.9 | 71.4 | 55.9 | 61.7 | 65.7 | 39.9 | 39.0 | 58.6 | 53.3 | 13.8 | 22.4 | 17.48 | 0.08 |
| magnitude_ls | 40 % | 26.3 | 31.0 | 39.6 | 37.34 | 42.51 | 51.94 | 74.0 | 68.2 | 46.2 | 58.8 | 59.3 | 33.8 | 33.2 | 53.3 | 44.0 | 12.8 | 21.9 | 16.27 | 0.07 |
| magnitude_ls | 50 % | 33.2 | 39.1 | 50.0 | 72.83 | 64.46 | 78.30 | 65.7 | 62.0 | 36.3 | 53.7 | 47.5 | 27.2 | 26.8 | 45.6 | 28.8 | 11.6 | 20.5 | 16.25 | 0.06 |
| model_folding | 20 % | 13.1 | 15.5 | 19.8 | 98.89 | 107.83 | 106.13 | 71.8 | 66.6 | 55.3 | 52.5 | 49.0 | 35.5 | 33.8 | 52.1 | 57.2 | 14.9 | 23.4 | 15.76 | 3.43 |
| model_folding | 30 % | 20.0 | 23.6 | 30.2 | 276.18 | 284.64 | 217.55 | 68.7 | 61.2 | 42.5 | 52.1 | 44.4 | 31.4 | 32.6 | 47.6 | 45.1 | 13.8 | 22.4 | 17.48 | 3.34 |
| model_folding | 40 % | 26.3 | 31.0 | 39.6 | 766.76 | 835.55 | 513.41 | 57.7 | 57.1 | 34.4 | 48.5 | 38.1 | 26.1 | 29.2 | 41.6 | 33.3 | 12.8 | 21.9 | 16.27 | 3.50 |
| model_folding | 50 % | 33.2 | 39.1 | 50.0 | 3033.42 | 3549.67 | 1759.00 | 48.2 | 55.9 | 28.6 | 49.7 | 31.6 | 24.9 | 31.8 | 38.7 | 24.6 | 11.6 | 20.5 | 16.25 | 3.35 |
| nirvana | 20 % | 13.1 | 15.5 | 19.8 | 12.40 | 18.84 | 21.08 | 78.9 | 71.3 | 62.6 | 62.6 | 72.7 | 41.8 | 36.4 | 60.9 | 62.7 | 14.9 | 23.4 | 15.76 | 0.00 |
| nirvana | 30 % | 20.0 | 23.6 | 30.2 | 15.46 | 23.12 | 25.35 | 75.0 | 68.8 | 53.9 | 58.4 | 65.2 | 35.0 | 32.4 | 55.5 | 53.8 | 13.8 | 22.4 | 17.48 | 0.00 |
| nirvana | 40 % | 26.3 | 31.0 | 39.6 | 20.34 | 30.73 | 33.54 | 69.7 | 64.7 | 46.2 | 55.2 | 56.3 | 29.3 | 30.0 | 50.2 | 47.0 | 12.8 | 21.9 | 16.27 | 0.00 |
| nirvana | 50 % | 33.2 | 39.1 | 50.0 | 31.90 | 48.99 | 53.16 | 64.9 | 59.6 | 38.4 | 53.2 | 46.1 | 25.8 | 28.6 | 45.2 | 39.4 | 11.6 | 20.5 | 16.25 | 0.00 |
| osscar | 20 % | 13.1 | 15.5 | 19.8 | 11.90 | 17.87 | 18.79 | 84.5 | 77.2 | 71.3 | 71.3 | 77.9 | 47.5 | 40.8 | 67.2 | 66.8 | 14.9 | 23.4 | 15.76 | 0.04 |
| osscar | 30 % | 20.0 | 23.6 | 30.2 | 13.77 | 19.68 | 20.16 | 81.1 | 74.8 | 66.3 | 69.3 | 70.1 | 39.6 | 38.6 | 62.8 | 59.9 | 13.8 | 22.4 | 17.48 | 0.04 |
| osscar | 40 % | 26.3 | 31.0 | 39.6 | 16.65 | 21.82 | 22.67 | 73.5 | 71.5 | 59.4 | 67.9 | 60.6 | 32.7 | 34.4 | 57.1 | 52.4 | 12.8 | 21.9 | 16.27 | 0.05 |
| osscar | 50 % | 33.2 | 39.1 | 50.0 | 22.59 | 25.36 | 25.78 | 64.6 | 68.7 | 50.8 | 63.5 | 53.5 | 28.7 | 32.2 | 51.7 | 39.7 | 11.6 | 20.5 | 16.25 | 0.05 |
| ppm | 20 % | 13.1 | 15.5 | 19.8 | 18.25 | 31.41 | 44.67 | 81.3 | 73.4 | 62.9 | 62.4 | 74.2 | 45.3 | 36.6 | 62.3 | 64.5 | 14.9 | 23.4 | 15.76 | 0.01 |
| ppm | 30 % | 20.0 | 23.6 | 30.2 | 28.86 | 47.85 | 78.44 | 69.8 | 67.8 | 51.7 | 56.8 | 63.5 | 36.9 | 33.8 | 54.4 | 53.7 | 13.8 | 22.4 | 17.48 | 0.00 |
| ppm | 40 % | 26.3 | 31.0 | 39.6 | 60.81 | 84.51 | 132.43 | 42.8 | 63.6 | 39.9 | 50.1 | 55.2 | 29.7 | 30.8 | 44.6 | 41.0 | 12.8 | 21.9 | 16.27 | 0.00 |
| ppm | 50 % | 33.2 | 39.1 | 50.0 | 131.73 | 170.50 | 236.23 | 38.3 | 58.4 | 31.4 | 49.4 | 44.0 | 24.1 | 30.0 | 39.4 | 29.7 | 11.6 | 20.5 | 16.25 | 0.00 |
| prunenet | 20 % | 13.1 | 15.5 | 19.8 | 20.51 | 28.61 | 34.35 | 67.0 | 70.5 | 57.1 | 56.7 | 66.1 | 39.6 | 34.6 | 55.9 | 53.1 | 14.9 | 23.4 | 15.76 | 0.77 |
| prunenet | 30 % | 20.0 | 23.6 | 30.2 | 44.99 | 52.55 | 63.27 | 57.5 | 64.2 | 46.1 | 52.4 | 55.2 | 29.8 | 29.6 | 47.8 | 27.6 | 13.8 | 22.4 | 17.48 | 0.92 |
| prunenet | 40 % | 26.3 | 31.0 | 39.6 | 117.85 | 117.10 | 155.51 | 51.8 | 59.0 | 35.5 | 51.1 | 41.2 | 25.0 | 27.8 | 41.6 | 28.3 | 12.8 | 21.9 | 16.27 | 1.04 |
| prunenet | 50 % | 33.2 | 39.1 | 50.0 | 861.56 | 540.42 | 819.76 | 52.8 | 53.0 | 28.6 | 49.3 | 31.8 | 22.5 | 27.0 | 37.9 | 25.1 | 11.6 | 20.5 | 16.25 | 1.18 |
| putri | 20 % | 13.1 | 15.5 | 19.8 | 11.29 | 16.96 | 17.92 | 85.4 | 76.4 | 71.1 | 69.3 | 75.5 | 48.3 | 40.0 | 66.6 | 65.7 | 14.9 | 23.4 | 15.76 | 0.09 |
| putri | 30 % | 20.0 | 23.6 | 30.2 | 13.03 | 18.42 | 19.50 | 78.7 | 73.6 | 65.5 | 67.6 | 67.2 | 39.9 | 37.8 | 61.5 | 57.2 | 13.8 | 22.4 | 17.48 | 0.09 |
| putri | 40 % | 26.3 | 31.0 | 39.6 | 14.65 | 20.42 | 21.02 | 73.5 | 71.0 | 58.6 | 66.1 | 59.9 | 32.4 | 36.4 | 56.9 | 50.0 | 12.8 | 21.9 | 16.27 | 0.09 |
| putri | 50 % | 33.2 | 39.1 | 50.0 | 19.19 | 24.10 | 23.86 | 62.8 | 66.4 | 50.9 | 62.7 | 51.0 | 26.6 | 31.4 | 50.3 | 39.5 | 11.6 | 20.5 | 16.25 | 0.09 |
| random_ffn | 20 % | 13.1 | 15.5 | 19.8 | 18.66 | 30.59 | 36.14 | 78.0 | 71.0 | 62.1 | 60.9 | 70.4 | 43.8 | 36.2 | 60.3 | 59.8 | 14.9 | 23.4 | 15.76 | 0.00 |
| random_ffn | 30 % | 20.0 | 23.6 | 30.2 | 45.58 | 65.60 | 75.61 | 70.6 | 67.0 | 50.6 | 54.0 | 54.8 | 32.3 | 30.2 | 51.4 | 38.0 | 13.8 | 22.4 | 17.48 | 0.00 |
| random_ffn | 40 % | 26.3 | 31.0 | 39.6 | 196.64 | 252.52 | 326.53 | 59.1 | 61.0 | 38.7 | 50.2 | 41.6 | 25.1 | 25.2 | 43.0 | 25.8 | 12.8 | 21.9 | 16.27 | 0.00 |
| random_ffn | 50 % | 33.2 | 39.1 | 50.0 | 1212.95 | 1088.70 | 982.36 | 38.9 | 53.4 | 29.5 | 50.2 | 30.3 | 24.2 | 26.4 | 36.1 | 24.4 | 11.6 | 20.5 | 16.25 | 0.00 |
| wanda_sp | 20 % | 13.1 | 15.5 | 19.8 | 11.77 | 17.94 | 19.03 | 80.3 | 76.6 | 70.9 | 67.3 | 73.8 | 45.2 | 41.2 | 65.0 | 66.1 | 14.9 | 23.4 | 15.76 | 0.01 |
| wanda_sp | 30 % | 20.0 | 23.6 | 30.2 | 14.21 | 20.70 | 21.64 | 79.6 | 73.6 | 65.4 | 65.2 | 67.1 | 37.5 | 37.8 | 60.9 | 59.5 | 13.8 | 22.4 | 17.48 | 0.01 |
| wanda_sp | 40 % | 26.3 | 31.0 | 39.6 | 18.05 | 24.21 | 24.88 | 75.0 | 70.2 | 58.8 | 63.9 | 57.8 | 32.3 | 31.2 | 55.6 | 49.8 | 12.8 | 21.9 | 16.27 | 0.01 |
| wanda_sp | 50 % | 33.2 | 39.1 | 50.0 | 30.75 | 32.12 | 31.60 | 71.4 | 63.7 | 48.6 | 58.6 | 48.1 | 27.0 | 27.8 | 49.3 | 37.8 | 11.6 | 20.5 | 16.25 | 0.01 |

#### Tabla 2 — solo FFN — mistral-7b

| método | ratio | % elim. total | % elim. sin emb. | % elim. FFN | PPL Wiki2 | PPL C4 | PPL PTB | boolq | piqa | hellaswag | winogrande | arc_easy | arc_challenge | openbookqa | media ZS | MMLU | mem. pico GB | prefill ms | decode ms/tok | compresión h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | 0 | 0.0 | 0.0 | 0.0 | 5.25 | 8.38 | 36.71 | 83.8 | 82.2 | 81.1 | 73.7 | 80.8 | 53.8 | 43.8 | 71.3 | 62.5 | 14.8 | 20.9 | 11.55 | 0.00 |
| amp | 20 % | 15.3 | 15.9 | 19.6 | 7.21 | 10.64 | 51.10 | 76.8 | 76.1 | 68.5 | 68.5 | 71.7 | 41.2 | 39.8 | 63.2 | 52.7 | 12.5 | 18.3 | 11.66 | 0.00 |
| amp | 30 % | 23.6 | 24.5 | 30.4 | 9.90 | 13.98 | 71.81 | 70.3 | 70.4 | 57.6 | 63.1 | 65.0 | 33.1 | 32.0 | 55.9 | 44.0 | 11.3 | 17.6 | 11.88 | 0.00 |
| amp | 40 % | 31.3 | 32.5 | 40.2 | 15.14 | 20.60 | 115.17 | 65.7 | 64.5 | 46.0 | 58.6 | 57.8 | 28.8 | 30.8 | 50.3 | 35.5 | 10.3 | 16.7 | 11.84 | 0.00 |
| amp | 50 % | 38.9 | 40.4 | 50.0 | 30.51 | 37.05 | 205.73 | 62.2 | 58.1 | 37.6 | 52.9 | 46.2 | 25.2 | 27.2 | 44.2 | 26.8 | 9.0 | 15.9 | 11.81 | 0.00 |
| cfsp | 20 % | 15.3 | 15.9 | 19.6 | 7.05 | 10.13 | 41.37 | 77.8 | 78.1 | 72.8 | 68.7 | 74.9 | 44.0 | 43.0 | 65.6 | 53.9 | 12.5 | 18.3 | 11.66 | 0.01 |
| cfsp | 30 % | 23.6 | 24.5 | 30.4 | 9.02 | 12.19 | 52.05 | 74.7 | 74.9 | 64.6 | 65.8 | 67.9 | 39.7 | 40.4 | 61.1 | 47.7 | 11.3 | 17.6 | 11.88 | 0.01 |
| cfsp | 40 % | 31.3 | 32.5 | 40.2 | 11.79 | 15.24 | 63.50 | 71.1 | 69.6 | 55.7 | 61.7 | 61.8 | 33.8 | 34.6 | 55.5 | 40.4 | 10.3 | 16.7 | 11.84 | 0.01 |
| cfsp | 50 % | 38.9 | 40.4 | 50.0 | 18.77 | 21.22 | 86.32 | 67.6 | 63.8 | 46.9 | 59.8 | 52.3 | 29.6 | 33.0 | 50.4 | 30.0 | 9.0 | 15.9 | 11.81 | 0.01 |
| depgraph | 20 % | 15.3 | 15.9 | 19.6 | 48.94 | 56.02 | 510.43 | 50.9 | 71.9 | 54.2 | 57.9 | 56.6 | 33.5 | 30.6 | 50.8 | 26.1 | 12.5 | 18.3 | 11.66 | 0.00 |
| depgraph | 30 % | 23.6 | 24.5 | 30.4 | 154.78 | 144.65 | 906.93 | 61.8 | 65.6 | 45.5 | 53.0 | 46.9 | 30.6 | 30.0 | 47.6 | 25.5 | 11.3 | 17.6 | 11.88 | 0.00 |
| depgraph | 40 % | 31.3 | 32.5 | 40.2 | 491.69 | 547.97 | 1901.79 | 58.4 | 60.3 | 36.3 | 50.0 | 38.6 | 28.3 | 30.0 | 43.1 | 24.5 | 10.3 | 16.7 | 11.84 | 0.00 |
| depgraph | 50 % | 38.9 | 40.4 | 50.0 | 1415.88 | 1398.46 | 4510.36 | 56.3 | 55.2 | 29.5 | 50.5 | 33.6 | 25.3 | 28.2 | 39.8 | 24.5 | 9.0 | 15.9 | 11.81 | 0.00 |
| flap | 20 % | 15.3 | 15.9 | 19.6 | 7.04 | 10.28 | 41.67 | 77.2 | 78.1 | 73.0 | 69.8 | 73.3 | 43.3 | 43.6 | 65.5 | 54.7 | 12.5 | 18.4 | 11.83 | 0.00 |
| flap | 30 % | 23.6 | 24.5 | 30.4 | 9.36 | 12.32 | 50.61 | 73.8 | 73.6 | 65.6 | 66.6 | 68.1 | 38.3 | 39.4 | 60.8 | 47.0 | 11.3 | 17.6 | 12.02 | 0.00 |
| flap | 40 % | 31.3 | 32.4 | 40.2 | 11.90 | 15.67 | 60.71 | 70.6 | 68.8 | 57.0 | 63.2 | 61.4 | 33.3 | 34.0 | 55.5 | 40.3 | 10.3 | 16.9 | 12.06 | 0.00 |
| flap | 50 % | 38.9 | 40.4 | 50.0 | 16.25 | 20.96 | 79.91 | 68.3 | 64.7 | 48.4 | 59.2 | 54.3 | 28.8 | 31.6 | 50.8 | 33.1 | 9.0 | 16.1 | 12.02 | 0.00 |
| functional_networks | 20 % | 15.3 | 15.9 | 19.6 | 8.67 | 13.68 | 82.81 | 65.3 | 76.3 | 69.1 | 68.8 | 69.9 | 41.0 | 38.4 | 61.3 | 50.4 | 12.5 | 18.3 | 11.66 | 3.60 |
| functional_networks | 30 % | 23.6 | 24.5 | 30.4 | 14.10 | 19.87 | 152.06 | 62.9 | 71.3 | 59.1 | 65.0 | 61.4 | 34.7 | 32.4 | 55.3 | 40.2 | 11.3 | 17.6 | 11.88 | 3.47 |
| functional_networks | 40 % | 31.3 | 32.5 | 40.2 | 30.52 | 37.66 | 359.82 | 62.2 | 64.9 | 48.7 | 60.3 | 49.7 | 27.9 | 31.0 | 49.2 | 30.8 | 10.3 | 16.7 | 11.84 | 3.49 |
| functional_networks | 50 % | 38.9 | 40.4 | 50.0 | 82.04 | 87.75 | 769.96 | 57.6 | 58.9 | 38.2 | 56.8 | 39.2 | 25.3 | 26.6 | 43.2 | 26.4 | 9.0 | 15.9 | 11.81 | 3.90 |
| llm_pruner | 20 % | 15.3 | 15.9 | 19.6 | 7.81 | 11.96 | 70.15 | 62.6 | 76.7 | 70.0 | 67.6 | 72.7 | 42.2 | 38.0 | 61.4 | 50.1 | 12.5 | 18.3 | 11.66 | 0.00 |
| llm_pruner | 30 % | 23.6 | 24.5 | 30.4 | 13.72 | 20.56 | 135.44 | 62.2 | 70.6 | 58.9 | 63.9 | 64.5 | 34.3 | 33.8 | 55.4 | 33.1 | 11.3 | 17.6 | 11.88 | 0.00 |
| llm_pruner | 40 % | 31.3 | 32.5 | 40.2 | 29.88 | 44.36 | 267.40 | 62.2 | 65.1 | 45.9 | 57.4 | 54.1 | 30.0 | 29.0 | 49.1 | 29.0 | 10.3 | 16.7 | 11.84 | 0.00 |
| llm_pruner | 50 % | 38.9 | 40.4 | 50.0 | 54.30 | 81.81 | 480.23 | 60.3 | 59.6 | 36.3 | 54.5 | 42.9 | 25.7 | 25.8 | 43.6 | 26.5 | 9.0 | 15.9 | 11.81 | 0.00 |
| mag_sp | 20 % | 15.3 | 15.9 | 19.6 | 5564.29 | 5132.76 | 5693.60 | 48.5 | 52.2 | 29.1 | 48.6 | 27.9 | 28.9 | 26.8 | 37.4 | 23.6 | 12.5 | 18.3 | 11.66 | 0.00 |
| mag_sp | 30 % | 23.6 | 24.5 | 30.4 | 1.04e+04 | 9432.64 | 8207.64 | 42.4 | 49.9 | 26.9 | 47.7 | 27.4 | 28.2 | 24.8 | 35.3 | 22.8 | 11.3 | 17.6 | 11.88 | 0.00 |
| mag_sp | 40 % | 31.3 | 32.5 | 40.2 | 8413.25 | 7249.53 | 8375.17 | 41.1 | 50.6 | 26.2 | 51.4 | 25.5 | 27.6 | 26.4 | 35.5 | 23.8 | 10.3 | 16.7 | 11.84 | 0.00 |
| mag_sp | 50 % | 38.9 | 40.4 | 50.0 | 7040.14 | 6494.00 | 8988.82 | 40.7 | 49.7 | 26.2 | 47.5 | 26.6 | 28.5 | 25.8 | 35.0 | 22.7 | 9.0 | 15.9 | 11.81 | 0.00 |
| magnitude | 20 % | 15.3 | 15.9 | 19.6 | 48.54 | 55.84 | 499.58 | 51.5 | 72.4 | 54.6 | 57.0 | 56.8 | 32.8 | 31.6 | 50.9 | 26.6 | 12.5 | 18.3 | 11.66 | 0.00 |
| magnitude | 30 % | 23.6 | 24.5 | 30.4 | 142.58 | 141.04 | 857.95 | 60.2 | 64.6 | 45.3 | 53.0 | 44.9 | 30.3 | 30.8 | 47.0 | 25.4 | 11.3 | 17.6 | 11.88 | 0.00 |
| magnitude | 40 % | 31.3 | 32.5 | 40.2 | 459.38 | 523.12 | 1873.97 | 58.0 | 59.6 | 36.5 | 50.7 | 38.8 | 27.3 | 29.0 | 42.8 | 24.5 | 10.3 | 16.7 | 11.84 | 0.00 |
| magnitude | 50 % | 38.9 | 40.4 | 50.0 | 1426.19 | 1403.03 | 3886.73 | 56.8 | 55.0 | 30.0 | 48.4 | 33.1 | 26.5 | 28.0 | 39.7 | 24.9 | 9.0 | 15.9 | 11.81 | 0.00 |
| magnitude_ls | 20 % | 15.3 | 15.9 | 19.6 | 9.00 | 12.23 | 68.39 | 69.5 | 79.0 | 73.6 | 66.8 | 75.4 | 45.6 | 40.8 | 64.4 | 38.4 | 12.5 | 18.3 | 11.66 | 0.07 |
| magnitude_ls | 30 % | 23.6 | 24.5 | 30.4 | 12.50 | 15.29 | 87.94 | 59.3 | 77.5 | 67.6 | 64.5 | 70.5 | 39.9 | 40.4 | 60.0 | 30.0 | 11.3 | 17.6 | 11.88 | 0.07 |
| magnitude_ls | 40 % | 31.3 | 32.5 | 40.2 | 19.53 | 20.97 | 155.54 | 57.2 | 74.4 | 59.4 | 62.0 | 63.4 | 36.3 | 36.6 | 55.6 | 26.0 | 10.3 | 16.7 | 11.84 | 0.05 |
| magnitude_ls | 50 % | 38.9 | 40.4 | 50.0 | 35.53 | 33.89 | 265.53 | 58.1 | 70.0 | 48.6 | 57.6 | 55.0 | 29.8 | 33.0 | 50.3 | 26.4 | 9.0 | 15.9 | 11.81 | 0.03 |
| model_folding | 20 % | 15.3 | 15.9 | 19.6 | 37.70 | 49.64 | 509.11 | 53.8 | 73.1 | 56.2 | 62.4 | 61.7 | 33.5 | 35.8 | 53.8 | 27.4 | 12.5 | 18.3 | 11.66 | 3.95 |
| model_folding | 30 % | 23.6 | 24.5 | 30.4 | 113.82 | 157.86 | 1110.69 | 54.3 | 66.3 | 42.3 | 56.0 | 46.1 | 28.0 | 29.6 | 46.1 | 26.2 | 11.3 | 17.6 | 11.88 | 3.95 |
| model_folding | 40 % | 31.3 | 32.5 | 40.2 | 327.14 | 409.03 | 1654.83 | 60.4 | 58.9 | 33.8 | 52.2 | 36.2 | 25.3 | 27.4 | 42.0 | 26.1 | 10.3 | 16.7 | 11.84 | 4.23 |
| model_folding | 50 % | 38.9 | 40.4 | 50.0 | 675.19 | 827.86 | 3151.73 | 48.1 | 54.1 | 29.4 | 48.0 | 32.3 | 24.4 | 25.4 | 37.4 | 26.5 | 9.0 | 15.9 | 11.81 | 4.15 |
| nirvana | 20 % | 15.3 | 15.9 | 19.6 | 6.82 | 10.75 | 54.42 | 69.2 | 76.6 | 68.5 | 65.1 | 70.5 | 41.0 | 38.4 | 61.3 | 47.2 | 12.5 | 18.3 | 11.66 | 0.00 |
| nirvana | 30 % | 23.6 | 24.5 | 30.4 | 9.32 | 14.61 | 79.51 | 65.6 | 70.8 | 56.6 | 62.4 | 63.7 | 33.1 | 34.6 | 55.3 | 42.3 | 11.3 | 17.6 | 11.88 | 0.00 |
| nirvana | 40 % | 31.3 | 32.5 | 40.2 | 14.14 | 22.66 | 127.99 | 64.4 | 64.3 | 45.3 | 56.1 | 52.4 | 24.8 | 30.2 | 48.2 | 33.8 | 10.3 | 16.7 | 11.84 | 0.00 |
| nirvana | 50 % | 38.9 | 40.4 | 50.0 | 23.34 | 39.05 | 205.17 | 63.7 | 58.3 | 36.6 | 51.2 | 43.1 | 22.3 | 26.6 | 43.1 | 26.7 | 9.0 | 15.9 | 11.81 | 0.00 |
| osscar | 20 % | 15.3 | 15.9 | 19.6 | 7.45 | 10.29 | 46.40 | 80.2 | 77.6 | 73.3 | 71.3 | 73.5 | 42.7 | 44.4 | 66.1 | 55.2 | 12.5 | 18.3 | 11.66 | 0.05 |
| osscar | 30 % | 23.6 | 24.5 | 30.4 | 9.35 | 12.15 | 52.79 | 76.5 | 73.2 | 65.5 | 67.7 | 66.5 | 39.2 | 38.2 | 61.0 | 49.0 | 11.3 | 17.6 | 11.88 | 0.06 |
| osscar | 40 % | 31.3 | 32.5 | 40.2 | 11.72 | 14.79 | 65.68 | 72.4 | 67.6 | 56.5 | 65.5 | 58.7 | 33.2 | 32.8 | 55.2 | 40.8 | 10.3 | 16.7 | 11.84 | 0.09 |
| osscar | 50 % | 38.9 | 40.4 | 50.0 | 15.42 | 18.97 | 87.66 | 68.9 | 61.8 | 47.2 | 61.4 | 50.3 | 27.6 | 30.4 | 49.7 | 36.8 | 9.0 | 15.9 | 11.81 | 0.10 |
| ppm | 20 % | 15.3 | 15.9 | 19.6 | 7.66 | 11.08 | 57.42 | 74.7 | 79.3 | 74.5 | 70.5 | 74.2 | 44.5 | 40.6 | 65.5 | 44.0 | 12.5 | 18.3 | 11.66 | 0.01 |
| ppm | 30 % | 23.6 | 24.5 | 30.4 | 10.26 | 14.37 | 89.53 | 69.6 | 76.0 | 67.1 | 66.4 | 68.8 | 39.8 | 37.4 | 60.7 | 37.9 | 11.3 | 17.6 | 11.88 | 0.01 |
| ppm | 40 % | 31.3 | 32.5 | 40.2 | 14.73 | 21.52 | 151.39 | 60.8 | 71.7 | 56.6 | 62.7 | 61.1 | 35.4 | 34.0 | 54.6 | 28.9 | 10.3 | 16.7 | 11.84 | 0.00 |
| ppm | 50 % | 38.9 | 40.4 | 50.0 | 24.83 | 40.38 | 236.66 | 63.7 | 66.4 | 42.6 | 58.0 | 48.6 | 27.6 | 30.0 | 48.1 | 24.7 | 9.0 | 15.9 | 11.81 | 0.00 |
| prunenet | 20 % | 15.3 | 15.9 | 19.6 | 318.73 | 439.97 | 1028.54 | 69.9 | 76.3 | 62.3 | 66.7 | 70.0 | 42.1 | 33.8 | 60.2 | 37.5 | 12.5 | 18.3 | 11.66 | 1.08 |
| prunenet | 30 % | 23.6 | 24.5 | 30.4 | 19.99 | 28.17 | 477.41 | 62.4 | 71.4 | 62.3 | 64.0 | 61.0 | 35.8 | 33.4 | 55.8 | 30.0 | 11.3 | 17.6 | 11.88 | 1.03 |
| prunenet | 40 % | 31.3 | 32.5 | 40.2 | 82.90 | 90.82 | 2006.26 | 44.3 | 62.2 | 43.6 | 52.5 | 42.8 | 28.6 | 26.6 | 42.9 | 25.5 | 10.3 | 16.7 | 11.84 | 0.95 |
| prunenet | 50 % | 38.9 | 40.4 | 50.0 | 771.87 | 786.10 | 6834.69 | 37.8 | 54.8 | 30.4 | 48.9 | 30.3 | 27.3 | 26.8 | 36.6 | 22.9 | 9.0 | 15.9 | 11.81 | 0.87 |
| random_ffn | 20 % | 15.3 | 15.9 | 19.6 | 8.01 | 12.22 | 82.74 | 72.3 | 76.7 | 71.2 | 67.2 | 69.0 | 41.9 | 37.2 | 62.2 | 47.1 | 12.5 | 18.3 | 11.66 | 0.00 |
| random_ffn | 30 % | 23.6 | 24.5 | 30.4 | 13.16 | 19.30 | 162.80 | 70.5 | 71.1 | 61.9 | 63.9 | 58.8 | 35.2 | 34.6 | 56.5 | 35.8 | 11.3 | 17.6 | 11.88 | 0.00 |
| random_ffn | 40 % | 31.3 | 32.5 | 40.2 | 28.75 | 40.63 | 380.99 | 57.4 | 64.4 | 49.3 | 55.8 | 47.7 | 31.7 | 27.8 | 47.7 | 28.3 | 10.3 | 16.7 | 11.84 | 0.00 |
| random_ffn | 50 % | 38.9 | 40.4 | 50.0 | 188.42 | 233.11 | 1511.52 | 47.6 | 56.4 | 33.4 | 49.9 | 35.0 | 26.4 | 26.0 | 39.2 | 23.4 | 9.0 | 15.9 | 11.81 | 0.00 |
| wanda_sp | 20 % | 15.3 | 15.9 | 19.6 | 7.16 | 10.31 | 43.26 | 76.6 | 78.2 | 74.1 | 70.2 | 75.3 | 46.4 | 43.8 | 66.4 | 55.7 | 12.5 | 18.3 | 11.66 | 0.01 |
| wanda_sp | 30 % | 23.6 | 24.5 | 30.4 | 9.43 | 12.72 | 52.77 | 72.9 | 74.1 | 66.3 | 66.1 | 68.9 | 39.9 | 39.0 | 61.1 | 45.9 | 11.3 | 17.6 | 11.88 | 0.01 |
| wanda_sp | 40 % | 31.3 | 32.5 | 40.2 | 13.11 | 16.39 | 68.66 | 71.8 | 67.0 | 56.3 | 63.2 | 61.1 | 34.2 | 33.2 | 55.3 | 40.3 | 10.3 | 16.7 | 11.84 | 0.01 |
| wanda_sp | 50 % | 38.9 | 40.4 | 50.0 | 18.63 | 22.56 | 95.24 | 66.4 | 61.0 | 45.8 | 58.9 | 50.3 | 28.0 | 30.4 | 48.7 | 33.6 | 9.0 | 15.9 | 11.81 | 0.01 |

#### Tabla 2 — solo FFN — gemma2-2b

| método | ratio | % elim. total | % elim. sin emb. | % elim. FFN | PPL Wiki2 | PPL C4 | PPL PTB | boolq | piqa | hellaswag | winogrande | arc_easy | arc_challenge | openbookqa | media ZS | MMLU | mem. pico GB | prefill ms | decode ms/tok | compresión h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | 0 | 0.0 | 0.0 | 0.0 | 8.72 | 13.18 | 22.30 | 72.5 | 79.0 | 73.0 | 68.8 | 80.3 | 50.1 | 41.8 | 66.5 | 53.2 | 7.4 | 17.6 | 16.36 | 0.00 |
| amp | 20 % | 12.3 | 15.9 | 19.4 | 11.31 | 16.74 | 34.15 | 72.8 | 75.7 | 61.7 | 62.6 | 72.1 | 41.0 | 37.8 | 60.5 | 41.3 | 6.8 | 19.0 | 17.57 | 0.00 |
| amp | 30 % | 19.4 | 25.0 | 30.6 | 14.23 | 21.26 | 43.87 | 68.3 | 72.0 | 52.8 | 59.4 | 67.6 | 36.8 | 34.4 | 55.9 | 33.8 | 6.4 | 17.8 | 16.21 | 0.00 |
| amp | 40 % | 25.5 | 33.0 | 40.3 | 18.89 | 28.13 | 63.55 | 63.9 | 68.1 | 45.4 | 57.6 | 61.5 | 32.8 | 31.0 | 51.5 | 29.9 | 6.1 | 18.2 | 16.99 | 0.00 |
| amp | 50 % | 31.7 | 40.9 | 50.0 | 25.23 | 38.61 | 102.02 | 62.4 | 64.5 | 38.7 | 54.1 | 56.1 | 28.4 | 30.0 | 47.8 | 25.7 | 5.7 | 41.5 | 35.38 | 0.00 |
| cfsp | 20 % | 12.3 | 15.9 | 19.4 | 11.16 | 16.28 | 34.14 | 74.5 | 75.6 | 63.9 | 63.1 | 69.9 | 36.9 | 38.0 | 60.3 | 45.8 | 6.8 | 19.0 | 17.57 | 0.00 |
| cfsp | 30 % | 19.4 | 25.0 | 30.6 | 13.69 | 19.50 | 45.29 | 70.2 | 72.1 | 57.5 | 61.2 | 66.3 | 34.6 | 35.4 | 56.8 | 39.4 | 6.4 | 17.8 | 16.21 | 0.00 |
| cfsp | 40 % | 25.5 | 33.0 | 40.3 | 16.88 | 23.65 | 53.66 | 67.2 | 69.2 | 51.6 | 59.0 | 60.7 | 30.8 | 32.8 | 53.0 | 32.5 | 6.1 | 18.2 | 16.99 | 0.00 |
| cfsp | 50 % | 31.7 | 40.9 | 50.0 | 21.55 | 30.18 | 71.36 | 63.3 | 65.6 | 45.9 | 57.5 | 55.2 | 28.5 | 29.2 | 49.3 | 23.6 | 5.7 | 41.5 | 35.38 | 0.01 |
| depgraph | 20 % | 12.3 | 15.9 | 19.4 | 6.56e+04 | 4.08e+04 | 2.37e+05 | 39.0 | 51.8 | 27.2 | 50.3 | 26.3 | 23.2 | 26.0 | 34.8 | 23.0 | 6.8 | 19.0 | 17.57 | 0.00 |
| depgraph | 30 % | 19.4 | 25.0 | 30.6 | 9.23e+05 | 5.59e+05 | 1.31e+06 | 43.2 | 48.4 | 25.8 | 52.5 | 26.1 | 24.5 | 28.0 | 35.5 | 22.9 | 6.4 | 17.8 | 16.21 | 0.00 |
| depgraph | 40 % | 25.5 | 33.0 | 40.3 | 1e+06 | 5.46e+05 | 1.39e+06 | 39.7 | 48.6 | 25.5 | 50.9 | 24.2 | 25.0 | 27.6 | 34.5 | 23.1 | 6.1 | 18.2 | 16.99 | 0.00 |
| depgraph | 50 % | 31.7 | 40.9 | 50.0 | 6.32e+05 | 3.53e+05 | 2.99e+06 | 37.8 | 51.2 | 25.8 | 53.1 | 25.5 | 25.7 | 28.6 | 35.4 | 24.4 | 5.7 | 41.5 | 35.38 | 0.00 |
| flap | 20 % | 12.3 | 15.9 | 19.4 | 11.71 | 16.93 | 33.56 | 71.3 | 75.5 | 61.9 | 65.0 | 72.7 | 41.5 | 39.6 | 61.1 | 43.7 | 6.7 | 18.1 | 16.74 | 0.00 |
| flap | 30 % | 19.4 | 25.0 | 30.6 | 14.85 | 21.47 | 49.71 | 69.6 | 72.7 | 54.3 | 60.8 | 65.2 | 35.5 | 37.4 | 56.5 | 38.2 | 6.4 | 17.9 | 16.49 | 0.00 |
| flap | 40 % | 25.5 | 32.9 | 40.3 | 18.94 | 26.89 | 72.58 | 64.0 | 70.3 | 48.6 | 58.6 | 60.1 | 31.5 | 35.4 | 52.6 | 29.0 | 6.0 | 18.5 | 17.19 | 0.00 |
| flap | 50 % | 31.7 | 40.9 | 50.0 | 25.14 | 35.04 | 106.10 | 63.2 | 67.0 | 43.4 | 57.5 | 56.9 | 28.6 | 29.8 | 49.5 | 26.2 | 5.7 | 18.0 | 16.61 | 0.00 |
| functional_networks | 20 % | 12.3 | 15.9 | 19.4 | 13.14 | 19.02 | 38.08 | 64.2 | 73.9 | 61.3 | 62.8 | 69.4 | 42.2 | 34.8 | 58.4 | 33.2 | 6.8 | 19.0 | 17.57 | 0.80 |
| functional_networks | 30 % | 19.4 | 25.0 | 30.6 | 18.60 | 27.75 | 62.26 | 63.1 | 69.0 | 52.0 | 58.8 | 61.4 | 32.5 | 32.4 | 52.8 | 28.3 | 6.4 | 17.8 | 16.21 | 0.63 |
| functional_networks | 40 % | 25.5 | 33.0 | 40.3 | 39.74 | 57.19 | 168.12 | 62.0 | 65.0 | 41.9 | 53.6 | 48.0 | 24.6 | 29.2 | 46.3 | 24.6 | 6.1 | 18.2 | 16.99 | 0.78 |
| functional_networks | 50 % | 31.7 | 40.9 | 50.0 | 116.25 | 141.78 | 401.09 | 61.6 | 59.0 | 33.6 | 51.8 | 36.3 | 23.2 | 25.2 | 41.5 | 24.8 | 5.7 | 41.5 | 35.38 | 0.64 |
| llm_pruner | 20 % | 12.3 | 15.9 | 19.4 | 13.55 | 19.93 | 38.75 | 68.9 | 74.1 | 59.4 | 61.9 | 72.5 | 40.9 | 34.8 | 58.9 | 41.3 | 6.8 | 19.0 | 17.57 | 0.00 |
| llm_pruner | 30 % | 19.4 | 25.0 | 30.6 | 19.89 | 28.38 | 58.22 | 62.2 | 71.5 | 50.8 | 57.1 | 67.6 | 35.7 | 34.4 | 54.2 | 32.8 | 6.4 | 17.8 | 16.21 | 0.00 |
| llm_pruner | 40 % | 25.5 | 33.0 | 40.3 | 28.96 | 41.28 | 82.37 | 62.1 | 68.3 | 44.6 | 57.5 | 58.6 | 28.5 | 32.0 | 50.2 | 27.9 | 6.1 | 18.2 | 16.99 | 0.00 |
| llm_pruner | 50 % | 31.7 | 40.9 | 50.0 | 42.12 | 58.45 | 190.48 | 57.2 | 64.0 | 39.7 | 55.7 | 53.7 | 25.3 | 29.4 | 46.4 | 27.2 | 5.7 | 41.5 | 35.38 | 0.00 |
| mag_sp | 20 % | 12.3 | 15.9 | 19.4 | 1.97e+06 | 1.36e+06 | 2.2e+06 | 38.0 | 50.4 | 25.7 | 48.7 | 27.1 | 24.1 | 27.8 | 34.6 | 24.4 | 6.8 | 19.0 | 17.57 | 0.00 |
| mag_sp | 30 % | 19.4 | 25.0 | 30.6 | 5.14e+07 | 1.72e+07 | 2.16e+07 | 37.9 | 50.5 | 25.9 | 49.9 | 25.9 | 23.8 | 30.0 | 34.8 | 22.9 | 6.4 | 17.8 | 16.21 | 0.00 |
| mag_sp | 40 % | 25.5 | 33.0 | 40.3 | 8.7e+06 | 3.59e+06 | 1.07e+07 | 38.7 | 50.1 | 26.5 | 49.9 | 25.4 | 24.1 | 29.2 | 34.8 | 22.9 | 6.1 | 18.2 | 16.99 | 0.00 |
| mag_sp | 50 % | 31.7 | 40.9 | 50.0 | 2.03e+07 | 8.87e+06 | 5.04e+07 | 48.5 | 50.4 | 26.6 | 49.8 | 26.8 | 23.3 | 28.4 | 36.3 | 22.9 | 5.7 | 41.5 | 35.38 | 0.00 |
| magnitude | 20 % | 12.3 | 15.9 | 19.4 | 5.68e+04 | 3.55e+04 | 2.13e+05 | 39.0 | 54.1 | 27.0 | 48.9 | 27.4 | 22.8 | 26.2 | 35.1 | 23.0 | 6.8 | 19.0 | 17.57 | 0.00 |
| magnitude | 30 % | 19.4 | 25.0 | 30.6 | 8.3e+05 | 5.3e+05 | 1.28e+06 | 43.1 | 47.9 | 26.0 | 51.2 | 25.8 | 24.2 | 26.2 | 34.9 | 22.9 | 6.4 | 17.8 | 16.21 | 0.00 |
| magnitude | 40 % | 25.5 | 33.0 | 40.3 | 8.93e+05 | 5.01e+05 | 1.24e+06 | 39.1 | 50.1 | 25.7 | 49.5 | 25.6 | 25.2 | 27.6 | 34.7 | 23.3 | 6.1 | 18.2 | 16.99 | 0.00 |
| magnitude | 50 % | 31.7 | 40.9 | 50.0 | 6.32e+05 | 3.65e+05 | 2.84e+06 | 37.9 | 49.7 | 25.9 | 51.9 | 25.8 | 24.8 | 27.2 | 34.8 | 24.6 | 5.7 | 41.5 | 35.38 | 0.00 |
| magnitude_ls | 20 % | 12.3 | 15.9 | 19.4 | 14.22 | 19.69 | 84.00 | 70.5 | 75.4 | 61.6 | 64.2 | 69.8 | 38.5 | 38.2 | 59.7 | 31.9 | 6.8 | 19.0 | 17.57 | 0.02 |
| magnitude_ls | 30 % | 19.4 | 25.0 | 30.6 | 18.93 | 26.01 | 163.93 | 63.9 | 72.7 | 54.2 | 61.9 | 62.8 | 33.7 | 36.4 | 55.1 | 28.6 | 6.4 | 17.8 | 16.21 | 0.02 |
| magnitude_ls | 40 % | 25.5 | 33.0 | 40.3 | 26.10 | 36.06 | 231.67 | 63.9 | 69.8 | 46.9 | 58.1 | 59.9 | 28.6 | 33.4 | 51.5 | 27.1 | 6.1 | 18.2 | 16.99 | 0.01 |
| magnitude_ls | 50 % | 31.7 | 40.9 | 50.0 | 38.56 | 52.10 | 385.99 | 62.1 | 65.9 | 39.6 | 55.2 | 54.9 | 26.0 | 28.6 | 47.5 | 25.1 | 5.7 | 41.5 | 35.38 | 0.01 |
| model_folding | 20 % | 12.3 | 15.9 | 19.4 | 6388.89 | 2941.72 | 6.49e+04 | 52.7 | 53.4 | 28.5 | 50.6 | 28.5 | 23.5 | 29.4 | 38.1 | 25.5 | 6.8 | 19.0 | 17.57 | 0.72 |
| model_folding | 30 % | 19.4 | 25.0 | 30.6 | 2.68e+04 | 2.44e+04 | 1.84e+05 | 48.9 | 51.1 | 27.4 | 52.3 | 26.7 | 23.2 | 28.8 | 36.9 | 23.6 | 6.4 | 17.8 | 16.21 | 0.70 |
| model_folding | 40 % | 25.5 | 33.0 | 40.3 | 1.19e+05 | 9.56e+04 | 4.27e+05 | 40.5 | 49.3 | 26.8 | 50.7 | 25.5 | 24.1 | 27.0 | 34.9 | 24.1 | 6.1 | 18.2 | 16.99 | 0.71 |
| model_folding | 50 % | 31.7 | 40.9 | 50.0 | 9.93e+05 | 7.23e+05 | 1.11e+06 | 37.8 | 50.7 | 25.9 | 50.4 | 26.3 | 25.1 | 29.0 | 35.0 | 24.7 | 5.7 | 41.5 | 35.38 | 0.72 |
| nirvana | 20 % | 12.3 | 15.9 | 19.4 | 12.50 | 19.19 | 34.14 | 71.3 | 75.1 | 60.2 | 62.6 | 71.8 | 40.5 | 34.4 | 59.4 | 42.6 | 6.8 | 19.0 | 17.57 | 0.00 |
| nirvana | 30 % | 19.4 | 25.0 | 30.6 | 18.25 | 29.65 | 56.16 | 67.9 | 70.6 | 49.5 | 59.7 | 66.5 | 34.0 | 33.8 | 54.6 | 37.5 | 6.4 | 17.8 | 16.21 | 0.00 |
| nirvana | 40 % | 25.5 | 33.0 | 40.3 | 28.81 | 50.40 | 93.58 | 63.2 | 65.3 | 42.6 | 56.0 | 59.6 | 28.2 | 31.2 | 49.5 | 30.5 | 6.1 | 18.2 | 16.99 | 0.00 |
| nirvana | 50 % | 31.7 | 40.9 | 50.0 | 44.69 | 79.74 | 143.87 | 62.1 | 61.5 | 37.1 | 52.1 | 54.4 | 25.2 | 28.0 | 45.8 | 27.4 | 5.7 | 41.5 | 35.38 | 0.00 |
| osscar | 20 % | 12.3 | 15.9 | 19.4 | 11.39 | 16.16 | 38.71 | 66.9 | 76.1 | 64.5 | 66.3 | 73.1 | 41.6 | 39.4 | 61.1 | 40.7 | 6.8 | 19.0 | 17.57 | 0.02 |
| osscar | 30 % | 19.4 | 25.0 | 30.6 | 13.61 | 19.03 | 55.15 | 68.5 | 72.6 | 56.6 | 61.5 | 67.2 | 35.1 | 34.8 | 56.6 | 35.6 | 6.4 | 17.8 | 16.21 | 0.02 |
| osscar | 40 % | 25.5 | 33.0 | 40.3 | 16.50 | 22.98 | 73.03 | 67.9 | 69.7 | 49.7 | 60.7 | 62.0 | 29.9 | 31.6 | 53.1 | 28.5 | 6.1 | 18.2 | 16.99 | 0.02 |
| osscar | 50 % | 31.7 | 40.9 | 50.0 | 20.69 | 29.15 | 80.91 | 62.8 | 66.8 | 42.7 | 56.3 | 57.5 | 25.3 | 27.0 | 48.3 | 25.6 | 5.7 | 41.5 | 35.38 | 0.03 |
| ppm | 20 % | 12.3 | 15.9 | 19.4 | 12.94 | 19.05 | 37.29 | 65.1 | 75.0 | 64.3 | 65.4 | 67.6 | 36.5 | 37.2 | 58.7 | 40.7 | 6.8 | 19.0 | 17.57 | 0.00 |
| ppm | 30 % | 19.4 | 25.0 | 30.6 | 17.89 | 26.17 | 53.60 | 63.4 | 72.7 | 55.1 | 61.9 | 59.0 | 32.3 | 34.0 | 54.1 | 28.7 | 6.4 | 17.8 | 16.21 | 0.00 |
| ppm | 40 % | 25.5 | 33.0 | 40.3 | 26.53 | 39.43 | 86.49 | 62.5 | 70.1 | 47.7 | 57.8 | 55.7 | 30.3 | 32.0 | 50.9 | 26.0 | 6.1 | 18.2 | 16.99 | 0.00 |
| ppm | 50 % | 31.7 | 40.9 | 50.0 | 40.00 | 61.77 | 157.38 | 60.5 | 67.2 | 40.0 | 53.6 | 51.7 | 25.9 | 33.2 | 47.4 | 26.2 | 5.7 | 41.5 | 35.38 | 0.00 |
| prunenet | 20 % | 12.3 | 15.9 | 19.4 | 17.50 | 24.40 | 60.85 | 66.3 | 72.5 | 57.4 | 61.9 | 65.4 | 36.4 | 37.0 | 56.7 | 29.4 | 6.8 | 19.0 | 17.57 | 0.15 |
| prunenet | 30 % | 19.4 | 25.0 | 30.6 | 31.99 | 41.21 | 114.55 | 62.1 | 67.8 | 47.8 | 57.5 | 57.1 | 30.6 | 30.6 | 50.5 | 25.6 | 6.4 | 17.8 | 16.21 | 0.16 |
| prunenet | 40 % | 25.5 | 33.0 | 40.3 | 198.54 | 213.93 | 1020.10 | 57.0 | 60.1 | 34.5 | 52.1 | 42.8 | 25.9 | 26.2 | 42.7 | 24.7 | 6.1 | 18.2 | 16.99 | 0.15 |
| prunenet | 50 % | 31.7 | 40.9 | 50.0 | 2525.37 | 1282.24 | 9802.16 | 41.1 | 52.8 | 29.0 | 51.1 | 33.0 | 23.4 | 29.2 | 37.1 | 23.9 | 5.7 | 41.5 | 35.38 | 0.16 |
| random_ffn | 20 % | 12.3 | 15.9 | 19.4 | 14.65 | 20.73 | 42.37 | 61.8 | 73.0 | 60.6 | 62.2 | 68.4 | 36.0 | 37.2 | 57.0 | 36.4 | 6.8 | 19.0 | 17.57 | 0.00 |
| random_ffn | 30 % | 19.4 | 25.0 | 30.6 | 25.21 | 33.09 | 81.89 | 59.9 | 68.0 | 51.5 | 57.9 | 58.9 | 31.2 | 33.2 | 51.5 | 28.3 | 6.4 | 17.8 | 16.21 | 0.00 |
| random_ffn | 40 % | 25.5 | 33.0 | 40.3 | 60.12 | 72.47 | 263.60 | 56.8 | 62.0 | 43.4 | 51.8 | 48.4 | 27.5 | 33.0 | 46.1 | 23.6 | 6.1 | 18.2 | 16.99 | 0.00 |
| random_ffn | 50 % | 31.7 | 40.9 | 50.0 | 300.29 | 275.91 | 809.00 | 59.0 | 56.5 | 34.7 | 50.8 | 38.8 | 23.1 | 26.6 | 41.4 | 23.3 | 5.7 | 41.5 | 35.38 | 0.00 |
| wanda_sp | 20 % | 12.3 | 15.9 | 19.4 | 11.44 | 17.03 | 35.13 | 69.1 | 75.0 | 61.5 | 63.9 | 72.3 | 41.7 | 38.4 | 60.3 | 42.2 | 6.8 | 19.0 | 17.57 | 0.00 |
| wanda_sp | 30 % | 19.4 | 25.0 | 30.6 | 15.16 | 22.82 | 47.78 | 65.6 | 72.5 | 53.0 | 60.1 | 67.2 | 35.5 | 36.8 | 55.8 | 35.1 | 6.4 | 17.8 | 16.21 | 0.00 |
| wanda_sp | 40 % | 25.5 | 33.0 | 40.3 | 19.96 | 29.13 | 62.99 | 63.4 | 68.3 | 45.7 | 57.9 | 60.9 | 31.0 | 33.0 | 51.4 | 33.3 | 6.1 | 18.2 | 16.99 | 0.00 |
| wanda_sp | 50 % | 31.7 | 40.9 | 50.0 | 26.62 | 37.88 | 91.90 | 62.5 | 65.6 | 39.7 | 52.6 | 54.0 | 28.3 | 29.8 | 47.5 | 25.4 | 5.7 | 41.5 | 35.38 | 0.00 |

#### Tabla 2 — solo FFN — pythia-410m

| método | ratio | % elim. total | % elim. sin emb. | % elim. FFN | PPL Wiki2 | PPL C4 | PPL PTB | boolq | piqa | hellaswag | winogrande | arc_easy | arc_challenge | openbookqa | media ZS | MMLU | mem. pico GB | prefill ms | decode ms/tok | compresión h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | 0 | 0.0 | 0.0 | 0.0 | 16.56 | 21.47 | 29.57 | 58.7 | 66.4 | 40.4 | 53.7 | 51.5 | 24.3 | 29.6 | 46.4 | 26.7 | 1.1 | 6.4 | 6.21 | 0.00 |
| amp | 20 % | 9.3 | 12.5 | 18.7 | 1.63e+04 | 1.18e+04 | 1.29e+04 | 62.1 | 53.2 | 27.7 | 50.3 | 27.4 | 23.4 | 28.0 | 38.9 | 24.5 | 1.0 | 6.5 | 6.40 | 0.00 |
| amp | 30 % | 15.5 | 20.8 | 31.2 | 2.08e+04 | 1.9e+04 | 2.75e+04 | 62.2 | 51.4 | 27.0 | 51.9 | 27.2 | 26.0 | 29.0 | 39.2 | 23.8 | 1.0 | 6.5 | 6.41 | 0.00 |
| amp | 40 % | 20.2 | 27.1 | 40.6 | 2.03e+04 | 1.67e+04 | 3.11e+04 | 62.2 | 50.6 | 26.5 | 50.6 | 26.1 | 24.5 | 28.2 | 38.4 | 24.4 | 0.9 | 6.6 | 6.41 | 0.00 |
| amp | 50 % | 24.8 | 33.3 | 50.0 | 1.69e+04 | 1.32e+04 | 2.6e+04 | 61.9 | 51.0 | 26.5 | 51.1 | 26.1 | 26.6 | 27.2 | 38.6 | 23.1 | 0.9 | 6.5 | 6.34 | 0.00 |
| cfsp | 20 % | 9.3 | 12.5 | 18.7 | 119.90 | 104.36 | 204.65 | 49.1 | 58.2 | 32.4 | 52.0 | 38.9 | 21.7 | 25.4 | 39.7 | 26.4 | 1.0 | 6.5 | 6.40 | 0.00 |
| cfsp | 30 % | 15.5 | 20.8 | 31.2 | 402.99 | 303.76 | 628.76 | 44.0 | 56.1 | 29.9 | 51.1 | 34.6 | 19.9 | 25.4 | 37.3 | 24.5 | 1.0 | 6.5 | 6.41 | 0.00 |
| cfsp | 40 % | 20.2 | 27.1 | 40.6 | 1028.54 | 655.53 | 1163.31 | 42.1 | 55.5 | 28.6 | 49.0 | 31.4 | 22.2 | 25.2 | 36.3 | 24.8 | 0.9 | 6.6 | 6.41 | 0.00 |
| cfsp | 50 % | 24.8 | 33.3 | 50.0 | 4097.15 | 2205.21 | 5535.82 | 38.0 | 53.7 | 27.2 | 50.1 | 28.7 | 23.2 | 26.0 | 35.3 | 23.5 | 0.9 | 6.5 | 6.34 | 0.00 |
| depgraph | 20 % | 9.3 | 12.5 | 18.7 | 486.14 | 345.74 | 490.16 | 41.6 | 60.4 | 29.1 | 50.3 | 36.8 | 26.9 | 25.6 | 38.7 | 23.3 | 1.0 | 6.5 | 6.40 | 0.00 |
| depgraph | 30 % | 15.5 | 20.8 | 31.2 | 1.26e+04 | 5412.48 | 1e+04 | 37.8 | 54.0 | 26.1 | 48.8 | 28.7 | 24.1 | 27.2 | 35.2 | 23.5 | 1.0 | 6.5 | 6.41 | 0.00 |
| depgraph | 40 % | 20.2 | 27.1 | 40.6 | 2.49e+04 | 1.27e+04 | 1.66e+04 | 38.4 | 50.7 | 26.1 | 49.5 | 28.8 | 24.1 | 25.8 | 34.8 | 24.0 | 0.9 | 6.6 | 6.41 | 0.00 |
| depgraph | 50 % | 24.8 | 33.3 | 50.0 | 4.86e+04 | 3.1e+04 | 3.06e+04 | 40.0 | 51.7 | 26.4 | 51.2 | 27.3 | 24.7 | 26.6 | 35.4 | 23.3 | 0.9 | 6.5 | 6.34 | 0.00 |
| flap | 20 % | 9.3 | 12.5 | 18.7 | 32.96 | 34.20 | 49.12 | 61.7 | 62.4 | 36.2 | 52.2 | 43.1 | 24.0 | 26.0 | 43.6 | 27.1 | 1.0 | 6.5 | 6.40 | 0.00 |
| flap | 30 % | 15.5 | 20.8 | 31.2 | 61.46 | 63.12 | 89.91 | 60.6 | 59.7 | 32.9 | 51.6 | 39.3 | 22.9 | 23.8 | 41.5 | 26.5 | 1.0 | 6.5 | 6.41 | 0.00 |
| flap | 40 % | 20.2 | 27.1 | 40.6 | 109.29 | 104.73 | 141.96 | 61.0 | 57.8 | 30.4 | 52.7 | 36.0 | 21.2 | 23.8 | 40.4 | 25.8 | 0.9 | 6.6 | 6.41 | 0.00 |
| flap | 50 % | 24.8 | 33.3 | 50.0 | 215.57 | 187.46 | 321.69 | 52.4 | 55.0 | 29.2 | 51.1 | 32.0 | 21.9 | 23.4 | 37.9 | 25.2 | 0.9 | 6.5 | 6.34 | 0.00 |
| functional_networks | 20 % | 9.3 | 12.5 | 18.7 | 37.68 | 43.87 | 61.06 | 61.3 | 62.7 | 35.0 | 52.2 | 44.9 | 23.0 | 25.6 | 43.5 | 26.5 | 1.0 | 6.5 | 6.40 | 0.14 |
| functional_networks | 30 % | 15.5 | 20.8 | 31.2 | 131.72 | 117.38 | 200.76 | 61.7 | 57.3 | 31.3 | 51.1 | 35.2 | 22.5 | 24.8 | 40.6 | 25.1 | 1.0 | 6.5 | 6.41 | 0.15 |
| functional_networks | 40 % | 20.2 | 27.1 | 40.6 | 819.26 | 607.51 | 1117.43 | 42.0 | 53.7 | 28.2 | 50.8 | 29.4 | 23.6 | 26.0 | 36.3 | 24.1 | 0.9 | 6.6 | 6.41 | 0.16 |
| functional_networks | 50 % | 24.8 | 33.3 | 50.0 | 4562.33 | 2584.49 | 5656.00 | 38.3 | 51.5 | 26.9 | 50.3 | 27.9 | 23.6 | 26.6 | 35.0 | 23.2 | 0.9 | 6.5 | 6.34 | 0.18 |
| llm_pruner | 20 % | 9.3 | 12.5 | 18.7 | 53.40 | 52.14 | 79.58 | 43.0 | 60.4 | 33.6 | 53.3 | 41.7 | 20.4 | 27.0 | 39.9 | 25.1 | 1.0 | 6.5 | 6.40 | 0.00 |
| llm_pruner | 30 % | 15.5 | 20.8 | 31.2 | 296.37 | 210.49 | 295.82 | 48.0 | 55.7 | 28.5 | 50.4 | 33.5 | 22.4 | 25.6 | 37.7 | 25.2 | 1.0 | 6.5 | 6.41 | 0.00 |
| llm_pruner | 40 % | 20.2 | 27.1 | 40.6 | 3647.16 | 1683.68 | 4295.68 | 47.4 | 52.2 | 26.6 | 51.3 | 28.7 | 22.9 | 25.4 | 36.4 | 23.4 | 0.9 | 6.6 | 6.41 | 0.00 |
| llm_pruner | 50 % | 24.8 | 33.3 | 50.0 | 1.72e+04 | 1.15e+04 | 1.1e+04 | 61.6 | 53.3 | 26.9 | 49.3 | 27.0 | 23.9 | 26.8 | 38.4 | 23.6 | 0.9 | 6.5 | 6.34 | 0.00 |
| mag_sp | 20 % | 9.3 | 12.5 | 18.7 | 194.62 | 283.12 | 313.84 | 38.1 | 60.5 | 32.2 | 50.7 | 39.3 | 23.5 | 24.6 | 38.4 | 25.4 | 1.0 | 6.5 | 6.40 | 0.00 |
| mag_sp | 30 % | 15.5 | 20.8 | 31.2 | 2.13e+04 | 1.56e+04 | 1.8e+04 | 49.0 | 54.4 | 26.4 | 52.7 | 26.4 | 25.0 | 26.4 | 37.2 | 23.8 | 1.0 | 6.5 | 6.41 | 0.00 |
| mag_sp | 40 % | 20.2 | 27.1 | 40.6 | 1.54e+05 | 9.27e+04 | 1.33e+05 | 51.3 | 51.2 | 26.0 | 49.8 | 25.6 | 25.7 | 27.6 | 36.7 | 23.3 | 0.9 | 6.6 | 6.41 | 0.00 |
| mag_sp | 50 % | 24.8 | 33.3 | 50.0 | 1.82e+05 | 1.33e+05 | 1.22e+05 | 38.0 | 49.7 | 26.4 | 50.2 | 28.8 | 24.4 | 27.4 | 35.0 | 22.9 | 0.9 | 6.5 | 6.34 | 0.00 |
| magnitude | 20 % | 9.3 | 12.5 | 18.7 | 476.11 | 343.45 | 470.79 | 41.9 | 60.8 | 29.2 | 50.0 | 37.5 | 25.9 | 25.4 | 38.7 | 23.4 | 1.0 | 6.5 | 6.40 | 0.00 |
| magnitude | 30 % | 15.5 | 20.8 | 31.2 | 1.27e+04 | 5226.26 | 9944.20 | 38.0 | 53.6 | 26.3 | 49.1 | 28.2 | 24.7 | 27.4 | 35.3 | 23.5 | 1.0 | 6.5 | 6.41 | 0.00 |
| magnitude | 40 % | 20.2 | 27.1 | 40.6 | 2.38e+04 | 1.21e+04 | 1.53e+04 | 38.7 | 51.7 | 25.9 | 50.9 | 28.8 | 24.1 | 24.6 | 34.9 | 24.4 | 0.9 | 6.6 | 6.41 | 0.00 |
| magnitude | 50 % | 24.8 | 33.3 | 50.0 | 4.59e+04 | 2.84e+04 | 2.87e+04 | 40.2 | 52.0 | 26.5 | 50.8 | 27.2 | 26.1 | 25.8 | 35.5 | 23.3 | 0.9 | 6.5 | 6.34 | 0.00 |
| magnitude_ls | 20 % | 9.3 | 12.5 | 18.7 | 22.31 | 26.77 | 39.25 | 61.9 | 64.9 | 37.4 | 52.2 | 47.7 | 23.8 | 28.6 | 45.2 | 26.7 | 1.0 | 6.5 | 6.40 | 0.00 |
| magnitude_ls | 30 % | 15.5 | 20.8 | 31.2 | 29.06 | 32.95 | 50.67 | 61.8 | 62.6 | 35.4 | 54.5 | 44.8 | 23.7 | 26.2 | 44.2 | 26.6 | 1.0 | 6.5 | 6.41 | 0.00 |
| magnitude_ls | 40 % | 20.2 | 27.1 | 40.6 | 39.28 | 40.38 | 65.26 | 62.0 | 62.6 | 34.3 | 51.5 | 42.8 | 24.0 | 26.4 | 43.4 | 25.4 | 0.9 | 6.6 | 6.41 | 0.00 |
| magnitude_ls | 50 % | 24.8 | 33.3 | 50.0 | 57.97 | 52.56 | 84.98 | 62.0 | 60.4 | 32.5 | 53.6 | 39.3 | 23.7 | 27.2 | 42.7 | 24.9 | 0.9 | 6.5 | 6.34 | 0.00 |
| model_folding | 20 % | 9.3 | 12.5 | 18.7 | 497.18 | 558.64 | 506.40 | 51.0 | 53.3 | 28.6 | 50.5 | 31.8 | 22.5 | 24.4 | 37.5 | 24.0 | 1.0 | 6.5 | 6.40 | 0.03 |
| model_folding | 30 % | 15.5 | 20.8 | 31.2 | 1159.16 | 999.79 | 2061.36 | 44.2 | 53.0 | 27.1 | 48.1 | 30.4 | 22.9 | 25.4 | 35.9 | 24.5 | 1.0 | 6.5 | 6.41 | 0.03 |
| model_folding | 40 % | 20.2 | 27.1 | 40.6 | 4398.63 | 3603.78 | 6523.84 | 39.0 | 53.1 | 26.6 | 50.8 | 30.5 | 24.2 | 28.0 | 36.0 | 25.2 | 0.9 | 6.6 | 6.41 | 0.04 |
| model_folding | 50 % | 24.8 | 33.3 | 50.0 | 1.19e+04 | 1.1e+04 | 1.65e+04 | 38.6 | 53.2 | 26.2 | 51.9 | 30.4 | 23.8 | 27.8 | 36.0 | 24.1 | 0.9 | 6.5 | 6.34 | 0.03 |
| nirvana | 20 % | 9.3 | 12.5 | 18.7 | 43.21 | 46.98 | 71.54 | 59.3 | 62.5 | 35.0 | 50.1 | 42.7 | 23.2 | 26.6 | 42.8 | 27.2 | 1.0 | 6.5 | 6.40 | 0.00 |
| nirvana | 30 % | 15.5 | 20.8 | 31.2 | 321.86 | 228.32 | 600.52 | 57.0 | 58.5 | 30.0 | 50.4 | 35.6 | 24.0 | 25.6 | 40.2 | 26.5 | 1.0 | 6.5 | 6.41 | 0.00 |
| nirvana | 40 % | 20.2 | 27.1 | 40.6 | 6671.79 | 2720.44 | 5620.37 | 61.6 | 54.1 | 27.1 | 50.4 | 29.8 | 22.0 | 24.8 | 38.6 | 24.3 | 0.9 | 6.6 | 6.41 | 0.00 |
| nirvana | 50 % | 24.8 | 33.3 | 50.0 | 1.86e+04 | 1.08e+04 | 1.85e+04 | 54.6 | 53.2 | 26.7 | 51.1 | 27.0 | 23.3 | 27.2 | 37.6 | 23.6 | 0.9 | 6.5 | 6.34 | 0.00 |
| osscar | 20 % | 9.3 | 12.5 | 18.7 | 22.36 | 26.30 | 38.23 | 60.6 | 64.9 | 37.1 | 53.0 | 47.9 | 23.7 | 27.4 | 44.9 | 26.1 | 1.0 | 6.5 | 6.40 | 0.00 |
| osscar | 30 % | 15.5 | 20.8 | 31.2 | 27.49 | 30.34 | 40.87 | 61.9 | 63.3 | 35.7 | 52.0 | 44.9 | 22.2 | 26.0 | 43.7 | 26.7 | 1.0 | 6.5 | 6.41 | 0.00 |
| osscar | 40 % | 20.2 | 27.1 | 40.6 | 33.92 | 36.33 | 48.18 | 62.2 | 61.3 | 34.2 | 52.2 | 43.6 | 20.8 | 26.2 | 42.9 | 26.1 | 0.9 | 6.6 | 6.41 | 0.00 |
| osscar | 50 % | 24.8 | 33.3 | 50.0 | 40.95 | 43.23 | 58.01 | 62.0 | 60.2 | 33.1 | 51.4 | 42.7 | 22.0 | 25.2 | 42.4 | 26.3 | 0.9 | 6.5 | 6.34 | 0.00 |
| ppm | 20 % | 9.3 | 12.5 | 18.7 | 169.55 | 139.46 | 187.43 | 44.8 | 61.0 | 30.9 | 52.6 | 38.4 | 22.5 | 28.4 | 39.8 | 24.0 | 1.0 | 6.5 | 6.40 | 0.00 |
| ppm | 30 % | 15.5 | 20.8 | 31.2 | 1718.46 | 1289.91 | 2473.30 | 49.4 | 53.5 | 27.3 | 48.8 | 32.7 | 23.4 | 25.8 | 37.3 | 24.4 | 1.0 | 6.5 | 6.41 | 0.00 |
| ppm | 40 % | 20.2 | 27.1 | 40.6 | 7665.26 | 5291.61 | 8884.34 | 37.9 | 51.5 | 26.4 | 50.4 | 27.7 | 24.6 | 26.4 | 35.0 | 23.0 | 0.9 | 6.6 | 6.41 | 0.00 |
| ppm | 50 % | 24.8 | 33.3 | 50.0 | 3.94e+04 | 2.4e+04 | 2.37e+04 | 37.9 | 50.7 | 26.4 | 50.5 | 28.2 | 24.8 | 25.2 | 34.8 | 24.0 | 0.9 | 6.5 | 6.34 | 0.00 |
| prunenet | 20 % | 9.3 | 12.5 | 18.7 | 42.44 | 47.43 | 80.50 | 45.6 | 61.6 | 34.2 | 51.1 | 42.6 | 23.6 | 27.4 | 40.9 | 25.9 | 1.0 | 6.5 | 6.40 | 0.13 |
| prunenet | 30 % | 15.5 | 20.8 | 31.2 | 291.37 | 266.06 | 577.54 | 59.1 | 56.4 | 29.1 | 52.3 | 31.7 | 24.8 | 23.4 | 39.6 | 24.7 | 1.0 | 6.5 | 6.41 | 0.07 |
| prunenet | 40 % | 20.2 | 27.1 | 40.6 | 3907.17 | 4002.55 | 1.01e+04 | 37.8 | 51.3 | 27.2 | 50.2 | 28.8 | 22.9 | 25.4 | 34.8 | 23.1 | 0.9 | 6.6 | 6.41 | 0.11 |
| prunenet | 50 % | 24.8 | 33.3 | 50.0 | 1.85e+04 | 1.14e+04 | 1.86e+04 | 40.7 | 52.1 | 26.2 | 50.0 | 28.5 | 24.7 | 26.6 | 35.5 | 23.0 | 0.9 | 6.5 | 6.34 | 0.08 |
| random_ffn | 20 % | 9.3 | 12.5 | 18.7 | 47.84 | 53.37 | 71.31 | 56.5 | 61.9 | 34.7 | 49.9 | 43.7 | 23.0 | 26.4 | 42.3 | 26.0 | 1.0 | 6.5 | 6.40 | 0.00 |
| random_ffn | 30 % | 15.5 | 20.8 | 31.2 | 387.43 | 332.50 | 644.12 | 57.3 | 56.3 | 29.5 | 49.7 | 33.5 | 24.1 | 24.4 | 39.3 | 24.0 | 1.0 | 6.5 | 6.41 | 0.00 |
| random_ffn | 40 % | 20.2 | 27.1 | 40.6 | 5570.25 | 3115.72 | 7313.99 | 55.0 | 53.8 | 27.4 | 49.7 | 29.0 | 25.3 | 25.2 | 37.9 | 24.9 | 0.9 | 6.6 | 6.41 | 0.00 |
| random_ffn | 50 % | 24.8 | 33.3 | 50.0 | 1.64e+04 | 1.39e+04 | 1.6e+04 | 38.8 | 51.0 | 26.2 | 49.5 | 28.8 | 26.3 | 26.0 | 35.2 | 23.5 | 0.9 | 6.5 | 6.34 | 0.00 |
| wanda_sp | 20 % | 9.3 | 12.5 | 18.7 | 98.65 | 89.11 | 171.51 | 39.7 | 59.5 | 32.3 | 50.4 | 38.7 | 21.6 | 27.2 | 38.5 | 24.6 | 1.0 | 6.5 | 6.40 | 0.00 |
| wanda_sp | 30 % | 15.5 | 20.8 | 31.2 | 1608.44 | 1031.50 | 2575.31 | 37.8 | 53.5 | 28.0 | 52.4 | 31.4 | 23.1 | 26.2 | 36.1 | 23.1 | 1.0 | 6.5 | 6.41 | 0.00 |
| wanda_sp | 40 % | 20.2 | 27.1 | 40.6 | 7969.61 | 3084.31 | 6672.88 | 37.8 | 52.6 | 26.7 | 49.6 | 27.3 | 24.3 | 27.4 | 35.1 | 23.0 | 0.9 | 6.6 | 6.41 | 0.00 |
| wanda_sp | 50 % | 24.8 | 33.3 | 50.0 | 3.27e+04 | 1.88e+04 | 4.16e+04 | 38.0 | 51.8 | 26.1 | 49.6 | 27.0 | 26.7 | 28.4 | 35.4 | 23.1 | 0.9 | 6.5 | 6.34 | 0.00 |

#### Tabla 3 — recuperación LoRA (métodos «Rec.», modo nativo) — llama2-7b

| método | ratio | % elim. total | % elim. sin emb. | % elim. FFN | PPL Wiki2 | PPL C4 | PPL PTB | boolq | piqa | hellaswag | winogrande | arc_easy | arc_challenge | openbookqa | media ZS | MMLU | mem. pico GB | prefill ms | decode ms/tok | compresión h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | 0 | 0.0 | 0.0 | 0.0 | 5.47 | 7.27 | 32.92 | 77.8 | 78.8 | 76.0 | 69.2 | 76.3 | 46.2 | 44.0 | 66.9 | 45.7 | 13.7 | 19.8 | 10.37 | 0.00 |
| amp | 20 % | 20.3 | 21.2 | 20.8 | 8.24 | 10.06 | 48.99 | 75.7 | 77.5 | 73.0 | 65.7 | 74.2 | 44.4 | 41.4 | 64.6 | 31.9 | 10.9 | 31.7 | 10.31 | 0.01 |
| amp | 30 % | 30.0 | 31.2 | 31.2 | 10.66 | 12.24 | 70.92 | 71.0 | 74.1 | 67.7 | 61.7 | 68.7 | 38.7 | 39.2 | 60.2 | 28.5 | 9.6 | 26.6 | 11.92 | 0.01 |
| amp | 40 % | 39.7 | 41.3 | 41.6 | 14.73 | 15.30 | 342.98 | 66.1 | 70.7 | 59.7 | 56.2 | 61.9 | 35.5 | 35.0 | 55.0 | 24.3 | 8.3 | 25.2 | 10.99 | 0.01 |
| amp | 50 % | 50.4 | 52.4 | 52.0 | 105.55 | 56.12 | 410.68 | 48.6 | 60.6 | 37.6 | 52.0 | 42.3 | 25.4 | 29.2 | 42.2 | 25.6 | 6.9 | 35.4 | 10.32 | 0.01 |
| cfsp | 20 % | 20.0 | 20.8 | 31.1 | 7.50 | 9.90 | 44.25 | 75.3 | 75.2 | 72.6 | 67.9 | 72.8 | 43.1 | 41.4 | 64.0 | 42.4 | 11.0 | 17.9 | 10.69 | 0.01 |
| cfsp | 30 % | 29.9 | 31.2 | 46.6 | 9.25 | 12.11 | 55.57 | 69.7 | 72.3 | 66.5 | 64.8 | 64.6 | 38.0 | 39.2 | 59.3 | 39.1 | 9.7 | 16.7 | 10.65 | 0.01 |
| cfsp | 40 % | 40.0 | 41.7 | 62.3 | 12.87 | 15.65 | 120.81 | 66.5 | 67.7 | 56.1 | 60.4 | 54.0 | 29.6 | 34.4 | 52.7 | 27.4 | 8.3 | 15.7 | 10.39 | 0.01 |
| cfsp | 50 % | 50.0 | 52.0 | 77.8 | 20.37 | 22.58 | 4441.08 | 61.8 | 60.3 | 43.7 | 55.8 | 42.8 | 25.6 | 27.8 | 45.4 | 26.4 | 7.0 | 15.0 | 10.35 | 0.01 |
| llm_pruner | 20 % | 19.8 | 20.6 | 20.8 | 10.63 | 10.88 | 64.97 | 70.5 | 76.3 | 71.0 | 64.6 | 72.4 | 41.3 | 39.6 | 62.2 | 27.9 | 11.1 | 25.1 | 10.46 | 0.00 |
| llm_pruner | 30 % | 29.8 | 31.0 | 31.2 | 14.99 | 13.65 | 84.42 | 66.1 | 75.6 | 65.0 | 60.4 | 67.2 | 36.3 | 41.2 | 58.8 | 25.7 | 9.7 | 24.0 | 10.25 | 0.00 |
| llm_pruner | 40 % | 39.7 | 41.3 | 41.6 | 23.98 | 17.65 | 127.65 | 61.2 | 71.8 | 56.0 | 54.5 | 60.4 | 31.7 | 34.8 | 52.9 | 25.7 | 8.4 | 34.0 | 10.45 | 0.00 |
| llm_pruner | 50 % | 49.6 | 51.6 | 52.0 | 32.62 | 24.10 | 185.98 | 59.1 | 67.3 | 45.4 | 51.5 | 51.7 | 26.5 | 30.0 | 47.4 | 24.6 | 7.1 | 27.1 | 10.04 | 0.00 |
| nirvana | 20 % | 20.3 | 21.1 | 21.2 | 41.35 | 16.38 | 75.98 | 68.5 | 61.0 | 65.8 | 51.7 | 41.9 | 29.6 | 29.8 | 49.8 | 30.6 | 11.0 | 18.1 | 10.64 | 0.00 |
| nirvana | 30 % | 30.3 | 31.6 | 31.8 | 301.75 | 309.65 | 577.50 | 52.0 | 51.7 | 27.3 | 49.3 | 27.1 | 27.6 | 24.0 | 37.0 | 23.0 | 9.7 | 16.8 | 10.40 | 0.00 |
| nirvana | 40 % | 40.4 | 42.1 | 42.3 | 509.91 | 21.13 | 102.79 | 52.6 | 54.6 | 49.5 | 48.8 | 33.8 | 28.8 | 25.0 | 41.9 | 25.8 | 8.3 | 15.3 | 11.03 | 0.00 |
| nirvana | 50 % | 50.6 | 52.7 | 52.9 | 963.70 | 28.42 | 189.66 | 40.6 | 54.1 | 40.1 | 50.7 | 31.6 | 27.1 | 27.8 | 38.9 | 25.3 | 6.9 | 14.0 | 10.66 | 0.00 |
| shortened_llm | 20 % | 21.0 | 21.9 | 21.9 | 8.12 | 10.92 | 54.71 | 60.2 | 76.3 | 66.1 | 57.9 | 67.4 | 36.9 | 39.6 | 57.8 | 26.4 | 10.9 | 15.9 | 9.89 | 0.00 |
| shortened_llm | 30 % | 30.0 | 31.2 | 31.2 | 10.05 | 12.48 | 68.12 | 55.7 | 73.6 | 60.2 | 54.4 | 64.3 | 33.5 | 36.2 | 54.0 | 26.7 | 9.7 | 13.9 | 7.41 | 0.00 |
| shortened_llm | 40 % | 39.0 | 40.6 | 40.6 | 12.69 | 15.31 | 81.98 | 60.3 | 70.1 | 54.1 | 53.4 | 58.2 | 31.5 | 35.2 | 51.8 | 26.0 | 8.5 | 11.9 | 6.10 | 0.00 |
| shortened_llm | 50 % | 51.1 | 53.1 | 53.1 | 21.22 | 21.53 | 161.51 | 61.2 | 64.6 | 41.8 | 51.9 | 49.0 | 25.5 | 32.8 | 46.7 | 25.9 | 6.8 | 9.5 | 4.99 | 0.00 |

#### Tabla 3 — recuperación LoRA (métodos «Rec.», modo nativo) — qwen2.5-7b

| método | ratio | % elim. total | % elim. sin emb. | % elim. FFN | PPL Wiki2 | PPL C4 | PPL PTB | boolq | piqa | hellaswag | winogrande | arc_easy | arc_challenge | openbookqa | media ZS | MMLU | mem. pico GB | prefill ms | decode ms/tok | compresión h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | 0 | 0.0 | 0.0 | 0.0 | 6.85 | 11.89 | 12.79 | 84.6 | 79.7 | 79.0 | 72.8 | 80.4 | 51.3 | 47.2 | 70.7 | 74.2 | 15.9 | 19.2 | 10.73 | 0.00 |
| cfsp | 20 % | 20.0 | 23.3 | 26.7 | 9.75 | 15.11 | 15.72 | 82.4 | 75.0 | 71.7 | 67.7 | 74.0 | 44.5 | 41.4 | 65.2 | 60.4 | 12.9 | 16.7 | 10.72 | 0.01 |
| cfsp | 30 % | 30.0 | 35.0 | 40.1 | 12.13 | 18.02 | 18.71 | 77.8 | 71.2 | 63.8 | 63.4 | 66.3 | 37.8 | 38.2 | 59.8 | 51.4 | 11.3 | 15.3 | 10.58 | 0.01 |
| cfsp | 40 % | 40.0 | 46.7 | 53.4 | 15.49 | 22.26 | 23.81 | 64.7 | 66.2 | 54.8 | 58.6 | 59.4 | 32.0 | 32.8 | 52.6 | 38.3 | 9.8 | 14.5 | 10.64 | 0.01 |
| cfsp | 50 % | 50.0 | 58.3 | 66.7 | 22.11 | 28.27 | 31.05 | 56.0 | 62.8 | 46.0 | 56.0 | 53.3 | 27.6 | 29.4 | 47.3 | 28.1 | 8.3 | 13.0 | 10.64 | 0.01 |
| llm_pruner | 20 % | 19.6 | 22.9 | 23.3 | 11.00 | 17.27 | 20.10 | 68.5 | 75.6 | 66.6 | 60.5 | 74.9 | 44.3 | 40.8 | 61.6 | 51.7 | 13.0 | 28.5 | 10.14 | 0.00 |
| llm_pruner | 30 % | 28.3 | 33.1 | 35.0 | 13.92 | 21.02 | 25.00 | 63.0 | 72.8 | 58.1 | 55.1 | 65.2 | 35.3 | 34.4 | 54.8 | 41.6 | 11.6 | 25.3 | 10.25 | 0.00 |
| llm_pruner | 40 % | 39.2 | 45.8 | 46.7 | 22.52 | 30.35 | 37.85 | 62.1 | 67.5 | 46.6 | 52.0 | 56.9 | 30.9 | 31.8 | 49.7 | 29.9 | 10.0 | 14.1 | 10.64 | 0.00 |
| llm_pruner | 50 % | 47.9 | 56.0 | 58.4 | 30.80 | 40.08 | 49.06 | 61.4 | 62.4 | 39.0 | 49.8 | 52.4 | 26.4 | 30.6 | 46.0 | 26.4 | 8.7 | 18.1 | 10.25 | 0.00 |
| nirvana | 20 % | 20.1 | 23.5 | 23.5 | 14.13 | 20.57 | 25.66 | 72.6 | 73.7 | 70.2 | 63.3 | 75.7 | 52.7 | 39.4 | 63.9 | 52.7 | 12.9 | 16.8 | 10.84 | 0.00 |
| nirvana | 30 % | 30.0 | 35.0 | 35.1 | 24.92 | 31.31 | 52.28 | 59.5 | 68.8 | 60.2 | 55.7 | 68.7 | 42.0 | 38.2 | 56.1 | 38.8 | 11.4 | 15.7 | 10.78 | 0.00 |
| nirvana | 40 % | 40.4 | 47.2 | 47.3 | 41.94 | 47.00 | 115.13 | 48.9 | 64.6 | 48.5 | 53.4 | 57.3 | 32.8 | 31.6 | 48.1 | 33.8 | 9.8 | 14.5 | 10.92 | 0.00 |
| nirvana | 50 % | 49.7 | 58.0 | 58.4 | 77.63 | 78.15 | 248.87 | 44.0 | 60.7 | 38.8 | 52.1 | 48.2 | 27.5 | 29.8 | 43.0 | 25.8 | 8.4 | 13.1 | 10.60 | 0.00 |
| shortened_llm | 20 % | 21.4 | 25.0 | 25.0 | 9.86 | 16.30 | 19.83 | 61.0 | 76.5 | 66.0 | 55.6 | 75.3 | 45.5 | 41.4 | 60.2 | 32.1 | 12.6 | 14.6 | 7.94 | 0.00 |
| shortened_llm | 30 % | 30.6 | 35.7 | 35.7 | 12.36 | 20.27 | 26.22 | 60.4 | 74.7 | 59.2 | 54.1 | 71.5 | 40.0 | 38.8 | 57.0 | 26.9 | 11.2 | 12.7 | 6.85 | 0.00 |
| shortened_llm | 40 % | 39.8 | 46.4 | 46.4 | 18.22 | 27.71 | 36.95 | 49.5 | 70.1 | 48.4 | 52.0 | 63.7 | 29.9 | 37.6 | 50.2 | 26.7 | 9.8 | 10.9 | 5.99 | 0.00 |
| shortened_llm | 50 % | 49.0 | 57.1 | 57.1 | 34.01 | 47.63 | 64.44 | 60.0 | 64.1 | 37.5 | 49.2 | 51.2 | 24.8 | 30.2 | 45.3 | 25.5 | 8.4 | 8.9 | 4.70 | 0.00 |

#### Tabla 3 — recuperación LoRA (métodos «Rec.», modo nativo) — qwen3-8b

| método | ratio | % elim. total | % elim. sin emb. | % elim. FFN | PPL Wiki2 | PPL C4 | PPL PTB | boolq | piqa | hellaswag | winogrande | arc_easy | arc_challenge | openbookqa | media ZS | MMLU | mem. pico GB | prefill ms | decode ms/tok | compresión h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | 0 | 0.0 | 0.0 | 0.0 | 9.73 | 15.43 | 17.17 | 86.6 | 77.7 | 74.9 | 68.0 | 83.4 | 56.6 | 41.8 | 69.9 | 74.9 | 17.1 | 24.8 | 16.60 | 0.00 |
| cfsp | 20 % | 20.0 | 23.6 | 30.1 | 11.27 | 17.13 | 18.01 | 82.6 | 73.9 | 70.1 | 67.9 | 72.9 | 43.0 | 39.2 | 64.2 | 63.8 | 13.8 | 22.3 | 16.32 | 0.01 |
| cfsp | 30 % | 30.0 | 35.4 | 45.2 | 14.35 | 20.81 | 22.52 | 62.2 | 69.5 | 61.8 | 63.7 | 65.2 | 39.2 | 35.6 | 56.8 | 53.4 | 12.1 | 21.1 | 16.28 | 0.01 |
| cfsp | 40 % | 40.0 | 47.2 | 60.3 | 21.25 | 27.15 | 28.86 | 62.4 | 66.1 | 51.8 | 60.9 | 57.6 | 30.9 | 31.4 | 51.6 | 43.1 | 10.5 | 19.9 | 16.06 | 0.01 |
| cfsp | 50 % | 50.0 | 59.0 | 75.4 | 64.70 | 63.84 | 49.27 | 60.9 | 62.5 | 41.2 | 54.9 | 49.4 | 28.3 | 28.0 | 46.4 | 24.7 | 8.9 | 18.6 | 16.38 | 0.01 |
| llm_pruner | 20 % | 19.5 | 23.0 | 23.6 | 12.85 | 19.97 | 23.56 | 72.1 | 73.8 | 63.9 | 57.9 | 74.3 | 43.7 | 35.6 | 60.2 | 53.5 | 13.9 | 36.0 | 15.78 | 0.00 |
| llm_pruner | 30 % | 29.2 | 34.5 | 35.4 | 17.73 | 25.53 | 33.12 | 64.8 | 69.7 | 53.9 | 57.6 | 66.2 | 36.0 | 32.8 | 54.4 | 31.7 | 12.3 | 46.8 | 16.06 | 0.00 |
| llm_pruner | 40 % | 39.0 | 46.0 | 47.2 | 24.60 | 34.31 | 44.94 | 55.0 | 64.7 | 43.3 | 51.0 | 55.6 | 29.2 | 30.8 | 47.1 | 27.5 | 10.7 | 26.2 | 15.61 | 0.00 |
| llm_pruner | 50 % | 48.7 | 57.5 | 59.0 | 45.07 | 50.11 | 66.05 | 57.6 | 59.6 | 35.2 | 51.1 | 48.8 | 25.0 | 28.8 | 43.7 | 23.6 | 9.2 | 32.4 | 15.36 | 0.00 |
| nirvana | 20 % | 20.3 | 23.9 | 23.7 | 13.87 | 20.42 | 27.71 | 71.6 | 73.0 | 66.0 | 57.9 | 75.0 | 47.6 | 34.6 | 60.8 | 53.0 | 13.8 | 22.4 | 16.14 | 0.00 |
| nirvana | 30 % | 30.0 | 35.3 | 35.4 | 18.85 | 27.45 | 43.46 | 55.6 | 68.0 | 54.7 | 55.3 | 65.8 | 37.3 | 35.4 | 53.1 | 42.0 | 12.2 | 21.1 | 16.57 | 0.00 |
| nirvana | 40 % | 39.9 | 47.0 | 47.3 | 34.07 | 43.55 | 69.24 | 53.3 | 62.6 | 42.8 | 52.8 | 55.1 | 29.9 | 28.8 | 46.5 | 31.7 | 10.6 | 19.4 | 16.44 | 0.00 |
| nirvana | 50 % | 49.5 | 58.4 | 59.1 | 64.20 | 78.29 | 145.52 | 47.7 | 60.5 | 34.3 | 50.9 | 47.5 | 26.4 | 29.8 | 42.4 | 26.1 | 9.0 | 19.7 | 18.45 | 0.00 |
| shortened_llm | 20 % | 18.8 | 22.2 | 22.2 | 12.56 | 20.50 | 25.58 | 62.7 | 74.5 | 62.6 | 58.6 | 75.1 | 47.2 | 41.8 | 60.3 | 38.1 | 14.0 | 19.7 | 12.30 | 0.00 |
| shortened_llm | 30 % | 30.6 | 36.1 | 36.1 | 19.01 | 28.02 | 35.08 | 51.9 | 70.9 | 49.6 | 53.4 | 66.0 | 33.5 | 35.8 | 51.6 | 26.4 | 12.0 | 16.3 | 10.54 | 0.00 |
| shortened_llm | 40 % | 40.0 | 47.2 | 47.2 | 25.76 | 36.83 | 45.30 | 46.4 | 65.8 | 41.6 | 54.0 | 58.5 | 30.3 | 33.4 | 47.1 | 25.0 | 10.5 | 13.8 | 8.39 | 0.00 |
| shortened_llm | 50 % | 49.5 | 58.3 | 58.3 | 45.53 | 58.29 | 69.72 | 62.0 | 61.5 | 33.9 | 52.2 | 47.6 | 24.6 | 26.8 | 44.1 | 25.5 | 9.0 | 11.2 | 7.53 | 0.00 |

#### Tabla 3 — recuperación LoRA (métodos «Rec.», modo nativo) — mistral-7b

| método | ratio | % elim. total | % elim. sin emb. | % elim. FFN | PPL Wiki2 | PPL C4 | PPL PTB | boolq | piqa | hellaswag | winogrande | arc_easy | arc_challenge | openbookqa | media ZS | MMLU | mem. pico GB | prefill ms | decode ms/tok | compresión h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | 0 | 0.0 | 0.0 | 0.0 | 5.25 | 8.38 | 36.71 | 83.8 | 82.2 | 81.1 | 73.7 | 80.8 | 53.8 | 43.8 | 71.3 | 62.5 | 14.8 | 20.9 | 11.55 | 0.00 |
| cfsp | 20 % | 20.0 | 20.8 | 25.7 | 7.31 | 10.70 | 46.69 | 80.6 | 78.6 | 75.7 | 68.1 | 75.5 | 49.3 | 41.2 | 67.0 | 55.7 | 11.9 | — | — | 0.01 |
| cfsp | 30 % | 29.9 | 31.1 | 38.4 | 9.01 | 13.12 | 54.10 | 76.2 | 72.7 | 69.4 | 65.5 | 68.6 | 40.9 | 36.6 | 61.4 | 52.8 | 10.4 | — | — | 0.01 |
| cfsp | 40 % | 40.0 | 41.5 | 51.3 | 11.60 | 16.51 | 69.41 | 67.6 | 67.5 | 59.9 | 61.6 | 60.7 | 35.6 | 34.0 | 55.3 | 45.8 | 9.0 | — | — | 0.01 |
| cfsp | 50 % | 50.0 | 51.9 | 64.3 | 19.99 | 24.78 | 90.05 | 64.3 | 64.6 | 51.0 | 59.4 | 53.7 | 30.0 | 30.2 | 50.5 | 35.0 | 7.5 | — | — | 0.01 |
| llm_pruner | 20 % | 19.9 | 20.7 | 20.8 | 7.90 | 11.70 | 59.61 | 62.7 | 77.3 | 71.1 | 64.8 | 74.3 | 46.6 | 38.6 | 62.2 | 43.0 | 11.9 | — | — | 0.00 |
| llm_pruner | 30 % | 29.9 | 31.0 | 31.1 | 9.86 | 14.13 | 75.12 | 62.2 | 73.6 | 63.2 | 58.7 | 66.7 | 38.5 | 36.0 | 57.0 | 29.8 | 10.5 | — | — | 0.00 |
| llm_pruner | 40 % | 39.8 | 41.3 | 41.5 | 12.48 | 17.47 | 96.37 | 62.2 | 70.5 | 54.4 | 54.9 | 59.7 | 33.2 | 32.4 | 52.4 | 25.9 | 9.0 | — | — | 0.00 |
| llm_pruner | 50 % | 49.8 | 51.7 | 51.9 | 17.13 | 22.84 | 129.56 | 60.7 | 65.2 | 44.8 | 53.1 | 50.3 | 27.5 | 28.6 | 47.2 | 25.2 | 7.6 | — | — | 0.00 |
| nirvana | 20 % | 20.3 | 21.1 | 21.1 | 9.93 | 14.05 | 174.65 | 63.4 | 67.8 | 28.9 | 49.0 | 35.2 | 27.4 | 25.4 | 42.4 | 35.1 | 11.9 | — | — | 0.00 |
| nirvana | 30 % | 30.2 | 31.3 | 31.4 | 12.76 | 20.28 | 181.97 | 57.6 | 63.7 | 30.1 | 50.7 | 34.0 | 26.3 | 24.0 | 40.9 | 27.7 | 10.4 | — | — | 0.00 |
| nirvana | 40 % | 40.0 | 41.5 | 41.5 | 25.00 | 37.02 | 6213.50 | 46.7 | 56.5 | 26.6 | 50.3 | 29.0 | 25.8 | 22.6 | 36.8 | 24.5 | 9.0 | — | — | 0.00 |
| nirvana | 50 % | 50.1 | 52.0 | 52.1 | 58.99 | 130.17 | 8121.33 | 58.4 | 51.6 | 26.7 | 49.5 | 27.6 | 27.0 | 24.6 | 37.9 | 24.6 | 7.5 | — | — | 0.00 |
| shortened_llm | 20 % | 21.1 | 21.9 | 21.9 | 8.31 | 12.38 | 80.76 | 59.6 | 78.9 | 69.9 | 57.3 | 73.5 | 41.0 | 39.8 | 60.0 | 25.7 | 11.7 | — | — | 0.00 |
| shortened_llm | 30 % | 30.1 | 31.2 | 31.2 | 9.86 | 14.41 | 89.58 | 58.4 | 76.6 | 64.2 | 55.6 | 68.4 | 35.2 | 37.6 | 56.6 | 25.5 | 10.4 | — | — | 0.00 |
| shortened_llm | 40 % | 39.2 | 40.6 | 40.6 | 39.06 | 67.94 | 247.12 | 50.3 | 72.7 | 55.4 | 52.8 | 60.8 | 32.9 | 35.2 | 51.4 | 25.7 | 9.1 | — | — | 0.00 |
| shortened_llm | 50 % | 51.2 | 53.1 | 53.1 | 167.02 | 264.53 | 782.95 | 45.5 | 67.5 | 44.4 | 52.4 | 50.4 | 27.7 | 30.2 | 45.5 | 24.7 | 7.3 | 10.0 | 5.67 | 0.00 |

#### Tabla 3 — recuperación LoRA (métodos «Rec.», modo nativo) — gemma2-2b

| método | ratio | % elim. total | % elim. sin emb. | % elim. FFN | PPL Wiki2 | PPL C4 | PPL PTB | boolq | piqa | hellaswag | winogrande | arc_easy | arc_challenge | openbookqa | media ZS | MMLU | mem. pico GB | prefill ms | decode ms/tok | compresión h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | 0 | 0.0 | 0.0 | 0.0 | 8.72 | 13.18 | 22.30 | 72.5 | 79.0 | 73.0 | 68.8 | 80.3 | 50.1 | 41.8 | 66.5 | 53.2 | 7.4 | 17.6 | 16.36 | 0.00 |
| cfsp | 20 % | 20.0 | 25.8 | 31.5 | 13.72 | 19.20 | 42.61 | 71.8 | 73.4 | 60.9 | 61.2 | 68.4 | 38.7 | 36.8 | 58.8 | 40.1 | 6.3 | 18.3 | 16.99 | 0.00 |
| cfsp | 30 % | 30.1 | 38.8 | 47.4 | 18.59 | 24.73 | 59.19 | 63.6 | 68.7 | 51.0 | 56.1 | 59.3 | 29.9 | 31.0 | 51.4 | 27.2 | 5.8 | 17.8 | 16.56 | 0.00 |
| cfsp | 40 % | 39.9 | 51.6 | 63.0 | 24.84 | 31.74 | 115.50 | 62.8 | 64.3 | 42.7 | 55.0 | 54.7 | 28.2 | 30.6 | 48.3 | 27.3 | 5.3 | 18.2 | 16.94 | 0.00 |
| cfsp | 50 % | 49.9 | 64.5 | 78.8 | 36.19 | 44.56 | 158.88 | 62.2 | 61.5 | 35.7 | 53.1 | 48.5 | 24.5 | 29.0 | 44.9 | 26.7 | 4.8 | 18.2 | 16.86 | 0.00 |
| llm_pruner | 20 % | 19.1 | 24.6 | 25.8 | 15.00 | 21.42 | 41.72 | 63.2 | 72.9 | 57.4 | 58.2 | 70.0 | 38.7 | 36.2 | 56.6 | 30.9 | 6.4 | — | — | 0.00 |
| llm_pruner | 30 % | 30.0 | 38.7 | 38.7 | 23.72 | 31.27 | 98.42 | 56.9 | 68.5 | 44.9 | 55.6 | 59.7 | 29.6 | 33.4 | 49.8 | 26.4 | 5.9 | — | — | 0.00 |
| llm_pruner | 40 % | 38.1 | 49.3 | 51.7 | 31.34 | 38.81 | 135.20 | 61.8 | 65.6 | 38.5 | 52.5 | 55.1 | 29.1 | 31.2 | 47.7 | 25.5 | 5.4 | — | — | 0.00 |
| llm_pruner | 50 % | 49.0 | 63.3 | 64.6 | 66.80 | 64.79 | 310.96 | 62.2 | 61.6 | 32.2 | 51.4 | 48.8 | 24.6 | 27.2 | 44.0 | 24.4 | 4.9 | — | — | 0.00 |
| nirvana | 20 % | 20.0 | 25.9 | 26.0 | 16.53 | 22.58 | 65.65 | 65.5 | 72.8 | 59.8 | 56.7 | 69.7 | 38.4 | 37.4 | 57.2 | 31.2 | 6.4 | 17.9 | 16.41 | 0.00 |
| nirvana | 30 % | 29.9 | 38.6 | 38.8 | 32.75 | 38.89 | 170.57 | 60.9 | 66.1 | 44.4 | 53.0 | 58.0 | 28.2 | 31.8 | 48.9 | 26.0 | 5.9 | 18.5 | 17.04 | 0.00 |
| nirvana | 40 % | 39.6 | 51.2 | 52.1 | 46.76 | 51.60 | 228.50 | 52.4 | 62.9 | 36.6 | 51.0 | 52.7 | 24.2 | 28.0 | 44.0 | 24.6 | 5.4 | 18.3 | 16.74 | 0.00 |
| nirvana | 50 % | 49.3 | 63.7 | 64.8 | 81.23 | 80.43 | 488.38 | 57.3 | 60.7 | 31.7 | 50.8 | 45.5 | 24.1 | 29.4 | 42.8 | 24.5 | 4.8 | 18.1 | 16.61 | 0.00 |
| shortened_llm | 20 % | 20.8 | 26.9 | 26.9 | 13.35 | 19.32 | 40.16 | 60.1 | 76.1 | 59.6 | 55.8 | 70.7 | 35.9 | 37.0 | 56.5 | 25.1 | 6.3 | 13.8 | 12.61 | 0.00 |
| shortened_llm | 30 % | 29.8 | 38.5 | 38.5 | 20.13 | 26.80 | 79.99 | 62.1 | 72.5 | 51.4 | 53.7 | 65.2 | 33.4 | 35.4 | 53.4 | 23.8 | 5.8 | 11.7 | 10.52 | 0.00 |
| shortened_llm | 40 % | 38.7 | 50.0 | 50.0 | 40.35 | 39.68 | 163.36 | 62.2 | 67.6 | 42.4 | 51.5 | 58.3 | 28.3 | 31.2 | 48.8 | 23.8 | 5.3 | 10.0 | 8.86 | 0.00 |
| shortened_llm | 50 % | 50.6 | 65.4 | 65.4 | 130.02 | 98.87 | 927.11 | 61.7 | 60.3 | 30.3 | 54.1 | 43.1 | 24.5 | 26.8 | 43.0 | 22.9 | 4.8 | — | — | 0.00 |

#### Tabla 3 — recuperación LoRA (métodos «Rec.», modo nativo) — pythia-410m

| método | ratio | % elim. total | % elim. sin emb. | % elim. FFN | PPL Wiki2 | PPL C4 | PPL PTB | boolq | piqa | hellaswag | winogrande | arc_easy | arc_challenge | openbookqa | media ZS | MMLU | mem. pico GB | prefill ms | decode ms/tok | compresión h |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dense | 0 | 0.0 | 0.0 | 0.0 | 16.56 | 21.47 | 29.57 | 58.7 | 66.4 | 40.4 | 53.7 | 51.5 | 24.3 | 29.6 | 46.4 | 26.7 | 1.1 | 6.4 | 6.21 | 0.00 |
| amp | 20 % | 19.5 | 26.2 | 26.8 | 355.36 | 80.67 | 1044.38 | 58.5 | 57.6 | 28.6 | 52.2 | 32.5 | 23.8 | 27.8 | 40.1 | 23.8 | 0.9 | — | — | 0.00 |
| amp | 30 % | 29.3 | 39.3 | 40.3 | 1155.17 | 168.51 | 2697.25 | 44.6 | 56.7 | 27.4 | 52.1 | 33.2 | 23.2 | 25.2 | 37.5 | 24.4 | 0.9 | — | — | 0.00 |
| amp | 40 % | 40.6 | 54.5 | 53.6 | 2288.81 | 436.81 | 6512.10 | 55.8 | 53.0 | 27.0 | 52.6 | 31.1 | 23.5 | 26.0 | 38.5 | 23.3 | 0.8 | — | — | 0.00 |
| amp | 50 % | 50.4 | 67.6 | 67.1 | 1758.02 | 539.29 | 4950.67 | 46.8 | 54.2 | 27.0 | 51.1 | 30.8 | 22.6 | 27.6 | 37.1 | 24.7 | 0.7 | — | — | 0.00 |
| cfsp | 20 % | 20.0 | 26.8 | 40.2 | 43.85 | 48.58 | 71.34 | 50.8 | 61.4 | 33.2 | 50.7 | 41.5 | 22.9 | 27.0 | 41.1 | 26.0 | 0.9 | — | — | 0.00 |
| cfsp | 30 % | 30.1 | 40.3 | 60.5 | 67.61 | 69.53 | 96.66 | 56.1 | 59.0 | 30.4 | 50.4 | 39.4 | 22.3 | 25.4 | 40.4 | 24.9 | 0.8 | — | — | 0.00 |
| cfsp | 40 % | 40.1 | 53.7 | 80.6 | 147.32 | 113.38 | 216.59 | 53.0 | 56.8 | 28.2 | 51.0 | 34.6 | 21.2 | 24.8 | 38.5 | 26.4 | 0.8 | — | — | 0.00 |
| cfsp | 50 % | 44.9 | 60.2 | 90.4 | 309.79 | 189.80 | 482.85 | 45.3 | 55.1 | 27.8 | 49.3 | 32.6 | 21.8 | 26.8 | 37.0 | 24.2 | 0.7 | — | — | 0.00 |
| llm_pruner | 20 % | 19.2 | 25.7 | 26.8 | 48.13 | 53.09 | 76.23 | 54.8 | 62.7 | 33.7 | 53.3 | 43.9 | 24.2 | 28.0 | 42.9 | 26.2 | 0.9 | — | — | 0.00 |
| llm_pruner | 30 % | 29.3 | 39.3 | 40.2 | 71.86 | 65.41 | 117.72 | 62.0 | 59.1 | 31.1 | 51.1 | 39.7 | 24.1 | 25.8 | 41.8 | 24.7 | 0.9 | — | — | 0.00 |
| llm_pruner | 40 % | 39.5 | 52.9 | 53.6 | 159.90 | 110.73 | 252.44 | 61.3 | 57.0 | 28.3 | 51.9 | 36.5 | 23.4 | 24.2 | 40.4 | 24.4 | 0.8 | — | — | 0.00 |
| llm_pruner | 50 % | 49.6 | 66.6 | 67.1 | 329.20 | 173.60 | 586.05 | 42.4 | 55.8 | 27.2 | 50.8 | 34.4 | 22.8 | 23.6 | 36.7 | 25.0 | 0.7 | — | — | 0.00 |
| nirvana | 20 % | 20.6 | 27.6 | 27.6 | 1647.35 | 896.06 | 1445.17 | 41.7 | 51.8 | 27.0 | 50.2 | 29.1 | 22.7 | 28.2 | 35.8 | 24.1 | 0.9 | — | — | 0.00 |
| nirvana | 30 % | 30.1 | 40.4 | 40.4 | 4099.33 | 1294.34 | 3007.17 | 38.1 | 52.2 | 26.6 | 51.9 | 30.0 | 22.8 | 26.4 | 35.4 | 24.2 | 0.9 | — | — | 0.00 |
| nirvana | 40 % | 40.1 | 53.7 | 53.7 | 1945.73 | 758.46 | 2003.10 | 38.2 | 53.4 | 25.9 | 50.4 | 29.9 | 24.1 | 26.6 | 35.5 | 24.2 | 0.8 | — | — | 0.00 |
| nirvana | 50 % | 49.8 | 66.7 | 67.2 | 1906.62 | 646.29 | 2407.37 | 38.3 | 52.3 | 25.7 | 51.3 | 28.6 | 23.3 | 26.8 | 35.2 | 22.9 | 0.7 | — | — | 0.00 |
| shortened_llm | 20 % | 18.6 | 25.0 | 25.0 | 40.08 | 45.70 | 66.04 | 56.2 | 62.9 | 33.2 | 52.6 | 46.3 | 23.8 | 28.8 | 43.4 | 26.6 | 0.9 | — | — | 0.00 |
| shortened_llm | 30 % | 31.1 | 41.7 | 41.7 | 88.21 | 79.10 | 148.37 | 49.4 | 59.7 | 30.3 | 51.5 | 40.7 | 23.6 | 25.6 | 40.1 | 26.3 | 0.8 | — | — | 0.00 |
| shortened_llm | 40 % | 40.4 | 54.2 | 54.2 | 174.40 | 128.51 | 295.02 | 59.2 | 56.4 | 28.4 | 51.0 | 36.2 | 22.6 | 23.6 | 39.6 | 24.0 | 0.8 | — | — | 0.00 |
| shortened_llm | 50 % | 49.7 | 66.7 | 66.7 | 678.39 | 271.43 | 1015.65 | 44.2 | 55.4 | 25.9 | 51.1 | 31.2 | 23.3 | 26.8 | 36.8 | 23.2 | 0.7 | 2.4 | 2.31 | 0.00 |

<!-- filas: 1002 con resultado, 0 PENDIENTE, 4 no válidas -->

---

## 9. Experimentos adicionales pedidos por los revisores (todo.md)

Resultados en `bench/results/todo_results.md` (regenerable con `bench/tests/todo_report.py`) y
`bench/results/paired_tests.md` (`bench/tests/paired_tests.py`). Conclusiones: **PENDIENTE**.
- §1 Reajuste LS común sobre la selección de cada método solo FFN (variantes `mask` y `ls`; definición del LS en
  el informe). Hecho en los 6 modelos al 30 y 50 %.
- §2 Diagnóstico de la PTB de Magnitud+LS (λ × {1, 10, 100}, calibración C4 o C4 + WikiText-2-train): hecho.
- §3 Latencia con CUDA graphs (torch.compile reduce-overhead) y anchos alineados a 128: hecho en los 6 modelos (c04).
- §4 Asignación por capa a igual presupuesto FFN (modo `ffn_alloc`): hecho para FLAP, CFSP y NIRVANA × 6 modelos ×
  4 ratios (72 runs, latencia en c04); OSSCAR y AMP no tienen reparto propio.
- §5 Pruebas pareadas (McNemar por tarea y bootstrap pareado de la media zero-shot, Holm) sobre OSSCAR, FLAP,
  CFSP, Wanda-sp, Putri y Magnitud+LS (solo FFN, 30 %): hecho en los 3 modelos.
- Hardware: estos experimentos (salvo §3) se ejecutaron en c03 (H100); los `orig` de la Tabla 2 en c04 (H200).
  La latencia se mide siempre en c04.

---

## 10. Conclusiones

**PENDIENTE.** La campaña ya ha terminado en los 6 modelos; falta revisar los resultados y redactarlas.

Preguntas que deberán responder las conclusiones (guía del survey y de C1), todas **PENDIENTES**:
- Ranking de métodos por calidad (PPL y media zero-shot/MMLU) a igualdad de parámetros: **PENDIENTE**.
- Eliminación frente a fusión, proyección, bajo rango y profundidad: **PENDIENTE**.
- Efecto de la compensación/reconstrucción (Magnitud frente a Magnitud+LS, FLAP, OSSCAR): **PENDIENTE**.
- Configuración nativa frente a solo FFN (¿cuánto aporta podar atención/capas además del FFN?): **PENDIENTE**.
- Ganancia real de memoria y latencia frente a reducción de parámetros: **PENDIENTE**.
- Cuánto recupera LoRA y si cambia el ranking: **PENDIENTE**.
- Consistencia entre familias de modelos (Llama, Qwen, Mistral, Gemma, GPT-NeoX) y entre GLU y GELU: **PENDIENTE**.
- Coste de compresión frente a calidad: **PENDIENTE**.
- Recomendaciones prácticas: **PENDIENTE**.
