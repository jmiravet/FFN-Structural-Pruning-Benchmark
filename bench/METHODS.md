# Métodos del benchmark: estado de integración

Criterio (decisión del 2026-10-19): se ejecutan los métodos de `survey.md` §1 cuyo código oficial poda un LLM
decoder y cuya ejecución tarda menos de 1 día en una H200; el 2026-10-26 se amplía a
menos de 2 días por ejecución (Dobi-SVD, LoRAPrune, LLM Surgeon). Modelos: Llama-2-7B, Qwen2.5-7B, Qwen3-8B y,
desde el 2026-11-04, Mistral-7B-v0.1 y Gemma-2-2B (survey.md §5; 4 familias: Llama, Qwen, Mistral, Gemma).
Gemma-2 se carga con atención eager (SDPA ignora su softcapping de logits). Adaptaciones a Gemma-2 (normas
"sandwich" antes y después de cada sub-bloque, embeddings escalados por sqrt(d)): BlockPruner aplica las dos normas
de cada sub-bloque; DepGraph conserva config.hidden_size (escala de los embeddings); GRASPrune usa su rama de
envoltorio (la reescrita de Llama perdería el softcapping); LLM Surgeon reconoce las clases Mistral/Gemma-2.
SliceGPT no es aplicable a Gemma-2 (las normas tras cada sub-bloque rompen la invariancia computacional).
Gemma-2 necesita BOS al inicio de cada secuencia (denso: PPL WikiText-2 68,9 sin BOS frente a 8,72 con BOS,
tests/diag_bos.py): en Gemma-2 todas las ventanas (calibración, validación, C4, WikiText-2, PTB) y los cortes que
hacen LLM-Pruner, NIRVANA, Shortened LLaMA y GRASPrune empiezan por BOS (c1bench/data.py); lm-eval ya lo añade.
En Llama-2 y Mistral la diferencia es < 1,5 % y se mantiene el protocolo de SparseGPT.

**Pythia-410M (GPT-NeoX, FFN GELU con sesgos, bloques paralelos, RoPE parcial).** Se carga con una vista exacta
"estilo Llama" (c1bench/neox.py: q/k/v/o_proj separadas, up/down_proj; logits y generación idénticos,
tests/test_neox_view.py), de modo que los métodos usan los mismos nombres. Adaptaciones (todas con la misma
selección/criterio del método; marcadas [C1] en los parches):
- GLU -> GELU: donde el método usa gate y up, se usa up (y su sesgo): LLM-Pruner, DepGraph, AMP, NIRVANA, CFSP,
  PPM (la biblioteca solo acepta GLU: misma puntuación sobre up), Model Folding (descriptor [fila up | sesgo | col.
  down], mismas fórmulas de plegado), FLAP/Wanda-sp/mag-sp, GRASPrune (puerta GELU equivalente).
- Constantes de Llama: head_dim = 128 en FLAP (Pythia 64); coste cabeza/neurona 512/3 en FLAP y 3 matrices por
  neurona en NIRVANA/GRASPrune -> 2 en GELU.
- Sesgos: q/k/v y up se recortan con sus filas; la compensación de FLAP se suma al sesgo propio de o/down
  (en Llama el sesgo es cero: idéntico).
- Ramas no GLU que ya tenían los repos: PruneNet (rama "phi", fc1/fc2), LLM Surgeon (rama OPT), SliceGPT
  (rotate_and_slice_parallel de Phi-2, con las dos LayerNorm de GPT-NeoX fundidas por separado).
- MKA buscaba las capas por el nombre "model.layers.i" (en GPT-NeoX solo borraba capas sin fusionar).
Observación (tests/diag_pythia_dc.py): en Pythia, quitar neuronas GELU con sesgo desplaza el residuo (media no nula)
y los criterios de magnitud de activación (AMP, Wanda-sp) conservan las neuronas "siempre activas": al 30 % del
FFN quedan peor que el azar (PPL 18 937 frente a 363; con compensación de la media 1 580 frente a 113). Los métodos
con reconstrucción (OSSCAR: 27) no sufren el efecto. Es comportamiento real, no un fallo de la adaptación.
Tabla 1 = configuración nativa (20/30/40/50 % de parámetros totales); Tabla 2 = solo FFN (20/30/40/50 % de
neuronas FFN, ancho uniforme múltiplo de 128); Tabla LoRA = métodos "Rec." con la receta de LLM-Pruner.
Los cambios a cada repo están en `bench/patches/<repo>.patch` y en la cabecera de `bench/methods/<método>.py`.
Entornos: `c1` (transformers 4.51.3), `c1_legacy` (4.37.2), `c1_t445` (4.45.1), `c1_t446` (4.46.3), contenedor NeMo (Minitron);
todos con torch 2.7.1 y lm-eval 0.4.8 (la evaluación es la misma).

Leyenda: ✅ probado en modelos pequeños · 🧪 en prueba · ❌ excluido

| Método | §survey | Tablas | Entorno | Estado | Notas |
|---|---|---|---|---|---|
| magnitude (control) | §7 | FFN | c1 | ✅ | colapsa en Qwen y Llama-3.x: elimina neuronas de activación masiva (comportamiento real) |
| magnitude_ls (control) | §7 | FFN | c1 | ✅ | misma selección + ridge por bloque; λ por capa en validación |
| random_ffn (control) | — | FFN | c1 | ✅ | control de cordura |
| FLAP | 1.2 | nativo (MHA) + FFN | c1 | ✅ | nativo AL-AM solo en Llama-2 y Pythia (q/k/v con la misma máscara: no GQA); el ratio del repo (sobre los bloques) se convierte a % del total |
| Wanda-sp | 1.2 | nativo (MHA) + FFN | c1 | ✅ | ídem |
| mag_sp | 1.2 | nativo (MHA) + FFN | c1 | ✅ | colapso real por la neurona masiva de la capa 1 (diagnóstico en tests/diag_magsp.py) |
| LLM-Pruner | 1.2 | nativo + FFN + LoRA | c1 | ✅ | Qwen3: pruner no-op para q_norm/k_norm (si no, la atención no se poda: tests/diag_llmpruner_qwen3.py) |
| OSSCAR | 1.2 | nativo (MHA) + FFN | c1 | ✅ | driver OPT portado a Llama/Qwen; solver original intacto |
| DepGraph (Torch-Pruning) | 1.1 | nativo + FFN | c1 | ✅ | ratio nativo por recuento estructural (±2.5 %); Qwen3: q_norm/k_norm -> Identity durante la poda (si no, horas). Qwen3-0.6B (head_dim irregular) intratable; Qwen3-8B 17 s; Gemma-2/Pythia: se traza sin RoPE (si no, no termina; mismo grafo) |
| Model Folding | 1.6 | FFN | c1 | ✅ | nativo no soportado (receta LLM inconsistente, sin GQA) |
| SliceGPT | 1.2 | nativo | c1 | ✅ | Qwen3: q_norm/k_norm excluidas de la fusión; lm_head no se recorta (scheduler por defecto) |
| Wanda (no estr.) | 1.2* | nativo (no estr.) | c1 | ✅ | máscaras: sin ganancia de memoria/latencia |
| SparseGPT (no estr.) | 1.2* | nativo (no estr.) | c1 | ✅ | ídem |
| SLEB | 1.5 | nativo | c1 | ✅ | búsqueda voraz anidada en caché entre ratios |
| Shortened LLaMA (PPL) | 1.5 | nativo + LoRA | c1 | ✅ | heurística "+" del original |
| BlockPruner | 1.5 | nativo | c1 | ✅ | búsqueda voraz anidada en caché |
| CFSP | 1.2 | nativo + FFN + LoRA | c1 | ✅ | nativo = reparto adaptativo propio; arccos acotado a [-1,1] (el original da NaN en Qwen3-8B) |
| AMP | 1.2 | nativo (MHA) + FFN + LoRA | c1 | ✅ | |
| GRASPrune | 1.4 | nativo | c1 | ✅ | reparto global (FFN + grupos KV) |
| PPM / Width Pruning Dichotomy | 1.4 | nativo + FFN | c1 | ✅ | biblioteca del autor (optipfair) |
| SVD-LLM | 1.6 | nativo | c1 | ✅ | LowRankLinear en lugar de SVD_LlamaAttention (misma factorización) |
| ASVD | 1.6 | nativo | c1 | ✅ | |
| Dobi-SVD | 1.6 | nativo (Llama-2) | c1_legacy | ✅ | receta completa (20 épocas): 30-56 h de entrenamiento por ratio con 1 GPU (medido); incluido con la ampliación a < 2 días |
| Bonsai | 1.2 | nativo (Llama-2) | c1_legacy | ✅ | modelo propio del repo (Llama MHA) |
| NIRVANA | 1.4 | nativo + FFN + LoRA | c1 | ✅ | FFN = adaptación uniforme de su saliencia |
| PruneNet | 1.6 | nativo + FFN | c1 | ✅ | sin datos; en Llama-3.2-1B peor que el azar (criterio solo de pesos); SVD con MAGMA (gesvdj falla en Qwen); Qwen3: logit de la política inf - inf = NaN en el episodio 12 -> z solo en los NaN (resto bit a bit igual) |
| MKA | 1.6 | nativo | c1 | ✅ | **bug del original corregido** (la fusión no se aplicaba); calibración C4 en vez de test de MMLU |
| Putri | 1.4 | nativo + FFN | c1 | ✅ | main.py importa un módulo inexistente; se llama a widthmerge_aux; percdamp 0.01 solo si Cholesky falla (Qwen3) |
| Functional Networks | 1.4 | nativo + FFN | c1 | ✅ | pipeline de notebook; umbral ajustado al presupuesto; SVD con MAGMA (gesvdj no admite 22 016 x 40 960); Qwen2.5: U por eigh(X X^T) FP64 (MAGMA segfault con 37 888 x 40 960) |
| Basis Sharing | 1.6 | nativo (Llama-2) | c1_t445 | ✅ | configuraciones oficiales 20/30/40/50 |
| Minitron (poda, sin destilación) | 1.3 | nativo | NeMo | ⛔ | bloqueado: apptainer del clúster roto (libsubid.so.4 ausente; hay libsubid5). Integración lista en methods/minitron*.py |
| TRSP | 1.5 | — | — | ❌ | código publicado no ejecutable: `pdb.set_trace()` en el bucle, `alive_list` sin definir, solo OPT |
| Search-LLM | 1.2 | — | — | ❌ | publicación incompleta: compensación sin aplicar la subred, materialización con config pegada y sin poda de cabezas (`# todo`) |
| Probe Pruning | 1.2 | — | — | ❌ | poda dinámica por lote: no produce un modelo podado estático; solo evaluable con su pipeline (transformers 4.35, Llama/OPT) |
| LLM Surgeon | 1.2 | nativo (máscaras fila/col.) | c1 | ✅ | KFAC, 40 disparos, 2 H200 por ejecución (≈ 11 h en Llama-2-7B; en 1 GPU no cabe); filas/columnas no alineadas entre capas -> máscaras (sin ganancia de memoria/latencia); `ratio` = sparsity de las lineales (como Wanda). Control 1B: 1 disparo 20 % PPL 145, 10 disparos 28,5; 1 vs 2 GPU idéntico |
| LoRAPrune | 1.3 | nativo (Llama-2) | c1_t446 | ❌ diverge | poda durante 2 épocas de LoRA en LaMini (incluye ajuste fino; ≈ 33 h por ratio); solo MHA de 32 cabezas (constante en utils.py); guardado de LoRA+máscaras con torch (save_pretrained de peft 0.13 incompatible). **Sin resultado válido:** el entrenamiento diverge (pesos NaN) al empezar la poda en bf16 y antes en fp16; ver CAMPAIGN.md 2026-11-04 |
| Sheared LLaMA | 1.3 | — | — | ❌ | entrenamiento de máscaras + 50 B tokens (> 1 día) |
| Cut Less, Fold More | 1.6 | — | — | ❌ | solo código de CNN/ViT/CLIP |
| Movement / Block Pruning | 1.1 | — | — | ❌ | nn_pruning: solo BERT con fine-tuning por tarea |
| MoEfication | 1.1 | — | — | ❌ | convierte el FFN en MoE (no poda); código T5/BERT |
| CoFi | 1.1 | — | — | ❌ | BERT + destilación por tarea |
| Kwon et al. | 1.1 | — | — | ❌ | código solo BERT/DistilBERT |
| Deja Vu | 1.5 | — | — | ❌ | esparsidad dinámica con predictores entrenados; solo OPT |
| Neuron Merging | 1.6 | — | — | ❌ | código solo CNN (VGG/ResNet) |
| ZipIt! | 1.6 | — | — | ❌ | código solo CNN |
