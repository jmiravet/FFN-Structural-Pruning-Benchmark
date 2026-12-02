# Campaña completa (lanzada el 2026-10-21)

- **Qué:** `survey.md` §1 × {Llama-2-7B, Qwen2.5-7B, Qwen3-8B} × ratios 20/30/40/50 %, semilla 0.
  Tabla nativa (% parámetros totales), tabla solo-FFN (% neuronas FFN, ancho uniforme múltiplo de 128) y
  tabla LoRA (métodos "Rec.", receta de LLM-Pruner). Métodos y exclusiones: `METHODS.md`.
- **Tamaño:** 443 ejecuciones (52 con LoRA), una H200 cada una, 4 en paralelo en c04.
- **Coste medido:** evaluación completa ≈ 20 min por ejecución 7–8B (PPL 0,5 min, 7 tareas + MMLU 12–13 min,
  latencia 6–8 min; la latencia se reutiliza entre ejecuciones con la misma arquitectura exacta).
  Compresión: de segundos (magnitud, PPM) a varias horas (Model Folding 2–7 h, Bonsai ~12 h al 50 %,
  BlockPruner/SLEB con búsqueda voraz). LoRA ≈ 1–2 h. **Estimación total: ~4–5 días.**
- **Orden:** densos → resto; SLEB/BlockPruner lanzan primero el 50 % y reutilizan la búsqueda (anidada).

## Seguimiento

```bash
squeue -u jmiravet                                   # cola
ls /home/jmiravet/Grover/survey/logs/bench/          # un log por ejecución
# resumen (results.json están en el disco local de c04):
srun -p C -w c04 -t 5 python3 bench/tests/summarize.py /scratch/grover/runs
# tablas y figuras finales:
srun -p C -w c04 -t 30 bash -c 'source ~/miniconda3/etc/profile.d/conda.sh; conda activate c1; python bench/report.py'
```

Relanzar lo que falte o falle: `python bench/campaign.py submit` (salta las ejecuciones ya correctas).

## Ampliación del 2026-10-26 (métodos de < 2 días) y correcciones

Primera pasada: 386 ejecuciones correctas y 60 fallidas, que se han corregido y relanzado:
- CFSP: arccos(1+eps) = NaN en Qwen3-8B (coseno acotado) y LoRA tras CFSP (in_features sin actualizar; ahora
  c1bench/lora.py sincroniza in/out_features de todas las lineales).
- Putri (Qwen3-8B): Cholesky sin amortiguar -> percdamp 0.01 solo en las capas que fallan.
- Functional Networks: la SVD de cuSOLVER (gesvdj) no admite 22 016 x 40 960 -> backend MAGMA (misma SVD exacta).
- PruneNet (Qwen): modelo de acción en FP32 (en FP16 desborda con I x I), SVD con MAGMA y CUDA_LAUNCH_BLOCKING
  (assert asíncrono reproducible en Qwen3). Se repiten también las 8 de Llama (resultados antiguos guardados como
  results_fp16_gesvdj.json) para que los 3 modelos usen el mismo código.
Nuevos: Dobi-SVD (Llama-2, ≈ 31 h/ratio), LoRAPrune (Llama-2, entorno c1_t446, ≈ 33 h/ratio),
LLM Surgeon (3 modelos, 2 GPU, ≈ 11-15 h/ratio). Límite de Slurm 2,5 días para estos tres.
Coste añadido ≈ 600 GPU-h -> ≈ 6-7 días más con las 4 H200.

### Revisión del 2026-10-30
- Dobi-SVD: el entrenamiento (20 épocas) terminó en los 4 ratios, pero tardó 30-56 h (no 31 h), y weight_updater
  falló porque svd_trainer añade la fecha al directorio de resultados. methods/dobi_svd.py reutiliza el
  entrenamiento terminado (final_gamma.json) y pasa el nombre real: relanzados solo para la actualización de pesos.
- Functional Networks en Qwen2.5-7B: MAGMA da segfault con 37 888 x 40 960 (workspace > 2^31) -> U de CanICA por
  eigh(X X^T) en FP64 solo por encima de 2^30 elementos (Llama-2 y Qwen3 no cambian; tests/diag_fn_svd.py).
- PruneNet en Qwen3-8B: el assert del episodio 12 seguía con CUDA_LAUNCH_BLOCKING; viene del topk de CUDA dentro
  de torch.multinomial. Se sustituye por el mismo algoritmo con argsort (índices idénticos a torch.multinomial con
  el mismo generador: tests/test_prunenet_multinomial.py), así que Llama-2 y Qwen2.5 no se repiten.

### Revisión del 2026-11-03
- LoRAPrune: las 4 ejecuciones divergieron (NaN entre el 2 % y el 25 % de la 1.ª época): con fp16 la sensibilidad se
  acumula con gradientes escalados antes de que el GradScaler descarte los desbordamientos. Se relanzan en bf16
  (resultados inválidos guardados como results_fp16_nan.json).
- PruneNet Qwen3: la causa real era NaN en la política (log(alpha) - log(1 - alpha) con alpha = 1); z solo en los NaN.
- Dobi-SVD: la actualización de pesos (IPCA) tarda ~10-15 h por ratio (no 1-3 h).

### Revisión del 2026-11-04
- LoRAPrune: en bf16 también diverge (pérdida ~0,78 -> ~3e11, grad_norm NaN) justo cuando empieza la poda progresiva
  (época 0,2-0,25 de 2) en las 4 proporciones, así que la causa no era solo fp16. Canceladas (jobs 1322-1325, ~20 h
  de 35); results.json con status "diverged" y el motivo; report.py lo lista en "Ejecuciones no válidas" y
  campaign.py ya no lo reenvía (FAILED). Copia de seguridad de los resultados ligeros: bench/runs_backup/.

### Ampliación del 2026-11-04: Mistral-7B-v0.1 y Gemma-2-2B
- Petición: no limitar el survey a dos familias (Llama y Qwen). Se añaden los dos modelos de survey.md §5 de otras
  familias ya descargados en c04: ~137 ejecuciones por modelo (mismos métodos y ratios; los métodos solo-Llama
  —Dobi-SVD, Bonsai, Basis Sharing, LoRAPrune, Putri— quedan fuera por su código; SliceGPT no aplica a Gemma-2).
- Primero pruebas de humo al 30 % (solo PPL, /scratch/grover/runs_test/, tests/submit_newmodels.py): Gemma-2 todos
  los métodos; Mistral todos menos LLM Surgeon y FN (largos, van directamente a la campaña). Después
  `campaign.py submit` (salta lo ya correcto).

- Pythia-410M también (petición del usuario; no Llama-3.1-8B: "ya hay muchos Llama"). Pruebas de humo de Pythia
  en serie dentro de pasos --overlap de 1 CPU de trabajos en marcha (tests/pythia_smoke.sh; la GPU estaba al 0 %
  durante la fase de CPU de FN). Protocolo de Gemma-2 corregido (BOS por ventana, ver METHODS.md).
- Proporción nativa = % de parámetros TOTALES como en el resto: en Pythia-410M y Gemma-2-2B los embeddings son
  ~25 % del modelo, así que el 30 % total equivale a ~40 % de los bloques (las tablas dan también % sin embeddings).

### Revisión del 2026-11-05: pruebas de humo de Mistral, Gemma-2 y Pythia
- Mistral-7B: todo correcto salvo DepGraph nativo (en transformers 4.51 la atención de Mistral/Gemma-2 no tiene
  `num_key_value_heads`): se lee de la configuración.
- Gemma-2: los métodos capa a capa (Wanda, SparseGPT, FLAP, Wanda-sp, OSSCAR, CFSP, Magnitud+LS) fallaban porque
  las capas de ventana deslizante leen `cache_position`, que esos bucles no pasan: el shim de compat.py lo añade
  (posiciones 0..L-1, lo mismo que el forward del modelo). LLM Surgeon: faltaba un import.
- Ratio nativo de FLAP, Wanda-sp, Mag-sp y OSSCAR: el repo aplica el ratio a los bloques (sin embeddings), así que
  en Pythia el 30 % quitaba solo el 22 % del total. Ahora se convierte a % del total
  (`M.block_frac_for_total`, como ya hacía Bonsai). En Llama-2 el factor es 1,04 (antes 19,2 % en vez de 20 %):
  se repiten esas 16 ejecuciones nativas de Llama-2 para que todos los modelos usen la misma definición.
- Observaciones de las pruebas (30 %, solo PPL WikiText-2; denso Gemma 8,72, Mistral 5,25): los criterios solo
  de pesos (Magnitud, Mag-sp, DepGraph, Model Folding) colapsan en Gemma-2 (PPL 1e4-5e7) mientras la poda aleatoria
  da 25,2; MKA también colapsa en Gemma-2 (6,5e6). Se confirmará con la evaluación completa.

- DepGraph nativo en Gemma-2 y Pythia: con el RoPE en el trazado, la construcción de grupos de Torch-Pruning no
  terminaba (las pruebas agotaron 12 h). Se traza sin RoPE en esos dos modelos: el RoPE solo mezcla dimensiones
  dentro de cada cabeza y no se poda head_dim, así que el grafo es el mismo (Llama, Qwen y Mistral no cambian).
- Captura capa a capa propia (Magnitud+LS, OSSCAR): conserva `cache_position` (Gemma-2).
- Segunda ronda de pruebas: todas correctas (incluidas LLM Surgeon en Gemma-2 y Pythia, y LoRA en Pythia).
- Incidencia: el script que debía liberar los 29 trabajos retenidos (PruneNet, FN, densos de Qwen) esperaba a que
  no quedara ningún trabajo "dense" pendiente, y los densos de Qwen estaban entre los retenidos: no se liberaron
  hasta el 2026-11-08 (unos 3 días perdidos; además c04 estaba ocupado por otro usuario).
- 2026-11-08: lanzada la campaña completa de los 3 modelos nuevos (Mistral 137, Gemma-2 133, Pythia 157
  ejecuciones) y las 16 nativas de Llama-2 (FLAP, Wanda-sp, Mag-sp, OSSCAR) con el ratio convertido; los resultados
  anteriores quedan como results_ratio_bloques_v1.json.

- Denso de Gemma-2 (job 1434): fallaba en la latencia con KV-cache (índice fuera de rango): la caché híbrida que
  Gemma-2 crea por defecto solo tiene sitio para el prompt. evaluate.latency reserva ahora una HybridCache de
  prompt + salida y pasa cache_position, como generate() (comprobado: mismos tokens que sin caché). Las 132
  ejecuciones no densas de Gemma-2 quedan retenidas (logs/held_gemma.txt) hasta que el denso (1702) pase la
  evaluación completa (lm-eval y latencia no se habían probado en Gemma-2).

## Experimentos de todo.md (2026-11-08)

Nodos: c04 (H200) y, desde el 2026-11-08, c03 (2× H100 NVL + 2× H100 PCIe; datos copiados de c04 a
c03:/scratch/grover vía /home/jmiravet/c03_stage). Lo que no mide latencia va a c03; la latencia, siempre a c04.
Resultados de c03 en c03:/scratch/grover/runs (hay que sincronizarlos también con bench/runs_backup/).

- §1 LS común (plan mínimo: Llama-2, Qwen2.5, Qwen3 × {30, 50 %}; 92 ejecuciones en c03,
  tests/submit_ls_common.py): modos `ffn_ls` / `ffn_mask` de run.py con methods/ls_refit.py. Vuelve a ejecutar la
  selección del método (misma PPL que la ejecución `ffn`, comprobado en Qwen2.5-0.5B), recupera los índices
  conservados por coincidencia exacta de filas de gate/up (guardados en kept_idx.json) y parte de los pesos
  originales. LS = el de Magnitud+LS (secuencial, objetivo FFN denso sobre la entrada ya reajustada, λ por capa en
  {1e-4, 1e-3, 1e-2, 1e-1}·mean diag(HᵀH) elegido en validación C4, Cholesky FP64), así que Magnitud+LS no se
  repite. Model Folding: se reajusta W_d de las neuronas plegadas. Sin latencia.
- §2 PTB (Llama-2, solo FFN 30 %, Magnitud+LS): λ×{1,10,100} × calibración {C4, 64 C4 + 64 WikiText-2-train};
  5 ejecuciones nuevas en c03 (×1/C4 = la ejecución ffn existente). Opciones --opt lam_mult, --opt calib.
- §3 latencia optimizada: bench/latency_opt.py (eager = medida de la campaña; compile = caché estática por capa +
  paso de decode con CUDA graphs). Formas: denso, solo FFN 20-50 %, nativos al 30 % (OSSCAR, FLAP, CFSP, SLEB,
  MKA reconstruidos con method_meta; SliceGPT y SVD-LLM vueltos a podar) y --align128. Encolado en c04 (2276-2281).
- §5: run.py --log-samples guarda el acierto por ejemplo (samples.json.gz). 17 reevaluaciones en c03 (solo FFN 30 %:
  OSSCAR, FLAP, CFSP, Wanda-sp, Putri, Magnitud+LS; tag _samples), con prioridad baja.
- §4 (reparto por capa a igual presupuesto FFN): pendiente, requiere adaptar cada método.

## Fuera de la campaña (decisión pendiente / bloqueo)

- **Minitron:** integración lista, bloqueada porque apptainer del clúster no arranca
  (`libsubid.so.4` ausente; el sistema tiene `libsubid5`). Hay que pedir a los técnicos que reinstalen
  apptainer o instalen libsubid4. Después: `python bench/campaign.py submit --only minitron` (añadirlo a METHODS).
- **Search-LLM, Probe Pruning, TRSP, Sheared LLaMA** y los no-LLM: ver `METHODS.md`.

### Revisión del 2026-11-09: cola depurada y trabajos movidos a c03
- c04 lo ocupa entero otro usuario (trabajo 1662, 4 H200, límite hasta el 2026-11-24).
- Cancelados 23 trabajos que repetían ejecuciones ya correctas: los PruneNet de Llama-2 y Qwen2.5 (16; el arreglo del
  NaN solo afectaba a Qwen3), PruneNet Qwen3 al 50 % (2), Functional Networks Qwen3 al 50 % (2; no determinista:
  repetirlo habría cambiado la referencia `orig` de §1) y los densos 1327, 1328 y 1701. Causa: `campaign.py submit`
  no saltaba las ejecuciones correctas; ahora las salta mirando runs_backup (`--force` para repetir).
- Las 16 nativas de Llama-2 con el ratio convertido se habían enviado sin `--force`: run.py las habría saltado (ya
  había un results.json correcto). Reenviadas con `--force`.
- 443 trabajos pendientes de c04 reenviados con `slurm/run_any.sbatch` (c03 o c04, el primero libre) y
  `run.py --latency-gpu H200` (tests/move_to_any.py, logs/move_to_any.txt). En H100 se evalúa la calidad y el modelo
  comprimido se guarda, uno por firma de formas, en /home/jmiravet/c03_stage/lat_models; después, en c04,
  `latency_saved.py` mide su latencia con el mismo protocolo (y la misma GPU H200 que el resto) y `fill_latency.py`
  la copia a los results.json. Si la firma ya está medida en c04 (espejo runs_backup/<modelo>/_cache/system), se
  reutiliza sin guardar nada. Probado en Pythia con 9 métodos (FLAP, SVD-LLM, SliceGPT, ASVD, GraSP, SLEB, MKA,
  LLM-Pruner, DepGraph): se recargan con la misma firma (tests/test_latency_saved.sh). Pythia usa clases de vista
  creadas con type() (se quitan al guardar), SliceGPT en Pythia una clase local (dill) y ASVD un módulo de su repo
  (se guarda su ruta).
- Se quedan en c04: LLM Surgeon en Mistral (87-129 GB en una GPU: no cabe en H100), los densos de Gemma-2 y Pythia
  (referencia de latencia) y la latencia optimizada de §3. Densos de Gemma-2 y Pythia también en c03 (sin latencia)
  como referencia de NLL; `_dense_ref` lee también runs_backup si el nodo no tiene el denso.
- Sincronización de c03: tests/sync_c03.sh (rsync --update, no pisa los densos correctos ni la caché de c04).
- Incidente durante la prueba: una versión con una variable sobrescrita guardó un modelo encima de
  envs/c1/.../torch/nn/modules/linear.py. Restaurado desde c1_legacy (misma versión de torch, hash igual al RECORD);
  ningún trabajo real se vio afectado.
- Gemma-2 en H100 PCIe (80 GB): MMLU 5-shot con lote 16 se queda sin memoria (logits con vocabulario de 256k).
  eval_tasks reduce el lote a la mitad solo si se agota la memoria (en H200 se sigue usando 16) y guarda el lote
  usado en tasks.batch_size. Denso de Gemma-2 en c03 reenviado (2882); dependencias de los 160 trabajos de Gemma-2
  actualizadas.

- 2026-11-10: LLM Surgeon de Pythia r0.2 (2443) falló en c03 (H100) con `G is not all finite!` en el primer pase de KFAC;
  la misma receta había terminado bien en c04 (prueba 1517, r0.3). Relanzado como 2883 en c04, y los LLM Surgeon de
  Pythia y Gemma-2 pendientes (2548, 2653, 2759, 2513, 2618, 2723, 2831) fijados en c04 (nodelist=c04). A los de Gemma-2
  se les quitó la dependencia del denso de c03 (2882), porque en c04 ya hay un denso correcto.
- 2026-11-10: SVD-LLM de Mistral r0.2 (2488) se quedó sin memoria en c03 (H100 PCIe, 80 GB) durante el perfilado de
  blanqueo. Relanzado como 2884 en c04; los pendientes (2593, 2698, 2806) fijados en c04.
- 2026-11-11: primera tanda de latencia diferida (`slurm/latency_saved.sbatch`, trabajo 2885 en c04): 104 modelos
  medidos sin errores y sus results.json rellenados (fill_latency.py). Desde ahora se lanza una tanda cada 6 h si hay
  ≥ 10 modelos guardados en /home/jmiravet/c03_stage/lat_models.
- 2026-11-11: NIRVANA en Gemma-2 (2520) falló en lm-eval: poda cabezas KV por capa y la HybridCache que Gemma-2
  crea en cada forward usa config.num_key_value_heads. Arreglo en c1bench/evaluate.py (`_uneven_kv`): si las
  cabezas KV de Gemma-2 difieren por capa, use_cache=False durante lm-eval (no la usa: mismo resultado) y la
  HybridCache de la latencia se redimensiona por capa. La primera versión rompió ASVD (2626: k_proj sustituida sin
  out_features); corregido. 2520 y 2626 relanzados (--force).
- 2026-11-12: ASVD en Gemma-2 r0.5 (2839): al sustituir lm_head (atada a embed_tokens) el original la manda a la CPU
  y los embeddings se van con ella -> error de dispositivo en la PPL. methods/asvd.py vuelve a llevar el modelo a la
  GPU tras la compresión (sin efecto en modelos sin pesos atados). Relanzado como 3094.
- 2026-11-12: `_uneven_kv` fallaba con las capas envueltas de BlockPruner (`_Masked` sin self_attn): 2847, 2868, 2874
  con error y 2880 cancelado (en marcha con ese código). Reescrito para recorrer los módulos de atención estén donde
  estén y devolver None ante cualquier sustitución (probado con un Gemma-2 diminuto: denso, envuelto, KV podadas,
  k_proj sustituida). BlockPruner de Gemma-2 relanzado en los cuatro ratios.
- 2026-11-12: el reenvío 3092 de NIRVANA Gemma-2 r0.2 omitió --lora; relanzado como 3103 con --lora.
- 2026-11-12: **campaña terminada.** 890 ejecuciones planificadas: todas con resultado salvo LoRAPrune en Llama-2 (4,
  no válidas). Latencia diferida: todas las ejecuciones de c03 medidas en c04 (0 pendientes). §3 (latency_opt.py)
  hecho también en Mistral, Gemma-2 y Pythia (3104–3109; latency_opt.py lee method_meta de runs_backup si la
  ejecución se hizo en c03). Informes regenerados (results/, todo_results.md, paired_tests.md, summary.md §8–§9).
- 2026-11-12: **todo.md §4 (alcance ampliado).** Modo nuevo `ffn_alloc` (run.py): solo FFN con el reparto por capa
  propio del método y el mismo número total de neuronas FFN que `ffn`; atención intacta; anchos múltiplos de 128 con
  suma exacta (c1bench/model.py `alloc_widths`, `alloc_from_scores`). FLAP (umbral global sobre WIFV estandarizada,
  parche del repo), CFSP (reparto angular de bloque, parche del repo) y NIRVANA (umbral global sobre |∇·W|). OSSCAR
  y AMP fuera: también en nativo dejan todas las capas con el mismo ancho. NIRVANA `ffn` uniforme reordenado (mismas
  puntuaciones y selección). Pruebas en Pythia y Gemma-2 ok (mismo −% FFN en los tres). 72 ejecuciones
  (6 modelos × 4 ratios × 3 métodos; tests/submit_alloc.py, logs/submit_alloc.txt), c03/c04 con latencia diferida.
  Informe: §4 en tests/todo_report.py.

- 2026-11-12: §4 `ffn_alloc` — las 72 runs (3155+) terminaron ok, todas en c03 (c04 ocupado por un trabajo ajeno de 2 días). Sincronizado c03; latencia diferida de los 72 modelos guardados encolada en c04 como job 3298 (`lat_saved`). Al terminar: `python bench/fill_latency.py` (lo hace el sbatch) y regenerar `bench/results/todo_results.md`.
- 2026-11-15: job 3298 terminado: latencia de las 72 `ffn_alloc` en c04 (rellenados 72, pendientes 0). Regenerados
  results/ (report.py, 1267 filas) y todo_results.md; summary.md §9 actualizado. **todo.md completo.**
