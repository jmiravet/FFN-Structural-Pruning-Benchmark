# TODO — experimentos nuevos (no contemplados en `summary.md`)

Fecha: 2026-11-08. Este archivo recoge **solo** experimentos que no estaban en la campaña de `summary.md`. No incluye lo que ya figura como PENDIENTE: los modelos Mistral-7B, Gemma-2-2B y Pythia-410M, PruneNet, Functional Networks en Qwen2.5, Minitron, la verificación de NIRVANA y MKA, ni las marcas `\pend` del paper.

Por qué hacen falta:
- Los revisores (D3, D5a y D5b en `paper/paper_work/`) coinciden en que la separación entre selección y compensación solo se ha medido con Magnitude, que además colapsa. Por eso el 60–86 % de brecha cerrada no se puede generalizar, y la Limitations del paper lo reconoce.
- La guía C1 ya pedía esta tabla ("una segunda tabla toma el mismo modelo comprimido y aplica a todos el mismo reajuste de salida por LS, bloque a bloque, con datos idénticos… No atribuir a la selección lo que aporta LS"), pero la campaña solo la implementó para Magnitude.

No se añaden semillas.

---

## 1. Reajuste LS común sobre todas las selecciones (PRIORIDAD ALTA)

### 1.1 Qué se mide
Para cada método de la configuración solo FFN, la **misma selección de neuronas** se evalúa en hasta tres variantes:

| Variante | Qué es | Para qué métodos |
|---|---|---|
| `orig` | Salida del método tal cual | Todos. **Ya existe**: es la Tabla 2 de `summary.md` |
| `mask` | Neuronas conservadas por el método, con los pesos originales y **sin** su compensación | Solo los C: FLAP (sin el sesgo), OSSCAR (W_d original), Putri |
| `ls` | Neuronas conservadas por el método + **reajuste LS común** de W_d | Todos los R, los C, Random y Model Folding |

Con esto, para cada método:
- `ls − orig` (R) o `ls − mask` (C) es lo que aporta el reajuste común a esa selección;
- `orig − mask` (C) es lo que aporta la compensación propia del método;
- `ls(método) − ls(Random)` es el valor de la selección con la compensación fija.

Esto responde a la pregunta 2 de la guía para todos los selectores, no solo para Magnitude.

### 1.2 Definición única del reajuste (fijarla antes de ejecutar)
La Eq. (1) del paper lleva `\pend{dense or sequential targets}`. Para el LS común conviene fijar una sola definición y aplicarla igual a todos:
- **Por bloque y en secuencia**, como OSSCAR y SparseGPT: para la capa ℓ, la entrada X es la del modelo **ya podado y reajustado** hasta ℓ−1, y el objetivo es la salida del FFN **denso** de la capa ℓ aplicado a esa misma X. Así el reajuste corrige también el error que viene de capas anteriores. Si `magnitude_ls.py` usa objetivos densos puros, decidid cuál se usa y repetid Magnitude + LS con la definición elegida para que todo sea homogéneo.
- `H` = activaciones intermedias del denso; `H_S` = activaciones intermedias de las neuronas conservadas. Con Model Folding, `H_S` son las activaciones de las neuronas **fusionadas** del modelo plegado.
- **Mismos datos para todos**: las 128 ventanas de C4 de calibración, incluso para los métodos sin calibración (Random, PPM, DepGraph, Mag-sp, Model Folding).
- **λ**: la misma rejilla y el mismo criterio para todos, elegido por capa en los 128 documentos de validación. Documentad la rejilla, que es otro `\pend` del paper.
- Solve en FP32 (Cholesky con `percdamp` como en Putri si falla) y pesos guardados en BF16. Registrad el tiempo del reajuste por separado del de la compresión.

### 1.3 Implementación propuesta en `bench/`
1. **Guardar las máscaras.** Haced que cada ejecución solo FFN escriba `kept_idx.json` (índices conservados por capa) junto a `results.json`. Para las ejecuciones ya hechas, recuperadlos del checkpoint podado comparando las filas de `gate_proj` (`up_proj` en Pythia) con las del modelo original: en R, FLAP y OSSCAR esas filas no cambian.
   - Comprobad Putri: si actualiza W_g o W_u, hay que volver a ejecutarlo guardando las máscaras.
   - Si los checkpoints no se guardaron, volved a ejecutar la selección. Casi todos los métodos tardan minutos; las excepciones son Model Folding (2–6 h) y Functional Networks (hasta 7 h).
2. **Nuevo post-proceso** `bench/methods/ls_refit.py`, generalizando `magnitude_ls.py`:
   - entrada: modelo original, `kept_idx.json` o checkpoint plegado, y variante (`mask` o `ls`);
   - salida: modelo con el mismo ancho, listo para el evaluador común.
3. **Nuevos modos del runner**: `ffn_mask` y `ffn_ls`, con resultados en `runs/<modelo>/ffn_ls/<método>/r<ratio>_s0/` y un campo `base_run` que apunte a la ejecución de la que salen los índices.
4. **Evaluación**: PPL (WikiText-2, C4, PTB), las 7 tareas zero-shot y MMLU. **Sin latencia ni memoria**: a igual ancho la forma es la misma que en la ejecución `orig`, y en solo FFN ya se vio que son idénticas.

### 1.4 Tamaño y coste
Variantes nuevas por (modelo, ratio):
- `ls` para 10 R (DepGraph, Mag-sp, PPM, Wanda-sp, AMP, CFSP, LLM-Pruner, NIRVANA, PruneNet y Functional Networks), Random y Model Folding: 12 variantes;
- `mask` + `ls` para FLAP, OSSCAR y Putri: 6 variantes.

En total, 18 por (modelo, ratio) (16 donde Putri no corre).

| Plan | Alcance | Ejecuciones |
|---|---|---|
| Completo | 6 modelos × 4 ratios | ≈ 400 |
| **Mínimo recomendado** | 6 modelos × {30, 50 %}; sin DepGraph ni Mag-sp (en solo FFN equivalen a Magnitude, |ΔZS| ≤ 0.7) | ≈ 170 |

- El reajuste cuesta 0.05–0.12 h por ejecución en 7–8B (tiempos medidos de Magnitude + LS); la evaluación sin latencia es lo que domina.
- Para planificar, medid el tiempo de evaluación de una ejecución y multiplicad.

### 1.5 Cambios en el paper cuando haya resultados
- **Results**: el párrafo "Selection versus compensation" pasa a comparar todos los selectores con y sin LS común, en una tabla o figura compacta al 30 % (ZS y MMLU antes y después del LS por selector).
- **Limitations**: desaparece "the selection–compensation split holds only for Magnitude".
- **Contribución (iii)**: "controls that separate selection from compensation for every selector".
- El espacio no sobra. Para hacer sitio, se puede reducir la Tabla 2 (por ejemplo, quitar las columnas Pre y Comp.h y llevarlas al material publicado).

---

## 2. Diagnóstico de la PTB de los métodos con LS (PRIORIDAD MEDIA)

**Problema.** En Llama-2, los métodos con reajuste LS tienen una PTB anómala aunque su WikiText-2 sea buena. Por ejemplo, al 20 %:
- Magnitude + LS da PTB 408.8, frente a 139.1 de Random, con WikiText-2 casi igual (8.32 frente a 8.33);
- OSSCAR da PTB 276.8, frente a 43.8 de CFSP.

La hipótesis es que el LS se sobreajusta a la distribución de C4. Si es así, afecta a la conclusión principal del paper.

**Experimento**: Llama-2-7B, solo FFN al 30 %, Magnitude + LS.
- λ × {1, 10, 100} sobre el λ elegido.
- Fuente de calibración del LS ∈ {C4, mezcla C4 + WikiText-2-train}.
- Evaluar PPL en WikiText-2, C4 y PTB, y ZS.

Unas 6 ejecuciones. Si el efecto se confirma, repetid OSSCAR con la mejor variante.

---

## 3. Latencia en un entorno optimizado (PRIORIDAD MEDIA)

**Problema.** El decode denso de Llama-2-7B (10.37 ms/token con lote 1) está unas 3.7 veces por encima del suelo de ancho de banda de la H200 (~2.8 ms). Probablemente domina la sobrecarga de lanzamiento de kernels, lo que explicaría que la poda de anchura no baje el decode y la de profundidad sí. Además, en nativa 15 de 26 métodos tienen un prefill más lento que el denso (OSSCAR 2.3×). Hoy el paper lo cubre con un `\pend` y una limitación.

**Experimento.** La latencia solo depende de la forma, así que basta con medir **una forma por (modelo, ratio)**, no por método.
1. **Backend optimizado.** Repetid la medida actual (lotes 1 y 8, entradas 512 y 2048, salida 128, 10 calentamientos y 30 repeticiones) con CUDA graphs o `torch.compile(mode="reduce-overhead")`. Si es viable con anchos no estándar, también con vLLM.
2. **Formas que medir:**
   - Denso.
   - Solo FFN al 20, 30, 40 y 50 % (una forma por ratio).
   - En nativa, al 30 % en Llama-2, un representante de cada forma distinta: OSSCAR y FLAP (anchos desiguales por capa), CFSP, SliceGPT, SVD-LLM, SLEB (profundidad) y MKA.
3. **Alineación de GEMM** (para el prefill lento): redondead los anchos por capa de OSSCAR y FLAP a múltiplos de 128 y volved a medir solo la latencia. Esto contrasta con Beyond FLOPs.

Son unas 15–20 medidas de latencia por modelo, sin evaluación de calidad.

---

## 4. Asignación nativa por capa a igual presupuesto FFN (PRIORIDAD BAJA, opcional)

**Problema.** La configuración solo FFN impone un ancho uniforme, así que FLAP (AL-AM), CFSP (etapa gruesa) y NIRVANA (γ) pierden su reparto entre capas. La guía C1 pedía presentar "cualquier asignación nativa por capa… aparte, a igual presupuesto total". La configuración nativa no lo cubre, porque mezcla atención y embeddings.

**Experimento.** Para FLAP, CFSP, NIRVANA, OSSCAR y AMP:
- solo FFN con **su reparto por capa**, a igual número total de neuronas FFN que la versión uniforme;
- atención intacta;
- anchos redondeados a 128.

Al 30 y al 50 %, en Llama-2-7B y Qwen3-8B. Unas 20 ejecuciones.

Aísla cuánto aporta el reparto frente a la selección local. Los revisores señalaron que en Llama-2 la nativa supera a la solo FFN entre +3 y +10.7 ZS.

---

## 5. Pruebas estadísticas pareadas sin nuevas semillas (PRIORIDAD BAJA)

No requiere semillas: usa la variabilidad por ejemplo.
- Si lm-eval guardó salidas por ejemplo (`--log_samples`), calculad pruebas pareadas (McNemar por tarea o bootstrap pareado sobre ejemplos) entre los primeros métodos de la Tabla 1 al 30 %. Por ejemplo OSSCAR, FLAP, CFSP, Wanda-sp, Putri y Magnitude + LS.
- Si no se guardaron, volved a evaluar solo esas ejecuciones con `--log_samples`, sin volver a podar: 6 métodos × 3 modelos × 1 ratio. Esto permitiría sustituir en el paper "diferencias < 1 punto no ordenables" por una afirmación con test.

---

## Orden sugerido
1. Fijar la definición del LS común (§1.2) y guardar o recuperar las máscaras (§1.3, paso 1).
2. Plan mínimo de §1 en los 3 modelos con resultados; después, en los otros 3 cuando terminen.
3. §2 (barato; puede cambiar cómo se interpreta §1).
4. §3 (solo latencia, sin evaluación).
5. §4 y §5 si hay tiempo.
