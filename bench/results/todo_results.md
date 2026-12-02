# Experimentos de todo.md: resultados

Generado por `bench/tests/todo_report.py`. **PENDIENTE** = aún no ejecutado. Sin conclusiones.

## §1 Reajuste LS común sobre todas las selecciones (solo FFN)

Celdas: media zero-shot (7 tareas, %) / MMLU (%) / PPL WikiText-2 / PPL PTB.
`orig` = ejecución solo FFN de la Tabla 2 (c04, H200). `mask` = neuronas conservadas por el método con los pesos originales y sin su compensación. `ls` = mismas neuronas + reajuste LS común de W_d (Model Folding: sus neuronas plegadas + reajuste de W_d). `mask` y `ls` se ejecutaron en c03 (H100): la selección se recalcula en el mismo trabajo (ver reproducibilidad abajo).

Definición del LS común (la de Magnitud+LS, que por eso no se repite): por bloque y en secuencia; la entrada de la capa l es la del modelo ya reajustado hasta l−1 y el objetivo es la salida del FFN denso de la capa l sobre esa misma entrada; ridge con λ = λ_rel · mean(diag(HᵀH)), λ_rel ∈ {1e-4, 1e-3, 1e-2, 1e-1} elegido por capa con el error en los 128 documentos de validación de C4; 128 ventanas de calibración de C4 (también para los métodos sin calibración); resolución por Cholesky en FP64, pesos en BF16; estadísticos HᵀH y HᵀY acumulados por bloques.

### llama2-7b, 30 %

| método | orig | mask | ls |
|---|---|---|---|
| random_ffn | 54.4 / 30.2 / 12.90 / 1498.2 | — | 55.4 / 32.5 / 12.17 / 1022.0 |
| ppm | 55.7 / 31.4 / 9.73 / 260.9 | — | 59.8 / 34.1 / 8.33 / 90.1 |
| wanda_sp | 61.2 / 37.9 / 8.51 / 68.8 | — | 61.0 / 38.1 / 8.50 / 57.1 |
| amp | 59.0 / 36.1 / 9.95 / 110.7 | — | 58.8 / 36.9 / 9.79 / 80.6 |
| cfsp | 61.3 / 38.7 / 7.89 / 58.3 | — | 61.1 / 38.6 / 8.01 / 56.4 |
| llm_pruner | 57.9 / 29.1 / 11.37 / 173.1 | — | 58.7 / 31.4 / 9.68 / 80.4 |
| nirvana | 58.4 / 30.7 / 8.68 / 125.5 | — | 58.9 / 32.8 / 8.33 / 71.7 |
| prunenet | 48.7 / 28.3 / 54.19 / 784.5 | — | 55.6 / 30.7 / 12.49 / 848.7 |
| functional_networks | 56.8 / 32.2 / 9.17 / 108.3 | — | 57.8 / 32.2 / 9.11 / 75.3 |
| model_folding | 44.3 / 25.6 / 40.56 / 120793.6 | — | 57.1 / 26.2 / 12.65 / 656.1 |
| flap | 61.2 / 38.7 / 7.83 / 60.6 | 61.1 / 38.2 / 8.12 / 72.1 | 61.0 / 39.2 / 8.00 / 56.3 |
| osscar | 61.7 / 39.3 / 8.15 / 164.9 | 61.0 / 37.2 / 8.62 / 227.2 | 61.7 / 38.5 / 8.31 / 266.7 |
| putri | 61.5 / 38.6 / 8.36 / 53.9 | 61.3 / 37.3 / 8.72 / 59.9 | 61.0 / 37.9 / 8.76 / 55.6 |
| magnitude | 44.7 / 25.7 / 62.27 / 10856.7 | — | — |
| magnitude_ls | 59.4 / 27.1 / 10.57 / 590.2 | — | — |

### llama2-7b, 50 %

| método | orig | mask | ls |
|---|---|---|---|
| random_ffn | 41.2 / 25.9 / 215.02 / 2576.7 | — | 46.2 / 27.6 / 35.16 / 1218.9 |
| ppm | 43.0 / 26.2 / 37.35 / 910.1 | — | 50.1 / 28.8 / 16.33 / 204.2 |
| wanda_sp | 51.7 / 30.5 / 16.59 / 251.3 | — | 53.0 / 30.4 / 15.30 / 115.8 |
| amp | 45.1 / 28.0 / 27.42 / 396.0 | — | 48.6 / 29.1 / 20.60 / 172.3 |
| cfsp | 53.3 / 26.8 / 14.63 / 201.5 | — | 54.0 / 30.3 / 13.98 / 106.8 |
| llm_pruner | 44.9 / 26.8 / 46.34 / 777.6 | — | 49.9 / 26.8 / 22.13 / 248.0 |
| nirvana | 45.6 / 28.1 / 22.71 / 519.2 | — | 49.5 / 26.0 / 16.40 / 180.0 |
| prunenet | 37.2 / 26.0 / 1195.64 / 4876.7 | — | 45.0 / 27.3 / 41.09 / 8851.1 |
| functional_networks | 46.3 / 27.9 / 23.35 / 461.2 | — | 47.8 / 27.7 / 19.14 / 180.9 |
| model_folding | 36.5 / 24.0 / 475.32 / 36188.4 | — | 46.1 / 24.5 / 36.06 / 1069.3 |
| flap | 54.1 / 29.6 / 13.43 / 213.4 | 53.4 / 27.1 / 14.65 / 295.0 | 54.3 / 30.3 / 13.94 / 105.1 |
| osscar | 54.8 / 30.1 / 15.32 / 247.7 | 53.0 / 27.2 / 17.86 / 658.1 | 54.5 / 29.6 / 15.69 / 354.4 |
| putri | 52.6 / 30.5 / 14.56 / 105.8 | 50.8 / 26.6 / 17.03 / 187.0 | 52.3 / 31.0 / 15.39 / 114.1 |
| magnitude | 37.3 / 26.1 / 708.63 / 7518.4 | — | — |
| magnitude_ls | 49.7 / 25.5 / 23.50 / 880.3 | — | — |

### qwen2.5-7b, 30 %

| método | orig | mask | ls |
|---|---|---|---|
| random_ffn | 56.3 / 48.8 / 17.77 / 31.1 | — | 56.8 / 52.8 / 14.30 / 25.8 |
| ppm | 57.7 / 54.6 / 20.66 / 41.3 | — | 59.6 / 55.2 / 15.71 / 25.5 |
| wanda_sp | 62.2 / 55.6 / 10.92 / 17.2 | — | 61.5 / 57.8 / 10.55 / 15.9 |
| amp | 57.6 / 58.7 / 11.67 / 17.3 | — | 57.9 / 57.2 / 11.70 / 80.2 |
| cfsp | 61.6 / 57.3 / 10.68 / 16.4 | — | 60.4 / 56.8 / 10.36 / 15.4 |
| llm_pruner | 58.4 / 38.2 / 12.45 / 21.4 | — | 57.6 / 41.9 / 11.68 / 18.5 |
| nirvana | 57.3 / 55.6 / 11.65 / 17.7 | — | 57.7 / 54.8 / 11.27 / 16.7 |
| prunenet | 56.6 / 40.8 / 19.12 / 33.1 | — | 57.4 / 45.9 / 15.48 / 24.4 |
| functional_networks | 55.5 / 50.4 / 17.24 / 29.5 | — | 56.1 / 47.9 / 14.04 / 21.8 |
| model_folding | 50.5 / 41.9 / 208.63 / 744.1 | — | 58.2 / 44.8 / 22.27 / 37.5 |
| flap | 61.6 / 59.3 / 10.86 / 18.0 | 61.3 / 59.2 / 11.16 / 19.0 | 60.7 / 59.9 / 10.60 / 16.6 |
| osscar | 63.0 / 50.5 / 10.54 / 17.0 | 63.0 / 48.5 / 11.50 / 20.8 | 62.8 / 50.3 / 10.63 / 17.0 |
| magnitude | 48.4 / 43.1 / 355.09 / 771.5 | — | — |
| magnitude_ls | 59.9 / 50.5 / 23.42 / 43.8 | — | — |

### qwen2.5-7b, 50 %

| método | orig | mask | ls |
|---|---|---|---|
| random_ffn | 44.4 / 30.2 / 117.44 / 226.2 | — | 47.2 / 29.3 / 35.01 / 60.1 |
| ppm | 46.0 / 35.6 / 62.19 / 105.4 | — | 45.9 / 33.5 / 32.07 / 46.4 |
| wanda_sp | 51.2 / 32.5 / 20.12 / 27.1 | — | 51.2 / 34.6 / 17.72 / 22.1 |
| amp | 47.2 / 43.2 / 23.01 / 28.4 | — | 47.4 / 41.7 / 20.02 / 45.0 |
| cfsp | 51.3 / 36.3 / 16.94 / 23.5 | — | 51.6 / 37.1 / 15.82 / 20.4 |
| llm_pruner | 47.3 / 32.4 / 30.21 / 49.1 | — | 48.4 / 29.1 / 20.93 / 29.6 |
| nirvana | 45.1 / 39.4 / 23.69 / 31.7 | — | 46.4 / 38.4 / 18.91 / 24.8 |
| prunenet | 41.5 / 26.7 / 225.76 / 353.1 | — | 47.5 / 29.2 / 35.99 / 60.6 |
| functional_networks | 42.3 / 26.6 / 76.56 / 175.7 | — | 46.3 / 29.9 / 29.27 / 53.7 |
| model_folding | 40.9 / 26.2 / 1317.39 / 2197.8 | — | 45.8 / 25.2 / 46.49 / 70.1 |
| flap | 50.8 / 33.0 / 17.79 / 28.2 | 51.1 / 32.4 / 18.07 / 30.4 | 50.5 / 36.5 / 16.33 / 23.6 |
| osscar | 51.6 / 29.7 / 16.23 / 22.6 | 51.7 / 28.7 / 18.45 / 31.1 | 51.5 / 30.8 / 16.50 / 22.8 |
| magnitude | 39.0 / 26.2 / 3014.38 / 2004.3 | — | — |
| magnitude_ls | 48.3 / 27.6 / 54.45 / 76.7 | — | — |

### qwen3-8b, 30 %

| método | orig | mask | ls |
|---|---|---|---|
| random_ffn | 51.4 / 38.0 / 45.58 / 75.6 | — | 55.9 / 51.2 / 20.02 / 32.9 |
| ppm | 54.4 / 53.7 / 28.86 / 78.4 | — | 57.8 / 57.2 / 17.70 / 31.6 |
| wanda_sp | 60.9 / 59.5 / 14.21 / 21.6 | — | 62.1 / 61.3 / 13.12 / 20.1 |
| amp | 56.3 / 56.0 / 14.72 / 22.4 | — | 56.1 / 54.6 / 13.83 / 21.4 |
| cfsp | 60.9 / 60.0 / 13.35 / 20.8 | — | 61.3 / 60.7 / 12.52 / 19.5 |
| llm_pruner | 55.4 / 47.7 / 17.01 / 27.9 | — | 56.1 / 51.9 / 14.94 / 24.2 |
| nirvana | 55.5 / 53.8 / 15.46 / 25.4 | — | 55.5 / 54.0 / 14.33 / 22.8 |
| prunenet | 47.8 / 27.6 / 44.99 / 63.3 | — | 57.2 / 38.4 / 26.71 / 33.4 |
| functional_networks | 53.4 / 47.3 / 21.03 / 35.8 | — | 55.5 / 50.9 / 17.38 / 27.1 |
| model_folding | 47.6 / 45.1 / 276.18 / 217.5 | — | 58.8 / 52.6 / 25.61 / 37.7 |
| flap | 61.2 / 59.7 / 14.52 / 21.9 | 59.8 / 58.2 / 14.84 / 22.7 | 62.0 / 60.2 / 13.40 / 20.3 |
| osscar | 62.8 / 59.9 / 13.77 / 20.2 | 59.6 / 56.0 / 14.86 / 22.6 | 62.9 / 59.7 / 13.86 / 20.2 |
| putri | 61.5 / 57.2 / 13.03 / 19.5 | 59.7 / 54.7 / 13.50 / 21.1 | 61.4 / 56.6 / 12.87 / 19.8 |
| magnitude | 41.4 / 31.9 / 701.13 / 573.0 | — | — |
| magnitude_ls | 58.6 / 53.3 / 26.29 / 38.4 | — | — |

### qwen3-8b, 50 %

| método | orig | mask | ls |
|---|---|---|---|
| random_ffn | 36.1 / 24.4 / 1212.95 / 982.4 | — | 44.9 / 31.7 / 59.83 / 80.8 |
| ppm | 39.4 / 29.7 / 131.73 / 236.2 | — | 41.6 / 36.3 / 35.42 / 60.2 |
| wanda_sp | 49.3 / 37.8 / 30.75 / 31.6 | — | 51.8 / 44.2 / 29.32 / 26.7 |
| amp | 46.1 / 42.0 / 28.11 / 38.7 | — | 46.5 / 41.2 / 21.81 / 32.3 |
| cfsp | 49.5 / 37.5 / 25.94 / 33.2 | — | 50.8 / 43.3 / 20.15 / 28.8 |
| llm_pruner | 43.4 / 30.0 / 46.69 / 71.2 | — | 45.8 / 32.9 / 25.32 / 41.6 |
| nirvana | 45.2 / 39.4 / 31.90 / 53.2 | — | 45.6 / 39.8 / 22.45 / 34.2 |
| prunenet | 37.9 / 25.1 / 861.56 / 819.8 | — | 44.1 / 26.4 / 69.45 / 70.1 |
| functional_networks | 42.1 / 26.7 / 101.60 / 173.2 | — | 44.3 / 31.7 / 47.18 / 67.5 |
| model_folding | 38.7 / 24.6 / 3033.42 / 1759.0 | — | 46.7 / 26.5 / 63.07 / 72.1 |
| flap | 49.9 / 31.5 / 33.16 / 40.3 | 48.0 / 28.8 / 27.63 / 34.4 | 50.5 / 41.9 / 23.46 / 31.0 |
| osscar | 51.7 / 39.7 / 22.59 / 25.8 | 48.3 / 25.7 / 23.50 / 32.0 | 51.4 / 39.1 / 23.16 / 25.9 |
| putri | 50.3 / 39.5 / 19.19 / 23.9 | 48.7 / 35.3 / 22.45 / 29.8 | 49.9 / 39.4 / 19.82 / 24.4 |
| magnitude | 36.2 / 25.3 / 6051.49 / 5807.7 | — | — |
| magnitude_ls | 45.6 / 28.8 / 72.83 / 78.3 | — | — |

### mistral-7b, 30 %

| método | orig | mask | ls |
|---|---|---|---|
| random_ffn | 56.5 / 35.8 / 13.16 / 162.8 | — | 58.6 / 35.2 / 12.34 / 109.8 |
| ppm | 60.7 / 37.9 / 10.26 / 89.5 | — | 61.3 / 39.7 / 9.51 / 69.1 |
| wanda_sp | 61.1 / 45.9 / 9.43 / 52.8 | — | 61.1 / 46.5 / 9.23 / 49.6 |
| amp | 55.9 / 44.0 / 9.90 / 71.8 | — | 56.8 / 44.9 / 9.88 / 62.2 |
| cfsp | 61.1 / 47.7 / 9.02 / 52.1 | — | 60.3 / 47.0 / 9.01 / 49.8 |
| llm_pruner | 55.4 / 33.1 / 13.72 / 135.4 | — | 55.9 / 39.0 / 10.21 / 72.6 |
| nirvana | 55.3 / 42.3 / 9.32 / 79.5 | — | 55.3 / 41.8 / 9.01 / 60.2 |
| prunenet | 55.8 / 30.0 / 19.99 / 477.4 | — | 59.1 / 30.0 / 11.47 / 102.0 |
| functional_networks | 55.3 / 40.2 / 14.10 / 152.1 | — | 45.5 / 28.5 / 51.12 / 217.7 |
| model_folding | 46.1 / 26.2 / 113.82 / 1110.7 | — | 60.0 / 25.6 / 14.37 / 104.9 |
| flap | 60.8 / 47.0 / 9.36 / 50.6 | 60.7 / 46.8 / 9.62 / 48.7 | 60.2 / 46.9 / 9.30 / 48.5 |
| osscar | 61.0 / 49.0 / 9.35 / 52.8 | 60.9 / 46.5 / 10.34 / 52.6 | 60.9 / 48.5 / 9.54 / 49.5 |
| magnitude | 47.0 / 25.4 / 142.58 / 858.0 | — | — |
| magnitude_ls | 60.0 / 30.0 / 12.50 / 87.9 | — | — |

### mistral-7b, 50 %

| método | orig | mask | ls |
|---|---|---|---|
| random_ffn | 39.2 / 23.4 / 188.42 / 1511.5 | — | 42.7 / 28.9 / 59.57 / 215.5 |
| ppm | 48.1 / 24.7 / 24.83 / 236.7 | — | 49.2 / 26.8 / 18.22 / 150.1 |
| wanda_sp | 48.7 / 33.6 / 18.63 / 95.2 | — | 48.7 / 36.7 / 16.20 / 83.9 |
| amp | 44.2 / 26.8 / 30.51 / 205.7 | — | 45.4 / 29.6 / 19.46 / 109.0 |
| cfsp | 50.4 / 30.0 / 18.77 / 86.3 | — | 50.0 / 36.4 / 15.33 / 76.2 |
| llm_pruner | 43.6 / 26.5 / 54.30 / 480.2 | — | 46.1 / 29.4 / 21.35 / 164.1 |
| nirvana | 43.1 / 26.7 / 23.34 / 205.2 | — | 44.7 / 28.9 / 17.60 / 122.9 |
| prunenet | 36.6 / 22.9 / 771.87 / 6834.7 | — | 39.0 / 25.1 / 65.66 / 369.4 |
| functional_networks | 43.2 / 26.4 / 82.04 / 770.0 | — | 39.3 / 26.0 / 98.08 / 345.2 |
| model_folding | 37.4 / 26.5 / 675.19 / 3151.7 | — | 46.6 / 25.5 / 45.79 / 287.1 |
| flap | 50.8 / 33.1 / 16.25 / 79.9 | 50.3 / 32.4 / 17.29 / 90.0 | 50.2 / 35.2 / 15.29 / 79.1 |
| osscar | 49.7 / 36.8 / 15.42 / 87.7 | 49.3 / 31.5 / 18.62 / 95.5 | 50.0 / 36.7 / 15.85 / 81.2 |
| magnitude | 39.7 / 24.9 / 1426.19 / 3886.7 | — | — |
| magnitude_ls | 50.3 / 26.4 / 35.53 / 265.5 | — | — |

### gemma2-2b, 30 %

| método | orig | mask | ls |
|---|---|---|---|
| random_ffn | 51.5 / 28.3 / 25.21 / 81.9 | — | 54.8 / 33.3 / 15.65 / 69.5 |
| ppm | 54.1 / 28.7 / 17.89 / 53.6 | — | 56.8 / 32.8 / 14.39 / 68.3 |
| wanda_sp | 55.8 / 35.1 / 15.16 / 47.8 | — | 56.0 / 38.3 / 13.61 / 45.0 |
| amp | 55.9 / 33.8 / 14.23 / 43.9 | — | 55.1 / 35.2 / 13.70 / 43.3 |
| cfsp | 56.8 / 39.4 / 13.69 / 45.3 | — | 56.1 / 39.4 / 13.20 / 43.2 |
| llm_pruner | 54.2 / 32.8 / 19.89 / 58.2 | — | 54.5 / 32.5 / 14.84 / 42.0 |
| nirvana | 54.6 / 37.5 / 18.25 / 56.2 | — | 54.3 / 38.3 / 14.37 / 38.9 |
| prunenet | 50.5 / 25.6 / 31.99 / 114.6 | — | 54.2 / 28.8 / 16.52 / 65.2 |
| functional_networks | 52.8 / 28.3 / 18.60 / 62.3 | — | 55.2 / 28.9 / 14.31 / 52.3 |
| model_folding | 36.9 / 23.6 / 26844.77 / 184239.0 | — | 55.2 / 28.1 / 21.87 / 97.5 |
| flap | 56.5 / 38.2 / 14.85 / 49.7 | 54.8 / 34.1 / 15.54 / 51.3 | 55.9 / 39.6 / 13.68 / 45.4 |
| osscar | 56.6 / 35.6 / 13.61 / 55.2 | 55.8 / 33.6 / 16.82 / 69.1 | 56.3 / 35.4 / 13.67 / 56.0 |
| magnitude | 34.9 / 22.9 / 829900.21 / 1275596.8 | — | — |
| magnitude_ls | 55.1 / 28.6 / 18.93 / 163.9 | — | — |

### gemma2-2b, 50 %

| método | orig | mask | ls |
|---|---|---|---|
| random_ffn | 41.4 / 23.3 / 300.29 / 809.0 | — | 48.2 / 24.2 / 28.55 / 168.5 |
| ppm | 47.4 / 26.2 / 40.00 / 157.4 | — | 49.2 / 26.8 / 25.02 / 163.6 |
| wanda_sp | 47.5 / 25.4 / 26.62 / 91.9 | — | 47.9 / 26.3 / 22.45 / 88.7 |
| amp | 47.8 / 25.7 / 25.23 / 102.0 | — | 47.3 / 27.2 / 22.13 / 102.0 |
| cfsp | 49.3 / 23.6 / 21.55 / 71.4 | — | 49.0 / 24.5 / 19.05 / 70.4 |
| llm_pruner | 46.4 / 27.2 / 42.12 / 190.5 | — | 46.6 / 28.0 / 24.88 / 92.7 |
| nirvana | 45.8 / 27.4 / 44.69 / 143.9 | — | 45.7 / 29.1 / 25.27 / 82.2 |
| prunenet | 37.1 / 23.9 / 2525.37 / 9802.2 | — | 48.2 / 25.5 / 30.56 / 180.7 |
| functional_networks | 41.5 / 24.8 / 116.25 / 401.1 | — | 47.8 / 26.6 / 22.93 / 106.3 |
| model_folding | 35.0 / 24.7 / 992639.30 / 1112158.2 | — | 46.7 / 24.3 / 46.54 / 265.2 |
| flap | 49.5 / 26.2 / 25.14 / 106.1 | 47.6 / 25.8 / 28.06 / 108.0 | 48.2 / 25.3 / 21.01 / 87.4 |
| osscar | 48.3 / 25.6 / 20.69 / 80.9 | 48.1 / 25.0 / 29.08 / 137.3 | 48.5 / 25.6 / 20.80 / 82.1 |
| magnitude | 34.8 / 24.6 / 631627.60 / 2840583.2 | — | — |
| magnitude_ls | 47.5 / 25.1 / 38.56 / 386.0 | — | — |

### pythia-410m, 30 %

| método | orig | mask | ls |
|---|---|---|---|
| random_ffn | 39.3 / 24.0 / 387.43 / 644.1 | — | 43.8 / 26.0 / 29.09 / 48.8 |
| ppm | 37.3 / 24.4 / 1718.46 / 2473.3 | — | 43.0 / 27.0 / 30.62 / 50.4 |
| wanda_sp | 36.1 / 23.1 / 1608.44 / 2575.3 | — | 43.2 / 26.7 / 33.22 / 52.1 |
| amp | 39.2 / 23.8 / 20847.04 / 27548.9 | — | 36.8 / 25.9 / 136.80 / 228.8 |
| cfsp | 37.3 / 24.5 / 402.99 / 628.8 | — | 43.2 / 26.3 / 36.86 / 57.7 |
| llm_pruner | 37.7 / 25.2 / 296.37 / 295.8 | — | 43.4 / 25.7 / 29.92 / 42.7 |
| nirvana | 40.2 / 26.5 / 321.86 / 600.5 | — | 43.5 / 26.8 / 26.30 / 41.5 |
| prunenet | 39.6 / 24.7 / 291.37 / 577.5 | — | 43.5 / 25.4 / 30.74 / 45.9 |
| functional_networks | 40.6 / 25.1 / 131.72 / 200.8 | — | 43.5 / 27.7 / 29.45 / 44.1 |
| model_folding | 35.9 / 24.5 / 1159.16 / 2061.4 | — | 43.2 / 26.3 / 31.67 / 48.4 |
| flap | 41.5 / 26.5 / 61.46 / 89.9 | 38.0 / 25.3 / 656.46 / 845.5 | 43.5 / 26.1 / 30.93 / 44.5 |
| osscar | 43.7 / 26.7 / 27.49 / 40.9 | 37.6 / 23.9 / 223.41 / 353.2 | 43.9 / 26.9 / 27.55 / 41.3 |
| magnitude | 35.3 / 23.5 / 12745.92 / 9944.2 | — | — |
| magnitude_ls | 44.2 / 26.6 / 29.06 / 50.7 | — | — |

### pythia-410m, 50 %

| método | orig | mask | ls |
|---|---|---|---|
| random_ffn | 35.2 / 23.5 / 16382.09 / 16037.7 | — | 41.9 / 26.1 / 53.73 / 80.4 |
| ppm | 34.8 / 24.0 / 39400.67 / 23716.0 | — | 41.1 / 27.3 / 55.88 / 85.4 |
| wanda_sp | 35.4 / 23.1 / 32661.53 / 41574.3 | — | 41.1 / 26.7 / 62.81 / 86.4 |
| amp | 38.6 / 23.1 / 16870.84 / 26032.3 | — | 36.1 / 25.6 / 181.68 / 447.4 |
| cfsp | 35.3 / 23.5 / 4097.15 / 5535.8 | — | 41.5 / 25.8 / 56.38 / 75.1 |
| llm_pruner | 38.4 / 23.6 / 17223.68 / 11000.1 | — | 41.9 / 26.4 / 46.58 / 64.2 |
| nirvana | 37.6 / 23.6 / 18592.06 / 18468.3 | — | 42.4 / 26.4 / 39.23 / 58.3 |
| prunenet | 35.5 / 23.0 / 18494.17 / 18618.3 | — | 41.8 / 25.4 / 51.21 / 74.7 |
| functional_networks | 35.0 / 23.2 / 4562.33 / 5656.0 | — | 42.3 / 26.0 / 44.27 / 64.7 |
| model_folding | 36.0 / 24.1 / 11899.25 / 16528.7 | — | 41.9 / 25.2 / 53.60 / 80.9 |
| flap | 37.9 / 25.2 / 215.57 / 321.7 | 35.1 / 23.5 / 25809.89 / 24016.7 | 41.8 / 25.8 / 48.68 / 62.6 |
| osscar | 42.4 / 26.3 / 40.95 / 58.0 | 35.1 / 23.9 / 12446.52 / 11266.6 | 41.9 / 26.6 / 40.89 / 58.0 |
| magnitude | 35.5 / 23.3 / 45916.25 / 28681.5 | — | — |
| magnitude_ls | 42.7 / 24.9 / 57.97 / 85.0 | — | — |

### Reproducibilidad de la selección

PPL WikiText-2 del modelo comprimido por el método dentro del trabajo `mask`/`ls` frente a la ejecución `orig`:

| modelo | variante | método | ratio | recalculada | orig | diferencia |
|---|---|---|---|---|---|---|
| llama2-7b | ffn_ls | functional_networks | 0.30 | 9.267 | 9.167 | +1.1 % |
| llama2-7b | ffn_ls | functional_networks | 0.50 | 23.769 | 23.346 | +1.8 % |
| llama2-7b | ffn_mask | putri | 0.30 | 8.402 | 8.357 | +0.5 % |
| mistral-7b | ffn_ls | functional_networks | 0.50 | 82.647 | 82.045 | +0.7 % |
| mistral-7b | ffn_ls | llm_pruner | 0.30 | 13.797 | 13.723 | +0.5 % |
| pythia-410m | ffn_ls | functional_networks | 0.30 | 164.028 | 131.717 | +24.5 % |
| pythia-410m | ffn_ls | functional_networks | 0.50 | 4466.740 | 4562.325 | -2.1 % |
| qwen2.5-7b | ffn_ls | functional_networks | 0.30 | 17.073 | 17.241 | -1.0 % |
| qwen3-8b | ffn_ls | functional_networks | 0.50 | 117.376 | 101.597 | +15.5 % |
| qwen3-8b | ffn_ls | putri | 0.30 | 12.721 | 13.031 | -2.4 % |
| qwen3-8b | ffn_mask | putri | 0.30 | 12.721 | 13.031 | -2.4 % |

Las demás comparaciones (de 176) coinciden dentro del 0,5 %. Functional Networks y Putri no son deterministas entre ejecuciones (y c03 usa H100 en lugar de H200), así que para ellos `ls − orig` incluye esa variación.

## §2 Diagnóstico de la PTB de Magnitud+LS (Llama-2-7B, solo FFN 30 %)

| calibración del LS | λ × | ZS | MMLU | PPL WikiText-2 | PPL C4 | PPL PTB |
|---|---|---|---|---|---|---|
| C4 | 1 | 59.4 | 27.1 | 10.57 | 12.43 | 590.2 |
| C4 | 10 | 56.2 | 27.0 | 15.58 | 16.93 | 1484.5 |
| C4 | 100 | 39.6 | 26.8 | 101.84 | 86.63 | 13357.7 |
| 64 C4 + 64 WikiText-2-train | 1 | 58.3 | 28.6 | 8.29 | 12.69 | 955.9 |
| 64 C4 + 64 WikiText-2-train | 10 | 55.6 | 28.4 | 10.75 | 17.64 | 7968.7 |
| 64 C4 + 64 WikiText-2-train | 100 | 38.5 | 25.8 | 48.97 | 97.93 | 13465.0 |

λ × m: el λ elegido por capa en validación se multiplica por m. La validación de λ es siempre la de C4.

## §3 Latencia en un entorno optimizado

| modelo | forma | align128 | backend | prefill bs1/512 (ms) | decode bs1/512 (ms/tok) | estado |
|---|---|---|---|---|---|---|
| gemma2-2b | dense | False | compile | 18.4 | 3.84 | ok |
| gemma2-2b | dense | False | eager | 17.5 | 16.48 | ok |
| gemma2-2b | ffn:0.2 | False | compile | 18.3 | 3.65 | ok |
| gemma2-2b | ffn:0.2 | False | eager | 18.1 | 16.82 | ok |
| gemma2-2b | ffn:0.3 | False | compile | 18.4 | 3.73 | ok |
| gemma2-2b | ffn:0.3 | False | eager | 18.2 | 16.85 | ok |
| gemma2-2b | ffn:0.4 | False | compile | 18.3 | 3.39 | ok |
| gemma2-2b | ffn:0.4 | False | eager | 18.0 | 16.78 | ok |
| gemma2-2b | ffn:0.5 | False | compile | 18.6 | 3.34 | ok |
| gemma2-2b | ffn:0.5 | False | eager | 18.0 | 16.79 | ok |
| gemma2-2b | rerun:svd_llm:0.3 | False | compile | 32.5 | 4.58 | ok |
| gemma2-2b | rerun:svd_llm:0.3 | False | eager | 30.9 | 18.93 | ok |
| gemma2-2b | run:cfsp:0.3 | True | compile | 18.4 | 3.50 | ok |
| gemma2-2b | run:cfsp:0.3 | True | eager | 17.9 | 16.73 | ok |
| gemma2-2b | run:cfsp:0.3 | False | compile | 18.4 | 3.56 | ok |
| gemma2-2b | run:cfsp:0.3 | False | eager | 18.1 | 16.83 | ok |
| gemma2-2b | run:sleb:0.3 | False | compile | 12.3 | 2.52 | ok |
| gemma2-2b | run:sleb:0.3 | False | eager | 11.9 | 10.88 | ok |
| llama2-7b | dense | False | compile | 21.6 | 6.43 | ok |
| llama2-7b | dense | False | eager | 19.7 | 10.11 | ok |
| llama2-7b | ffn:0.2 | False | compile | 20.6 | 6.31 | ok |
| llama2-7b | ffn:0.2 | False | eager | 18.8 | 10.31 | ok |
| llama2-7b | ffn:0.3 | False | compile | 19.6 | 5.82 | ok |
| llama2-7b | ffn:0.3 | False | eager | 18.1 | 10.36 | ok |
| llama2-7b | ffn:0.4 | False | compile | 19.2 | 5.67 | ok |
| llama2-7b | ffn:0.4 | False | eager | 17.7 | 10.35 | ok |
| llama2-7b | ffn:0.5 | False | compile | 18.2 | 5.37 | ok |
| llama2-7b | ffn:0.5 | False | eager | 16.6 | 10.28 | ok |
| llama2-7b | rerun:slicegpt:0.3 | False | compile | 18.0 | 5.86 | ok |
| llama2-7b | rerun:slicegpt:0.3 | False | eager | 16.4 | 10.75 | ok |
| llama2-7b | rerun:svd_llm:0.3 | False | compile | 52.1 | 7.34 | ok |
| llama2-7b | rerun:svd_llm:0.3 | False | eager | 50.3 | 12.98 | ok |
| llama2-7b | run:cfsp:0.3 | True | compile | 18.7 | 5.48 | ok |
| llama2-7b | run:cfsp:0.3 | True | eager | 16.9 | 10.70 | ok |
| llama2-7b | run:cfsp:0.3 | False | compile | 18.6 | 5.52 | ok |
| llama2-7b | run:cfsp:0.3 | False | eager | 17.0 | 10.38 | ok |
| llama2-7b | run:flap:0.3 | True | compile | 18.7 | 5.54 | ok |
| llama2-7b | run:flap:0.3 | True | eager | 17.0 | 10.58 | ok |
| llama2-7b | run:flap:0.3 | False | compile | 33.4 | 5.98 | ok |
| llama2-7b | run:flap:0.3 | False | eager | 31.8 | 10.24 | ok |
| llama2-7b | run:mka:0.3 | False | compile | 15.0 | 4.47 | ok |
| llama2-7b | run:mka:0.3 | False | eager | 13.9 | 7.24 | ok |
| llama2-7b | run:osscar:0.3 | True | compile | 18.1 | 5.41 | ok |
| llama2-7b | run:osscar:0.3 | True | eager | 16.6 | 10.37 | ok |
| llama2-7b | run:osscar:0.3 | False | compile | 47.6 | 6.13 | ok |
| llama2-7b | run:osscar:0.3 | False | eager | 46.1 | 10.27 | ok |
| llama2-7b | run:sleb:0.3 | False | compile | 15.2 | 4.47 | ok |
| llama2-7b | run:sleb:0.3 | False | eager | 13.9 | 7.29 | ok |
| mistral-7b | dense | False | compile | 23.0 | 6.99 | ok |
| mistral-7b | dense | False | eager | 20.9 | 11.61 | ok |
| mistral-7b | ffn:0.2 | False | compile | 20.4 | 6.43 | ok |
| mistral-7b | ffn:0.2 | False | eager | 18.4 | 11.71 | ok |
| mistral-7b | ffn:0.3 | False | compile | 19.8 | 6.25 | ok |
| mistral-7b | ffn:0.3 | False | eager | 17.8 | 12.01 | ok |
| mistral-7b | ffn:0.4 | False | compile | 18.8 | 6.06 | ok |
| mistral-7b | ffn:0.4 | False | eager | 17.0 | 11.90 | ok |
| mistral-7b | ffn:0.5 | False | compile | 17.9 | 5.70 | ok |
| mistral-7b | ffn:0.5 | False | eager | 16.2 | 11.94 | ok |
| mistral-7b | rerun:svd_llm:0.3 | False | compile | 42.6 | 8.04 | ok |
| mistral-7b | rerun:svd_llm:0.3 | False | eager | 40.6 | 13.54 | ok |
| mistral-7b | run:cfsp:0.3 | True | compile | 19.0 | 5.93 | ok |
| mistral-7b | run:cfsp:0.3 | True | eager | 17.0 | 11.32 | ok |
| mistral-7b | run:cfsp:0.3 | False | compile | 19.0 | 5.97 | ok |
| mistral-7b | run:cfsp:0.3 | False | eager | 17.2 | 11.90 | ok |
| mistral-7b | run:sleb:0.3 | False | compile | 16.1 | 4.83 | ok |
| mistral-7b | run:sleb:0.3 | False | eager | 14.7 | 8.16 | ok |
| pythia-410m | dense | False | compile | 6.9 | 2.72 | ok |
| pythia-410m | dense | False | eager | 6.4 | 6.25 | ok |
| pythia-410m | ffn:0.2 | False | compile | 7.1 | 2.71 | ok |
| pythia-410m | ffn:0.2 | False | eager | 6.6 | 6.34 | ok |
| pythia-410m | ffn:0.3 | False | compile | 7.2 | 2.70 | ok |
| pythia-410m | ffn:0.3 | False | eager | 6.6 | 6.48 | ok |
| pythia-410m | ffn:0.4 | False | compile | 7.1 | 2.90 | ok |
| pythia-410m | ffn:0.4 | False | eager | 6.6 | 6.36 | ok |
| pythia-410m | ffn:0.5 | False | compile | 7.0 | 2.84 | ok |
| pythia-410m | ffn:0.5 | False | eager | 6.6 | 6.31 | ok |
| pythia-410m | rerun:svd_llm:0.3 | False | compile | 10.1 | 2.95 | ok |
| pythia-410m | rerun:svd_llm:0.3 | False | eager | 8.9 | 7.66 | ok |
| pythia-410m | run:cfsp:0.3 | True | compile | 7.2 | 2.74 | ok |
| pythia-410m | run:cfsp:0.3 | True | eager | 6.8 | 6.47 | ok |
| pythia-410m | run:cfsp:0.3 | False | compile | 7.0 | 2.76 | ok |
| pythia-410m | run:cfsp:0.3 | False | eager | 6.5 | 6.20 | ok |
| pythia-410m | run:sleb:0.3 | False | compile | 4.3 | 1.61 | ok |
| pythia-410m | run:sleb:0.3 | False | eager | 4.0 | 3.84 | ok |
| qwen2.5-7b | dense | False | compile | 20.7 | 6.68 | ok |
| qwen2.5-7b | dense | False | eager | 19.0 | 10.04 | ok |
| qwen2.5-7b | ffn:0.2 | False | compile | 19.1 | 6.01 | ok |
| qwen2.5-7b | ffn:0.2 | False | eager | 17.4 | 10.32 | ok |
| qwen2.5-7b | ffn:0.3 | False | compile | 18.2 | 5.81 | ok |
| qwen2.5-7b | ffn:0.3 | False | eager | 16.5 | 10.17 | ok |
| qwen2.5-7b | ffn:0.4 | False | compile | 17.0 | 5.44 | ok |
| qwen2.5-7b | ffn:0.4 | False | eager | 15.4 | 10.30 | ok |
| qwen2.5-7b | ffn:0.5 | False | compile | 16.2 | 5.38 | ok |
| qwen2.5-7b | ffn:0.5 | False | eager | 14.7 | 10.36 | ok |
| qwen2.5-7b | rerun:svd_llm:0.3 | False | compile | 40.0 | 7.50 | ok |
| qwen2.5-7b | rerun:svd_llm:0.3 | False | eager | 38.5 | 11.70 | ok |
| qwen2.5-7b | run:cfsp:0.3 | True | compile | 17.2 | 5.49 | ok |
| qwen2.5-7b | run:cfsp:0.3 | True | eager | 15.4 | 10.32 | ok |
| qwen2.5-7b | run:cfsp:0.3 | False | compile | 17.1 | 5.51 | ok |
| qwen2.5-7b | run:cfsp:0.3 | False | eager | 15.6 | 10.39 | ok |
| qwen2.5-7b | run:sleb:0.3 | False | compile | 13.8 | 4.40 | ok |
| qwen2.5-7b | run:sleb:0.3 | False | eager | 12.8 | 6.80 | ok |
| qwen3-8b | dense | False | compile | 27.0 | 7.75 | ok |
| qwen3-8b | dense | False | eager | 24.8 | 15.87 | ok |
| qwen3-8b | ffn:0.2 | False | compile | 25.4 | 7.37 | ok |
| qwen3-8b | ffn:0.2 | False | eager | 23.5 | 16.08 | ok |
| qwen3-8b | ffn:0.3 | False | compile | 24.6 | 7.10 | ok |
| qwen3-8b | ffn:0.3 | False | eager | 22.7 | 16.32 | ok |
| qwen3-8b | ffn:0.4 | False | compile | 23.8 | 6.73 | ok |
| qwen3-8b | ffn:0.4 | False | eager | 22.0 | 16.17 | ok |
| qwen3-8b | ffn:0.5 | False | compile | 22.9 | 6.37 | ok |
| qwen3-8b | ffn:0.5 | False | eager | 21.0 | 16.19 | ok |
| qwen3-8b | rerun:svd_llm:0.3 | False | compile | 71.4 | 8.58 | ok |
| qwen3-8b | rerun:svd_llm:0.3 | False | eager | 69.4 | 18.40 | ok |
| qwen3-8b | run:cfsp:0.3 | True | compile | 23.2 | 6.43 | ok |
| qwen3-8b | run:cfsp:0.3 | True | eager | 21.1 | 15.82 | ok |
| qwen3-8b | run:cfsp:0.3 | False | compile | 23.6 | 6.51 | ok |
| qwen3-8b | run:cfsp:0.3 | False | eager | 21.5 | 16.26 | ok |
| qwen3-8b | run:sleb:0.3 | False | compile | 18.1 | 5.11 | ok |
| qwen3-8b | run:sleb:0.3 | False | eager | 16.6 | 10.65 | ok |

## §4 Asignación por capa a igual presupuesto FFN

Solo FFN con el reparto por capa propio de cada método (`ffn_alloc`) frente al ancho uniforme de la Tabla 2 (`ffn`), con el mismo número total de neuronas FFN, atención intacta y anchos múltiplos de 128. FLAP: puntuación WIFV estandarizada por capa con umbral global (su AL-AM restringido al FFN). CFSP: su reparto por importancia angular de bloque. NIRVANA: umbral global sobre la saliencia |∇·W| sin normalizar. OSSCAR y AMP no tienen reparto propio (sus ejecuciones nativas dejan el mismo ancho en todas las capas). Celdas como en §1; «decode» = ms/token con lote 1 y entrada 512 (H200); «anchos» = mínimo–máximo por capa en `ffn_alloc`.

### llama2-7b, 20 %

| método | uniforme (`ffn`) | reparto propio (`ffn_alloc`) | decode uniforme | decode reparto | anchos |
|---|---|---|---|---|---|
| flap | 63.9 / 43.0 / 6.67 / 46.5 | 62.9 / 40.4 / 6.66 / 39.7 | 10.95 | 10.53 | 6784–11008 |
| cfsp | 64.3 / 42.6 / 6.63 / 43.8 | 64.5 / 43.9 / 6.54 / 39.5 | 10.09 | 10.39 | 7424–10880 |
| nirvana | 62.3 / 36.2 / 6.81 / 63.8 | 61.4 / 37.9 / 7.83 / 90.6 | 10.09 | 10.41 | 384–11008 |

### llama2-7b, 30 %

| método | uniforme (`ffn`) | reparto propio (`ffn_alloc`) | decode uniforme | decode reparto | anchos |
|---|---|---|---|---|---|
| flap | 61.2 / 38.7 / 7.83 / 60.6 | 60.6 / 37.6 / 7.91 / 46.2 | 10.66 | 10.49 | 5760–11008 |
| cfsp | 61.3 / 38.7 / 7.89 / 58.3 | 62.6 / 42.3 / 7.61 / 45.4 | 10.37 | 10.35 | 5632–10880 |
| nirvana | 58.4 / 30.7 / 8.68 / 125.5 | 56.7 / 28.4 / 10.41 / 235.0 | 10.37 | 10.38 | 384–10752 |

### llama2-7b, 40 %

| método | uniforme (`ffn`) | reparto propio (`ffn_alloc`) | decode uniforme | decode reparto | anchos |
|---|---|---|---|---|---|
| flap | 58.6 / 35.4 / 9.66 / 97.6 | 57.6 / 34.6 / 9.45 / 53.7 | 10.39 | 10.56 | 4352–11008 |
| cfsp | 58.6 / 34.5 / 9.99 / 89.9 | 59.6 / 39.5 / 8.91 / 53.9 | 10.42 | 10.42 | 3968–10752 |
| nirvana | 53.0 / 27.6 / 12.24 / 249.9 | 50.3 / 27.2 / 15.49 / 343.1 | 10.42 | 10.38 | 256–10240 |

### llama2-7b, 50 %

| método | uniforme (`ffn`) | reparto propio (`ffn_alloc`) | decode uniforme | decode reparto | anchos |
|---|---|---|---|---|---|
| flap | 54.1 / 29.6 / 13.43 / 213.4 | 53.9 / 28.9 / 12.72 / 74.0 | 10.57 | 10.51 | 3200–11008 |
| cfsp | 53.3 / 26.8 / 14.63 / 201.5 | 55.3 / 35.0 / 11.65 / 70.3 | 10.51 | 10.34 | 2048–10752 |
| nirvana | 45.6 / 28.1 / 22.71 / 519.2 | 42.6 / 27.4 / 33.43 / 768.3 | 10.51 | 10.40 | 256–8960 |

### qwen2.5-7b, 20 %

| método | uniforme (`ffn`) | reparto propio (`ffn_alloc`) | decode uniforme | decode reparto | anchos |
|---|---|---|---|---|---|
| flap | 66.0 / 65.0 / 9.09 / 15.3 | 66.1 / 63.1 / 8.85 / 14.6 | 10.55 | 10.35 | 7552–18944 |
| cfsp | 65.9 / 62.5 / 9.05 / 14.7 | 65.5 / 61.6 / 8.98 / 14.8 | 10.63 | 10.22 | 13696–18688 |
| nirvana | 62.2 / 63.1 / 9.35 / 15.2 | 62.5 / 58.8 / 13.41 / 20.6 | 10.63 | 10.30 | 2304–18944 |

### qwen2.5-7b, 30 %

| método | uniforme (`ffn`) | reparto propio (`ffn_alloc`) | decode uniforme | decode reparto | anchos |
|---|---|---|---|---|---|
| flap | 61.6 / 59.3 / 10.86 / 18.0 | 61.6 / 57.6 / 10.70 / 17.0 | 10.52 | 10.41 | 6272–18944 |
| cfsp | 61.6 / 57.3 / 10.68 / 16.4 | 61.3 / 55.1 / 10.57 / 16.5 | 10.37 | 10.18 | 11264–18688 |
| nirvana | 57.3 / 55.6 / 11.65 / 17.7 | 56.0 / 46.8 / 21.27 / 34.7 | 10.37 | 10.30 | 1664–18944 |

### qwen2.5-7b, 40 %

| método | uniforme (`ffn`) | reparto propio (`ffn_alloc`) | decode uniforme | decode reparto | anchos |
|---|---|---|---|---|---|
| flap | 56.6 / 39.2 / 13.40 / 21.8 | 54.3 / 48.7 / 14.32 / 22.0 | 10.36 | 10.41 | 5376–18944 |
| cfsp | 56.3 / 46.7 / 13.12 / 19.2 | 55.2 / 42.8 / 13.08 / 19.6 | 10.58 | 10.32 | 8576–18560 |
| nirvana | 50.4 / 48.4 / 15.63 / 22.2 | 47.5 / 37.7 / 35.69 / 64.0 | 10.61 | 10.32 | 1408–18432 |

### qwen2.5-7b, 50 %

| método | uniforme (`ffn`) | reparto propio (`ffn_alloc`) | decode uniforme | decode reparto | anchos |
|---|---|---|---|---|---|
| flap | 50.8 / 33.0 / 17.79 / 28.2 | 48.4 / 37.7 / 22.55 / 39.3 | 10.78 | 10.39 | 3456–18944 |
| cfsp | 51.3 / 36.3 / 16.94 / 23.5 | 49.2 / 29.4 / 16.83 / 24.7 | 10.74 | 10.30 | 5888–18560 |
| nirvana | 45.1 / 39.4 / 23.69 / 31.7 | 40.7 / 32.3 / 72.15 / 133.4 | 10.74 | 10.29 | 1280–17024 |

### qwen3-8b, 20 %

| método | uniforme (`ffn`) | reparto propio (`ffn_alloc`) | decode uniforme | decode reparto | anchos |
|---|---|---|---|---|---|
| flap | 66.1 / 66.7 / 12.00 / 19.0 | 65.2 / 65.4 / 12.61 / 19.5 | 16.39 | 15.76 | 6528–12288 |
| cfsp | 65.8 / 65.9 / 11.66 / 19.0 | 64.6 / 67.6 / 11.60 / 19.1 | 15.76 | 15.76 | 8960–12160 |
| nirvana | 60.9 / 62.7 / 12.40 / 21.1 | 60.3 / 54.5 / 15.14 / 26.8 | 15.76 | 15.51 | 1408–12288 |

### qwen3-8b, 30 %

| método | uniforme (`ffn`) | reparto propio (`ffn_alloc`) | decode uniforme | decode reparto | anchos |
|---|---|---|---|---|---|
| flap | 61.2 / 59.7 / 14.52 / 21.9 | 56.7 / 37.4 / 17.35 / 25.3 | 16.42 | 15.87 | 6016–12288 |
| cfsp | 60.9 / 60.0 / 13.35 / 20.8 | 57.9 / 61.6 / 13.52 / 20.7 | 17.48 | 15.58 | 7296–12160 |
| nirvana | 55.5 / 53.8 / 15.46 / 25.4 | 49.8 / 40.6 / 26.70 / 46.3 | 17.48 | 15.70 | 1152–12160 |

### qwen3-8b, 40 %

| método | uniforme (`ffn`) | reparto propio (`ffn_alloc`) | decode uniforme | decode reparto | anchos |
|---|---|---|---|---|---|
| flap | 55.3 / 53.5 / 21.31 / 28.8 | 50.3 / 25.6 / 26.77 / 38.7 | 16.17 | 15.69 | 4352–12288 |
| cfsp | 54.5 / 51.0 / 16.62 / 24.1 | 53.5 / 54.7 / 16.03 / 24.0 | 16.27 | 15.61 | 5760–12032 |
| nirvana | 50.2 / 47.0 / 20.34 / 33.5 | 41.7 / 32.5 / 60.02 / 90.7 | 16.27 | 15.74 | 896–11904 |

### qwen3-8b, 50 %

| método | uniforme (`ffn`) | reparto propio (`ffn_alloc`) | decode uniforme | decode reparto | anchos |
|---|---|---|---|---|---|
| flap | 49.9 / 31.5 / 33.16 / 40.3 | 42.6 / 26.0 / 57.96 / 70.0 | 16.49 | 15.89 | 3456–12288 |
| cfsp | 49.5 / 37.5 / 25.94 / 33.2 | 48.9 / 44.4 / 20.36 / 29.8 | 16.25 | 15.72 | 3968–12032 |
| nirvana | 45.2 / 39.4 / 31.90 / 53.2 | 38.3 / 28.0 / 176.94 / 268.1 | 16.25 | 15.69 | 768–10496 |

### mistral-7b, 20 %

| método | uniforme (`ffn`) | reparto propio (`ffn_alloc`) | decode uniforme | decode reparto | anchos |
|---|---|---|---|---|---|
| flap | 65.5 / 54.7 / 7.04 / 41.7 | 65.1 / 51.5 / 7.62 / 44.8 | 11.83 | 11.67 | 7936–14336 |
| cfsp | 65.6 / 53.9 / 7.05 / 41.4 | 66.3 / 57.0 / 6.81 / 42.3 | 11.66 | 11.33 | 9728–14208 |
| nirvana | 61.3 / 47.2 / 6.82 / 54.4 | 58.9 / 38.5 / 7.69 / 95.5 | 11.66 | 11.41 | 3072–14208 |

### mistral-7b, 30 %

| método | uniforme (`ffn`) | reparto propio (`ffn_alloc`) | decode uniforme | decode reparto | anchos |
|---|---|---|---|---|---|
| flap | 60.8 / 47.0 / 9.36 / 50.6 | 60.4 / 46.2 / 9.56 / 53.9 | 12.02 | 11.62 | 6528–14336 |
| cfsp | 61.1 / 47.7 / 9.02 / 52.1 | 61.1 / 53.7 / 8.32 / 48.7 | 11.88 | 11.35 | 7296–14080 |
| nirvana | 55.3 / 42.3 / 9.32 / 79.5 | 50.8 / 26.4 / 12.10 / 163.6 | 11.88 | 11.43 | 2304–13568 |

### mistral-7b, 40 %

| método | uniforme (`ffn`) | reparto propio (`ffn_alloc`) | decode uniforme | decode reparto | anchos |
|---|---|---|---|---|---|
| flap | 55.5 / 40.3 / 11.90 / 60.7 | 54.0 / 37.8 / 12.37 / 69.4 | 12.06 | 11.63 | 5504–14336 |
| cfsp | 55.5 / 40.4 / 11.79 / 63.5 | 55.8 / 49.3 / 10.41 / 58.3 | 11.84 | 11.45 | 4992–14080 |
| nirvana | 48.2 / 33.8 / 14.14 / 128.0 | 43.6 / 26.3 / 22.01 / 292.1 | 11.84 | 11.45 | 1792–12416 |

### mistral-7b, 50 %

| método | uniforme (`ffn`) | reparto propio (`ffn_alloc`) | decode uniforme | decode reparto | anchos |
|---|---|---|---|---|---|
| flap | 50.8 / 33.1 / 16.25 / 79.9 | 49.2 / 30.0 / 16.11 / 89.0 | 12.02 | 11.64 | 4864–14336 |
| cfsp | 50.4 / 30.0 / 18.77 / 86.3 | 49.7 / 43.1 / 13.89 / 76.4 | 11.81 | 11.45 | 2432–14336 |
| nirvana | 43.1 / 26.7 / 23.34 / 205.2 | 39.8 / 26.0 / 53.83 / 509.2 | 11.81 | 11.50 | 1280–11264 |

### gemma2-2b, 20 %

| método | uniforme (`ffn`) | reparto propio (`ffn_alloc`) | decode uniforme | decode reparto | anchos |
|---|---|---|---|---|---|
| flap | 61.1 / 43.7 / 11.71 / 33.6 | 60.7 / 43.6 / 11.99 / 29.5 | 16.74 | 16.61 | 3584–9216 |
| cfsp | 60.3 / 45.8 / 11.16 / 34.1 | 59.5 / 46.3 / 11.52 / 33.7 | 17.57 | 16.39 | 6400–9088 |
| nirvana | 59.4 / 42.6 / 12.50 / 34.1 | 59.7 / 43.5 / 12.34 / 33.4 | 17.57 | 16.42 | 4352–8960 |

### gemma2-2b, 30 %

| método | uniforme (`ffn`) | reparto propio (`ffn_alloc`) | decode uniforme | decode reparto | anchos |
|---|---|---|---|---|---|
| flap | 56.5 / 38.2 / 14.85 / 49.7 | 55.9 / 37.2 / 16.12 / 44.4 | 16.49 | 16.57 | 3328–9216 |
| cfsp | 56.8 / 39.4 / 13.69 / 45.3 | 55.4 / 35.9 / 14.61 / 43.0 | 16.21 | 16.32 | 4864–9088 |
| nirvana | 54.6 / 37.5 / 18.25 / 56.2 | 53.8 / 32.3 / 20.24 / 71.2 | 16.21 | 16.32 | 3072–8576 |

### gemma2-2b, 40 %

| método | uniforme (`ffn`) | reparto propio (`ffn_alloc`) | decode uniforme | decode reparto | anchos |
|---|---|---|---|---|---|
| flap | 52.6 / 29.0 / 18.94 / 72.6 | 52.4 / 30.7 / 21.28 / 59.6 | 17.19 | 16.49 | 2944–9216 |
| cfsp | 53.0 / 32.5 / 16.88 / 53.7 | 51.4 / 26.2 / 18.93 / 54.4 | 16.99 | 16.34 | 3456–9088 |
| nirvana | 49.5 / 30.5 / 28.81 / 93.6 | 48.4 / 28.4 / 37.75 / 134.0 | 16.99 | 16.21 | 2176–8192 |

### gemma2-2b, 50 %

| método | uniforme (`ffn`) | reparto propio (`ffn_alloc`) | decode uniforme | decode reparto | anchos |
|---|---|---|---|---|---|
| flap | 49.5 / 26.2 / 25.14 / 106.1 | 48.7 / 26.2 / 27.70 / 106.0 | 16.61 | 16.55 | 2432–8832 |
| cfsp | 49.3 / 23.6 / 21.55 / 71.4 | 47.4 / 26.0 / 25.72 / 77.9 | 35.38 | 16.35 | 2048–8960 |
| nirvana | 45.8 / 27.4 / 44.69 / 143.9 | 44.4 / 26.3 / 66.04 / 186.6 | 35.38 | 16.27 | 1536–7680 |

### pythia-410m, 20 %

| método | uniforme (`ffn`) | reparto propio (`ffn_alloc`) | decode uniforme | decode reparto | anchos |
|---|---|---|---|---|---|
| flap | 43.6 / 27.1 / 32.96 / 49.1 | 43.5 / 27.1 / 30.86 / 52.6 | 6.40 | 6.30 | 2176–4096 |
| cfsp | 39.7 / 26.4 / 119.90 / 204.7 | 39.6 / 26.6 / 124.57 / 154.8 | 6.40 | 6.29 | 3072–4096 |
| nirvana | 42.8 / 27.2 / 43.21 / 71.5 | 39.3 / 25.9 / 2727.96 / 4641.2 | 6.40 | 6.31 | 384–4096 |

### pythia-410m, 30 %

| método | uniforme (`ffn`) | reparto propio (`ffn_alloc`) | decode uniforme | decode reparto | anchos |
|---|---|---|---|---|---|
| flap | 41.5 / 26.5 / 61.46 / 89.9 | 38.1 / 26.8 / 241.78 / 427.8 | 6.41 | 6.25 | 1664–4096 |
| cfsp | 37.3 / 24.5 / 402.99 / 628.8 | 38.8 / 26.0 / 395.07 / 322.5 | 6.41 | 6.21 | 2432–3968 |
| nirvana | 40.2 / 26.5 / 321.86 / 600.5 | 35.8 / 22.9 / 18224.05 / 9430.1 | 6.41 | 6.28 | 256–4096 |

### pythia-410m, 40 %

| método | uniforme (`ffn`) | reparto propio (`ffn_alloc`) | decode uniforme | decode reparto | anchos |
|---|---|---|---|---|---|
| flap | 40.4 / 25.8 / 109.29 / 142.0 | 35.9 / 25.4 / 727.63 / 1159.6 | 6.41 | 6.30 | 1280–4096 |
| cfsp | 36.3 / 24.8 / 1028.54 / 1163.3 | 36.7 / 25.7 / 724.51 / 653.4 | 6.41 | 6.26 | 1792–3968 |
| nirvana | 38.6 / 24.3 / 6671.79 / 5620.4 | 34.9 / 23.2 / 26163.96 / 13323.0 | 6.41 | 6.26 | 128–4096 |

### pythia-410m, 50 %

| método | uniforme (`ffn`) | reparto propio (`ffn_alloc`) | decode uniforme | decode reparto | anchos |
|---|---|---|---|---|---|
| flap | 37.9 / 25.2 / 215.57 / 321.7 | 35.1 / 25.5 / 1104.80 / 1693.7 | 6.34 | 6.19 | 1152–4096 |
| cfsp | 35.3 / 23.5 / 4097.15 / 5535.8 | 36.8 / 23.8 / 2452.06 / 1546.8 | 6.34 | 6.25 | 1408–3968 |
| nirvana | 37.6 / 23.6 / 18592.06 / 18468.3 | 34.9 / 23.0 / 51515.55 / 39203.7 | 6.34 | 6.19 | 128–3968 |

## §5 Pruebas pareadas

Ver `bench/results/paired_tests.md` (generado por `bench/tests/paired_tests.py` a partir de `samples.json.gz`).

