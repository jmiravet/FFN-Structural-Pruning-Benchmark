# Pruebas pareadas (todo.md §5): solo FFN al 30 %

McNemar exacto por tarea y bootstrap pareado de la media zero-shot (7 tareas); p de Holm sobre los pares de cada modelo. Δ = método A − método B en puntos.

## llama2-7b

| A | B | Δ media ZS | IC95 % | p bootstrap | p Holm | tareas con McNemar p<0,05 (signo) |
|---|---|---|---|---|---|---|
| osscar | flap | +0.32 | [-0.25, +0.89] | 0.2738 | 1.0000 | boolq (+, p=0.000); hellaswag (−, p=0.000); arc_easy (+, p=0.032) |
| osscar | cfsp | +0.42 | [-0.20, +1.04] | 0.1806 | 1.0000 | boolq (+, p=0.000); hellaswag (−, p=0.000) |
| osscar | wanda_sp | +0.49 | [-0.11, +1.10] | 0.1136 | 1.0000 | boolq (+, p=0.000); hellaswag (−, p=0.000); arc_easy (+, p=0.003) |
| osscar | putri | +0.27 | [-0.32, +0.87] | 0.3728 | 1.0000 | hellaswag (+, p=0.016) |
| osscar | magnitude_ls | +2.40 | [+1.59, +3.19] | 0.0000 | 0.0000 | boolq (+, p=0.006); hellaswag (+, p=0.000); arc_easy (+, p=0.000) |
| flap | cfsp | +0.10 | [-0.43, +0.64] | 0.7168 | 1.0000 | hellaswag (+, p=0.031); winogrande (+, p=0.005) |
| flap | wanda_sp | +0.18 | [-0.37, +0.73] | 0.5324 | 1.0000 | — |
| flap | putri | -0.05 | [-0.69, +0.59] | 0.8844 | 1.0000 | boolq (−, p=0.000); hellaswag (+, p=0.000) |
| flap | magnitude_ls | +2.08 | [+1.24, +2.92] | 0.0000 | 0.0000 | hellaswag (+, p=0.000); winogrande (+, p=0.008); arc_easy (+, p=0.002) |
| cfsp | wanda_sp | +0.08 | [-0.45, +0.61] | 0.7798 | 1.0000 | boolq (+, p=0.006); hellaswag (−, p=0.048) |
| cfsp | putri | -0.15 | [-0.83, +0.53] | 0.6734 | 1.0000 | boolq (−, p=0.000); hellaswag (+, p=0.000); winogrande (−, p=0.012) |
| cfsp | magnitude_ls | +1.98 | [+1.15, +2.81] | 0.0000 | 0.0000 | hellaswag (+, p=0.000); arc_easy (+, p=0.001) |
| wanda_sp | putri | -0.23 | [-0.90, +0.45] | 0.5144 | 1.0000 | boolq (−, p=0.000); hellaswag (+, p=0.000) |
| wanda_sp | magnitude_ls | +1.91 | [+1.07, +2.75] | 0.0000 | 0.0000 | hellaswag (+, p=0.000); arc_easy (+, p=0.020) |
| putri | magnitude_ls | +2.13 | [+1.33, +2.95] | 0.0000 | 0.0000 | boolq (+, p=0.000); hellaswag (+, p=0.000); winogrande (+, p=0.003); arc_easy (+, p=0.001) |

## qwen2.5-7b

| A | B | Δ media ZS | IC95 % | p bootstrap | p Holm | tareas con McNemar p<0,05 (signo) |
|---|---|---|---|---|---|---|
| osscar | flap | +1.38 | [+0.76, +2.03] | 0.0000 | 0.0000 | hellaswag (+, p=0.000); winogrande (+, p=0.027); openbookqa (+, p=0.002) |
| osscar | cfsp | +1.38 | [+0.66, +2.08] | 0.0004 | 0.0024 | hellaswag (+, p=0.002); winogrande (+, p=0.032); openbookqa (+, p=0.030) |
| osscar | wanda_sp | +0.82 | [+0.09, +1.52] | 0.0258 | 0.1032 | winogrande (+, p=0.008); arc_easy (+, p=0.037) |
| osscar | magnitude_ls | +3.05 | [+2.16, +3.93] | 0.0000 | 0.0000 | boolq (+, p=0.000); hellaswag (+, p=0.000); winogrande (+, p=0.000); arc_easy (−, p=0.003) |
| flap | cfsp | -0.01 | [-0.65, +0.63] | 0.9770 | 0.9770 | hellaswag (−, p=0.000) |
| flap | wanda_sp | -0.57 | [-1.22, +0.07] | 0.0866 | 0.2598 | hellaswag (−, p=0.000); arc_easy (+, p=0.001); openbookqa (−, p=0.028) |
| flap | magnitude_ls | +1.66 | [+0.76, +2.56] | 0.0002 | 0.0014 | boolq (+, p=0.000); hellaswag (+, p=0.000); winogrande (+, p=0.006); arc_easy (−, p=0.031) |
| cfsp | wanda_sp | -0.56 | [-1.21, +0.10] | 0.0970 | 0.2598 | hellaswag (−, p=0.000); arc_easy (+, p=0.039) |
| cfsp | magnitude_ls | +1.67 | [+0.75, +2.62] | 0.0004 | 0.0024 | boolq (+, p=0.000); hellaswag (+, p=0.000); winogrande (+, p=0.009); arc_easy (−, p=0.004) |
| wanda_sp | magnitude_ls | +2.23 | [+1.28, +3.16] | 0.0000 | 0.0000 | boolq (+, p=0.000); hellaswag (+, p=0.000); winogrande (+, p=0.036); arc_easy (−, p=0.000) |

## qwen3-8b

| A | B | Δ media ZS | IC95 % | p bootstrap | p Holm | tareas con McNemar p<0,05 (signo) |
|---|---|---|---|---|---|---|
| osscar | flap | +1.66 | [+1.04, +2.28] | 0.0000 | 0.0000 | boolq (+, p=0.000); hellaswag (+, p=0.000) |
| osscar | cfsp | +1.90 | [+1.19, +2.62] | 0.0000 | 0.0000 | boolq (+, p=0.015); piqa (+, p=0.022); winogrande (+, p=0.001); arc_easy (+, p=0.013) |
| osscar | wanda_sp | +1.96 | [+1.26, +2.66] | 0.0000 | 0.0000 | boolq (+, p=0.016); hellaswag (+, p=0.007); winogrande (+, p=0.001); arc_easy (+, p=0.000) |
| osscar | putri | +1.15 | [+0.44, +1.83] | 0.0026 | 0.0182 | boolq (+, p=0.000); hellaswag (+, p=0.016); arc_easy (+, p=0.001) |
| osscar | magnitude_ls | +3.98 | [+3.09, +4.86] | 0.0000 | 0.0000 | boolq (+, p=0.000); piqa (+, p=0.000); hellaswag (+, p=0.000); winogrande (+, p=0.000); arc_easy (+, p=0.000) |
| flap | cfsp | +0.25 | [-0.40, +0.89] | 0.4646 | 1.0000 | boolq (−, p=0.000); hellaswag (−, p=0.000); winogrande (+, p=0.004) |
| flap | wanda_sp | +0.31 | [-0.35, +0.94] | 0.3464 | 1.0000 | boolq (−, p=0.000); hellaswag (−, p=0.002); winogrande (+, p=0.010); arc_easy (+, p=0.004) |
| flap | putri | -0.51 | [-1.23, +0.22] | 0.1628 | 0.6512 | boolq (−, p=0.018); hellaswag (−, p=0.002) |
| flap | magnitude_ls | +2.32 | [+1.44, +3.24] | 0.0000 | 0.0000 | piqa (+, p=0.003); hellaswag (+, p=0.000); winogrande (+, p=0.000); arc_easy (+, p=0.001) |
| cfsp | wanda_sp | +0.06 | [-0.63, +0.73] | 0.8682 | 1.0000 | hellaswag (+, p=0.001) |
| cfsp | putri | -0.76 | [-1.52, -0.01] | 0.0460 | 0.2376 | hellaswag (+, p=0.008); winogrande (−, p=0.009) |
| cfsp | magnitude_ls | +2.08 | [+1.20, +2.98] | 0.0000 | 0.0000 | boolq (+, p=0.000); hellaswag (+, p=0.000); arc_easy (+, p=0.015) |
| wanda_sp | putri | -0.82 | [-1.57, -0.04] | 0.0396 | 0.2376 | winogrande (−, p=0.015); arc_challenge (−, p=0.041) |
| wanda_sp | magnitude_ls | +2.02 | [+1.11, +2.95] | 0.0000 | 0.0000 | boolq (+, p=0.000); piqa (+, p=0.009); hellaswag (+, p=0.000) |
| putri | magnitude_ls | +2.84 | [+1.95, +3.73] | 0.0000 | 0.0000 | boolq (+, p=0.017); piqa (+, p=0.009); hellaswag (+, p=0.000); winogrande (+, p=0.000) |
