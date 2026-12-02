#!/bin/bash
# Lote de pruebas de control en modelos pequeños (30 %). Uso: submit_tests.sh <lista de "metodo:modo[:extra]">
C1_ROOT=${C1_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}
C1_SCRATCH=${C1_SCRATCH:-$C1_ROOT/scratch}; export C1_ROOT C1_SCRATCH
cd "$C1_ROOT"                                        # sbatch escribe los logs en logs/bench/ (relativo)
S=$C1_ROOT/bench/slurm/run_one.sbatch
MODELS=${MODELS:-"llama3.2-1b qwen3-0.6b"}
RATIO=${RATIO:-0.3}
for spec in "$@"; do
  IFS=: read meth mode extra <<< "$spec"
  for m in $MODELS; do
    out=$C1_SCRATCH/runs_test/${meth}_${m}_${mode}${RATIO/0./}
    sbatch -J t_${meth}_${m}_${mode} -t 3:00:00 $S --model $m --method $meth --mode $mode --ratio $RATIO \
      --no-tasks --no-mmlu ${extra:---no-latency} --out $out | awk -v s="$meth/$m/$mode" '{print $4, s}'
  done
done
