#!/bin/bash
# Lote de pruebas de control en modelos pequeños (30 %). Uso: submit_tests.sh <lista de "metodo:modo[:extra]">
S=/home/jmiravet/Grover/survey/bench/slurm/run_one.sbatch
MODELS=${MODELS:-"llama3.2-1b qwen3-0.6b"}
RATIO=${RATIO:-0.3}
for spec in "$@"; do
  IFS=: read meth mode extra <<< "$spec"
  for m in $MODELS; do
    out=/scratch/grover/runs_test/${meth}_${m}_${mode}${RATIO/0./}
    sbatch -J t_${meth}_${m}_${mode} -t 3:00:00 $S --model $m --method $meth --mode $mode --ratio $RATIO \
      --no-tasks --no-mmlu ${extra:---no-latency} --out $out | awk -v s="$meth/$m/$mode" '{print $4, s}'
  done
done
