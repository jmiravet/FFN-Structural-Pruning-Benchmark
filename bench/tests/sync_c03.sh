#!/bin/bash
# Copia los resultados de /scratch de c03 a bench/runs_backup (vía un trabajo nuestro en marcha en c03) y rellena la
# latencia diferida (fill_latency.py). Los results.json de c04 (con latencia H200) no se sobrescriben con los de c03:
# --update solo copia si el de c03 es más reciente, y los densos de c03 (sin latencia) solo si no hay uno correcto.
#   bench/tests/sync_c03.sh
set -e
C1_ROOT=${C1_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}
C1_SCRATCH=${C1_SCRATCH:-$C1_ROOT/scratch}; export C1_ROOT C1_SCRATCH
B=$C1_ROOT/bench/runs_backup
J=$(squeue -u $USER -h -w c03 -t R -o %i | head -1)
[ -z "$J" ] && { echo "ningún trabajo nuestro en marcha en c03"; exit 1; }
srun --overlap --jobid "$J" bash -c "
for d in $C1_SCRATCH/runs/*/native/dense/r0.00_s0; do
  m=\$(basename \$(dirname \$(dirname \$(dirname \$d)))); t=$B/\$m/native/dense/r0.00_s0
  if ! python3 -c \"import json,sys;sys.exit(json.load(open('\$t/results.json')).get('status')!='ok')\" 2>/dev/null; then
    mkdir -p \$t; cp \$d/results.json \$d/log.txt \$d/nll_windows.npz \$t/ 2>/dev/null || true
  fi
  [ -f \$t/nll_windows.npz ] || cp \$d/nll_windows.npz \$t/ 2>/dev/null || true
done
rsync -a --update --exclude '*/native/dense/' --exclude '_cache/' --include '*/' \
  --include '*.json' --include '*.json.gz' --include '*.log' --include '*.txt' --include '*.csv' --exclude '*' \
  $C1_SCRATCH/runs/ $B/
"
source "${C1_CONDA:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate c1
python "$C1_ROOT/bench/fill_latency.py" | head -3
