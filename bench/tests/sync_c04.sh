#!/bin/bash
# Copia los resultados de /scratch de c04 a bench/runs_backup (vía un trabajo nuestro en marcha en c04), incluida la
# caché de latencia (_cache/system: el espejo que reutiliza run.py --latency-gpu en c03) y rellena la latencia diferida.
#   bench/tests/sync_c04.sh
set -e
C1_ROOT=${C1_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}
C1_SCRATCH=${C1_SCRATCH:-$C1_ROOT/scratch}; export C1_ROOT C1_SCRATCH
B=$C1_ROOT/bench/runs_backup
J=$(squeue -u $USER -h -w c04 -t R -o %i | head -1)
[ -z "$J" ] && { echo "ningún trabajo nuestro en marcha en c04"; exit 1; }
srun --overlap --jobid "$J" bash -c "
for d in $C1_SCRATCH/runs/*/native/dense/r0.00_s0; do        # c04 = referencia (con latencia H200)
  m=\$(basename \$(dirname \$(dirname \$(dirname \$d)))); t=$B/\$m/native/dense/r0.00_s0
  mkdir -p \$t; cp \$d/results.json \$d/log.txt \$d/nll_windows.npz \$t/ 2>/dev/null || true
done
rsync -a --update --include "_cache/" --include "_cache/system/" --include "_cache/system/*.json" --exclude "_cache/*" --include '*/' \
  --include '*.json' --include '*.json.gz' --include '*.log' --include '*.txt' --include '*.csv' --exclude '*' \
  $C1_SCRATCH/runs/ $B/
"
source "${C1_CONDA:-$HOME/miniconda3}/etc/profile.d/conda.sh"
conda activate c1
python "$C1_ROOT/bench/fill_latency.py" | head -3
