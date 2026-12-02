#!/bin/bash
# Copia los resultados de /scratch de c04 a bench/runs_backup (vía un trabajo nuestro en marcha en c04), incluida la
# caché de latencia (_cache/system: el espejo que reutiliza run.py --latency-gpu en c03) y rellena la latencia diferida.
#   bench/tests/sync_c04.sh
set -e
B=/home/jmiravet/Grover/survey/bench/runs_backup
J=$(squeue -u jmiravet -h -w c04 -t R -o %i | head -1)
[ -z "$J" ] && { echo "ningún trabajo nuestro en marcha en c04"; exit 1; }
srun --overlap --jobid "$J" bash -c "
for d in /scratch/grover/runs/*/native/dense/r0.00_s0; do        # c04 = referencia (con latencia H200)
  m=\$(echo \$d | cut -d/ -f5); t=$B/\$m/native/dense/r0.00_s0
  mkdir -p \$t; cp \$d/results.json \$d/log.txt \$d/nll_windows.npz \$t/ 2>/dev/null || true
done
rsync -a --update --include "_cache/" --include "_cache/system/" --include "_cache/system/*.json" --exclude "_cache/*" --include '*/' \
  --include '*.json' --include '*.json.gz' --include '*.log' --include '*.txt' --include '*.csv' --exclude '*' \
  /scratch/grover/runs/ $B/
"
source /home/jmiravet/miniconda3/etc/profile.d/conda.sh
conda activate c1
python /home/jmiravet/Grover/survey/bench/fill_latency.py | head -3
