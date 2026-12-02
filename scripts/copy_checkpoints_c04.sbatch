#!/bin/bash
#SBATCH -J cp_ckpt
#SBATCH -p C
#SBATCH -w c04
#SBATCH -n 1
#SBATCH -c 2
#SBATCH --mem=2G
#SBATCH -t 12:00:00
#SBATCH -o /home/jmiravet/Grover/survey/logs/cp_ckpt_%j.log
# Copia checkpoints/ (NFS /home) -> c04:/scratch/grover/models
SRC=/home/jmiravet/Grover/survey/checkpoints
DST=/scratch/grover/models
mkdir -p $DST || exit 1
echo "$(date +%H:%M) inicio en $(hostname)"
rsync -a --exclude ".cache" $SRC/ $DST/ || { echo "RSYNC FAIL"; exit 1; }
echo "$(date +%H:%M) rsync terminado; comprobando"
bad=0
for d in $SRC/*/; do m=$(basename $d)
  for f in $(cd $d && ls); do
    a=$(stat -c %s "$d/$f"); b=$(stat -c %s "$DST/$m/$f" 2>/dev/null || echo -1)
    [ "$a" = "$b" ] || { echo "MISMATCH $m/$f $a vs $b"; bad=1; }
  done
  echo "$m $(du -sh $DST/$m | cut -f1)"
done
[ $bad = 0 ] && echo "VERIFY OK" || echo "VERIFY FAIL"
df -h /scratch | tail -1
echo DONE
