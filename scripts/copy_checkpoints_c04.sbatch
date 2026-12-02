#!/bin/bash
#SBATCH -J cp_ckpt
#SBATCH -p C
#SBATCH -w c04
#SBATCH -n 1
#SBATCH -c 2
#SBATCH --mem=2G
#SBATCH -t 12:00:00
#SBATCH -o logs/cp_ckpt_%j.log
C1_ROOT=${C1_ROOT:-$SLURM_SUBMIT_DIR}                  # raíz del repositorio (sbatch se lanza desde ella)
C1_SCRATCH=${C1_SCRATCH:-$C1_ROOT/scratch}
# Copia checkpoints/ (NFS /home) -> $C1_SCRATCH/models
SRC=$C1_ROOT/checkpoints
DST=$C1_SCRATCH/models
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
