"""todo.md §4 (alcance ampliado): solo FFN con el reparto por capa propio del método, a igual número total de
neuronas FFN que la versión uniforme (modo `ffn_alloc` de run.py; anchos múltiplos de 128, atención intacta).

Solo FLAP, CFSP y NIRVANA tienen reparto por capa: OSSCAR y AMP dejan todas las capas con el mismo ancho también en
nativo (comprobado en runs_backup), así que su `ffn_alloc` sería idéntico a `ffn`.
Con latencia (las formas cambian): c03 o c04, run.py --latency-gpu H200 (latencia diferida si cae en c03).
  python tests/submit_alloc.py [--dry] [--models ...] [--ratios 0.2,0.3,0.4,0.5]
"""
import argparse
import subprocess
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH))
import campaign as C

METHODS = ["flap", "cfsp", "nirvana"]

ap = argparse.ArgumentParser()
ap.add_argument("--dry", action="store_true")
ap.add_argument("--models", default=",".join(C.MODELS) if hasattr(C, "MODELS") else
                "llama2-7b,qwen2.5-7b,qwen3-8b,mistral-7b,gemma2-2b,pythia-410m")
ap.add_argument("--ratios", default="0.2,0.3,0.4,0.5")
a = ap.parse_args()

for model in a.models.split(","):
    for ratio in (float(x) for x in a.ratios.split(",")):
        for m in METHODS:
            inf = C.info(m)
            name = f"{model}|{m}|ffn_alloc|{ratio}"
            cmd = ["sbatch", "--parsable", "-J", name]
            if m in C.BIG_MEM:
                cmd.append(f"--mem={C.BIG_MEM[m]}")
            cmd += [str(BENCH / "slurm" / "run_any.sbatch"), "--env", inf.get("env", "c1"), "--model", model,
                    "--method", m, "--mode", "ffn_alloc", "--ratio", str(ratio),
                    "--out", f"{C.RUNS}/{model}/ffn_alloc/{m}/r{ratio:.2f}_s0", "--latency-gpu", "H200"]
            if a.dry:
                print(" ".join(cmd))
            else:
                print(subprocess.check_output(cmd, text=True, cwd=C.sbatch_cwd()).strip(), name, flush=True)
