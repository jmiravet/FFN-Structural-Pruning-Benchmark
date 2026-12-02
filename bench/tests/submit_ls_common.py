"""todo.md §1 (plan mínimo) y §2: reajuste LS común sobre la selección de cada método solo-FFN.

Sin latencia (a igual ancho la forma es la de la ejecución `ffn`), así que el tipo de GPU no importa: van a c03.
  python tests/submit_ls_common.py [--dry] [--models llama2-7b,qwen2.5-7b,qwen3-8b] [--ratios 0.3,0.5] [--node c03]
  python tests/submit_ls_common.py --ptb [--dry]        # §2: diagnóstico PTB de Magnitud+LS (Llama-2, 30 %)
"""
import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import campaign as C

R = ["ppm", "wanda_sp", "amp", "cfsp", "llm_pruner", "nirvana", "prunenet", "functional_networks",
     "random_ffn", "model_folding"]              # solo `ls` (DepGraph y Mag-sp fuera del plan mínimo)
COMP = ["flap", "osscar", "putri"]               # `mask` y `ls`

ap = argparse.ArgumentParser()
ap.add_argument("--dry", action="store_true")
ap.add_argument("--models", default="llama2-7b,qwen2.5-7b,qwen3-8b")
ap.add_argument("--ratios", default="0.3,0.5")
ap.add_argument("--node", default="c03")
ap.add_argument("--ptb", action="store_true")
a = ap.parse_args()
gres = "gpu:1"


def sub(model, method, mode, ratio, extra=(), tag=""):
    inf = C.info(method)
    if inf.get("models") and model not in inf["models"]:
        return
    name = f"{model}|{method}|{mode}|{ratio}{tag}"
    cmd = ["sbatch", "--parsable", "-J", name, "-w", a.node, f"--gres={gres}"]
    if method in C.BIG_MEM:
        cmd.append(f"--mem={C.BIG_MEM[method]}")
    if method in C.LONG:
        cmd.append("--time=2-12:00:00")
    cmd += [str(C.SBATCH), "--env", inf.get("env", "c1"), "--model", model, "--method", method, "--mode", mode,
            "--ratio", str(ratio), "--no-latency", *extra]
    if tag:
        cmd += ["--tag", tag]
    if a.dry:
        print(" ".join(cmd))
    else:
        print(subprocess.check_output(cmd, text=True, cwd=C.sbatch_cwd()).strip(), name, flush=True)


if a.ptb:
    for calib in ("c4", "c4+wiki"):
        for mult in (1, 10, 100):
            if calib == "c4" and mult == 1:
                continue                          # = la ejecución ffn de Magnitud+LS al 30 % ya hecha
            sub("llama2-7b", "magnitude_ls", "ffn", 0.3,
                ["--opt", f"lam_mult={mult}", "--opt", f"calib={calib}"], tag=f"_ptb_{calib.replace('+', '')}_x{mult}")
else:
    for model in a.models.split(","):
        for ratio in (float(x) for x in a.ratios.split(",")):
            for m in R + COMP:
                sub(model, m, "ffn_ls", ratio)
            for m in COMP:
                sub(model, m, "ffn_mask", ratio)
