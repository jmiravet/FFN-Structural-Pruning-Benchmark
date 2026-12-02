"""2026-11-04: pruebas de humo (30 %, solo PPL) de los métodos de la campaña en los modelos nuevos.
El denso de cada modelo es la ejecución real de la campaña (construye la caché de datos); las pruebas dependen de él.
  python tests/submit_newmodels.py gemma2-2b mistral-7b [--skip m1,m2]"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import campaign as C

args = sys.argv[1:]
skip = set()
if "--skip" in args:
    i = args.index("--skip")
    skip = set(args[i + 1].split(","))
    args = args[:i] + args[i + 2:]
S = str(C.SBATCH)
for model in args:
    dense = subprocess.check_output(["sbatch", "--parsable", "-J", f"{model}|dense|native|0.0", S, "--env", "c1",
                                     "--model", model, "--method", "dense", "--mode", "native", "--ratio", "0.0",
                                     "--out", f"{C.RUNS}/{model}/native/dense/r0.00_s0"], text=True, cwd=C.sbatch_cwd()).strip()
    print(dense, model, "dense")
    for r in C.plan():
        if r["model"] != model or r["method"] == "dense" or r["ratio"] != 0.3 or r["method"] in skip:
            continue
        cmd = ["sbatch", "--parsable", "-J", f"t_{r['method']}_{model}_{r['mode']}", "-t", "12:00:00",
               f"--dependency=afterany:{dense}"]
        if r["method"] in C.BIG_MEM:
            cmd.append(f"--mem={C.BIG_MEM[r['method']]}")
        if r["method"] in C.GPUS:
            cmd += [f"--gres=gpu:h200:{C.GPUS[r['method']]}", f"--cpus-per-task={10 * C.GPUS[r['method']]}"]
        cmd += [S, "--env", r["env"], "--model", model, "--method", r["method"], "--mode", r["mode"], "--ratio", "0.3",
                "--no-tasks", "--no-mmlu", "--no-latency",
                "--out", f"{C.RUNS.parent}/runs_test/{r['method']}_{model}_{r['mode']}30"]
        print(subprocess.check_output(cmd, text=True, cwd=C.sbatch_cwd()).strip(), model, r["method"], r["mode"])
