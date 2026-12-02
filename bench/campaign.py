#!/usr/bin/env python
"""Planifica y lanza la evaluación completa en c04 (una GPU por ejecución).

  python campaign.py plan                  # lista de ejecuciones y coste estimado (no lanza nada)
  python campaign.py submit [--only X]     # sbatch de lo que falte (salta ejecuciones con results.json 'ok')

Reglas (survey.md + decisiones del 2026-10-19):
- Modelos: llama2-7b, qwen2.5-7b, qwen3-8b. Ratios 0.2/0.3/0.4/0.5. Semilla 0.
- Tabla nativa: todos los métodos con modo 'native' (respetando INFO['models'] si el código solo soporta Llama).
- Tabla solo-FFN: métodos con modo 'ffn' + controles (magnitude, magnitude_ls, random_ffn).
- Tabla LoRA: métodos con INFO['rec'] (receta de LLM-Pruner) en modo nativo; mismo job (--lora).
- Densos primero; los demás dependen de su denso (para ΔNLL). SLEB/BlockPruner: el ratio 0.5 primero y el resto
  con dependencia, para reutilizar la búsqueda voraz anidada en caché.
"""
import argparse
import importlib
import json
import subprocess
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH))
ROOT = BENCH.parent


def sbatch_cwd():
    """sbatch se lanza desde la raíz del repositorio: los .sbatch escriben en logs/bench/ (ruta relativa)."""
    (ROOT / "logs" / "bench").mkdir(parents=True, exist_ok=True)
    return ROOT

MODELS = ["llama2-7b", "qwen2.5-7b", "qwen3-8b",
          "mistral-7b", "gemma2-2b", "pythia-410m"]               # 2026-11-04: 5 familias (+ Mistral, Gemma, Pythia GELU)
RATIOS = [0.2, 0.3, 0.4, 0.5]
GQA = {"qwen2.5-7b", "qwen3-8b", "mistral-7b", "gemma2-2b"}
METHODS = ["magnitude", "magnitude_ls", "random_ffn", "flap", "wanda_sp", "mag_sp", "llm_pruner", "osscar",
           "depgraph", "model_folding", "slicegpt", "wanda", "sparsegpt", "sleb", "shortened_llm", "blockpruner",
           "cfsp", "amp", "grasprune", "ppm", "svd_llm", "asvd", "bonsai", "nirvana", "prunenet", "mka",
           "putri", "functional_networks", "basis_sharing",
           # 2026-10-26: se amplía a los métodos de menos de 2 días por ejecución
           "dobi_svd", "loraprune", "llm_surgeon"]
# Fuera: minitron (apptainer roto en el clúster: libsubid.so.4), search_llm / probe_pruning (ver METHODS.md).
# Métodos que fallan de forma reproducible: no se reenvían (salvo --only explícito); el motivo queda en results.json
# (status "diverged") y en la sección de ejecuciones no válidas de report.py.
FAILED = {"loraprune"}
LONG = {"dobi_svd", "loraprune", "llm_surgeon", "functional_networks"}   # > 1 día: límite de Slurm ampliado (FN: eigh en CPU en Qwen2.5)
BIG_MEM = {"functional_networks": "500G", "llm_surgeon": "400G"}
GPUS = {"llm_surgeon": 2}                                          # KFAC no cabe en 1 H200 (el original usa 4 GPU)
NESTED = {"sleb", "blockpruner"}
NATIVE_MHA_ONLY = {"flap", "wanda_sp", "mag_sp", "osscar", "amp"}     # su modo nativo poda q/k/v con la misma máscara
SBATCH = BENCH / "slurm" / "run_one.sbatch"
from c1bench.paths import RUNS


def info(m):
    try:
        return importlib.import_module(f"methods.{m}").INFO
    except ModuleNotFoundError:
        return None


def plan():
    runs = []
    for model in MODELS:
        runs.append(dict(model=model, method="dense", mode="native", ratio=0.0, env="c1", lora=False))
        for m in METHODS:
            inf = info(m)
            if inf is None:
                continue
            if inf.get("models") and model not in inf["models"]:
                continue
            if model in inf.get("skip_models", {}):             # no aplicable a esa arquitectura (motivo en INFO)
                continue
            for mode in inf.get("modes", ()):
                if mode == "native" and m in NATIVE_MHA_ONLY and model in GQA:
                    continue
                for r in RATIOS:
                    runs.append(dict(model=model, method=m, mode=mode, ratio=r, env=inf.get("env", "c1"),
                                     lora=bool(inf.get("rec")) and mode == "native"))
    return runs


def out_dir(r):
    return f"{RUNS}/{r['model']}/{r['mode']}/{r['method']}/r{r['ratio']:.2f}_s0"


def done(r):
    """Ya correcta en runs_backup (/home; /scratch es local a cada nodo y no se ve desde el nodo de envío)."""
    f = BENCH / "runs_backup" / r["model"] / r["mode"] / r["method"] / f"r{r['ratio']:.2f}_s0" / "results.json"
    try:
        x = json.loads(f.read_text())
    except Exception:
        return False
    return x.get("status") == "ok" and (not r["lora"] or "lora" in x)


def submit(runs, dry=False, only=None, force=False):
    """2026-11-09: salta las ejecuciones ya correctas (antes no lo hacía: se reenviaron 20 repetidas el 2026-11-03)."""
    if not force:
        skipped = [r for r in runs if done(r)]
        runs = [r for r in runs if not done(r)]
        print(f"{len(skipped)} ya correctas en runs_backup: no se reenvían (usar --force)")
    dense_jobs, nested_first = {}, {}
    order = sorted(runs, key=lambda r: (r["method"] != "dense", r["method"] in NESTED and r["ratio"] != 0.5, r["ratio"]))
    for r in order:
        if only and r["method"] not in only and r["method"] != "dense":
            continue
        if r["method"] in FAILED and not (only and r["method"] in only):
            continue
        deps = []
        if r["method"] != "dense" and r["model"] in dense_jobs:
            deps.append(dense_jobs[r["model"]])
        key = (r["model"], r["method"], r["mode"])
        if r["method"] in NESTED and r["ratio"] != 0.5 and key in nested_first:
            deps.append(nested_first[key])
        name = f"{r['model']}|{r['method']}|{r['mode']}|{r['ratio']}"
        cmd = ["sbatch", "--parsable", "-J", name]
        if deps:
            cmd.append("--dependency=afterany:" + ":".join(deps))
        if r["method"] in BIG_MEM:
            cmd.append(f"--mem={BIG_MEM[r['method']]}")
        if r["method"] in GPUS:
            cmd += [f"--gres=gpu:h200:{GPUS[r['method']]}", f"--cpus-per-task={10 * GPUS[r['method']]}"]
        if r["method"] in LONG:
            cmd.append("--time=2-12:00:00")
        cmd += [str(SBATCH), "--env", r["env"], "--model", r["model"], "--method", r["method"], "--mode", r["mode"],
                "--ratio", str(r["ratio"]), "--out", out_dir(r)]
        if r["lora"]:
            cmd.append("--lora")
        if dry:
            print(" ".join(cmd))
            jid = f"DRY{len(dense_jobs) + len(nested_first)}"
        else:
            jid = subprocess.check_output(cmd, text=True, cwd=sbatch_cwd()).strip()
        if r["method"] == "dense":
            dense_jobs[r["model"]] = jid
        if r["method"] in NESTED and r["ratio"] == 0.5:
            nested_first[key] = jid


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "submit", "dry"])
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    runs = plan()
    if a.cmd == "plan":
        from collections import Counter
        c = Counter((r["mode"], r["model"]) for r in runs)
        print(f"{len(runs)} ejecuciones ({sum(r['lora'] for r in runs)} con LoRA)")
        for k, v in sorted(c.items()):
            print(f"  {k[0]:7s} {k[1]:12s} {v}")
        per = Counter(r["method"] for r in runs)
        print("  por método:", dict(per))
    else:
        submit(runs, dry=(a.cmd == "dry"), only=a.only, force=a.force)
