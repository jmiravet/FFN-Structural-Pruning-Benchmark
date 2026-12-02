"""Dobi-SVD (ICLR 2025) — repo oficial wangqinsi1/Dobi-SVD (svd_trainer.py + weight_updater.py, sin remapping).

Se ejecutan los dos scripts del repo tal cual (runpy, como `python svd_trainer.py ...`) con sus valores por
defecto: 20 épocas, 256 secuencias de 2048, lambda_reg=200, BETA=10, seed 0; después weight_updater (IPCA).
Entorno: c1_legacy (transformers 4.37.2, la versión del repo); solo Llama (el código distingue llama/opt).
Cambios documentados:
- prepare_train_loaders se sustituye por los datos del benchmark: entrenamiento = 256 secuencias de C4-train
  (las 128 comunes + 128 adicionales disjuntas; el original admite 'c4' con este mismo shard), validación =
  los 128 documentos de validación C4 (el original con wikitext2 valida sobre wikitext2-test).
- svd_trainer/weight_updater usan model.module (DataParallel multi-GPU); con 1 GPU se usa el modelo directo
  (bench/patches/wangqinsi1_Dobi-SVD.patch).
- Sin remapping: el remapping cuantiza U/V (familia cuantización, fuera de la comparación).
- target_ratio (fracción de parámetros conservada en las lineales, sin lm_head) se fija para quitar `ratio`
  de los parámetros totales.
Familia: bajo rango -> solo tabla nativa.
"""
import os
import runpy
import sys

import torch

from c1bench import data as D
from c1bench import model as M
from c1bench.paths import METODOS, RUNS, model_path

INFO = {"family": "bajo rango", "modes": ("native",), "calib": True, "code": "oficial", "env": "c1_legacy",
        "models": ("llama2-7b", "llama3.2-1b"), "repo": "metodos/wangqinsi1_Dobi-SVD", "rec": False,
        "note": "truncamiento diferenciable de activaciones + actualización de pesos por IPCA"}
REPO = "wangqinsi1_Dobi-SVD"


def prune(model, tok, splits, ratio, mode, log=print, model_name="?", seed=0, n_train=256, epochs=20, **kw):
    lin = sum(m.weight.numel() for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and "lm_head" not in n)
    total = sum(p.numel() for p in model.parameters())
    keep = round(max(0.05, 1 - ratio * total / lin), 4)
    train = D.calibration(model_name, tok, n_train, seed=seed)
    valid = splits["valid"]
    to_items = lambda t: [{"input_ids": r, "attention_mask": torch.ones_like(r)} for r in t]
    from c1bench import compat
    repo = str(compat.vendor(REPO))                       # copia con parche (1 GPU sin DataParallel)
    work = RUNS / model_name / "_cache" / f"dobi_svd_r{ratio:.2f}_s{seed}"
    work.mkdir(parents=True, exist_ok=True)
    model.to("cpu")                                       # el script carga su propia copia del modelo
    torch.cuda.empty_cache()
    sys.path.insert(0, repo)
    cwd = os.getcwd()
    os.chdir(work)
    try:
        import utils.datautils as du
        du.prepare_train_loaders = lambda *a, **k: (to_items(train), to_items(valid))
        mp = str(model_path(model_name))
        common = ["--model_id", mp, "--seed", str(seed), "--n_train_samples", str(n_train),
                  "--training_dataset", "c4"]
        # svd_trainer guarda en Diff-Noremapping-<keep>_c4_2048_<fecha>; final_gamma.json = entrenamiento terminado
        done = lambda: sorted(work.glob(f"results/training_output/*/Diff-Noremapping-{keep}_c4_2048_*/final_gamma.json"),
                              key=lambda p: p.stat().st_mtime)
        if not done():
            sys.argv = ["svd_trainer.py", *common, "--target_ratio", str(keep), "--seq_len", "2048",
                        "--n_eval_samples", str(valid.shape[0]), "--n_train_epochs", str(epochs)]
            runpy.run_path(os.path.join(repo, "svd_trainer.py"), run_name="__main__")
        res = done()[-1].parent.name
        log(f"  resultado del entrenamiento: {res}")
        sys.argv = ["weight_updater.py", *common, "--training_result_path", res]
        runpy.run_path(os.path.join(repo, "weight_updater.py"), run_name="__main__")
        outs = sorted(work.rglob("*.pt"), key=lambda p: p.stat().st_mtime)
        ckpt = [p for p in outs if "compressed_model" in str(p)][-1]
        new = torch.load(ckpt, map_location="cuda", weights_only=False)["model"]
    finally:
        os.chdir(cwd)
        sys.path.remove(repo)
    new.eval()
    new.config.use_cache = True
    return {"model": new.to(torch.bfloat16), "target_ratio_keep": keep, "n_train": n_train, "epochs": epochs,
            "checkpoint": str(ckpt)}
