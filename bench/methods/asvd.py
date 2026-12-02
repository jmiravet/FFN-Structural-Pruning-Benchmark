"""ASVD (preprint 2023) — repo oficial hahnyuan/ASVD4LLM (asvd.py: calib_input_distribution ->
calib_sensitivity_ppl -> binary_search_truncation_rank, con SVDLinear).

Se llaman sin cambios esas funciones con los valores por defecto de asvd.py (act_aware, alpha=0.5, abs_mean,
sigma_fuse=UV, rank_align=1, sensibilidad por PPL con candidatos 0.4-0.9, 32 muestras de calibración).
Como en el original, se comprimen todas las nn.Linear (incluida lm_head) y la sensibilidad se guarda en caché
(no depende del ratio objetivo) en RUNS/<modelo>/_cache/asvd/.
Cambios documentados:
- evaluate_utils importa lm_eval.base (lm-eval 0.3); solo se usa evaluate_perplexity, así que ese import se
  sustituye por un stub.
- Calibración: las 32 primeras secuencias (x 2048) de la calibración común de C4 (original: wikitext2).
- Gemma-2 (pesos de lm_head atados a los embeddings): tras la compresión el modelo se vuelve a llevar a la GPU,
  porque el original manda a la CPU la lm_head sustituida y con ella los embeddings.
- param_ratio_target (fracción de parámetros conservada en las capas lineales) se fija para quitar `ratio` del total.
Familia: bajo rango -> solo tabla nativa.
"""
import os
import sys
import types
from types import SimpleNamespace

import torch

from c1bench import model as M
from c1bench.paths import METODOS, RUNS

INFO = {"family": "bajo rango", "modes": ("native",), "calib": True, "code": "oficial",
        "repo": "metodos/hahnyuan_ASVD4LLM", "rec": False,
        "note": "SVD escalada por activaciones + rango por capa con sensibilidad y búsqueda binaria"}
REPO = "hahnyuan_ASVD4LLM"


def prune(model, tok, splits, ratio, mode, log=print, model_name="?", n_calib_samples=32, **kw):
    base = r = str(METODOS / REPO)
    if "lm_eval.base" not in sys.modules:
        stub = types.ModuleType("lm_eval.base")
        stub.BaseLM = object
        sys.modules["lm_eval.base"] = stub
    for k in [k for k in sys.modules if k in ("modules", "datautils", "evaluate_utils", "sensitivity",
                                                "binary_search", "act_aware_utils") or k.startswith("modules.")]:
        del sys.modules[k]
    sys.path.insert(0, base)
    try:
        from act_aware_utils import calib_input_distribution
        from binary_search import binary_search_truncation_rank
        from sensitivity import calib_sensitivity_ppl
    finally:
        sys.path.remove(base)
    lin = sum(m.weight.numel() for m in model.modules() if isinstance(m, torch.nn.Linear))
    total = sum(p.numel() for p in model.parameters())
    target = max(0.05, 1 - ratio * total / lin)
    args = SimpleNamespace(alpha=0.5, act_aware=True, sigma_fuse="UV", rank_align=1, compress_kv_cache=False,
                           kv_cache_ratio_target=-1, n_calib_samples=n_calib_samples, scaling_method="abs_mean",
                           calib_dataset="c4common", param_ratio_target=target, ppl_target=-1, use_cache=True)
    calib = [{"input_ids": splits["calib"][i:i + 1].cuda(), "attention_mask": torch.ones_like(splits["calib"][i:i + 1]).cuda()}
             for i in range(n_calib_samples)]
    cache = RUNS / model_name / "_cache" / "asvd"
    (cache / "cache").mkdir(parents=True, exist_ok=True)
    cwd = os.getcwd()
    os.chdir(cache)                                   # el original escribe en ./cache/
    try:
        model.config.use_cache = False
        calib_input_distribution(model, calib, args.scaling_method, args.use_cache)
        sens = calib_sensitivity_ppl(model, calib, args, args.use_cache)
        binary_search_truncation_rank(model, sens, calib, args)
    finally:
        os.chdir(cwd)
    # binary_search manda a la CPU cada nn.Linear sustituida; en Gemma-2 lm_head comparte el peso con embed_tokens
    # (tie_word_embeddings), que se iba con ella. El resto ya está en la GPU.
    model.to("cuda")
    return {"param_ratio_target": target, "alpha": 0.5, "n_calib_samples": n_calib_samples}
