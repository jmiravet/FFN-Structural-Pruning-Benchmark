"""Adaptador del repo oficial de Wanda (locuslab/wanda): wanda y sparsegpt NO estructurados (survey.md §1.2, *).

Se llaman sin cambios prune_wanda / prune_sparsegpt de lib/prune.py. Cambios documentados:
- Datos: los 128 x 2048 de C4 comunes (el original: 128 de C4 con seqlen = contexto del modelo).
- transformers 4.51: shim de RoPE (bench/c1bench/compat.py); BF16 en lugar de FP16.
- `ratio` = fracción de pesos puestos a cero en las capas lineales de los bloques (definición del paper).
Son máscaras: el modelo no se encoge (parámetros almacenados y latencia = densos); se informa la sparsity real.
"""
from types import SimpleNamespace

import torch

from c1bench import compat
from c1bench import data as D
from c1bench import model as M
from c1bench.paths import METODOS

REPO = "locuslab_wanda"


def run(variant, model, tok, splits, ratio, mode, log=print, seed=0, **kw):
    prune = compat.import_from(METODOS / REPO, "lib.prune")
    loader = D.sparsegpt_loader(splits["calib"])
    prune.get_loaders = lambda *a, **k: (loader, None)
    compat.install_rope_shim(model)
    model.seqlen = splits["calib"].shape[1]
    args = SimpleNamespace(nsamples=len(loader), seed=seed, sparsity_ratio=ratio, sparsity_type="unstructured",
                           use_variant=False)
    dev = torch.device("cuda")
    if variant == "wanda":
        prune.prune_wanda(args, model, tok, dev, prune_n=0, prune_m=0)
    else:
        prune.prune_sparsegpt(args, model, tok, dev, prune_n=0, prune_m=0)
    z = n = 0
    for l in M.layers(model):
        for m in l.modules():
            if isinstance(m, torch.nn.Linear):
                z += (m.weight == 0).sum().item()
                n += m.weight.numel()
    return {"unstructured": True, "linear_sparsity": z / n, "nonzero_params": sum(p.count_nonzero().item() for p in model.parameters())}
