"""CFSP (COLING 2025) — repo oficial wyxscir/CFSP (prune_cfsp, start.sh: global angular, local three_w_one_wa,
a=b=c=1, 128 muestras, cuda_friendly).

Cambios documentados (bench/patches/wyxscir_CFSP.patch): buffer de entradas del tamaño real (el original 2048);
opción `uniform` para la tabla solo-FFN (todas las capas con el mismo ancho, múltiplo de 128); en la métrica
angular el coseno se acota a [-1, 1] antes de arccos (el original da NaN cuando el redondeo lo deja en 1+eps,
lo que ocurre en Qwen3-8B y anula todo el reparto). Calibración:
128 x 2048 de C4 común (original: wikitext2). transformers 4.51 vía shim de RoPE. BF16.
Nativo = reparto adaptativo por capas del propio método; como CFSP solo poda el FFN, la fracción de FFN se
elige para quitar el porcentaje pedido de parámetros totales. Recuperación nativa: LoRA (tabla LoRA).
todo.md §4 (modo ffn_alloc): el reparto por capa nativo (importancia angular de bloque) con la fracción de FFN de
la versión uniforme; los anchos se ajustan a múltiplos de 128 con suma exacta (M.alloc_widths) y dentro de cada capa
se conservan las neuronas de mayor métrica local.
"""
from types import SimpleNamespace

import torch

from c1bench import compat
from c1bench import data as D
from c1bench import model as M

INFO = {"family": "eliminación", "modes": ("native", "ffn", "ffn_alloc"), "calib": True, "code": "oficial",
        "repo": "metodos/wyxscir_CFSP", "rec": True,
        "note": "importancia de bloque (angular) para el reparto + métrica local pesos/activaciones (coarse-to-fine)"}
REPO = "wyxscir_CFSP"


def prune(model, tok, splits, ratio, mode, log=print, seed=0, **kw):
    path = compat.vendor(REPO)
    prune_mod = compat.import_from(path, "lib.prune")
    loader = D.sparsegpt_loader(splits["calib"])
    prune_mod.get_loaders = lambda *a, **k: (loader, None)
    compat.install_rope_shim(model)
    model.seqlen = splits["calib"].shape[1]
    w = M.ffn_width(M.layers(model)[0].mlp)
    total = M.uniform_keep_width(w, ratio) * len(M.layers(model))
    if mode in ("ffn", "ffn_alloc"):
        r = 1 - M.uniform_keep_width(w, ratio) / w
    else:
        r = M.ffn_frac_for_total(model, ratio)
    args = SimpleNamespace(nsamples=len(loader), seed=seed, a=1.0, b=1.0, c=1.0, global_metrics="angular",
                           local_metrics="three_w_one_wa", cuda_friendly=True, pruning_ratio=r,
                           uniform=(mode == "ffn"),
                           ffn_alloc=(lambda t: M.alloc_widths(t, [w] * len(t), total)) if mode == "ffn_alloc" else None)
    prune_mod.prune_cfsp(args, model, tok, torch.device("cuda"))
    for l in M.layers(model):                            # compress() no actualiza down_proj.in_features
        l.mlp.down_proj.in_features = l.mlp.down_proj.weight.shape[1]
    return {"ffn_pruning_ratio": r, "widths": [M.ffn_width(l.mlp) for l in M.layers(model)],
            "global_metrics": "angular", "local_metrics": "three_w_one_wa"}
