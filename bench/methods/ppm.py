"""Width Pruning Dichotomy / PPM (preprint 2025) — implementación del autor en la biblioteca
peremartra/optipfair (optipfair.pruning.mlp_glu.prune_model_mlp_glu, método "MAW" = PPM, el seleccionado en el
paper; el repo peremartra/llama-glu-expansion-pruning contiene los notebooks que la llaman).

Sin cambios: importancia = (max + |min|) de las filas de gate_proj y up_proj, mismo porcentaje en todas las capas,
sin datos (variante estática del paper). expansion_divisor=128 redondea el ancho como el resto del benchmark.
Pythia (FFN GELU, sin gate; adaptación, la biblioteca solo acepta GLU): misma puntuación (max + |min|) sobre las
filas de up_proj, el mismo cálculo de k (int + redondeo a 128 de la biblioteca) y eliminación con M.prune_ffn.
Nativo: solo poda el FFN; la fracción se elige para quitar `ratio` de los parámetros totales.
"""
import importlib
import sys

from c1bench import model as M
from c1bench.paths import BIBLIOTECAS

INFO = {"family": "eliminación", "modes": ("native", "ffn"), "calib": False, "code": "oficial (biblioteca del autor)",
        "repo": "bibliotecas/peremartra_optipfair", "rec": False,
        "note": "Peak-to-Peak Magnitude de gate/up (MAW), sin datos"}


def prune(model, tok, splits, ratio, mode, log=print, **kw):
    p = str(BIBLIOTECAS / "peremartra_optipfair")
    if p not in sys.path:
        sys.path.insert(0, p)
    glu = importlib.import_module("optipfair.pruning.mlp_glu")
    if mode == "ffn":
        w = M.ffn_width(M.layers(model)[0].mlp)
        frac = 1 - M.uniform_keep_width(w, ratio) / w
    else:
        frac = M.ffn_frac_for_total(model, ratio)
    if M.is_glu(model):
        glu.prune_model_mlp_glu(model, neuron_selection_method="MAW", pruning_percentage=100 * frac,
                                expansion_divisor=128, show_progress=False)
    else:
        import torch
        for l in M.layers(model):
            w = l.mlp.up_proj.weight.data.float()
            score = w.max(1).values + w.min(1).values.abs()        # = compute_neuron_pair_importance_maw sin gate
            n = w.shape[0]
            k = max(1, glu.round_to_divisor(n - min(int(frac * n), n - 1), 128))
            M.prune_ffn(l.mlp, torch.topk(score, k).indices)
    return {"ffn_pruning_frac": frac, "widths": [M.ffn_width(l.mlp) for l in M.layers(model)]}
