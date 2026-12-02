"""Control propio 1: selección por magnitud, sin reajuste (survey.md §7)."""
from c1bench import model as M
from methods._ffn_common import keep_topk, magnitude_scores

INFO = {"family": "eliminación", "modes": ("ffn",), "calib": False, "code": "propio",
        "rec": False, "note": "norma L2 de gate/up (filas) + down (columna) de cada neurona"}


def prune(model, tok, splits, ratio, mode, log=print, **kw):
    widths = []
    for layer in M.layers(model):
        mlp = layer.mlp
        k = M.uniform_keep_width(M.ffn_width(mlp), ratio)
        M.prune_ffn(mlp, keep_topk(magnitude_scores(mlp), k))
        widths.append(k)
    return {"widths": widths}
