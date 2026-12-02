"""Control de cordura: neuronas FFN elegidas al azar (cualquier método debería superarlo)."""
import torch

from c1bench import model as M

INFO = {"family": "control", "modes": ("ffn",), "calib": False, "code": "propio", "rec": False}


def prune(model, tok, splits, ratio, mode, seed=0, log=print, **kw):
    g = torch.Generator().manual_seed(seed)
    for layer in M.layers(model):
        w = M.ffn_width(layer.mlp)
        k = M.uniform_keep_width(w, ratio)
        M.prune_ffn(layer.mlp, torch.randperm(w, generator=g)[:k])
    return {}
