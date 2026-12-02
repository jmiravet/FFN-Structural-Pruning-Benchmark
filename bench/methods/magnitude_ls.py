"""Control propio 2: mismo subconjunto que `magnitude` + reajuste LS (ridge) de down_proj por bloque."""
import torch

from c1bench import data as D
from c1bench import model as M
from methods._ffn_common import keep_topk, magnitude_scores, sequential_ls

INFO = {"family": "eliminación + LS", "modes": ("ffn",), "calib": True, "code": "propio",
        "rec": False, "note": "selección idéntica a magnitude; ridge con λ por capa elegido en validación"}


def prune(model, tok, splits, ratio, mode, log=print, lam_mult=1.0, calib="c4", model_name=None, seed=0, **kw):
    """Opciones del diagnóstico de PTB (todo.md §2, --opt): lam_mult multiplica el λ elegido por capa;
    calib="c4+wiki" calibra el LS con 64 ventanas de C4 (las primeras de la calibración común) + 64 de
    WikiText-2-train. La validación de λ sigue siendo la de C4."""
    keeps = []
    for layer in M.layers(model):
        mlp = layer.mlp
        keeps.append(keep_topk(magnitude_scores(mlp), M.uniform_keep_width(M.ffn_width(mlp), ratio)))
    key = "calib"
    if calib == "c4+wiki":
        n = splits["calib"].shape[0] // 2
        splits = dict(splits, calib_mix=torch.cat([splits["calib"][:n],
                                                   D.wikitext_train_calib(model_name, tok, n, seed=seed)]))
        key = "calib_mix"
    else:
        assert calib == "c4", calib
    chosen = sequential_ls(model, splits, keeps, log=log, lam_mult=float(lam_mult), calib_key=key)
    return {"widths": [int(k.numel()) for k in keeps], "ls": chosen, "solver": "Cholesky float64 (ridge)",
            "lam_mult": float(lam_mult), "ls_calib": calib}
