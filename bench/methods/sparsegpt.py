"""sparsegpt (no estructurado) — repo oficial locuslab/wanda (incluye SparseGPT). Ver methods/_wanda_repo.py."""
from methods import _wanda_repo

INFO = {"family": "no estructurada (máscara)", "modes": ("native",), "calib": True, "code": "oficial",
        "repo": "metodos/locuslab_wanda", "rec": False,
        "note": "OBS por capas con reconstrucción (blocksize 128, percdamp 0.01)"}


def prune(model, tok, splits, ratio, mode, log=print, **kw):
    return _wanda_repo.run("sparsegpt", model, tok, splits, ratio, mode, log=log, **kw)
