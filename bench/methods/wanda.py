"""wanda (no estructurado) — repo oficial locuslab/wanda (incluye SparseGPT). Ver methods/_wanda_repo.py."""
from methods import _wanda_repo

INFO = {"family": "no estructurada (máscara)", "modes": ("native",), "calib": True, "code": "oficial",
        "repo": "metodos/locuslab_wanda", "rec": False,
        "note": "|W|·||X|| por fila de salida"}


def prune(model, tok, splits, ratio, mode, log=print, **kw):
    return _wanda_repo.run("wanda", model, tok, splits, ratio, mode, log=log, **kw)
