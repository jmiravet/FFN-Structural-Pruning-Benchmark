"""Referencia: modelo original sin podar (fija la NLL de referencia para ΔNLL)."""
INFO = {"family": "referencia", "modes": ("native", "ffn"), "calib": False, "code": "—", "rec": False}


def prune(model, tok, splits, ratio, mode, log=print, **kw):
    assert ratio == 0, "dense solo tiene sentido con ratio 0"
    return {}
