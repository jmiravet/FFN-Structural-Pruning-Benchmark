"""flap — repo oficial CASIA-IVA-Lab/FLAP. Ver methods/_flap_repo.py para los cambios documentados."""
from methods import _flap_repo

INFO = {"family": "eliminación + compensación (bias)", "modes": ("native", "ffn", "ffn_alloc"), "calib": True, "code": "oficial",
        "repo": "metodos/CASIA-IVA-Lab_FLAP", "rec": False, "note": "fluctuación de activaciones (WIFV) + compensación con bias; nativo AL-AM"}


def prune(model, tok, splits, ratio, mode, log=print, **kw):
    return _flap_repo.run("flap", model, tok, splits, ratio, mode, log=log, **kw)
