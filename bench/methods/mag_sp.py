"""mag_sp — repo oficial CASIA-IVA-Lab/FLAP. Ver methods/_flap_repo.py para los cambios documentados."""
from methods import _flap_repo

INFO = {"family": "eliminación", "modes": ("native", "ffn"), "calib": False, "code": "oficial",
        "repo": "metodos/CASIA-IVA-Lab_FLAP", "rec": False, "note": "norma de columna de down_proj/o_proj (implementación de los autores de FLAP)"}


def prune(model, tok, splits, ratio, mode, log=print, **kw):
    return _flap_repo.run("mag_sp", model, tok, splits, ratio, mode, log=log, **kw)
