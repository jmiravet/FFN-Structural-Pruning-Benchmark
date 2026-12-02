"""Compatibilidad del código original (escrito para transformers 4.28-4.46) con transformers 4.51.

Shim de RoPE: muchos repos (SparseGPT, Wanda, FLAP, OSSCAR, SliceGPT, LLM-Pruner...) recorren el modelo
capa a capa llamando `layer(x, attention_mask=..., position_ids=...)`. Desde transformers 4.48 el bloque
exige `position_embeddings=(cos, sin)`, que antes calculaba la propia atención. El shim los calcula con el
rotary_emb del modelo cuando faltan; no cambia ningún cálculo del método. En Gemma-2 también añade
`cache_position` (posiciones 0..L-1), que sus capas de ventana deslizante necesitan.
"""
import importlib
import shutil
import subprocess
import sys
from pathlib import Path

import torch

from .paths import BENCH, METODOS, BIBLIOTECAS

VENDOR = BENCH / "vendor"
PATCHES = BENCH / "patches"
# Directorios pesados que ningún adaptador necesita (copias de lm-eval, figuras, notebooks, git)
VENDOR_IGNORE = (".git", "*.pdf", "*.png", "*.jpg", "*.gif", "figures", "lm-evaluation-harness", "lm_harness",
                 "*.ipynb", "notebooks", "__pycache__")


def install_rope_shim(model):
    from .model import layers
    base = model.model if hasattr(model, "model") else None
    rotary = getattr(base, "rotary_emb", None)
    if rotary is None:
        return
    for layer in layers(model):
        object.__setattr__(layer, "_c1_rotary", rotary)      # atributo plano, no submódulo
        cls = type(layer)
        if getattr(cls, "_c1_shim", False):
            continue
        orig = cls.forward

        def fwd(self, hidden_states, *args, position_embeddings=None, **kw):
            if position_embeddings is None and hasattr(self, "_c1_rotary"):
                pos = kw.get("position_ids")
                if pos is None:
                    pos = torch.arange(hidden_states.shape[1], device=hidden_states.device).unsqueeze(0)
                    kw["position_ids"] = pos
                position_embeddings = self._c1_rotary(hidden_states, pos.to(hidden_states.device))
            if getattr(self, "is_sliding", None) is not None and kw.get("cache_position") is None:
                # Gemma-2: las capas de ventana deslizante leen cache_position (que estos bucles no pasan)
                kw["cache_position"] = torch.arange(hidden_states.shape[1], device=hidden_states.device)
            return orig(self, hidden_states, *args, position_embeddings=position_embeddings, **kw)

        cls.forward = fwd
        cls._c1_shim = True


def vendor(repo: str, base=METODOS) -> Path:
    """Copia el repo a bench/vendor/<repo> y aplica bench/patches/<repo>.patch (si existe).
    Se rehace si el parche es más nuevo que la copia. Devuelve la ruta de la copia."""
    import fcntl
    import os
    import tempfile

    src = Path(base) / repo
    dst = VENDOR / repo
    patch = PATCHES / f"{repo}.patch"
    stamp = dst / ".c1_patched"

    def fresh():
        return dst.exists() and stamp.exists() and (not patch.exists() or stamp.stat().st_mtime >= patch.stat().st_mtime)

    if fresh():
        return dst
    VENDOR.mkdir(exist_ok=True)
    with open(VENDOR / f".{repo}.lock", "w") as lk:            # varios jobs a la vez: uno construye, el resto espera
        fcntl.flock(lk, fcntl.LOCK_EX)
        if fresh():
            return dst
        tmp = Path(tempfile.mkdtemp(prefix=f".{repo}.", dir=VENDOR))
        shutil.copytree(src, tmp / "x", ignore=shutil.ignore_patterns(*VENDOR_IGNORE))
        if patch.exists():
            subprocess.run(["patch", "-p1", "-s", "-d", str(tmp / "x"), "-i", str(patch)], check=True)
        (tmp / "x" / ".c1_patched").touch()
        if dst.exists():
            old = Path(tempfile.mkdtemp(prefix=f".{repo}.old.", dir=VENDOR))
            os.rename(dst, old / "x")
            shutil.rmtree(old, ignore_errors=True)
        os.rename(tmp / "x", dst)
        shutil.rmtree(tmp, ignore_errors=True)
    return dst


def make_patch(repo: str, base=METODOS):
    """Regenera bench/patches/<repo>.patch a partir de las diferencias entre el repo y su copia vendor."""
    src, dst = Path(base) / repo, VENDOR / repo
    excl = []
    for pat in VENDOR_IGNORE + (".c1_patched", "*.pyc"):
        excl += ["-x", pat]
    r = subprocess.run(["diff", "-ruN", *excl, str(src), str(dst)], capture_output=True, text=True)
    out = r.stdout.replace(str(src) + "/", "a/").replace(str(dst) + "/", "b/")
    PATCHES.mkdir(exist_ok=True)
    (PATCHES / f"{repo}.patch").write_text(out)
    (dst / ".c1_patched").touch()
    return PATCHES / f"{repo}.patch"


def import_from(path: Path, module: str):
    """Importa `module` desde `path` aislando nombres genéricos (lib, utils, models...) entre repos."""
    path = str(path)
    top = module.split(".")[0]
    for k in list(sys.modules):
        if k == top or k.startswith(top + "."):
            del sys.modules[k]
    sys.path.insert(0, path)
    try:
        return importlib.import_module(module)
    finally:
        sys.path.remove(path)
