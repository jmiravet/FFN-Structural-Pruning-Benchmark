"""PruneNet / YOPO (preprint 2025) — repo oficial LCS2-IIITD/PruneNet (prunenet/prunenet.py).

Se usan sin cambios _get_action_model, _training (20 episodios, lr 1e-3, recompensa = 1/KS entre espectros de
valores singulares de gate_proj, descuento 0.99) y _prune_model (muestreo multinomial de la política), seed 42.
Poda solo el FFN y con el mismo ancho int((1-c)·n) en todas las capas; no usa datos de calibración.
Cambios documentados:
- El código distingue arquitecturas por el nombre del checkpoint ("llama" en model_name); a Qwen2/Qwen3
  (mismo MLP gate/up/down) se les pasa un nombre con "llama" para seleccionar esa rama.
- Pythia (GELU): se usa la rama "phi" del propio repo (fc1/fc2 con sesgo), la que el código tiene para MLP no GLU.
- compression_ratio: en solo-FFN se fija para que el ancho sea el múltiplo de 128 del benchmark; en nativo, para
  quitar `ratio` de los parámetros totales.
- Modelo de acción en FP32 en lugar de autocast FP16 (proj_ es I x I: en FP16 desborda o satura con los anchos de Qwen,
  probabilidades NaN o nulas -> fallo de multinomial/SVD). SVD en GPU con el backend MAGMA.
- SparsityPredictor: log(alpha) - log(1 - alpha) da NaN (inf - inf) cuando alpha satura a 1 y eps = 0 (Qwen3-8B,
  episodio 12; era la causa real del assert). Solo en esos elementos se usa el logit z (igual matemáticamente);
  el resto, bit a bit como el original, así que Llama-2 y Qwen2.5 no cambian.
- CUDA_LAUNCH_BLOCKING=1 (slurm/run_one.sbatch): en Qwen3-8B hay un device-side assert reproducible en modo
  asíncrono que no aparece con lanzamientos síncronos (tests/diag_prunenet.py). No cambia el cálculo.
"""
import sys
from types import SimpleNamespace

import torch

from c1bench import compat
from c1bench import model as M
from c1bench.paths import METODOS

INFO = {"family": "eliminación", "modes": ("native", "ffn"), "calib": False, "code": "oficial",
        "repo": "metodos/LCS2-IIITD_PruneNet", "rec": False,
        "note": "política aprendida (RL) sobre las filas de gate_proj, recompensa espectral, sin datos"}
REPO = "LCS2-IIITD_PruneNet"


def _prune(model, tok, splits, ratio, mode, log=print, seed=42, **kw):
    sg = compat.vendor("microsoft_TransformerCompression") / "src"
    for p in (str(sg), str(compat.vendor(REPO) / "prunenet")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import prunenet as pn
    import prunenet_utils as pu
    from slicegpt.config import config as sg_config
    sg_config.device = torch.device("cuda")
    n = M.ffn_width(M.layers(model)[0].mlp)
    if mode == "ffn":
        c = 1 - (M.uniform_keep_width(n, ratio) + 0.5) / n
    else:
        c = M.ffn_frac_for_total(model, ratio)
    # rama del repo: "llama" (MLP GLU, filas de gate_proj) o, para Pythia (GELU con sesgo), "phi" (fc1/fc2 con sesgo;
    # la vista c1bench/neox.py expone fc1/fc2 como alias de up_proj/down_proj)
    name = ("llama-compatible/" if M.is_glu(model) else "phi-compatible/") + model.config.model_type
    args = SimpleNamespace(model_name=name, seed=seed, compression_ratio=c, num_episodes=20,
                           learning_rate_action=0.001, use_kld=False)
    pu._set_seed(seed)
    base = model.model
    action = pu._get_action_model(name, model.config).to("cuda")
    svds = {}
    for i, layer in enumerate(pu._get_all_layers(name, base)):
        w = pu._get_layer_weight(name, layer).float()
        svds[i] = torch.svd(w)[1]
    ckpt = f"/tmp/prunenet_action_{model.config.model_type}_{c:.4f}_{seed}.ckpt"
    base_cpu = base.to("cpu")                               # _training hace deepcopy del modelo en cada episodio
    pn._training(args, base_cpu, action, svds, ckpt)
    base.to("cuda")
    action.load_state_dict(torch.load(ckpt, weights_only=True))
    pn._prune_model(args, base, action)
    for l in M.layers(model):
        l.mlp.intermediate_size = M.ffn_width(l.mlp)
    return {"compression_ratio_ffn": c, "widths": [M.ffn_width(l.mlp) for l in M.layers(model)], "episodes": 20}


def _multinomial_sort(p, n, replacement=False, *, generator=None):
    """torch.multinomial sin reemplazo con el mismo algoritmo que ATen (argmax de p / q, q ~ Exp(1), mismo consumo
    del generador) pero ordenando en lugar de topk: el topk de CUDA lanza un device-side assert en Qwen3-8B
    (episodio 12, I = 12 288). Mismos índices que torch.multinomial (tests/test_prunenet_multinomial.py)."""
    assert not replacement and p.dim() == 1
    if not ((p.max() < float("inf")) & (p.min() >= 0)).item():
        raise RuntimeError("probability tensor contains either `inf`, `nan` or element < 0")
    if (p.sum() == 0).item():
        raise RuntimeError("invalid multinomial distribution (sum of probabilities <= 0)")
    q = torch.empty_like(p).exponential_(1, generator=generator)
    return (p / q).argsort(descending=True)[:n]


def prune(*a, **kw):
    """SVD de CUDA con MAGMA en lugar de cuSOLVER gesvdj: gesvdj falla (CUSOLVER_STATUS_*) con las matrices FFN de Qwen2.5/Qwen3; MAGMA calcula
    la misma descomposición exacta. torch.multinomial -> _multinomial_sort (mismo muestreo)."""
    prev = torch.backends.cuda.preferred_linalg_library()
    torch.backends.cuda.preferred_linalg_library("magma")
    mult = torch.multinomial
    torch.multinomial = _multinomial_sort
    try:
        return _prune(*a, **kw)
    finally:
        torch.multinomial = mult
        torch.backends.cuda.preferred_linalg_library(prev)
