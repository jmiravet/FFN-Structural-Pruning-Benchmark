"""Putri (preprint 2026) — repo oficial Coello-dev/Putri (src/widthmerge_aux.widthmerge_aux = rama "putri" de main.py).

Se llama a widthmerge_aux con los valores por defecto de main.py: score_method=sparsegpt_norm,
merge_method=min_mse, attn_prune_method=ppl_head, alpha=1.5, num_calibration_second_stage=1, 256 secuencias de
calibración de 2048 tokens. Primera etapa: poda las neuronas FFN con el mismo ancho en todos los bloques y
actualiza los pesos que quedan; segunda etapa: elimina submódulos de atención completos (Ec. 5 del paper).
Cambios documentados:
- main.py importa src.widthmerge, que no existe en el repo publicado; la rama "putri" solo usa widthmerge_aux,
  que se llama directamente.
- Calibración: 256 secuencias de C4-train (las 128 comunes + 128 adicionales disjuntas; el original: 256 de C4).
- transformers 4.51 en lugar de 5.3 (el código usa model.model.rotary_emb, disponible desde 4.48).
- Nativo: pruning_rate (relativo a los parámetros de los bloques) se fija para quitar `ratio` del total.
- Atenciones a las que se quitan todas las cabezas -> módulo que devuelve 0 (en 4.51, 0 cabezas divide por
  cero en SDPA). El código solo soporta llama/opt/qwen3 (no qwen2): Qwen2.5 queda fuera.
- percdamp=0 del original -> 0.01 (valor de SparseGPT) solo en las capas en que Cholesky falla (Qwen3-8B).
- Solo-FFN: num_attn_submodules_to_prune=0 y pruning_rate tal que el ancho FFN sea el múltiplo de 128 del benchmark.
"""
import logging
import sys

import torch

from c1bench import data as D
from c1bench import model as M
from c1bench.paths import METODOS

INFO = {"family": "eliminación + actualización (FFN, submódulos de atención)", "modes": ("native", "ffn"),
        "models": ("llama2-7b", "qwen3-8b", "llama3.2-1b", "qwen3-0.6b"), "calib": True, "code": "oficial", "repo": "metodos/Coello-dev_Putri", "rec": False,
        "note": "poda secuencial de neuronas FFN con actualización de los pesos restantes + recorte de atención"}
REPO = "Coello-dev_Putri"


def prune(model, tok, splits, ratio, mode, log=print, seed=0, model_name="?", **kw):
    p = str(METODOS / REPO)
    for k in [k for k in sys.modules if k == "src" or k.startswith("src.")]:
        del sys.modules[k]
    sys.path.insert(0, p)
    try:
        from src.widthmerge_aux import widthmerge_aux
        import src.widthmerge_utils.sparsegpt as sg
    finally:
        sys.path.remove(p)
    _damp_on_failure(sg)
    logging.getLogger().setLevel(logging.INFO)
    calib = D.calibration(model_name, tok, 256, seed=seed)
    data = [calib[i:i + 1] for i in range(calib.shape[0])]
    ls = M.layers(model)
    main = sum(p.numel() for p in ls.parameters())
    mlp1 = sum(p.numel() for p in ls[0].mlp.parameters())
    if mode == "ffn":
        n = M.ffn_width(ls[0].mlp)
        k = M.uniform_keep_width(n, ratio)
        rate = (1 - k / n) * mlp1 * len(ls) / main
        out = widthmerge_aux(model, data, rate, merge_method="min_mse", score_method="sparsegpt_norm",
                             attn_prune_method="ppl_head", num_attn_submodules_to_prune=0)
    else:
        total = sum(p.numel() for p in model.parameters())
        rate = ratio * total / main
        out = widthmerge_aux(model, data, rate, merge_method="min_mse", score_method="sparsegpt_norm",
                             attn_prune_method="ppl_head")
    if out is False:
        raise RuntimeError("Putri no puede alcanzar la sparsity pedida con su Ec. 5 (devuelve False)")
    model = out.to("cuda")
    _zero_empty_attention(model)
    for l in M.layers(model):
        if hasattr(l, "mlp") and l.mlp is not None:
            l.mlp.intermediate_size = M.ffn_width(l.mlp)
    return {"model": model, "pruning_rate_blocks": rate, "calib_samples": 256,
            "widths": [M.ffn_width(l.mlp) for l in M.layers(model)]}


def _damp_on_failure(sg):
    """El original usa percdamp=0: con neuronas FFN muertas (Qwen3-8B) H no es definida positiva y Cholesky falla.
    Solo en ese caso se repite con el amortiguamiento estándar de SparseGPT (1 % de la media de la diagonal)."""
    cls = sg.SparseGPTPruner
    if getattr(cls, "_c1_damp", False):
        return
    orig = cls.get_prune_mask

    def get_prune_mask(self, new_intermediate_size, percdamp=0.0, **kw):
        try:
            return orig(self, new_intermediate_size, percdamp=percdamp, **kw)
        except torch.linalg.LinAlgError:
            logging.info("  Putri: H no definida positiva -> percdamp=0.01")
            return orig(self, new_intermediate_size, percdamp=0.01, **kw)
    cls.get_prune_mask, cls._c1_damp = get_prune_mask, True


class _ZeroAttention(torch.nn.Module):
    """Atención a la que Putri ha quitado todas las cabezas: su salida es exactamente 0 (o_proj de una entrada
    vacía). En transformers 4.51 una atención con 0 cabezas provoca una división por cero en SDPA."""

    def forward(self, hidden_states, *a, **k):
        return torch.zeros_like(hidden_states), None


def _zero_empty_attention(model):
    j = 0
    for l in M.layers(model):
        if l.self_attn.q_proj.weight.shape[0] == 0:          # Putri asigna .weight.data sin tocar out_features
            l.self_attn = _ZeroAttention()
        else:
            l.self_attn.layer_idx = j                      # índices de KV-cache consecutivos
            j += 1
