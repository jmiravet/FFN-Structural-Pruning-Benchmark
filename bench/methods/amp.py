"""AMP (IJCNN 2025) — repo oficial c2d-usp/Efficient-LLMs-with-AMP (prune_groups.prune_model, criterio "standard").

Se usan sin cambios los hooks de importancia (store_head_importance: L1 de la contribución de cada cabeza a
o_proj; store_amp_mlp_input_average: |activación| media de entrada a down_proj), select_indices,
prune_attention_heads / prune_mlp_units y la fórmula de reparto de prune_model.
Cambios documentados:
- El original recoge activaciones generando 1 token para 50 prompts de alpaca mediante un pipeline de HF; aquí
  se hace un forward sobre la calibración común (128 x 2048 de C4) con los mismos hooks.
- head_dim se toma del modelo (el original lo fija a 128) y se fija layer.self_attn.num_heads (transformers 4.51
  ya no lo expone).
- Nativo (prune_model): mismo ratio en cabezas y MLP, calculado para eliminar `ratio` de los parámetros totales.
  prune_attention_heads usa los mismos índices en q/k/v: solo MHA (Llama-2), no GQA.
- Solo-FFN: neuronas por |activación| media, ancho exacto (múltiplo de 128).
- Pythia (GELU con sesgos, vista c1bench/neox.py): mismos hooks y selección; la eliminación física usa
  M.prune_ffn / M.prune_heads, que recortan también los sesgos (las funciones del repo solo conocen Llama).
Recuperación nativa: LoRA (tabla LoRA).
"""
import numpy as np
import torch

from c1bench import compat
from c1bench import model as M
from c1bench.paths import METODOS

INFO = {"family": "eliminación", "modes": ("native", "ffn"), "calib": True, "code": "oficial",
        "repo": "metodos/c2d-usp_Efficient-LLMs-with-AMP", "rec": True,
        "note": "importancia por proyección de activaciones (cabezas: L1 de la salida por cabeza; neuronas: |act| media)"}
REPO = "c2d-usp_Efficient-LLMs-with-AMP"


def prune(model, tok, splits, ratio, mode, log=print, **kw):
    cfg = model.config
    gqa = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads) != cfg.num_attention_heads
    if mode == "native" and gqa:
        raise NotImplementedError("AMP nativo poda q/k/v con los mismos índices: no soporta GQA")
    crit = compat.import_from(METODOS / REPO, "amp_criterion")
    import sys
    sys.path.insert(0, str(METODOS / REPO))
    try:
        pg = __import__("prune_groups")
    finally:
        sys.path.remove(str(METODOS / REPO))
    ls = M.layers(model)
    hd = ls[0].self_attn.head_dim
    # Pythia (GELU, sesgos): mismas selecciones, pero la eliminación física con M.prune_ffn / M.prune_heads, que
    # también recortan los sesgos (prune_mlp_units/prune_attention_heads del repo solo conocen Llama sin sesgos).
    generic = not M.is_glu(model) or ls[0].self_attn.q_proj.bias is not None

    def prune_mlp(mlp, drop):
        if not generic:
            return pg.prune_mlp_units(mlp, drop, "llama")
        keep = sorted(set(range(M.ffn_width(mlp))) - set(int(i) for i in drop))
        M.prune_ffn(mlp, torch.tensor(keep))

    def prune_att(att, drop):
        if not generic:
            return pg.prune_attention_heads(att, drop, "llama")
        M.prune_heads(att, sorted(set(range(att.num_heads)) - set(int(h) for h in drop)))
    crit.ARCHITECTURE_SETTINGS["llama"]["head_dim"] = hd
    for l in ls:
        l.self_attn.num_heads = l.self_attn.q_proj.out_features // hd
    crit.layer_activations.clear()
    crit.head_importance.clear()
    if mode == "native":
        crit.register_attention_hooks(model, cfg.num_attention_heads, "llama")
    crit.register_mlp_hooks(model, "llama")
    with torch.no_grad():
        for i in range(splits["calib"].shape[0]):
            model(splits["calib"][i:i + 1].cuda(), use_cache=False)
    crit.remove_all_hooks()
    mlp_imp = crit.compute_average_neuron_importance()
    meta = {}
    if mode == "ffn":
        for i, l in enumerate(ls):
            n = M.ffn_width(l.mlp)
            k = M.uniform_keep_width(n, ratio)
            prune_mlp(l.mlp, pg.select_indices(np.array(mlp_imp[i]), n - k, "standard"))
    else:
        head_imp = crit.compute_average_head_importance()
        att = sum(p.numel() for l in ls for p in l.self_attn.parameters())
        mlp = sum(p.numel() for l in ls for p in l.mlp.parameters())
        total = sum(p.numel() for p in model.parameters())
        pr = total * ratio / (att + mlp)                     # = prune_model (final_pruning_ratio = ratio)
        for i, l in enumerate(ls):
            nh = l.self_attn.num_heads
            nph = min(round(pr * nh), nh - 1)
            prune_att(l.self_attn, pg.select_indices(head_imp[i], nph, "standard"))
            I = M.ffn_width(l.mlp)
            npm = min(round(I * ((nh / I) * (pr - (nph / nh)) + pr)), I - 1)
            prune_mlp(l.mlp, pg.select_indices(np.array(mlp_imp[i]), npm, "standard"))
        meta["pruning_ratio_blocks"] = pr
    crit.layer_activations.clear()
    crit.head_importance.clear()
    for l in ls:
        l.mlp.intermediate_size = M.ffn_width(l.mlp)
        if hasattr(l.self_attn, "num_key_value_groups"):
            l.self_attn.num_key_value_groups = 1 if not gqa else l.self_attn.num_key_value_groups
    meta.update({"widths": [M.ffn_width(l.mlp) for l in ls],
                 "heads": [l.self_attn.q_proj.out_features // hd for l in ls], "calib_forward": "C4 128x2048"})
    return meta
