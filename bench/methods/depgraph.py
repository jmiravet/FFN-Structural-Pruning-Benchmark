"""DepGraph (CVPR 2023) — biblioteca oficial VainF/Torch-Pruning v1.6.1, ejemplo examples/LLMs/prune_llm.py.

Nativo (igual que el ejemplo): BasePruner local, GroupMagnitudeImportance(p=2, mean), poda uniforme de la
dimensión oculta, de cabezas completas (prune_num_heads, sin tocar head_dim) y del FFN con el mismo ratio,
round_to=4, lm_head ignorado; sin datos de calibración.
El ratio de anchura p se elige por bisección sobre un recuento estructural de parámetros para eliminar la
fracción pedida del total (en GQA el ejemplo solo quita cabezas q dentro de cada grupo; las kv se mantienen).

Solo-FFN: mismo grafo de dependencias e importancia, pero solo se forman grupos con raíz en gate_proj
(neurona FFN = fila gate/up + columna down) y el ancho es exacto (múltiplo de 128).
"""
import sys

import torch

from c1bench import model as M
from c1bench.paths import BIBLIOTECAS

INFO = {"family": "eliminación", "modes": ("native", "ffn"), "calib": False, "code": "oficial (biblioteca)",
        "repo": "bibliotecas/VainF_Torch-Pruning", "rec": False,
        "note": "grafo de dependencias + magnitud L2 por grupo (ejemplo LLM de Torch-Pruning)"}


def _tp():
    p = str(BIBLIOTECAS / "VainF_Torch-Pruning")
    if p not in sys.path:
        sys.path.insert(0, p)
    import torch_pruning as tp
    return tp


def _params_after(model, p, round_to=4):
    """Recuento estructural de parámetros tras podar con anchura p como hace BasePruner (d, cabezas, FFN):
    en GQA se quitan cabezas q dentro de cada grupo y las kv se mantienen; en MHA q/k/v bajan a la vez."""
    c = model.config
    ls = M.layers(model)
    a0 = ls[0].self_attn
    hd = a0.head_dim
    ins, out = M.ffn_in_out(ls[0].mlp)
    d, I, L = c.hidden_size, ins[0].out_features, len(ls)
    Hq, Hkv = c.num_attention_heads, getattr(c, "num_key_value_heads", c.num_attention_heads)
    r4 = lambda x: max(round_to, int(x) - int(x) % round_to)
    d2, I2 = r4(d * (1 - p)), r4(I * (1 - p))
    if Hq == Hkv:
        q2 = kv2 = max(1, Hq - int(Hq * p))
    else:
        g = Hq // Hkv
        q2, kv2 = Hkv * max(1, g - int(g * p)), Hkv
    tied = model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    V = model.model.embed_tokens.weight.shape[0]
    qkv_bias = a0.q_proj.bias is not None
    head_norms = 2 * hd if hasattr(a0, "q_norm") else 0
    o_bias = d2 if a0.o_proj.bias is not None else 0
    mlp_bias = (len(ins) * I2 + d2) if out.bias is not None else 0
    norm = 2 if isinstance(ls[0].input_layernorm, torch.nn.LayerNorm) else 1      # LayerNorm (Pythia): peso + sesgo
    blk = (d2 * hd * (q2 + 2 * kv2) + (hd * (q2 + 2 * kv2) if qkv_bias else 0) + q2 * hd * d2 + o_bias
           + (len(ins) + 1) * d2 * I2 + mlp_bias + 2 * norm * d2 + head_norms)
    return V * d2 * 2 + L * blk + norm * d2   # tras podar, lm_head queda desatado de los embeddings


def _width_ratio(model, target):
    """Bisección sobre p para eliminar la fracción `target` de los parámetros totales."""
    T = sum(p.numel() for p in model.parameters())
    lo, hi = 0.0, 0.95
    for _ in range(50):
        p = (lo + hi) / 2
        r = 1 - _params_after(model, p) / T
        lo, hi = (p, hi) if r < target else (lo, p)
    return (lo + hi) / 2


def prune(model, tok, splits, ratio, mode, log=print, **kw):
    tp = _tp()
    dev = next(model.parameters()).device
    inputs = splits["calib"][:1, :16].to(dev)           # solo para trazar el grafo
    imp = tp.importance.GroupMagnitudeImportance(p=2, group_reduction="mean")
    cfg = model.config
    ls = M.layers(model)
    model.config.use_cache = False
    if mode == "ffn":
        DG = tp.DependencyGraph().build_dependency(model, example_inputs=inputs,
                                                   output_transform=lambda x: x.logits)
        for layer in ls:
            g = M.ffn_in_out(layer.mlp)[0][0]            # gate_proj (GLU) o up_proj (GELU, Pythia)
            n = g.out_features
            k = M.uniform_keep_width(n, ratio)
            group = DG.get_pruning_group(g, tp.prune_linear_out_channels, idxs=list(range(n)))
            scores = imp(group)
            drop = scores.argsort()[: n - k].tolist()
            DG.get_pruning_group(g, tp.prune_linear_out_channels, idxs=drop).prune()
            layer.mlp.intermediate_size = k
        return {"widths": [M.ffn_width(l.mlp) for l in ls], "importance": "GroupMagnitudeImportance(p=2, mean)"}

    p = _width_ratio(model, ratio)
    num_heads = {}
    n_kv = getattr(cfg, "num_key_value_heads", None) or cfg.num_attention_heads   # Mistral/Gemma-2 (4.51): no es atributo de la atención
    for l in ls:
        a = l.self_attn
        num_heads[a.q_proj] = cfg.num_attention_heads
        num_heads[a.k_proj] = n_kv
        num_heads[a.v_proj] = n_kv
    gqa = cfg.num_attention_heads != n_kv
    # Qwen3: q_norm/k_norm (RMSNorm sobre head_dim) no cambian al quitar cabezas completas (prune_head_dims=False);
    # con ellas en el grafo, Torch-Pruning las trata como parámetros sin envoltura y la poda tarda horas.
    head_norms = []
    for l in ls:                                        # q_norm/k_norm -> Identity mientras se traza y poda
        for n in ("q_norm", "k_norm"):
            if hasattr(l.self_attn, n):
                head_norms.append((l.self_attn, n, getattr(l.self_attn, n)))
                setattr(l.self_attn, n, torch.nn.Identity())
    # [C1] Gemma-2 y Pythia: con RoPE en el trazado, la construcción de grupos de Torch-Pruning no termina (horas en
    # 2 capas de prueba; rotate_half/RoPE parcial cortan y concatenan dentro de cada cabeza). El RoPE solo mezcla
    # dimensiones dentro de una cabeza y aquí no se poda head_dim, así que el grafo de dependencias es el mismo:
    # se traza sin RoPE (la importancia es solo de pesos). Llama, Qwen y Mistral no cambian.
    rope_mod = None
    if cfg.model_type in ("gemma2", "gpt_neox"):
        import importlib
        rope_mod = importlib.import_module(f"transformers.models.{cfg.model_type}.modeling_{cfg.model_type}")
        rope_fn = rope_mod.apply_rotary_pos_emb
        rope_mod.apply_rotary_pos_emb = lambda q, k, cos, sin, *a, **kw: (q, k)
    try:
        pruner = tp.pruner.BasePruner(model, example_inputs=inputs, importance=imp, global_pruning=False,
                                      output_transform=lambda x: x.logits, pruning_ratio=p,
                                      ignored_layers=[model.lm_head], num_heads=num_heads, prune_num_heads=True,
                                      prune_head_dims=False, head_pruning_ratio=p, round_to=4)
        for g in pruner.step(interactive=True):
            g.prune()
    finally:
        if rope_mod is not None:
            rope_mod.apply_rotary_pos_emb = rope_fn
    for mod, n, norm in head_norms:                     # restaurar (head_dim no cambia: prune_head_dims=False)
        setattr(mod, n, norm)
    # actualizar atributos como el ejemplo (prune_llm.py)
    # Gemma-2 escala los embeddings por sqrt(config.hidden_size) en cada forward: se conserva el valor original
    # (el escalado del modelo denso); el ancho podado queda en el meta "hidden".
    if model.config.model_type != "gemma2":
        model.config.hidden_size = model.lm_head.in_features
    for l in ls:
        a = l.self_attn
        nh = a.q_proj.out_features // a.head_dim
        nkv = a.k_proj.out_features // a.head_dim
        a.num_heads, a.num_key_value_heads = nh, nkv
        a.num_key_value_groups = nh // nkv
        l.mlp.hidden_size = M.ffn_in_out(l.mlp)[0][0].in_features
        l.mlp.intermediate_size = M.ffn_width(l.mlp)
    model.config.num_attention_heads = ls[0].self_attn.num_heads
    if hasattr(model.config, "num_key_value_heads"):
        model.config.num_key_value_heads = ls[0].self_attn.num_key_value_heads
    model.config.intermediate_size = ls[0].mlp.intermediate_size
    norms = ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm")
    for norm in [model.model.norm] + [getattr(l, n) for l in ls for n in norms if hasattr(l, n)]:
        if hasattr(norm, "hidden_size"):
            norm.hidden_size = norm.weight.numel()
    return {"width_ratio": p, "hidden": model.lm_head.in_features,
            "heads": [l.self_attn.num_heads for l in ls], "kv_heads": [l.self_attn.num_key_value_heads for l in ls],
            "widths": [M.ffn_width(l.mlp) for l in ls], "gqa": gqa}
