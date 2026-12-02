"""Adaptador común para el repo oficial de FLAP (CASIA-IVA-Lab/FLAP): flap, wanda_sp, mag_sp.

Cambios respecto al original (bench/patches/CASIA-IVA-Lab_FLAP.patch):
- Datos de calibración: los 128 x 2048 de C4 comunes del benchmark (el original: FLAP 1024 x 128 de
  WikiText-2; Wanda-sp 128 x 128 de C4).
- BF16 en vez de FP16; buffer de entradas del tamaño real; transformers 4.51 (num_heads, RoPE shim).
- Modo solo-FFN: no se toca la atención y el ancho por capa es exacto (múltiplo de 128).
- todo.md §4 (modo ffn_alloc, solo FLAP): la puntuación estandarizada por capa del reparto AL-AM, con umbral global
  solo sobre las neuronas FFN y el mismo número total de neuronas que la versión uniforme (anchos múltiplos de 128,
  M.alloc_from_scores); la atención no se toca y la compensación con bias es la de siempre.
- La atención nativa asume MHA (misma máscara para q/k/v): en modelos GQA (Qwen) el modo nativo no aplica.
"""
from types import SimpleNamespace

import torch

from c1bench import compat
from c1bench import data as D
from c1bench import model as M

REPO = "CASIA-IVA-Lab_FLAP"


def _add_zero_bias(lin: torch.nn.Linear):
    if lin.bias is None:
        lin.bias = torch.nn.Parameter(torch.zeros(lin.out_features, dtype=lin.weight.dtype, device=lin.weight.device))


def is_gqa(model) -> bool:
    c = model.config
    return getattr(c, "num_key_value_heads", c.num_attention_heads) != c.num_attention_heads


def run(variant, model, tok, splits, ratio, mode, log=print, metrics="WIFV", structure=None, **kw):
    if mode == "native" and is_gqa(model):
        raise NotImplementedError(f"{variant} nativo poda q/k/v con la misma máscara: no soporta GQA")
    path = compat.vendor(REPO)
    prune = compat.import_from(path, "lib.prune")
    loader = D.sparsegpt_loader(splits["calib"])
    prune.get_loaders = lambda *a, **k: (loader, None)      # datos comunes en vez de descargar
    compat.install_rope_shim(model)

    alloc = mode == "ffn_alloc"
    if alloc and variant != "flap":
        raise NotImplementedError(f"{variant}: sin reparto por capa propio (todo.md §4)")
    ffn_only = mode in ("ffn", "ffn_alloc")
    width = M.ffn_width(M.layers(model)[0].mlp)
    keep = M.uniform_keep_width(width, ratio) if mode == "ffn" else None
    total = M.uniform_keep_width(width, ratio) * len(M.layers(model))
    structure = structure or ("AL-AM" if alloc else "UL-UM" if ffn_only else ("AL-AM" if variant == "flap" else "UL-UM"))
    # [C1] nativo: el ratio del repo es sobre los bloques; se convierte a % del total como el resto de la tabla
    block_ratio = ratio if ffn_only else M.block_frac_for_total(model, ratio)
    args = SimpleNamespace(nsamples=len(loader), seed=kw.get("seed", 0), pruning_ratio=block_ratio, remove_heads=-1,
                           metrics=metrics, structure=structure, unstr=False, ffn_only=ffn_only, keep_width=keep,
                           ffn_alloc=(lambda sc: M.alloc_from_scores(sc, total)) if alloc else None)
    model.seqlen = splits["calib"].shape[1]
    if variant == "flap":                                    # FLAP compensa con bias (como su get_llm)
        for layer in M.layers(model):
            _add_zero_bias(layer.mlp.down_proj)
            if not ffn_only:
                _add_zero_bias(layer.self_attn.o_proj)
        prune.prune_flap(args, model, tok, torch.device("cuda"))
    elif variant == "wanda_sp":
        prune.prune_wanda_sp(args, model, tok, torch.device("cuda"))
    elif variant == "mag_sp":
        prune.prune_magnitude_sp(args, model, tok, torch.device("cuda"))
    _sync_attn(model)
    return {"structure": structure, "metrics": metrics if variant == "flap" else None, "keep_width": keep,
            "block_ratio": block_ratio,
            "nsamples": len(loader), "widths": [M.ffn_width(l.mlp) for l in M.layers(model)],
            "heads": [l.self_attn.q_proj.out_features // l.self_attn.head_dim for l in M.layers(model)]}


def _sync_attn(model):
    """Tras podar cabezas, deja los atributos de la atención coherentes con las formas nuevas."""
    for l in M.layers(model):
        a = l.self_attn
        q = a.q_proj.out_features // a.head_dim
        kv = a.k_proj.out_features // a.head_dim
        if kv > 0:
            a.num_key_value_groups = q // kv
