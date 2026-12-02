"""LLM-Pruner (NeurIPS 2023) — repo oficial horseee/LLM-Pruner, ruta `llama3.py` (transformers moderno, GQA).

Receta nativa (README / scripts): block_wise, importancia Taylor `param_first`, agrupación `sum`,
capas [4, L-2) para atención y MLP, 10 ejemplos de 64 tokens para el gradiente, LoRA aparte.
Cambios documentados:
- Los 10 ejemplos x 64 tokens se toman de la calibración común de C4 (el original: bookcorpus).
- `pruning_ratio` se calcula para eliminar la fracción pedida de parámetros TOTALES (el paper usa 0.25
  sobre las capas 4-30 para ~20 % en LLaMA-7B).
- Modo solo-FFN: raíz solo en gate_proj de todas las capas y ancho exacto (múltiplo de 128).
- Pythia (GELU, vista c1bench/neox.py): raíz del FFN en up_proj (no hay gate_proj); LayerNorm con el pruner
  propio de torch_pruning (el de RMSNorm del repo solo poda el peso, no el sesgo).
- BF16 en vez de FP16. Qwen3: q_norm/k_norm (por cabeza) con pruner no-op; sin ello el grafo invalida
  el grupo de k_proj y la atención no se poda (diagnóstico en tests/diag_llmpruner_qwen3.py).
"""
import sys

import torch

from c1bench import compat
from c1bench import data as D
from c1bench import model as M

INFO = {"family": "eliminación", "modes": ("native", "ffn"), "calib": True, "code": "oficial",
        "repo": "metodos/horseee_LLM-Pruner", "rec": True,
        "note": "grupos de dependencias + Taylor de primer orden (param_first); LoRA como recuperación"}
REPO = "horseee_LLM-Pruner"


def _examples(splits, n=10, L=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    c = splits["calib"]
    bos = D.split_bos(splits)                             # Gemma-2: cada corte empieza por BOS como las ventanas
    rows = torch.randperm(c.shape[0], generator=g)[:n]
    starts = torch.randint(0, c.shape[1] - L, (n,), generator=g)
    return D.with_bos(torch.stack([c[r, s:s + L] for r, s in zip(rows.tolist(), starts.tolist())]), bos)


def _block_params(model, start, end):
    n = 0
    for l in M.layers(model)[start:end]:
        n += sum(p.numel() for p in l.self_attn.parameters()) + sum(p.numel() for p in l.mlp.parameters())
    return n


def prune(model, tok, splits, ratio, mode, log=print, seed=0, taylor="param_first", num_examples=10, **kw):
    path = compat.vendor(REPO)
    lp = compat.import_from(path, "LLMPruner.pruner.hf_llama_pruner")
    tp = sys.modules["LLMPruner.torch_pruning"]                   # el mismo objeto que usa hf_llama_pruner
    ls = M.layers(model)
    L = len(ls)
    norm_cls = type(ls[0].input_layernorm)
    ignored = []
    norm_pruner = lp.hf_rmsnorm_pruner
    if hasattr(ls[0].self_attn, "q_norm"):
        # Qwen3: q_norm/k_norm son RMSNorm(head_dim) compartidas por todas las cabezas. El grafo las mete en el
        # grupo de k_proj con índices de canal (fuera de rango) y check_pruning_group descarta el grupo: la
        # atención no se podaría nunca. Al quitar cabezas completas esas normas no cambian -> pruner no-op.
        # Seguro porque ni block_wise ni solo-FFN podan la dimensión oculta (las demás RMSNorm no entran).
        class _NoOpNorm(tp.BasePruningFunc):
            def prune_out_channels(self, layer, idxs):
                return layer
            prune_in_channels = prune_out_channels
            def get_out_channels(self, layer):
                return None
            get_in_channels = get_out_channels
        norm_pruner = _NoOpNorm()

    if mode == "native":
        start, end = 4, L - 2
        total = sum(p.numel() for p in model.parameters())
        p = min(0.95, ratio * total / _block_params(model, start, end))
        roots = [ls[i].self_attn.k_proj for i in range(start, end)] + [M.ffn_in_out(ls[i].mlp)[0][0] for i in range(start, end)]
        consecutive = {l.self_attn.k_proj: l.self_attn.head_dim for l in ls}
        meta = {"pruning_ratio": p, "layers": [start, end]}
    else:
        width = M.ffn_width(ls[0].mlp)
        keep = M.uniform_keep_width(width, ratio)
        p = 1 - (keep + 0.5) / width                              # int(width*(1-p)) == keep exacto
        roots = [M.ffn_in_out(l.mlp)[0][0] for l in ls]        # gate_proj (GLU) o up_proj (GELU, Pythia)
        consecutive = {}
        meta = {"pruning_ratio": p, "keep_width": keep}

    for prm in model.parameters():
        prm.requires_grad_(True)
    imp = lp.TaylorImportance(group_reduction="sum", taylor=taylor)
    dev = next(model.parameters()).device
    forward_prompts = splits["calib"][:2, :8].to(dev)             # solo para trazar el grafo
    pruner = tp.pruner.MetaPruner(
        model, forward_prompts, importance=imp, global_pruning=False, iterative_steps=1, ch_sparsity=p,
        ignored_layers=ignored, channel_groups={}, consecutive_groups=consecutive,
        customized_pruners={} if norm_cls is torch.nn.LayerNorm else {norm_cls: norm_pruner}, root_module_types=None, root_instances=roots)
    model.zero_grad()
    ex = _examples(splits, num_examples, 64, seed).to(dev)
    if taylor in ("param_mix", "param_second"):
        raise NotImplementedError("solo se usa la variante nativa param_first")
    model.config.use_cache = False
    loss = model(ex, labels=ex).loss
    log(f"LLM-Pruner: pérdida de calibración {loss.item():.4f}")
    loss.backward()
    pruner.step()
    model.zero_grad()
    for prm in model.parameters():
        prm.grad = None
        prm.requires_grad_(False)
    del pruner
    for l in ls:
        a = l.self_attn
        a.num_heads = a.q_proj.out_features // a.head_dim
        a.num_key_value_heads = a.k_proj.out_features // a.head_dim
        if a.num_key_value_heads:
            a.num_key_value_groups = a.num_heads // a.num_key_value_heads
    torch.cuda.empty_cache()
    meta.update({"taylor": taylor, "num_examples": num_examples, "widths": [M.ffn_width(l.mlp) for l in ls],
                 "heads": [l.self_attn.q_proj.out_features // l.self_attn.head_dim for l in ls],
                 "kv_heads": [l.self_attn.k_proj.out_features // l.self_attn.head_dim for l in ls]})
    return meta
