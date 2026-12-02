"""NIRVANA (COLM 2026) — repo oficial iDEA-iSAIL-Lab-UIUC/NIRVANA (Llama/main.py, run.sh).

Nativo: se llama a `nirvana_prune` = el bloque de poda de main() extraído sin cambios (patch de refactor):
saliencia |∇·W| del logit máximo medio, agregada por cabeza/grupo KV y por neurona; umbrales globales con el
reparto atención/MLP de gamma; las neuronas que se conservan se redondean a múltiplos de 8.
Hiperparámetros de run.sh: 32 ejemplos x 128 tokens; gamma = 1.0 (valor por defecto del argparse; run.sh solo
da 3.36 para Llama-3.1-8B y 3.0 para Llama-3.2-3B).
Cambios documentados (bench/patches/iDEA-iSAIL-Lab-UIUC_NIRVANA.patch):
- main.py importable (argparse/main solo como script) y la poda extraída a una función.
- Se usa el LlamaForCausalLM/Qwen*ForCausalLM de transformers 4.51 (la atención usa reshape(-1), así que el
  modelo podado funciona sin la copia de modeling_llama del repo); sesgos 1-D de q/k/v (Qwen2) se podan con las filas.
- Ejemplos de calibración: 32 x 128 de la calibración común de C4 (original: bookcorpus).
- `sparsity` (fracción de parámetros de atención+MLP) se fija para quitar `ratio` del total.
Pythia (GELU, vista c1bench/neox.py; [C1] en el repo): 2 matrices por neurona en el reparto (3 en GLU),
num_key_value_heads = num_attention_heads (MHA), sesgo de up_proj podado con sus filas y el de o_proj intacto.
Solo-FFN (adaptación de la puntuación, no reproducción oficial): misma saliencia por neurona (L1 de |∇·W| en
filas de gate/up y columnas de down) con ancho uniforme múltiplo de 128.
todo.md §4 (modo ffn_alloc): la misma saliencia con el umbral global del nativo (todas las neuronas FFN juntas, sin
normalizar por capa) y el presupuesto de la versión uniforme; anchos múltiplos de 128 (M.alloc_from_scores).
"""
import sys
import types
from types import SimpleNamespace

import torch

from c1bench import compat
from c1bench import data as D
from c1bench import model as M

INFO = {"family": "eliminación", "modes": ("native", "ffn", "ffn_alloc"), "calib": True, "code": "oficial",
        "repo": "metodos/iDEA-iSAIL-Lab-UIUC_NIRVANA", "rec": True,
        "note": "saliencia inspirada en NTK (|∇·W| del logit máximo) + reparto analítico atención/MLP (gamma)"}
REPO = "iDEA-iSAIL-Lab-UIUC_NIRVANA"


def _examples(splits, n=32, L=128, seed=12):
    g = torch.Generator().manual_seed(seed)
    c = splits["calib"]
    bos = D.split_bos(splits)                             # Gemma-2: cada corte empieza por BOS como las ventanas
    rows = torch.randperm(c.shape[0], generator=g)[:n]
    starts = torch.randint(0, c.shape[1] - L, (n,), generator=g)
    return D.with_bos(torch.stack([c[r, s:s + L] for r, s in zip(rows.tolist(), starts.tolist())]), bos)


def _import_main():
    from transformers import LlamaConfig, LlamaForCausalLM
    stub = types.ModuleType("llama")                      # el paquete `llama` del repo solo se usa en main()
    stub.LlamaForCausalLM, stub.LlamaConfig = LlamaForCausalLM, LlamaConfig
    sys.modules["llama"] = stub
    path = compat.vendor(REPO) / "Llama"
    return compat.import_from(path, "main")


def prune(model, tok, splits, ratio, mode, log=print, gamma=1.0, **kw):
    ls = M.layers(model)
    ex = _examples(splits).cuda()
    for p in model.parameters():
        p.requires_grad_(True)
    model.zero_grad()
    model.config.use_cache = False
    if mode == "native":
        nm = _import_main()
        blocks = sum(p.numel() for l in ls for m in (l.self_attn, l.mlp) for p in m.parameters())
        total = sum(p.numel() for p in model.parameters())
        s = min(0.9, ratio * total / blocks)
        nm.nirvana_prune(model, ex, SimpleNamespace(prune=True, prune_type="NIRVANA", sparsity=s, gamma=gamma))
        meta = {"sparsity_blocks": s, "gamma": gamma}
    else:
        out = model(ex, labels=ex, return_dict=True)["logits"]
        torch.mean(torch.max(out, dim=1)[0]).backward()       # = objetivo de NIRVANA
        scores = []
        for l in ls:
            mlp = l.mlp
            ins, _ = M.ffn_in_out(mlp)                             # gate+up (GLU) o up (GELU, Pythia)
            sc = sum((p.grad * p.data).abs().float().norm(p=1, dim=1) for p in (lin.weight for lin in ins))
            sc = sc + (mlp.down_proj.weight.grad * mlp.down_proj.weight.data).abs().float().norm(p=1, dim=0)
            scores.append(sc)
            for p in mlp.parameters():
                p.grad = None
        k = M.uniform_keep_width(scores[0].numel(), ratio)
        if mode == "ffn_alloc":                                    # todo.md §4: umbral global como el nativo
            widths = M.alloc_from_scores(scores, k * len(ls))
        else:
            widths = [k] * len(ls)
        for l, sc, kk in zip(ls, scores, widths):
            M.prune_ffn(l.mlp, sc.topk(kk).indices)
        meta = {"widths": widths, "score": "NIRVANA |grad*W| " + ("(reparto global, todo.md §4)" if mode == "ffn_alloc"
                                                                 else "(adaptación uniforme)")}
    model.zero_grad()
    for p in model.parameters():
        p.grad = None
        p.requires_grad_(False)
    for l in ls:
        a = l.self_attn
        q, kv = a.q_proj.out_features // a.head_dim, a.k_proj.out_features // a.head_dim
        if kv:
            a.num_key_value_groups = q // kv
    meta.update({"heads": [l.self_attn.q_proj.out_features // l.self_attn.head_dim for l in ls],
                 "ffn_widths": [M.ffn_width(l.mlp) for l in ls]})
    return meta
