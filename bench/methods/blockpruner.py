"""BlockPruner (ACL Findings 2025) — repo oficial MrGGLS/BlockPruner (block_search.py, block-type "mix").

Algoritmo de `block_search_by_ppl` sin cambios: búsqueda voraz sobre sub-bloques MHA y MLP de todas las capas;
en cada paso se prueba a quitar cada candidato restante (además de los ya quitados) y se conserva el que deja
menor PPL de calibración (evaluate_ppl: media de la NLL por secuencia, exp de la media).
Cambios documentados:
- MaskedLlamaDecoderLayer del original sigue la API de transformers <4.48 (atención con 3 salidas); el
  enmascarado se hace con un envoltorio equivalente (salta el sub-bloque con su residuo intacto).
- Calibración: 128 x 2048 de C4 común (original: 128 muestras de alpaca, seqlen 2048).
- Se continúa la búsqueda hasta eliminar ~ratio de los parámetros totales (el original fija del-block-num).
- La secuencia voraz se guarda en caché y se reutiliza entre ratios (es anidada).
- Gemma-2 (2026-11-04): cada sub-bloque lleva dos normas (MHA: input_layernorm + post_attention_layernorm;
  MLP: pre_feedforward_layernorm + post_feedforward_layernorm) y el envoltorio las aplica como Gemma2DecoderLayer.
Al terminar se eliminan físicamente los sub-bloques: un bloque sin MHA ni MLP desaparece entero.
"""
import torch
import torch.nn as nn

from c1bench import model as M

INFO = {"family": "profundidad (sub-bloques MHA/MLP)", "modes": ("native",), "calib": True,
        "code": "oficial (búsqueda reproducida)", "repo": "metodos/MrGGLS_BlockPruner", "rec": False,
        "note": "eliminación voraz de sub-bloques MHA/MLP por PPL de calibración"}


def _norms(layer, kind):
    """Normas de cada sub-bloque: (antes, después). Llama/Qwen/Mistral: MLP tras post_attention_layernorm."""
    if hasattr(layer, "pre_feedforward_layernorm"):              # Gemma-2: sandwich norm
        return (("input_layernorm", "post_attention_layernorm") if kind == "mha"
                else ("pre_feedforward_layernorm", "post_feedforward_layernorm"))
    return ("input_layernorm",) if kind == "mha" else ("post_attention_layernorm",)


def _apply(layer, kind, x, kw=None):
    names = _norms(layer, kind)
    h = getattr(layer, names[0])(x)
    if kind == "mha":
        h, _ = layer.self_attn(hidden_states=h, **{k: v for k, v in kw.items() if k != "output_attentions"})
    else:
        h = layer.mlp(h)
    if len(names) > 1:
        h = getattr(layer, names[1])(h)
    return x + h


class _Masked(nn.Module):
    """Equivalente a MaskedLlamaDecoderLayer: salta MHA y/o MLP (con su norma) manteniendo el residuo."""

    def __init__(self, layer):
        super().__init__()
        self.layer = layer
        self.mask = set()

    def forward(self, hidden_states, *a, **kw):
        l = self.layer
        if not self.mask:
            return l(hidden_states, *a, **kw)
        if "mha" not in self.mask:
            hidden_states = _apply(l, "mha", hidden_states, kw)
        if "mlp" not in self.mask:
            hidden_states = _apply(l, "mlp", hidden_states)
        return (hidden_states,)


@torch.no_grad()
def evaluate_ppl(model, calib, bs=8):
    """= utils.evaluate_ppl sin padding: exp(media de las NLL medias por secuencia)."""
    loss_fn = nn.CrossEntropyLoss(reduction="none")
    nlls = []
    for i in range(0, calib.shape[0], bs):
        x = calib[i:i + bs].cuda()
        logits = model(x, use_cache=False).logits[:, :-1, :]
        nlls.append(loss_fn(logits.permute(0, 2, 1).float(), x[:, 1:]).mean(1))
    return torch.exp(torch.cat(nlls).mean()).item()


def _sub_params(layer, kind):
    mods = [layer.self_attn if kind == "mha" else layer.mlp] + [getattr(layer, n) for n in _norms(layer, kind)]
    return sum(p.numel() for m in mods for p in m.parameters())


def prune(model, tok, splits, ratio, mode, log=print, seed=0, model_name="?", **kw):
    ls = M.layers(model)
    L = len(ls)
    wrapped = [_Masked(l) for l in ls]
    model.model.layers = nn.ModuleList(wrapped)
    total = sum(p.numel() for p in model.parameters())
    target = ratio * total
    calib = splits["calib"]
    cache, save = M.greedy_cache(model_name, f"blockpruner_s{seed}")
    order = [tuple(x) for x in cache.get("order", [])]
    seq, removed = [], 0
    for kind, b in order:                                  # prefijo en caché
        if removed >= target:
            break
        wrapped[b].mask.add(kind)
        seq.append((kind, b))
        removed += _sub_params(ls[b], kind)
    if seq:
        log(f"  reutilizando {len(seq)} pasos de la búsqueda en caché")
    while removed < target:
        best = None
        for kind in ("mha", "mlp"):
            for b in range(L):
                if (kind, b) in seq:
                    continue
                wrapped[b].mask.add(kind)
                ppl = evaluate_ppl(model, calib)
                wrapped[b].mask.discard(kind)
                if best is None or ppl < best[0]:
                    best = (ppl, kind, b)
        _, kind, b = best
        wrapped[b].mask.add(kind)
        seq.append((kind, b))
        removed += _sub_params(ls[b], kind)
        log(f"  paso {len(seq)}: se elimina {kind} del bloque {b} (PPL calib {best[0]:.3f}, "
            f"{100 * removed / total:.1f}% params)")
        if len(seq) > len(order):
            save({"order": seq})
    # materializar: quitar sub-bloques; bloques vacíos se eliminan
    model.model.layers = nn.ModuleList(wrapped)
    drop = [i for i, w in enumerate(wrapped) if w.mask == {"mha", "mlp"}]
    for w in wrapped:
        for kind in ("mha", "mlp"):
            if kind in w.mask and w.mask != {"mha", "mlp"}:
                for n in ("self_attn" if kind == "mha" else "mlp",) + _norms(w.layer, kind):
                    setattr(w.layer, n, None)
    keep = [w if w.mask else w.layer for i, w in enumerate(wrapped) if i not in drop]
    model.model.layers = nn.ModuleList(keep)
    j = 0                                                  # índices de caché consecutivos entre capas con atención
    for l in keep:
        att = (l.layer if isinstance(l, _Masked) else l).self_attn
        if att is not None:
            att.layer_idx = j
            j += 1
    model.config.num_hidden_layers = len(keep)
    return {"sequence": seq, "removed_blocks": drop, "removed_params_target": ratio}
