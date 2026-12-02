"""SLEB (ICML 2024) — repo oficial jiwonsong-dev/SLEB (sleb.py).

Se reproduce el algoritmo de `sleb()` sin cambios: en cada fase se apaga cada bloque vivo j en
[early_barrier, n_vivos - latter_barrier), se mide la NLL total de calibración con `get_loss` (bs=1) y se elimina
el bloque con menor pérdida; early_barrier = latter_barrier = 1, 128 muestras.
Cambios documentados:
- sleb.py importa en cabecera el lm-eval embebido del repo y las capas OnOff escritas para transformers <4.48;
  el apagado se hace con un envoltorio identidad equivalente a `pass_layer=True` (devuelve hidden_states).
- Calibración: 128 x 2048 de C4 común (el original: wikitext2 por defecto).
- Nº de bloques = el que elimina ~ratio de los parámetros totales.
Familia: profundidad (bloques completos) -> solo tabla nativa.
"""
import torch
import torch.nn as nn

from c1bench import model as M

INFO = {"family": "profundidad (bloques)", "modes": ("native",), "calib": True, "code": "oficial (bucle reproducido)",
        "repo": "metodos/jiwonsong-dev_SLEB", "rec": False,
        "note": "eliminación voraz del bloque cuya ausencia menos sube la NLL de calibración"}


class _OnOff(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer
        self.pass_layer = False

    def forward(self, hidden_states, *a, **kw):
        if self.pass_layer:
            return (hidden_states,)
        return self.layer(hidden_states, *a, **kw)


@torch.no_grad()
def get_loss(model, calib, bs=1, device="cuda"):
    """= sleb.get_loss: suma de NLL (CrossEntropy media x seqlen x bs) sobre la calibración."""
    losses = []
    seqlen = calib.shape[1]
    for i in range(0, calib.shape[0], bs):
        inputs = calib[i:i + bs].to(device)
        lm_logits = model(inputs, use_cache=False).logits
        loss = nn.CrossEntropyLoss()(lm_logits[:, :-1, :].reshape(-1, lm_logits.size(-1)).float(),
                                     inputs[:, 1:].reshape(-1))
        losses.append(loss.float() * seqlen * inputs.shape[0])
    return torch.stack(losses).sum().item()


def prune(model, tok, splits, ratio, mode, log=print, early_barrier=1, latter_barrier=1, seed=0, **kw):
    kw["seed"] = seed
    num_remove = M.n_layers_for_ratio(model, ratio)
    ls = M.layers(model)
    num_blocks = len(ls)
    wrapped = [_OnOff(l) for l in ls]
    model.model.layers = nn.ModuleList(wrapped)
    calib = splits["calib"]
    alive = list(range(num_blocks))
    removal = []
    cache, save = M.greedy_cache(kw.get("model_name", "?"), f"sleb_s{kw.get('seed', 0)}")
    cached = cache.get("order", [])[:num_remove]           # prefijo ya calculado (búsqueda anidada)
    for b in cached:
        wrapped[b].pass_layer = True
        removal.append(b)
        alive.remove(b)
    if cached:
        log(f"  reutilizando {len(cached)} pasos de la búsqueda en caché: {cached}")
    for i in range(len(cached), num_remove):
        min_loss, min_idx = 1e99, -1
        for j in range(early_barrier, num_blocks - i - latter_barrier):
            wrapped[alive[j]].pass_layer = True
            loss = get_loss(model, calib)
            if loss < min_loss:
                min_loss, min_idx = loss, j
            wrapped[alive[j]].pass_layer = False
        wrapped[alive[min_idx]].pass_layer = True
        removal.append(alive[min_idx])
        log(f"  fase {i + 1}/{num_remove}: se elimina el bloque {alive[min_idx]} (NLL calib {min_loss:.1f})")
        del alive[min_idx]
        if len(removal) > len(cache.get("order", [])):
            save({"order": removal})
    model.model.layers = nn.ModuleList([w.layer for w in wrapped])
    M.drop_layers(model, removal)
    return {"removed_blocks": removal, "num_remove": num_remove, "barriers": [early_barrier, latter_barrier]}
