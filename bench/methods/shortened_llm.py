"""Shortened LLaMA (preprint 2024) — repo oficial Nota-NetsPresso/shortened-llm, criterio PPL
(script/prune_llama2-7b_crit-ppl.sh = anal_block_sensitivity_ppl.py + block_prune.py).

Reproducido sin cambios de lógica: se quita cada bloque por separado, se mide la PPL en 10 muestras de 128 tokens,
se ordena de menor a mayor PPL y se eliminan los primeros, con la heurística "+" activa por defecto en
block_prune.py (nunca se quitan los bloques 0-3 ni los dos últimos).
Cambios documentados: las 10 x 128 muestras salen de la calibración C4 común (original: bookcorpus); los
scripts del repo son CLIs que leen/escriben CSV y cargan el modelo con su propio get_model, así que el bucle
se ejecuta en memoria. Nº de bloques = el que elimina ~ratio de los parámetros totales.
Recuperación nativa: LoRA (alpaca-cleaned, r=8, 2 épocas) -> tabla LoRA del benchmark.
"""
import numpy as np
import torch
import torch.nn as nn

from c1bench import data as D
from c1bench import model as M

INFO = {"family": "profundidad (bloques)", "modes": ("native",), "calib": True, "code": "oficial (bucle reproducido)",
        "repo": "metodos/Nota-NetsPresso_shortened-llm", "rec": True,
        "note": "importancia de bloque = PPL al quitarlo (10 x 128 tokens), heurística + (mantiene 4 primeros y 2 últimos)"}


class _Skip(nn.Module):
    def forward(self, hidden_states, *a, **kw):
        return (hidden_states,)


def _examples(splits, n=10, L=128, seed=1234):
    g = torch.Generator().manual_seed(seed)
    c = splits["calib"]
    bos = D.split_bos(splits)                             # Gemma-2: cada corte empieza por BOS como las ventanas
    rows = torch.randperm(c.shape[0], generator=g)[:n]
    starts = torch.randint(0, c.shape[1] - L, (n,), generator=g)
    return D.with_bos(torch.stack([c[r, s:s + L] for r, s in zip(rows.tolist(), starts.tolist())]), bos)


def prune(model, tok, splits, ratio, mode, log=print, num_calib_data=10, max_seq_len=128, plus_heuristic=True, **kw):
    n_remove = M.n_layers_for_ratio(model, ratio)
    ex = _examples(splits, num_calib_data, max_seq_len).cuda()
    loss_fct = nn.CrossEntropyLoss(reduction="none")
    ls = M.layers(model)
    L = len(ls)
    ppls = []
    for b in range(L):
        orig = ls[b]
        ls[b] = _Skip()
        nlls = []
        with torch.no_grad():
            for j in range(num_calib_data):
                x = ex[j].unsqueeze(0)
                logits = model(x, use_cache=False).logits
                nlls.append(loss_fct(logits[:, :-1, :].reshape(-1, logits.size(-1)).float(), x[:, 1:].reshape(-1)))
        ls[b] = orig
        ppls.append(float(np.exp(torch.cat(nlls).mean().item())))
    order = sorted(range(L), key=lambda i: ppls[i])
    if plus_heuristic:
        order = [i for i in order if i not in (0, 1, 2, 3, L - 2, L - 1)]
    removed = order[:n_remove]
    log(f"  PPL al quitar cada bloque: {[round(p, 1) for p in ppls]}")
    log(f"  se eliminan {removed}")
    M.drop_layers(model, removed)
    return {"removed_blocks": sorted(removed), "block_ppl": ppls, "num_remove": n_remove, "plus_heuristic": plus_heuristic}
