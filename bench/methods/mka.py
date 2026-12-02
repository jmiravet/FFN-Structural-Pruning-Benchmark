"""MKA — Pruning via Merging (preprint 2024), repo oficial SempraETY/Pruning-via-Merging (pipeline.py).

Se usan las funciones del original: activaciones por capa (hidden_states, 512 tokens) -> diffusionKernel
(sigmaK=8, alpha=0.5, d=2) -> normalización por rangos de load_embeddings -> similitud NPIB global ->
fusión iterativa de las dos últimas capas con compute_fusion_ratios (beta=1) y layer_fusion.
- Pythia: las capas se buscan por módulo (el original filtra por el nombre "model.layers.i", que GPT-NeoX no tiene:
  sin el cambio solo se borraba la capa). Se fusionan los pesos de las lineales como en Llama/Qwen (no los sesgos).
Cambios documentados (bench/patches/SempraETY_Pruning-via-Merging.patch):
- BUG del original corregido: layer_fusion asignaba los pesos fusionados en el dict temporal de
  model.state_dict(), así que la fusión no tenía efecto (solo se eliminaba la capa). Se copian en el parámetro.
- Calibración: el original usa 1 pregunta del test de cada una de las 57 materias de MMLU (que aquí es tarea de
  evaluación); se usan 57 secuencias de 512 tokens de la calibración común de C4.
- Nº de capas a fusionar = el que elimina ~ratio de los parámetros totales.
Familia: fusión de capas (profundidad) -> tabla nativa.
"""
import numpy as np
import torch

from c1bench import compat
from c1bench import model as M

INFO = {"family": "fusión (capas)", "modes": ("native",), "calib": True, "code": "oficial (con corrección de bug)",
        "repo": "metodos/SempraETY_Pruning-via-Merging", "rec": False,
        "note": "similitud de capas por manifold learning (difusión + NPIB) y fusión ponderada de capas adyacentes"}
REPO = "SempraETY_Pruning-via-Merging"


def prune(model, tok, splits, ratio, mode, log=print, n_samples=57, **kw):
    pl = compat.import_from(compat.vendor(REPO), "pipeline")
    pl.set_seed(1)
    n_layers = len(M.layers(model))
    acts = {i: [] for i in range(n_layers)}
    for r in range(n_samples):
        ids = splits["calib"][r:r + 1, :512].cuda()
        with torch.no_grad():
            hs = model(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
        for i in range(n_layers):
            acts[i].append(hs[i].detach().float().cpu().numpy())
    embeddings = []
    for i in range(n_layers):
        st = np.vstack(acts[i])
        emb = pl.diffusionKernel(st, sigmaK=8, alpha=0.5, d=2, total_size=st.shape[0])
        emb = np.nan_to_num(emb, nan=0.0, posinf=0.0, neginf=0.0)          # = load_embeddings
        emb = np.argsort(np.argsort(emb, axis=0), axis=0) / emb.shape[0]
        embeddings.append(emb)
    sim = pl.compute_similarity_matrix_npib_global(embeddings)
    weight_types = ["mlp.down_proj.weight", "mlp.up_proj.weight", "mlp.gate_proj.weight", "self_attn.k_proj.weight",
                    "self_attn.o_proj.weight", "self_attn.q_proj.weight", "self_attn.v_proj.weight"]
    n_fuse = M.n_layers_for_ratio(model, ratio)
    num = n_layers
    ratios = []
    for _ in range(n_fuse):
        if num <= 1:
            break
        ri, rj = pl.compute_fusion_ratios(sim, [(num - 2, num - 1)])[0]
        model = pl.layer_fusion(model, num - 2, num - 1, ri, weight_types)
        ratios.append(float(ri))
        num -= 1
    for j, l in enumerate(M.layers(model)):
        l.self_attn.layer_idx = j
    model.config.num_hidden_layers = num
    return {"fused_layers": n_fuse, "fusion_ratios": ratios, "n_samples": n_samples}
