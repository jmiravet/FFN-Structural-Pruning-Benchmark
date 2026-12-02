"""Functional Networks (preprint 2025) — repo oficial WhatAboutMyStar/LLM_ACTIVATION (notebook
CanICA-GPU-Vicuna-7B-test.ipynb + paquete llmfact).

Reproducido con el código del notebook (celda 5, SingleLayerAnalysis, extraída sin cambios a
bench/vendor/WhatAboutMyStar_LLM_ACTIVATION_nb/single_ica.py) y su configuración (celdas 2 y 8): salidas de
mlp.act_fn y mlp.up_proj, 40 textos de hasta 1024 tokens, z-score, CanICA por capa con 128 componentes,
max_iter=300, random_state=327; una neurona pertenece a una red funcional si |mixing normalizado| supera el
umbral en alguna componente (act o up). Poda física con la lógica de llmfact.pruner (filas gate/up, columna down).
Cambios documentados:
- Textos: 40 secuencias de la calibración común de C4 truncadas a 1024 tokens (original: 40 líneas de wikitext-2 train).
- Umbral: el notebook usa |mixing| > 3.46 (sparsity resultante no controlada); aquí se elige el umbral que da el
  presupuesto pedido. Nativo: como en el notebook, las 3 primeras y 2 últimas capas no se podan y el umbral es
  global (reparto no uniforme). Solo-FFN (adaptación): mismo puntaje max|mixing| por neurona, ancho uniforme en
  todas las capas.
- SVD de CanICA en GPU con el backend MAGMA (cuSOLVER gesvdj no admite matrices de 22 016 x 40 960); en Qwen2.5-7B
  (37 888 x 40 960) también falla MAGMA y los 128 primeros vectores de U se obtienen de eigh(X X^T) en FP64
  (syevr parcial de LAPACK en CPU; mismos vectores).
"""
import sys

import torch

from c1bench import model as M
from c1bench.paths import BENCH, METODOS

INFO = {"family": "eliminación", "modes": ("native", "ffn"), "calib": True, "code": "oficial (notebook)",
        "repo": "metodos/WhatAboutMyStar_LLM_ACTIVATION", "rec": False,
        "note": "redes funcionales por ICA (CanICA) sobre activaciones del MLP; se conservan sus neuronas clave"}
REPO = "WhatAboutMyStar_LLM_ACTIVATION"


def _neuron_scores(model, splits, n_texts=40, max_len=1024, n_components=128, max_iter=300):
    for p in (str(METODOS / REPO), str(BENCH / "vendor" / "WhatAboutMyStar_LLM_ACTIVATION_nb")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import single_ica
    include = [n for n, _ in model.named_modules() if "mlp.act" in n or "mlp.up" in n]   # = celda 2
    L = len(M.layers(model))
    ext = single_ica.SingleLayerAnalysis(model, include_layers=include, device=model.device)
    from transformers import BatchEncoding                # el notebook pasa la salida del tokenizer (BatchEncoding)
    inputs = [BatchEncoding({"input_ids": splits["calib"][i:i + 1, :max_len],
                             "attention_mask": torch.ones(1, max_len, dtype=torch.long)}) for i in range(n_texts)]
    ext.fit(inputs=inputs, n_components=n_components, random_state=327, preprocessing=True, total_layer_num=L,
            method="canica", max_iter=max_iter, norm=False, n_iter=4)
    mix = ext.normal_mixing_.abs()                       # [componentes, L * 2 * I]
    I = M.ffn_width(M.layers(model)[0].mlp)
    return mix.amax(0).reshape(L, 2, I).amax(1).float()  # max sobre componentes y sobre {act, up}


def _prune(model, tok, splits, ratio, mode, log=print, **kw):
    model.config.use_cache = False
    score = _neuron_scores(model, splits)
    ls = M.layers(model)
    L, I = score.shape
    widths = []
    if mode == "ffn":
        k = M.uniform_keep_width(I, ratio)
        keeps = [score[i].topk(k).indices for i in range(L)]
    else:
        frac = M.ffn_frac_for_total(model, ratio)
        eligible = list(range(3, L - 2))                 # celda 12: no se podan 0-2 ni las dos últimas
        n_remove = round(frac * L * I)
        sub = score[eligible].flatten()
        n_remove = min(n_remove, sub.numel() - len(eligible))
        thr = sub.kthvalue(n_remove).values if n_remove > 0 else -1
        keeps = [torch.arange(I) if i not in eligible else (score[i] > thr).nonzero().flatten() for i in range(L)]
        log(f"  umbral equivalente |mixing| = {float(thr):.3f} (el notebook usa 3.46)")
    for l, keep in zip(ls, keeps):
        M.prune_ffn(l.mlp, keep.to(l.mlp.down_proj.weight.device))
        widths.append(int(keep.numel()))
    return {"widths": widths, "n_components": 128, "texts": 40}


def _svd_gram(A, full_matrices=False, k=128):
    """Primeros k vectores singulares izquierdos de A (m <= n) como vectores propios de A A^T en FP64 (CanICA solo usa
    U[:, :n_components], n_components = 128). G se calcula en GPU; la descomposición, con LAPACK syevr parcial en CPU:
    eigh completo de cuSOLVER (también la API de 64 bits) y de MAGMA fallan con m = 37 888. Devuelve (U, S, None)
    con k columnas en orden descendente; mismos vectores que la SVD salvo el signo (tests/diag_fn_svd.py)."""
    import scipy.linalg as sl
    Ad = A.double()
    G = (Ad @ Ad.T).cpu().numpy()
    del Ad
    m = G.shape[0]
    w, U = sl.eigh(G, subset_by_index=[m - k, m - 1], driver="evr", overwrite_a=True, check_finite=False)
    del G
    U = torch.from_numpy(U[:, ::-1].copy()).to(A.device, A.dtype)
    S = torch.from_numpy(w[::-1].copy()).clamp_min(0).sqrt().to(A.device, A.dtype)
    return U, S, None


def prune(*a, **kw):
    """SVD de CUDA con MAGMA en lugar de cuSOLVER gesvdj: gesvdj falla (CUSOLVER_STATUS_*) con la matriz de activaciones de un modelo 7B (2·I x 40 960); MAGMA calcula
    la misma descomposición exacta. Por encima de 2^30 elementos (Qwen2.5-7B: 37 888 x 40 960) MAGMA también falla
    (segfault: workspace > 2^31) y la SVD se calcula con _svd_gram; Llama-2-7B y Qwen3-8B quedan por debajo."""
    prev = torch.backends.cuda.preferred_linalg_library()
    torch.backends.cuda.preferred_linalg_library("magma")
    svd = torch.linalg.svd

    def svd_safe(A, full_matrices=True, **k):
        if A.is_cuda and A.dim() == 2 and A.numel() > 2 ** 30 and not full_matrices and A.shape[0] <= A.shape[1]:
            return _svd_gram(A)
        return svd(A, full_matrices=full_matrices, **k)
    torch.linalg.svd = svd_safe
    try:
        return _prune(*a, **kw)
    finally:
        torch.linalg.svd = svd
        torch.backends.cuda.preferred_linalg_library(prev)
