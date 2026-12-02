"""SVD-LLM (ICLR 2025) — repo oficial AIoT-MLSys-Lab/SVD-LLM (SVDLLM.py, step 1 = whitening only).

Reproducido con las mismas operaciones de `profle_svdllm` + `whitening`:
1) Por cada nn.Linear de los bloques se acumula XᵀX de su entrada sobre la calibración y se factoriza con
   Cholesky (si no es definida positiva, se desplaza por el autovalor mínimo + 1e-6, como el original).
2) W·S -> SVD -> se conservan k = int(m·n·ratio/(m+n)) valores singulares; U·√Σ y √Σ·Vᵀ·S⁻¹.
Cambios documentados:
- El original sustituye la atención/MLP por SVD_LlamaAttention/SVD_LlamaMLP (API de transformers 4.35); aquí cada
  proyección pasa a LowRankLinear (u(v(x))), que es la misma factorización sin reimplementar la atención.
  Esto también permite Qwen2 (sesgo de q/k/v en u) y Qwen3.
- Calibración: 128 x 2048 de C4 común (original: 256 de wikitext2).
- `ratio` del original = fracción de parámetros conservada por matriz; se fija para quitar `ratio` del total.
Familia: bajo rango -> solo tabla nativa.
"""
import torch
import torch.nn as nn

from c1bench import model as M

INFO = {"family": "bajo rango", "modes": ("native",), "calib": True, "code": "oficial (operaciones reproducidas)",
        "repo": "metodos/AIoT-MLSys-Lab_SVD-LLM", "rec": False,
        "note": "blanqueo por Cholesky de XᵀX + truncamiento SVD consciente de la pérdida"}

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


@torch.no_grad()
def profile(model, calib, bs=1):
    lins = {n: m for n, m in model.named_modules() if isinstance(m, nn.Linear) and n.split(".")[-1] in TARGETS}
    grams, hooks = {}, []
    for n, m in lins.items():
        grams[n] = 0

        def hook(mod, inp, out, n=n):
            x = inp[0].detach().float()
            grams[n] = grams[n] + torch.sum(torch.matmul(x.transpose(1, 2), x), dim=0)
        hooks.append(m.register_forward_hook(hook))
    for i in range(0, calib.shape[0], bs):
        model(calib[i:i + bs].cuda(), use_cache=False)
    for h in hooks:
        h.remove()
    chol = {}
    for n, G in grams.items():
        G = G.double()
        try:
            chol[n] = torch.linalg.cholesky(G)
        except Exception:
            ev = torch.linalg.eigvalsh(G)
            G += (-ev[0] + 1e-6) * torch.eye(G.shape[0], device=G.device, dtype=G.dtype)
            chol[n] = torch.linalg.cholesky(G)
        grams[n] = None
    return lins, chol


@torch.no_grad()
def whiten_truncate(W, S, keep_ratio):
    try:
        Sinv = torch.linalg.inv(S)
    except Exception:
        S = S + 1e-6 * torch.eye(S.shape[0], device=S.device)
        Sinv = torch.linalg.inv(S)
    S, Sinv = S.float(), Sinv.float()
    U, s, VT = torch.linalg.svd(W.float() @ S, full_matrices=False)
    k = int(W.shape[0] * W.shape[1] * keep_ratio / (W.shape[0] + W.shape[1]))
    sq = torch.diag(torch.sqrt(s[:k]))
    return U[:, :k] @ sq, sq @ (VT[:k, :] @ Sinv)


def prune(model, tok, splits, ratio, mode, log=print, **kw):
    lins, chol = profile(model, splits["calib"])
    blk = sum(m.weight.numel() for m in lins.values())
    total = sum(p.numel() for p in model.parameters())
    keep = max(0.02, 1 - ratio * total / blk)
    for n, m in lins.items():
        U, V = whiten_truncate(m.weight.data, chol[n], keep)
        M.set_module(model, n, M.LowRankLinear(U.to(m.weight.dtype), V.to(m.weight.dtype), m.bias))
        chol[n] = None
    torch.cuda.empty_cache()
    return {"param_keep_ratio_per_matrix": keep, "whitening_nsamples": splits["calib"].shape[0]}
