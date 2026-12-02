"""Reajuste LS común sobre la selección de cualquier método solo-FFN (todo.md §1; guía C1: "aplica a todos el
mismo reajuste de salida por LS, bloque a bloque, con datos idénticos").

Modos del runner (run.py): `ffn_ls` y `ffn_mask`, con --method <método base>.
1. Se ejecuta el método base en modo `ffn` (misma selección que la Tabla 2; se registra la PPL WikiText-2 del
   modelo así comprimido para comprobar que coincide con la ejecución `ffn` original).
2. Índices conservados por capa: cada fila de gate_proj (up_proj en GELU) del modelo comprimido se empareja con
   su fila original (coincidencia exacta; los métodos de selección no cambian esas filas: R, FLAP, OSSCAR, Putri).
3. Variantes, partiendo SIEMPRE de los pesos originales (se descarta lo que el método haya hecho a W_d/bias):
   - `mask`: neuronas conservadas con W_g/W_u/W_d originales, sin la compensación propia (FLAP, OSSCAR, Putri);
   - `ls`:   neuronas conservadas + reajuste común de W_d (`_ffn_common.sequential_ls`, el de Magnitud+LS:
             por bloque y en secuencia, entrada = modelo ya reajustado hasta l-1, objetivo = FFN denso de la capa l
             sobre esa misma entrada, λ por capa en la rejilla LAMBDAS elegido en validación, Cholesky FP64).
   Model Folding (`ls`): sus neuronas plegadas se conservan tal cual (W_g/W_u fusionadas) y solo se reajusta W_d
   con el FFN denso de referencia; `mask` no tiene sentido (no hay subconjunto de neuronas originales).
Datos: los 128 documentos de calibración de C4 y los 128 de validación, también para los métodos sin calibración.
"""
import copy
import importlib
import math
import time

import torch

from c1bench import evaluate as E
from c1bench import model as M
from methods._ffn_common import LAMBDAS, sequential_ls

INFO = {"family": "post-proceso: reajuste LS común", "modes": ("ffn_ls", "ffn_mask"), "calib": True,
        "code": "propio", "rec": False,
        "note": "misma selección que el método base en solo FFN + W_d original (mask) o reajuste LS común (ls)"}
FOLDING = {"model_folding"}
COMPENSATING = {"flap", "osscar", "putri"}          # métodos C: tienen variante mask


@torch.no_grad()
def kept_rows(orig_w: torch.Tensor, comp_w: torch.Tensor, chunk: int = 2048):
    """Índice original de cada fila de comp_w (filas de gate/up), por coincidencia exacta."""
    o = orig_w.float().cuda()
    on = o / o.norm(dim=1, keepdim=True).clamp_min(1e-12)
    idx = []
    for i in range(0, comp_w.shape[0], chunk):
        c = comp_w[i:i + chunk].float().cuda()
        cn = c / c.norm(dim=1, keepdim=True).clamp_min(1e-12)
        idx.append((cn @ on.T).argmax(1))
    idx = torch.cat(idx)
    exact = int((o[idx] == comp_w.float().cuda()).all(1).sum())
    return idx.cpu(), exact


def prune(model, tok, splits, ratio, mode, log=print, base=None, **kw):
    assert mode in INFO["modes"] and base, "ls_refit: modo ffn_ls/ffn_mask con un método base"
    variant = mode.split("_", 1)[1]
    if variant == "mask":
        assert base in COMPENSATING, f"mask solo para métodos con compensación propia ({sorted(COMPENSATING)})"
    meth = importlib.import_module(f"methods.{base}")
    assert "ffn" in meth.INFO.get("modes", ()), f"{base} no tiene modo ffn"
    ls = M.layers(model)
    dense_mlps = [copy.deepcopy(l.mlp).cpu() for l in ls]       # pesos originales (CPU)
    non_mlp = {n: p.numel() for n, p in model.named_parameters() if ".mlp." not in n}

    t0 = time.time()
    meta = meth.prune(model, tok, splits, ratio, "ffn", log=log, **kw) or {}
    if isinstance(meta, dict) and "model" in meta:
        model = meta.pop("model")
    t_select = time.time() - t0
    ls = M.layers(model)
    after = {n: p.numel() for n, p in model.named_parameters() if ".mlp." not in n}
    assert after == non_mlp, "el método base cambió parámetros fuera del FFN en modo ffn"
    model.eval()
    ppl_base = E.eval_ppl(model, splits, names=("wikitext2",))[0]["wikitext2"]["ppl"]
    log(f"selección de {base} ({t_select:.0f}s): PPL WikiText-2 del modelo comprimido = {ppl_base:.3f}")

    t1 = time.time()
    if base in FOLDING:                     # neuronas plegadas: solo se reajusta W_d contra el FFN denso
        keeps, exact = [None] * len(ls), None
        chosen = sequential_ls(model, splits, keeps, log=log, dense_mlps=dense_mlps)
    else:
        keeps, exact = [], []
        for l, d in zip(ls, dense_mlps):
            k, ex = kept_rows(M.ffn_in_out(d)[0][0].weight, M.ffn_in_out(l.mlp)[0][0].weight)
            keeps.append(k.sort().values)
            exact.append((ex, int(k.numel()), int(k.unique().numel())))
        bad = [(i, e) for i, e in enumerate(exact) if not (e[0] == e[1] == e[2])]
        if bad:
            log(f"AVISO: filas sin coincidencia exacta o repetidas en capas {bad[:5]}")
        for l, d in zip(ls, dense_mlps):                        # volver a los pesos originales
            l.mlp = d.cuda()
        if variant == "mask":
            for l, k in zip(ls, keeps):
                M.prune_ffn(l.mlp, k.cuda())
            chosen = None
        else:
            chosen = sequential_ls(model, splits, keeps, log=log)
    t_refit = time.time() - t1
    out = {"base": base, "variant": variant, "t_select_s": t_select, "t_refit_s": t_refit,
           "ppl_wikitext2_base_selection": ppl_base, "lambdas": list(LAMBDAS), "ls": chosen,
           "row_match": exact, "widths": [M.ffn_width(l.mlp) for l in ls],
           "base_meta": {k: v for k, v in meta.items() if isinstance(v, (int, float, str, bool))}}
    if keeps[0] is not None:
        out["kept_idx"] = [k.tolist() for k in keeps]
    out["model"] = model
    return out
