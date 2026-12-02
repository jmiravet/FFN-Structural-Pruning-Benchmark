"""OSSCAR (ICML 2024) — repo oficial mazumder-lab/OSSCAR (solo OPT). Se reutilizan SIN CAMBIOS la clase
`OSSCAR_prune` (osscar_prune.py) y el solver `OSSCAR_fastprune` (prune_algo.py); se porta el driver
`opt_sequential` de OPT a Llama/Qwen:

- OPT fc2 -> down_proj (neuronas FFN = canales de entrada, ksize=1); OPT out_proj -> o_proj (cabezas, ksize=head_dim).
- Igual que el original: secuencial, XtX de la entrada actual (modelo ya podado), XtY = XtX·W_denso,
  lambda2=1e-2, update_iter=10 (FFN) / update_iter2=2 (cabezas), sin búsqueda local (comando del README),
  128 muestras x 2048 tokens.
- El original solo pone a cero columnas de fc2; aquí además se eliminan físicamente las filas de gate/up
  (o las de q/k/v de una cabeza) cuyas columnas de salida quedaron a cero, y se instalan los pesos reajustados.
- Modo nativo = poda de cabezas y FFN con la misma sparsity (sp_out = sp, como el original por defecto).
  Solo MHA: en GQA quitar cabezas de q rompe el reparto uniforme de repeat_kv (no aplica a Qwen).
- Modo solo-FFN: k exacto (múltiplo de 128); num_sp = k.
"""
import torch

from c1bench import compat
from c1bench import model as M
from c1bench.paths import METODOS

INFO = {"family": "eliminación + reconstrucción", "modes": ("native", "ffn"), "calib": True, "code": "oficial (driver portado)",
        "repo": "metodos/mazumder-lab_OSSCAR", "rec": False,
        "note": "optimización combinatoria de la reconstrucción local (OSSCAR_fastprune) con reajuste LS de pesos"}
REPO = "mazumder-lab_OSSCAR"


def _gqa(model):
    c = model.config
    return getattr(c, "num_key_value_heads", c.num_attention_heads) != c.num_attention_heads


def prune(model, tok, splits, ratio, mode, log=print, update_iter=10, update_iter2=2, lambda2=1e-2, **kw):
    if mode == "native" and _gqa(model):
        raise NotImplementedError("OSSCAR nativo poda cabezas de atención: no soporta GQA")
    mod = compat.import_from(METODOS / REPO, "osscar_prune")
    OSSCAR_prune = mod.OSSCAR_prune
    compat.install_rope_shim(model)
    calib = splits["calib"]
    nsamples, seqlen = calib.shape
    inps, kw_l = M.capture_layer_inputs(model, calib)
    ls = M.layers(model)
    widths, heads = [], []
    sp = ratio if mode == "ffn" else M.block_frac_for_total(model, ratio)   # nativo: % del total (ver _flap_repo)
    for i, layer in enumerate(ls):
        subset = {"mlp.down_proj": layer.mlp.down_proj}
        if mode == "native":
            subset["self_attn.o_proj"] = layer.self_attn.o_proj
        osc = {}
        for name, lin in subset.items():
            # el original distingue la capa de atención por el nombre "self_attn.out_proj"
            lname = "self_attn.out_proj" if name == "self_attn.o_proj" else "fc2"
            osc[name] = OSSCAR_prune(lin, "OSSCAR_prune", nsamples=nsamples, seqlen=seqlen, update_iter=update_iter,
                                     update_iter2=update_iter2, lambda2=lambda2, layername=lname,
                                     num_heads=lin.in_features // layer.self_attn.head_dim if lname != "fc2" else 1,
                                     local_out=False, local_fc=False)
        hs = [lin.register_forward_hook(lambda m, x, o, n=n: osc[n].add_batch(x[0].data, o.data))
              for n, lin in subset.items()]
        M.layer_forward(layer, inps, kw_l, bs=1)
        for h in hs:
            h.remove()

        n_ffn = M.ffn_width(layer.mlp)
        if mode == "ffn":
            k = M.uniform_keep_width(n_ffn, ratio)
            sp_fc = 1 - (k + 0.5) / n_ffn                     # int(n*(1-sp)) == k
        else:
            sp_fc = sp
        for name in subset:
            osc[name].prune(sp_fc=sp_fc, sp_out=sp)
            osc[name].free()
        del osc
        _materialize(layer, mode, log, i)
        widths.append(M.ffn_width(layer.mlp))
        heads.append(layer.self_attn.q_proj.out_features // layer.self_attn.head_dim)
        inps = M.layer_forward(layer, inps, kw_l, bs=8)       # secuencial: entrada de la siguiente = salida podada
        torch.cuda.empty_cache()
    return {"widths": widths, "heads": heads, "block_ratio": sp, "update_iter": update_iter, "lambda2": lambda2,
            "nsamples": nsamples, "local_search": False}


@torch.no_grad()
def _materialize(layer, mode, log, i):
    """Convierte las columnas a cero que deja OSSCAR en una poda física (FFN y, en nativo, cabezas)."""
    W = layer.mlp.down_proj.weight.data
    keep = (W.abs().sum(0) > 0).nonzero().flatten()
    M.prune_ffn(layer.mlp, keep, down_weight=W[:, keep])
    msg = f"  capa {i}: FFN {W.shape[1]} -> {keep.numel()}"
    if mode == "native":
        a = layer.self_attn
        hd = a.head_dim
        Wo = a.o_proj.weight.data
        alive = Wo.view(Wo.shape[0], -1, hd).abs().sum((0, 2)) > 0
        idx = torch.cat([torch.arange(h * hd, (h + 1) * hd, device=Wo.device) for h in alive.nonzero().flatten().tolist()])
        for n in ("q_proj", "k_proj", "v_proj"):
            lin = getattr(a, n)
            setattr(a, n, M._new_linear(lin, lin.weight.data[idx], None if lin.bias is None else lin.bias.data[idx]))
        a.o_proj = M._new_linear(a.o_proj, Wo[:, idx], a.o_proj.bias)
        a.num_key_value_groups = 1
        msg += f", cabezas {alive.numel()} -> {int(alive.sum())}"
    log(msg)
