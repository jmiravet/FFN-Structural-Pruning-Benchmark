"""Carga de modelos y utilidades estructurales comunes (FFN GLU de Llama/Qwen y FFN GELU de Pythia)."""
import json
import math
from pathlib import Path

import torch
import torch.nn as nn

from .paths import model_path

DTYPE = torch.bfloat16


def load(name: str, device="cuda", dtype=DTYPE, attn="sdpa"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    p = model_path(name)
    tok = AutoTokenizer.from_pretrained(p, use_fast=True)
    if json.loads((p / "config.json").read_text()).get("model_type") == "gemma2":
        attn = "eager"                                   # SDPA ignora el softcapping de logits de atención de Gemma-2
    model = AutoModelForCausalLM.from_pretrained(p, torch_dtype=dtype, attn_implementation=attn,
                                                 device_map=device if device != "cpu" else None)
    if model.config.model_type == "gpt_neox":            # Pythia: vista estilo Llama exacta (c1bench/neox.py)
        from .neox import to_view
        model = to_view(model)
    model.eval()
    model.config.use_cache = False
    model.seqlen = 2048
    return model, tok


# ---------------------------------------------------------------- estructura
def layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "gpt_neox"):
        return model.gpt_neox.layers
    raise ValueError(f"arquitectura no soportada: {type(model)}")


def is_glu(model) -> bool:
    return hasattr(layers(model)[0].mlp, "gate_proj")


def ffn_in_out(mlp):
    """(lista de proyecciones de entrada [filas = neuronas], proyección de salida [columnas = neuronas])."""
    if hasattr(mlp, "gate_proj"):
        return [mlp.gate_proj, mlp.up_proj], mlp.down_proj
    if hasattr(mlp, "up_proj"):                          # FFN GELU con nombres de la vista (Pythia, c1bench/neox.py)
        return [mlp.up_proj], mlp.down_proj
    return [mlp.dense_h_to_4h], mlp.dense_4h_to_h       # GPT-NeoX / Pythia sin vista


def ffn_width(mlp) -> int:
    out = ffn_in_out(mlp)[1]
    for m in (out, getattr(out, "BLinear", None), getattr(out, "v", None)):   # Linear, SVDLinear (ASVD), LowRankLinear
        if m is not None and hasattr(m, "in_features"):
            return m.in_features
    raise AttributeError(f"no se puede deducir el ancho FFN de {type(out)}")


def _new_linear(old: nn.Linear, weight: torch.Tensor, bias):
    lin = nn.Linear(weight.shape[1], weight.shape[0], bias=bias is not None,
                    device=weight.device, dtype=weight.dtype)
    lin.weight.data.copy_(weight)
    if bias is not None:
        lin.bias.data.copy_(bias)
    return lin


@torch.no_grad()
def prune_ffn(mlp, keep: torch.Tensor, down_weight: torch.Tensor = None, down_bias: torch.Tensor = None):
    """Elimina físicamente las neuronas FFN no incluidas en `keep` (fila de gate/up + columna de down).
    `down_weight`/`down_bias` permiten instalar una salida reajustada (LS, compensación...)."""
    keep = keep.sort().values.to(ffn_in_out(mlp)[1].weight.device)
    ins, out = ffn_in_out(mlp)
    for lin in ins:
        new = _new_linear(lin, lin.weight[keep], None if lin.bias is None else lin.bias[keep])
        for n, m in mlp.named_children():
            if m is lin:
                setattr(mlp, n, new)
    W = out.weight[:, keep] if down_weight is None else down_weight
    b = out.bias if down_bias is None else down_bias
    new = _new_linear(out, W.to(out.weight.dtype), None if b is None else b.to(out.weight.dtype))
    for n, m in mlp.named_children():
        if m is out:
            setattr(mlp, n, new)
    if hasattr(mlp, "intermediate_size"):
        mlp.intermediate_size = keep.numel()


@torch.no_grad()
def prune_heads(attn, keep_heads):
    """Elimina cabezas completas de una atención MHA (q/k/v: filas de cada cabeza, con sesgo; o_proj: columnas).
    Para modelos con sesgos o sin nombres GLU (Pythia, vista c1bench/neox.py), donde los podadores originales
    pensados para Llama (sin sesgos) dejarían los sesgos desalineados."""
    hd = attn.head_dim
    keep = torch.as_tensor(sorted(int(h) for h in keep_heads))
    rows = (keep[:, None] * hd + torch.arange(hd)[None]).reshape(-1).to(attn.q_proj.weight.device)
    for n in ("q_proj", "k_proj", "v_proj"):
        lin = getattr(attn, n)
        setattr(attn, n, _new_linear(lin, lin.weight[rows], None if lin.bias is None else lin.bias[rows]))
    o = attn.o_proj
    attn.o_proj = _new_linear(o, o.weight[:, rows], o.bias)
    attn.num_heads = attn.num_key_value_heads = len(keep)
    attn.num_key_value_groups = 1


def uniform_keep_width(width: int, ratio_removed: float, multiple: int = 128) -> int:
    """Ancho FFN retenido redondeado al múltiplo de 128 más cercano (C1 §3)."""
    keep = width * (1.0 - ratio_removed)
    return int(max(multiple, min(width, round(keep / multiple) * multiple)))


def alloc_widths(targets, caps, total: int, multiple: int = 128) -> list:
    """todo.md §4: anchos FFN por capa proporcionales a `targets` (reparto propio del método), múltiplos de
    `multiple`, entre `multiple` y el ancho original `caps`, con suma exacta `total` (presupuesto de la versión
    uniforme). Redondeo por restos mayores."""
    T = total // multiple
    cap = [c // multiple for c in caps]
    assert total % multiple == 0 and len(cap) <= T <= sum(cap), (total, caps)
    t = [max(float(x), 0.0) for x in targets]
    s = sum(t) or 1.0
    want = [x * T / s for x in t]
    u = [min(c, max(1, int(w))) for w, c in zip(want, cap)]
    while sum(u) != T:
        if sum(u) < T:                                      # sube la capa con mayor resto que no esté al máximo
            i = max((i for i in range(len(u)) if u[i] < cap[i]), key=lambda i: want[i] - u[i])
            u[i] += 1
        else:                                               # baja la capa con menor resto que no esté al mínimo
            i = min((i for i in range(len(u)) if u[i] > 1), key=lambda i: want[i] - u[i])
            u[i] -= 1
    return [x * multiple for x in u]


def alloc_from_scores(scores, total: int, multiple: int = 128) -> list:
    """Reparto por umbral global: cuántas de las `total` neuronas con mayor puntuación (todas las capas juntas)
    caen en cada capa; después alloc_widths. `scores`: lista de tensores 1-D (uno por capa)."""
    flat = torch.cat([s.float().flatten().cpu() for s in scores])
    top = torch.topk(flat, total).indices
    sizes = torch.tensor([s.numel() for s in scores])
    layer = torch.bucketize(top, sizes.cumsum(0), right=True)
    counts = torch.bincount(layer, minlength=len(scores)).tolist()
    return alloc_widths(counts, sizes.tolist(), total, multiple)


def sync_config(model):
    """Actualiza config.intermediate_size si todas las capas tienen el mismo ancho, y guarda los anchos."""
    widths = [ffn_width(m) if m is not None else 0 for m in (block_mlp(l) for l in layers(model))]
    model.config.c1_ffn_widths = widths
    if len(set(widths)) == 1:
        model.config.intermediate_size = widths[0]
    return widths


# ---------------------------------------------------------------- conteos
def block_mlp(layer):
    """MLP de un bloque (desenvolviendo envoltorios con .layer); None si el bloque ya no tiene MLP."""
    l = getattr(layer, "layer", layer)
    return getattr(l, "mlp", None)


def count_params(model) -> dict:
    total = sum(p.numel() for p in model.parameters())
    mlps = [block_mlp(l) for l in layers(model)]
    ffn = sum(p.numel() for m in mlps if m is not None for p in m.parameters())
    emb = 0
    for n, p in model.named_parameters():
        if "embed" in n or "lm_head" in n or n.endswith("embed_in.weight") or n.endswith("embed_out.weight"):
            emb += p.numel()
    return {"total": total, "ffn": ffn, "non_embedding": total - emb, "n_layers": len(layers(model)),
            "ffn_widths": [ffn_width(m) if m is not None else 0 for m in mlps]}


def storage_bytes(model) -> int:
    seen, b = set(), 0
    for p in list(model.parameters()) + list(model.buffers()):
        if p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())
        b += p.numel() * p.element_size()
    return b


# ---------------------------------------------------------------- captura bloque a bloque
class _Catcher(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module
        self.inps, self.kw = [], None

    def forward(self, x, **kw):
        self.inps.append(x.detach())
        self.kw = kw
        raise ValueError


@torch.no_grad()
def capture_layer_inputs(model, calib: torch.Tensor, device="cuda", bs: int = 1):
    """Ejecuta el modelo hasta la capa 0 y devuelve (entradas [N,L,d] en `device`, kwargs de la capa).
    Los kwargs incluyen position_embeddings/attention_mask tal como los genera transformers 4.51."""
    ls = layers(model)
    ls[0] = _Catcher(ls[0])
    for i in range(0, calib.shape[0], bs):
        try:
            model(calib[i:i + bs].to(device), use_cache=False)
        except ValueError:
            pass
    cat = ls[0]
    ls[0] = cat.module
    inps = torch.cat(cat.inps, 0)
    # cache_position se conserva: las capas de ventana deslizante de Gemma-2 lo leen (sin caché no afecta al resto)
    kw = {k: v for k, v in cat.kw.items() if k not in ("past_key_value", "past_key_values", "use_cache")}
    kw["use_cache"] = False
    return inps, kw


@torch.no_grad()
def layer_forward(layer, inps, kw, bs: int = 8):
    outs = torch.empty_like(inps)
    for i in range(0, inps.shape[0], bs):
        o = layer(inps[i:i + bs], **_kw_bs(kw, min(bs, inps.shape[0] - i)))
        outs[i:i + bs] = o[0] if isinstance(o, tuple) else o
    return outs


def _kw_bs(kw, n):
    """Ajusta los tensores con dimensión de batch (position_embeddings, attention_mask) a n."""
    out = {}
    for k, v in kw.items():
        if isinstance(v, tuple) and all(torch.is_tensor(t) for t in v):
            out[k] = tuple(t.expand(n, *t.shape[1:]) if t.shape[0] == 1 else t[:n] for t in v)
        elif torch.is_tensor(v) and v.dim() >= 2 and k != "position_ids":
            out[k] = v.expand(n, *v.shape[1:]) if v.shape[0] == 1 else v[:n]
        else:
            out[k] = v
    return out


@torch.no_grad()
def mlp_io(layer, inps, kw, bs: int = 8):
    """Para una capa: devuelve (entrada normalizada del MLP [N*L,d], salida de la capa [N,L,d]).
    Usa un hook para capturar la entrada del MLP (tras post_attention_layernorm)."""
    xs = []
    h = layer.mlp.register_forward_hook(lambda m, i, o: xs.append(i[0].detach()))
    outs = layer_forward(layer, inps, kw, bs)
    h.remove()
    X = torch.cat(xs, 0)
    return X.reshape(-1, X.shape[-1]), outs


@torch.no_grad()
def ffn_hidden(mlp, X: torch.Tensor) -> torch.Tensor:
    """Activación intermedia (entrada de down_proj) para entradas X [T,d]."""
    if hasattr(mlp, "gate_proj"):
        return mlp.act_fn(mlp.gate_proj(X)) * mlp.up_proj(X)
    if hasattr(mlp, "up_proj"):
        return mlp.act_fn(mlp.up_proj(X))
    return mlp.act(mlp.dense_h_to_4h(X))


# ---------------------------------------------------------------- LS común (ridge) por bloque
@torch.no_grad()
def ridge_down(H: torch.Tensor, Y: torch.Tensor, lam_rel: float, bias: bool = False):
    """Resuelve min_W ||H W^T - Y||^2 + lam ||W||^2 con lam = lam_rel * mean(diag(H^T H)).
    Acumula en float64 vía ecuaciones normales (Cholesky; si falla, lstsq). H:[T,k], Y:[T,d]."""
    if bias:
        H = torch.cat([H, torch.ones(H.shape[0], 1, device=H.device, dtype=H.dtype)], 1)
    G = torch.zeros(H.shape[1], H.shape[1], device=H.device, dtype=torch.float64)
    C = torch.zeros(H.shape[1], Y.shape[1], device=H.device, dtype=torch.float64)
    for i in range(0, H.shape[0], 8192):
        h = H[i:i + 8192].double()
        G += h.T @ h
        C += h.T @ Y[i:i + 8192].double()
    lam = lam_rel * G.diagonal().mean()
    G.diagonal().add_(lam)
    try:
        L = torch.linalg.cholesky(G)
        W = torch.cholesky_solve(C, L).T
    except RuntimeError:
        W = torch.linalg.lstsq(G, C).solution.T
    if bias:
        return W[:, :-1].contiguous(), W[:, -1].contiguous()
    return W.contiguous(), None


@torch.no_grad()
def ridge_from_stats(G: torch.Tensor, C: torch.Tensor, lam_rel: float, bias: bool = False):
    """Igual que ridge_down a partir de G = HᵀH y C = HᵀY ya acumulados (H con columna de unos si bias)."""
    G = G.clone()
    G.diagonal().add_(lam_rel * G.diagonal().mean())
    try:
        W = torch.cholesky_solve(C, torch.linalg.cholesky(G)).T
    except RuntimeError:
        W = torch.linalg.lstsq(G, C).solution.T
    if bias:
        return W[:, :-1].contiguous(), W[:, -1].contiguous()
    return W.contiguous(), None


# ---------------------------------------------------------------- poda de profundidad
def drop_layers(model, remove: list):
    """Elimina bloques completos y renumera layer_idx (necesario para la KV-cache de transformers 4.51)."""
    import torch.nn as nn
    remove = set(int(i) for i in remove)
    keep = [l for i, l in enumerate(layers(model)) if i not in remove]
    model.model.layers = nn.ModuleList(keep)
    for j, l in enumerate(keep):
        if hasattr(l, "self_attn"):
            l.self_attn.layer_idx = j
    model.config.num_hidden_layers = len(keep)
    if hasattr(model.config, "layer_types") and model.config.layer_types:
        model.config.layer_types = [t for i, t in enumerate(model.config.layer_types) if i not in remove]
    return sorted(remove)


def n_layers_for_ratio(model, ratio):
    """Nº de bloques a eliminar para quitar ~ratio de los parámetros totales."""
    total = sum(p.numel() for p in model.parameters())
    per = sum(p.numel() for p in layers(model)[0].parameters())
    return max(1, min(len(layers(model)) - 1, round(ratio * total / per)))


# ---------------------------------------------------------------- caché de búsquedas voraces anidadas
def greedy_cache(model_name: str, method: str, key: str = "order"):
    """Fichero JSON con la secuencia voraz de un método (SLEB, BlockPruner): la solución para un ratio menor es
    un prefijo de la de uno mayor (mismos datos y cómputo determinista), así que se reutiliza entre ratios."""
    import json
    from .paths import RUNS
    f = RUNS / model_name / "_cache" / f"{method}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(f.read_text()) if f.exists() else {}

    def save(d):
        f.write_text(json.dumps(d))
    return data, save


def block_frac_for_total(model, ratio, cap=0.9):
    """Para métodos cuyo ratio se aplica a los bloques (atención + FFN): fracción de los parámetros sin embeddings
    a quitar para eliminar `ratio` del total (Llama-2: x1,04; Gemma-2-2B y Pythia-410M: x1,3)."""
    c = count_params(model)
    return min(cap, ratio * c["total"] / c["non_embedding"])


def ffn_frac_for_total(model, ratio, cap=0.9):
    """Para métodos que solo podan el FFN: fracción de neuronas FFN a quitar para eliminar `ratio` del total."""
    total = sum(p.numel() for p in model.parameters())
    ffn = sum(p.numel() for l in layers(model) for p in l.mlp.parameters())
    return min(cap, ratio * total / ffn)


# ---------------------------------------------------------------- bajo rango
class LowRankLinear(nn.Module):
    """W ~ U·V como dos Linear (v: in->r sin bias, u: r->out con el bias original). Es la misma factorización
    que los módulos SVD_* de SVD-LLM/ASVD (q_u_proj(q_v_proj(x))) pero sin reimplementar la atención."""

    def __init__(self, U: torch.Tensor, V: torch.Tensor, bias=None):
        super().__init__()
        r = V.shape[0]
        self.v = nn.Linear(V.shape[1], r, bias=False, device=V.device, dtype=V.dtype)
        self.u = nn.Linear(r, U.shape[0], bias=bias is not None, device=U.device, dtype=U.dtype)
        self.v.weight.data.copy_(V)
        self.u.weight.data.copy_(U)
        if bias is not None:
            self.u.bias.data.copy_(bias)
        self.in_features, self.out_features, self.rank = V.shape[1], U.shape[0], r

    def forward(self, x):
        return self.u(self.v(x))


def set_module(root, name, new):
    parent, attr = root, name
    if "." in name:
        p, attr = name.rsplit(".", 1)
        parent = root.get_submodule(p)
    setattr(parent, attr, new)
