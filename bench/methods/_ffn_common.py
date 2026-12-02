"""Piezas compartidas por los controles propios (survey.md §7: magnitud; magnitud + LS)."""
import torch

from c1bench import model as M


@torch.no_grad()
def magnitude_scores(mlp) -> torch.Tensor:
    """Puntuación de cada neurona FFN = norma L2 de todos sus pesos (filas de gate/up + columna de down)."""
    ins, out = M.ffn_in_out(mlp)
    s = sum(l.weight.float().pow(2).sum(1) for l in ins) + out.weight.float().pow(2).sum(0)
    return s.sqrt()


def keep_topk(scores: torch.Tensor, k: int) -> torch.Tensor:
    return scores.topk(k).indices.sort().values


LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1)        # rejilla de λ relativa a mean(diag(HᵀH)), común a todos los reajustes LS


@torch.no_grad()
def _stats(mlp, ref, X, k, bias, chunk: int = 16384):
    """HᵀH, HᵀY e ||Y||² (FP64) acumulados por bloques de tokens; H = activación intermedia de `mlp`
    (columnas k), Y = salida del MLP de referencia (denso) para la misma entrada X."""
    G = C = None
    yy = 0.0
    for i in range(0, X.shape[0], chunk):
        x = X[i:i + chunk]
        h = M.ffn_hidden(mlp, x)
        if k is not None:
            h = h[:, k]
        if bias:
            h = torch.cat([h, torch.ones(h.shape[0], 1, device=h.device, dtype=h.dtype)], 1)
        y = ref(x).double()
        h = h.double()
        G = h.T @ h if G is None else G.add_(h.T @ h)
        C = h.T @ y if C is None else C.add_(h.T @ y)
        yy += y.pow(2).sum().item()
        del h, y
    return G, C, yy


@torch.no_grad()
def sequential_ls(model, splits, keeps: list, lambdas=LAMBDAS, bs: int = 8, log=print, dense_mlps=None,
                  lam_mult: float = 1.0, calib_key: str = "calib"):
    """Poda las neuronas de `keeps[i]` en cada capa y reajusta down_proj por ridge, bloque a bloque.

    Entrada de cada bloque = salida del bloque anterior ya comprimido (calibración y validación).
    Objetivo = salida del MLP original para esa misma entrada. λ se elige por capa con el error de
    reconstrucción sobre los 128 documentos de validación (nunca con tareas finales).

    LS común (todo.md §1): keeps[i] = None deja el MLP de la capa como está (p. ej. neuronas plegadas de Model
    Folding) y solo reajusta down_proj; dense_mlps[i] = MLP denso de referencia cuando el de la capa ya no lo es.
    lam_mult multiplica el λ elegido (diagnóstico de PTB, todo.md §2); calib_key elige los datos de calibración."""
    ls = M.layers(model)
    cal, kw = M.capture_layer_inputs(model, splits[calib_key])
    val, _ = M.capture_layer_inputs(model, splits["valid"])
    chosen = []
    for i, layer in enumerate(ls):
        Xc, _ = M.mlp_io(layer, cal, kw, bs)
        Xv, _ = M.mlp_io(layer, val, kw, bs)
        mlp = layer.mlp
        _, down = M.ffn_in_out(mlp)
        ref = mlp if dense_mlps is None else dense_mlps[i].to(Xc.device)
        k = keeps[i].to(Xc.device) if keeps[i] is not None else None
        has_b = down.bias is not None
        # Estadísticos por bloques (memoria acotada en H100): G = HᵀH, C = HᵀY (H con columna de unos si hay bias)
        Gc, Cc, _ = _stats(mlp, ref, Xc, k, has_b)
        Gv, Cv, yy = _stats(mlp, ref, Xv, k, has_b)
        nv = Xv.shape[0] * down.out_features
        if dense_mlps is not None:
            dense_mlps[i].to("cpu")

        def val_mse(W, b):                               # ||H W^T + b - Y||^2 / n en forma cerrada
            Wa = torch.cat([W, b[:, None]], 1) if b is not None else W
            return ((Wa @ Gv * Wa).sum() - 2 * (Wa * Cv.T).sum() + yy).item() / nv
        best = None
        for lam in lambdas:
            W, b = M.ridge_from_stats(Gc, Cc, lam, bias=has_b)
            err = val_mse(W, b)
            if best is None or err < best[0]:
                best = (err, lam, W, b)
        if lam_mult != 1.0:                              # mismo λ elegido, escalado (todo.md §2)
            W, b = M.ridge_from_stats(Gc, Cc, best[1] * lam_mult, bias=has_b)
            best = (val_mse(W, b), best[1] * lam_mult, W, b)
        Wd = (down.weight if k is None else down.weight[:, k]).double()
        base_err = val_mse(Wd, down.bias.double() if has_b else None)
        del Gc, Cc, Gv, Cv
        if k is not None:
            M.prune_ffn(mlp, k, down_weight=best[2].to(down.weight.dtype),
                        down_bias=None if best[3] is None else best[3].to(down.weight.dtype))
        else:
            down.weight.data.copy_(best[2].to(down.weight.dtype))
            if best[3] is not None:
                down.bias.data.copy_(best[3].to(down.weight.dtype))
        chosen.append({"layer": i, "lambda_rel": best[1], "val_mse_ls": best[0], "val_mse_noLS": base_err})
        log(f"  capa {i}: λ={best[1]:g}  mse sin LS={base_err:.3e}  con LS={best[0]:.3e}")
        cal = M.layer_forward(layer, cal, kw, bs)        # propagar con el bloque ya comprimido
        val = M.layer_forward(layer, val, kw, bs)
        del Xc, Xv, ref
        torch.cuda.empty_cache()
    return chosen
