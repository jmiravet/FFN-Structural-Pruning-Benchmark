"""Model Folding (ICLR 2025) — repo oficial nanguoyu/model-folding-universal, ruta LLM (`weight_clustering_on_the_fly`).

Lo que se usa del código original, sin cambios de lógica:
- `weight_distance_llama_mlp`: cada neurona = [fila gate | fila up | columna down].
- `WeightClustering(use_kmeans=False)`: PCA (90 % varianza) + clustering aglomerativo (Ward) a k clústeres.
- `cluster_llama_mlp`: gate/up se promedian por clúster y las columnas de down se suman (plegado).
Sin datos de calibración ni reparación (el original indica "LLM model, no need to repair").

Cambios documentados (bench/patches/nanguoyu_model-folding-universal.patch):
- BF16 en lugar del FP16 forzado de la matriz de plegado.
- Solo-FFN con k = ancho uniforme (múltiplo de 128) en todas las capas. Se llama a las funciones de
  MLP directamente porque el recorrido del original exige clases Llama (Qwen2MLP/Qwen3MLP tienen la misma forma).
- Modo nativo no soportado: la receta LLM del repo (pr por capa en llama_2_7b_hf_recipe) pliega además la
  dimensión oculta y la atención (sin GQA) y su semántica de `pr` no es consistente (pr=1.0 -> 0 clústeres).
- Pythia (FFN GELU, sin gate): mismo descriptor de neurona sin la fila de gate ([fila up | sesgo up | columna
  down]) y mismas fórmulas de plegado (entradas y sesgo promediados por clúster, columnas de down sumadas).
- `hkmeans` y `models.resnet` (visión) se sustituyen por stubs: la ruta LLM no los usa.
"""
import sys
import time
import types

import torch

from c1bench import compat
from c1bench import model as M

INFO = {"family": "fusión", "modes": ("ffn",), "calib": False, "code": "oficial",
        "repo": "metodos/nanguoyu_model-folding-universal", "rec": False,
        "note": "k-means/aglomerativo sobre neuronas FFN y plegado (promedio entrada, suma salida), sin datos"}
REPO = "nanguoyu_model-folding-universal"


def _stubs():
    if "hkmeans" not in sys.modules:
        sys.modules["hkmeans"] = types.SimpleNamespace(HKMeans=None)
    for name in ("models", "models.resnet"):
        mod = types.ModuleType(name)
        mod.LayerNorm2d = type("LayerNorm2d", (torch.nn.Module,), {})
        mod.__path__ = []
        sys.modules[name] = mod


def prune(model, tok, splits, ratio, mode, log=print, **kw):
    path = compat.vendor(REPO)
    _stubs()
    sys.path.insert(0, str(path))
    try:
        for k in [k for k in sys.modules if k == "core" or k.startswith("core.") or k == "utils"]:
            del sys.modules[k]
        U = __import__("core.weight_clustering_utils", fromlist=["x"])
    finally:
        sys.path.remove(str(path))

    dev = next(model.parameters()).device
    glu = M.is_glu(model)
    widths, inertias = [], []
    for i, layer in enumerate(M.layers(model)):
        mlp = layer.mlp
        name = f"model.layers.{i}.mlp"
        n = M.ffn_width(mlp)
        k = M.uniform_keep_width(n, ratio)
        if not hasattr(mlp, "hidden_size"):
            mlp.hidden_size = mlp.down_proj.out_features
        mlp.intermediate_size = n
        d = mlp.hidden_size
        graph = {f"{name}_gateup": {"do_folding": True, "num_channels": n, "merge": None, "pre": None,
                                    "consistent_map": None},
                 f"{name}_down": {"do_folding": True, "num_channels": d, "pre": f"{name}_gateup",
                                  "merge": torch.eye(d, device=dev), "consistent_map": None}}   # dim. oculta intacta
        t0 = time.time()
        if glu:
            # FP32 para el clustering (el original pasa FP16 a numpy; numpy no admite BF16)
            params = {f"{name}.{s}.weight": getattr(mlp, s).weight.data.float() for s in ("gate_proj", "up_proj", "down_proj")}
            # = get_weight_merge(...) del original, sin su despacho por isinstance(LlamaMLP) (Qwen2MLP/Qwen3MLP)
            A = U.weight_distance_llama_mlp(mlp, name, graph, model, params, "output", n, dev, verbose=False)
        else:
            # GELU (Pythia): el mismo descriptor que weight_distance_llama_mlp sin gate: [fila up | sesgo up | columna down]
            params = None
            up, down = mlp.up_proj, mlp.down_proj
            A = torch.cat([up.weight.data.float(), up.bias.data.float()[:, None], down.weight.data.float().T], 1)
        merger = U.WeightClustering(n_clusters=k, n_features=A.shape[0], device=dev, normalize=False, use_kmeans=False)
        merge, inertia = merger(A)
        del A
        graph[f"{name}_gateup"]["merge"] = merge
        if glu:
            U.cluster_llama_mlp(model, graph, name, order="output", device=dev, verbose=False)
        else:
            # mismas fórmulas que cluster_llama_mlp: entradas promediadas por clúster (peso y sesgo), columnas de
            # down sumadas; el sesgo de down no cambia (merge de la dimensión oculta = identidad)
            Mg = merge.to(up.weight.dtype).to(dev)
            avg = torch.diag(1.0 / torch.diag(Mg @ Mg.T)) @ Mg
            up.weight.data = avg @ up.weight.data
            up.bias.data = avg @ up.bias.data
            down.weight.data = (Mg @ down.weight.data.T).T.contiguous()
        # las formas de los Linear cambian: dejamos los metadatos coherentes
        for s in ("gate_proj", "up_proj") if glu else ("up_proj",):
            getattr(mlp, s).out_features = k
        mlp.down_proj.in_features = k
        mlp.intermediate_size = k
        widths.append(k)
        inertias.append(float(inertia))
        log(f"  capa {i}: {n} -> {k} neuronas, inercia {inertia:.4f} ({time.time() - t0:.1f}s)")
        del graph, params, merge
        torch.cuda.empty_cache()
    return {"widths": widths, "inertia": inertias, "clustering": "PCA(0.9) + AgglomerativeClustering (ward)"}
