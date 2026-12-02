"""SliceGPT (ICLR 2024) — repo oficial microsoft/TransformerCompression (src/slicegpt).

Flujo idéntico a experiments/run_slicegpt.py: replace_layers -> fuse_modules -> rotate_and_slice con
ConstSlicingScheduler, final_orientation="random", round_interval=8, calibración por lotes de 16.
Cambios documentados (bench/patches/microsoft_TransformerCompression.patch y este fichero):
- La capa comprimida se adapta a transformers 4.51 (position_embeddings; la atención devuelve 2 valores).
- Qwen2/Qwen3 usan el adaptador de Llama con sus propias clases de capa/norma (misma estructura de bloque;
  los sesgos de q/k/v y q_norm/k_norm no se ven afectados por rotar la entrada).
- Calibración: los 128 x 2048 de C4 comunes (el original: wikitext2 por defecto).
- BF16 (el original FP16). rotary_emb se mueve a la GPU para capturar las entradas de la capa 0
  (el original deja el modelo en CPU y solo sube los embeddings).
- `sparsity` (fracción de d que se corta) se elige para quitar la fracción pedida de parámetros TOTALES,
  contando las matrices Q (k x k) de los atajos, que lm_head no se recorta (scheduler por defecto) y que
  se desata si estaba atada.
- Qwen3: q_norm/k_norm (RMSNorm sobre head_dim) se excluyen del reemplazo por RMSN(d) de fuse_modules
  (el original no contempla normas por cabeza; sin esto el modelo colapsa, PPL > 1e5).
- Gemma-2 no es aplicable (INFO["skip_models"]): las normas tras cada sub-bloque rompen la invariancia
  computacional en la que se basa el método (no se pueden absorber en la rotación).
- Pythia (GPT-NeoX, bloques paralelos): adaptador propio sobre el de Phi-2 del repo (rotate_and_slice_parallel);
  las dos LayerNorm del bloque se funden cada una en sus lineales (ln1 -> q/k/v, ln2 -> up) y quedan como la misma
  RMSN; un solo atajo por bloque en el cálculo de la sparsity.
Familia: proyección de la dimensión oculta (no elimina neuronas FFN) -> solo tabla nativa.
"""
import sys

import torch

from c1bench import compat
from c1bench import model as M

INFO = {"family": "proyección (dimensión oculta)", "modes": ("native",), "calib": True, "code": "oficial",
        "repo": "metodos/microsoft_TransformerCompression", "rec": False,
        "skip_models": {"gemma2-2b": "Gemma-2 normaliza también la salida de atención y MLP antes del residuo "
                                     "(post_attention/post_feedforward_layernorm): sin invariancia computacional"},
        "note": "rotación PCA por bloque (invariancia computacional) y recorte de filas/columnas de d"}
REPO = "microsoft_TransformerCompression"


def _adapter(sg, model):
    from slicegpt.adapters.llama_adapter import CompressedLlamaDecoderLayer, LlamaModelAdapter
    layer_cls = type(M.layers(model)[0])
    norm_cls = type(model.model.norm)
    cfg_cls = type(model.config)
    comp = type("Compressed" + layer_cls.__name__, (layer_cls,), {"forward": CompressedLlamaDecoderLayer.forward})

    class Adapter(LlamaModelAdapter):
        config_type = property(lambda self: cfg_cls)
        original_layer_type = property(lambda self: layer_cls)
        original_layer_norm_type = property(lambda self: norm_cls)
        compressed_layer_type = property(lambda self: comp)

    return Adapter(model)


def _neox_adapter(sg, model):
    """Pythia (GPT-NeoX, vista c1bench/neox.py): bloques paralelos x + attn(ln1(x)) + mlp(ln2(x)) como Phi-2, cuyo
    adaptador del repo usa rotate_and_slice_parallel; GPT-NeoX tiene dos LayerNorm por bloque (Phi-2 una), ver _fuse_neox."""
    import torch.nn as nn
    from c1bench.neox import NeoXLayer
    from slicegpt.adapters.phi2_adapter import Phi2LayerAdapter, Phi2ModelAdapter

    class Compressed(NeoXLayer):
        def forward(self, hidden_states, attention_mask=None, position_embeddings=None, output_attentions=False, **kw):
            # = CompressedPhiDecoderLayer: x·Q + attn(ln1(x)) + mlp(ln2(x)) (el residuo se rota y recorta con Q)
            a, w = self.self_attn(self.input_layernorm(hidden_states), attention_mask=attention_mask,
                                  position_embeddings=position_embeddings, output_attentions=output_attentions, **kw)
            m = self.mlp(self.post_attention_layernorm(hidden_states))
            r = hidden_states if self.attn_shortcut_Q is None else torch.matmul(hidden_states, self.attn_shortcut_Q)
            return (r + a + m, w) if output_attentions else (r + a + m,)

    class LayerAd(Phi2LayerAdapter):
        get_second_layernorm = lambda self: self.layer.post_attention_layernorm
        get_attention_output = lambda self: self.layer.self_attn.o_proj
        get_mlp_inputs = lambda self: [self.layer.mlp.up_proj]
        get_mlp_output = lambda self: self.layer.mlp.down_proj

    class Adapter(Phi2ModelAdapter):
        config_type = property(lambda self: type(model.config))
        original_layer_type = property(lambda self: NeoXLayer)
        original_layer_norm_type = property(lambda self: nn.LayerNorm)
        layer_adapter_type = property(lambda self: LayerAd)
        compressed_layer_type = property(lambda self: Compressed)
        seqlen = property(lambda self: 2048)
        get_pre_head_layernorm = lambda self: self.model.model.norm

        def convert_layer_to_compressed(self, layer, layer_idx):
            layer.__class__ = Compressed                  # mismos módulos y pesos (la vista no se construye desde config)
            return layer

    return Adapter(model)


def _fuse_neox(ad, lf):
    """= layernorm_fusion.fuse_modules con dos LayerNorm por bloque paralelo: ln1 se funde en q/k/v y ln2 en up (el
    original de Phi-2 funde su única norma en ambos). Tras restar la media del flujo residual, las dos normas se
    reducen a la misma RMSN(x), así que el bloque es exactamente el que rotate_and_slice_parallel espera."""
    import torch.nn as nn
    from slicegpt.modules import RMSN
    head = ad.get_lm_head()
    head.weight = nn.Parameter(head.weight.clone())
    for W in ad.get_embeddings():
        W_ = W.weight.data.double()
        W.weight.data = (W_ - W_.mean(dim=-1, keepdim=True)).to(W.weight.data.dtype)
    for la in ad.get_layers():
        lf.fuse_ln_linear(la.get_first_layernorm(), la.get_attention_inputs())
        lf.fuse_ln_linear(la.get_second_layernorm(), la.get_mlp_inputs())
        lf.bake_mean_into_linear(la.get_attention_output())
        lf.bake_mean_into_linear(la.get_mlp_output())
    lf.fuse_ln_linear(ad.get_pre_head_layernorm(), [ad.get_lm_head()])
    lf.replace_modules(ad.model, nn.LayerNorm, lambda _: RMSN(ad.hidden_size), replace_layers=False)


def _sparsity_for(model, target, rint=8):
    """sparsity s de d tal que los parámetros finales ~ (1-target)·total. Con ConstSlicingScheduler (por defecto)
    SliceGPT NO recorta lm_head (la última capa vuelve a d), fuse_modules desata lm_head si estaba atado y añade
    dos matrices de atajo k x k por bloque."""
    d = model.config.hidden_size
    L = len(M.layers(model))
    T = sum(p.numel() for p in model.parameters())
    E = model.model.embed_tokens.weight.numel()
    tied = model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    H = model.lm_head.weight.numel()
    B = T - E - (0 if tied else H)                     # bloques + normas
    best = None
    shortcuts = 1 if getattr(model.config, "use_parallel_residual", False) else 2    # bloques paralelos: un atajo
    for k in range(rint, d, rint):                       # k = nueva dimensión oculta
        f = k / d
        new = E * f + H + B * f + shortcuts * L * k * k
        err = abs(new - (1 - target) * T)
        if best is None or err < best[0]:
            best = (err, k)
    return 1 - best[1] / d, best[1]


def prune(model, tok, splits, ratio, mode, log=print, **kw):
    path = compat.vendor(REPO) / "src"
    for k in [k for k in sys.modules if k == "slicegpt" or k.startswith("slicegpt.")]:
        del sys.modules[k]
    sys.path.insert(0, str(path))
    import slicegpt
    from slicegpt import layernorm_fusion, rotate
    from slicegpt.config import config as sg_config
    from slicegpt.slicing_scheduler import ConstSlicingScheduler

    sparsity, new_dim = _sparsity_for(model, ratio)
    if kw.get("new_dim"):                                # diagnóstico: dimensión fija
        new_dim = int(kw["new_dim"]); sparsity = 1 - new_dim / model.config.hidden_size
    sg_config.device = torch.device("cuda")
    sg_config.dtype = model.dtype
    model.config.torch_dtype = model.dtype
    model.to("cpu")
    model.model.rotary_emb.to("cuda")
    neox = model.config.model_type == "gpt_neox"
    ad = (_neox_adapter if neox else _adapter)(slicegpt, model)
    loader = [{"input_ids": splits["calib"][i:i + 16], "attention_mask": torch.ones_like(splits["calib"][i:i + 16])}
              for i in range(0, splits["calib"].shape[0], 16)]
    layernorm_fusion.replace_layers(ad)
    # Qwen3: q_norm/k_norm son de la misma clase que las RMSNorm del bloque pero actúan sobre head_dim y no se
    # pueden fusionar; el original las sustituiría por RMSN(d) sin pesos (colapso). Se excluyen del reemplazo.
    orig_replace = layernorm_fusion.replace_modules

    def replace_skip_head_norms(root, type_to_replace, factory, replace_layers):
        if replace_layers:
            return orig_replace(root, type_to_replace, factory, replace_layers)
        for name, module in root.named_children():
            if name in ("q_norm", "k_norm"):
                continue
            if isinstance(module, type_to_replace):
                setattr(root, name, factory(module))
            elif len(list(module.children())) > 0:
                replace_skip_head_norms(module, type_to_replace, factory, replace_layers)

    layernorm_fusion.replace_modules = replace_skip_head_norms
    try:
        _fuse_neox(ad, layernorm_fusion) if neox else layernorm_fusion.fuse_modules(ad)
    finally:
        layernorm_fusion.replace_modules = orig_replace
    log(f"SliceGPT: d {model.config.hidden_size} -> {new_dim} (sparsity {sparsity:.4f})")
    rotate.rotate_and_slice(ad, loader, ConstSlicingScheduler(new_dim), final_orientation="random")
    model.to("cuda")
    sys.path.remove(str(path))
    return {"sparsity": sparsity, "new_hidden": new_dim, "final_orientation": "random", "round_interval": 8}
