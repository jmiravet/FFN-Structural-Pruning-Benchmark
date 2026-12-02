"""Vista "estilo Llama" exacta de GPT-NeoX (Pythia) para que los métodos del benchmark usen los mismos nombres.

Cambia solo la organización de los pesos, no el cálculo:
- query_key_value (fusionada, filas por cabeza [q|k|v]) -> q_proj, k_proj, v_proj (con sesgo); dense -> o_proj.
- mlp.dense_h_to_4h -> mlp.up_proj, mlp.dense_4h_to_h -> mlp.down_proj, mlp.act -> mlp.act_fn (no hay gate_proj:
  el FFN es GELU, no GLU; los nombres antiguos siguen accesibles como alias).
- attention -> self_attn; model.model = gpt_neox, model.lm_head = embed_out, embed_tokens = embed_in, norm = final_layer_norm.
Se conservan el residuo paralelo (x + attn(ln1(x)) + mlp(ln2(x))), las LayerNorm con sesgo y el RoPE parcial (25 %).
tests/test_neox_view.py comprueba que los logits (y la generación con caché) son idénticos al modelo original.
"""
import torch
import torch.nn as nn
from transformers.models.gpt_neox import modeling_gpt_neox as G


class NeoXAttention(nn.Module):
    def __init__(self, src: G.GPTNeoXAttention):
        super().__init__()
        c = src.config
        self.config = c
        self.layer_idx = src.layer_idx
        self.head_dim = src.head_size
        self.num_heads = c.num_attention_heads
        self.num_key_value_heads = c.num_attention_heads
        self.num_key_value_groups = 1
        self.rotary_ndims = src.rotary_ndims
        self.scaling = src.scaling
        self.attention_dropout = src.attention_dropout
        self.is_causal = True
        H, hd, d = self.num_heads, self.head_dim, c.hidden_size
        W = src.query_key_value.weight.data.view(H, 3, hd, d)
        b = src.query_key_value.bias.data.view(H, 3, hd) if src.query_key_value.bias is not None else None
        for i, n in enumerate(("q_proj", "k_proj", "v_proj")):
            lin = nn.Linear(d, H * hd, bias=b is not None, device=W.device, dtype=W.dtype)
            lin.weight.data.copy_(W[:, i].reshape(H * hd, d))
            if b is not None:
                lin.bias.data.copy_(b[:, i].reshape(-1))
            setattr(self, n, lin)
        self.o_proj = src.dense

    def forward(self, hidden_states, attention_mask=None, position_embeddings=None, layer_past=None,
                past_key_value=None, cache_position=None, head_mask=None, output_attentions=False, **kwargs):
        shape = (*hidden_states.shape[:-1], -1, self.head_dim)
        q = self.q_proj(hidden_states).view(shape).transpose(1, 2)
        k = self.k_proj(hidden_states).view(shape).transpose(1, 2)
        v = self.v_proj(hidden_states).view(shape).transpose(1, 2)
        cos, sin = position_embeddings
        q, k = G.apply_rotary_pos_emb(q, k, cos, sin)
        cache = layer_past if layer_past is not None else past_key_value
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx, {"sin": sin, "cos": cos, "partial_rotation_size": self.rotary_ndims,
                                                       "cache_position": cache_position})
        impl = self.config._attn_implementation
        if output_attentions or head_mask is not None or impl == "eager":
            fn = G.eager_attention_forward
        else:
            fn = G.ALL_ATTENTION_FUNCTIONS[impl]
        kwargs.pop("position_ids", None)
        kwargs.pop("use_cache", None)
        out, w = fn(self, q, k, v, attention_mask, scaling=self.scaling,
                    dropout=0.0 if not self.training else self.attention_dropout, head_mask=head_mask, **kwargs)
        out = out.reshape(*hidden_states.shape[:-1], -1).contiguous()
        return self.o_proj(out), w


class NeoXMLP(nn.Module):
    def __init__(self, src: G.GPTNeoXMLP):
        super().__init__()
        self.up_proj = src.dense_h_to_4h
        self.down_proj = src.dense_4h_to_h
        self.act_fn = src.act
        self.intermediate_size = self.up_proj.out_features
        self.hidden_size = self.up_proj.in_features

    dense_h_to_4h = property(lambda self: self.up_proj)
    dense_4h_to_h = property(lambda self: self.down_proj)
    act = property(lambda self: self.act_fn)
    fc1 = property(lambda self: self.up_proj)            # nombres de Phi (rama GELU de PruneNet)
    fc2 = property(lambda self: self.down_proj)

    def forward(self, x):
        return self.down_proj(self.act_fn(self.up_proj(x)))


class NeoXLayer(nn.Module):
    def __init__(self, src: G.GPTNeoXLayer):
        super().__init__()
        self.use_parallel_residual = src.use_parallel_residual
        self.input_layernorm = src.input_layernorm
        self.post_attention_layernorm = src.post_attention_layernorm
        self.self_attn = NeoXAttention(src.attention)
        self.mlp = NeoXMLP(src.mlp)

    attention = property(lambda self: self.self_attn)

    def forward(self, hidden_states, attention_mask=None, position_ids=None, position_embeddings=None,
                layer_past=None, past_key_value=None, use_cache=False, output_attentions=False, cache_position=None,
                head_mask=None, **kwargs):
        a, w = (self.self_attn(self.input_layernorm(hidden_states), attention_mask=attention_mask,
                               position_embeddings=position_embeddings, layer_past=layer_past,
                               past_key_value=past_key_value, cache_position=cache_position, head_mask=head_mask,
                               output_attentions=output_attentions, **kwargs)
                if self.self_attn is not None else (0, None))
        if self.use_parallel_residual:
            m = self.mlp(self.post_attention_layernorm(hidden_states)) if self.mlp is not None else 0
            hidden_states = hidden_states + a + m
        else:
            hidden_states = hidden_states + a
            if self.mlp is not None:
                hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return (hidden_states, w) if output_attentions else (hidden_states,)


_ALIASES_MODEL = {"embed_tokens": "embed_in", "norm": "final_layer_norm"}
_ALIASES_LM = {"lm_head": "embed_out"}


def _aliased(cls, aliases, extra=None):
    ns = {n: property(lambda self, t=t: getattr(self, t)) for n, t in aliases.items()}
    ns.update(extra or {})

    def __setattr__(self, name, value):
        nn.Module.__setattr__(self, aliases.get(name, name), value)
    ns["__setattr__"] = __setattr__
    return type(cls.__name__ + "View", (cls,), ns)


def to_view(model):
    """Convierte in situ un GPTNeoXForCausalLM en la vista (mismos tensores para LN, o_proj, MLP y embeddings)."""
    base = model.gpt_neox
    for i, l in enumerate(base.layers):
        base.layers[i] = NeoXLayer(l)
    base.__class__ = _aliased(type(base), _ALIASES_MODEL)
    model.__class__ = _aliased(type(model), _ALIASES_LM, {"model": property(lambda self: self.gpt_neox)})
    return model


def unview(model):
    """Quita las clases de la vista (creadas con type(), pickle no las encuentra) para torch.save; reapply_view las
    vuelve a poner. Las capas NeoXLayer sí se guardan tal cual."""
    model.gpt_neox.__class__ = type(model.gpt_neox).__mro__[1]
    model.__class__ = type(model).__mro__[1]


def reapply_view(model):
    base = model.gpt_neox
    base.__class__ = _aliased(type(base), _ALIASES_MODEL)
    model.__class__ = _aliased(type(model), _ALIASES_LM, {"model": property(lambda self: self.gpt_neox)})
    return model
