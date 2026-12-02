"""La vista estilo Llama de GPT-NeoX (c1bench/neox.py) da los mismos logits y la misma generación que el original.
  python tests/test_neox_view.py [ruta_modelo]   (sin ruta: GPT-NeoX aleatorio pequeño en CPU)"""
import copy
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transformers import AutoModelForCausalLM, GPTNeoXConfig, GPTNeoXForCausalLM

from c1bench.neox import to_view

torch.manual_seed(0)
if len(sys.argv) > 1:
    ref = AutoModelForCausalLM.from_pretrained(sys.argv[1], torch_dtype=torch.float32)
else:
    ref = GPTNeoXForCausalLM(GPTNeoXConfig(vocab_size=100, hidden_size=64, intermediate_size=256, num_hidden_layers=3,
                                           num_attention_heads=4, rotary_pct=0.25))
for m in ref.modules():
    if isinstance(m, torch.nn.LayerNorm):
        m.weight.data.normal_()
        m.bias.data.normal_()
ref.eval()
for impl in ("eager", "sdpa"):
    ref.config._attn_implementation = impl
    view = to_view(copy.deepcopy(ref)).eval()
    x = torch.randint(0, ref.config.vocab_size, (2, 24))
    with torch.no_grad():
        d = (view(x).logits - ref(x).logits).abs().max().item()
        g1 = ref.generate(x[:1, :8], max_new_tokens=12, do_sample=False)
        g2 = view.generate(x[:1, :8], max_new_tokens=12, do_sample=False)
    assert view.model.layers[0].self_attn.q_proj.out_features == ref.config.hidden_size
    assert view.lm_head is view.embed_out and view.model.embed_tokens is view.gpt_neox.embed_in
    print(f"{impl}: max |Δlogits| = {d:.2e}, generación idéntica = {torch.equal(g1, g2)}")
    assert d < 1e-4 and torch.equal(g1, g2)
print("OK")
