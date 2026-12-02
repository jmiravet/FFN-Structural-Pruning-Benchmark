"""LLM Surgeon (ICLR 2024) — repo oficial Qualcomm-AI-research/llm-surgeon (curvature.KFAC + sparsify.sparsify_model).

Receta estructurada de scripts/structured/surgeon.sh: --curvature kfac --structures row column --shots 40
--use_iad, resto por defecto (128 muestras, Fisher empírica, krank 1, kpca_iter 1, damp_g = damp_a = 0.01,
max_correlate 0, calendario lineal: en el disparo i la sparsity objetivo es i·ratio/40, con la curvatura
re-estimada en cada disparo). El bucle es el de surgeon.main() sin sus partes opcionales (LoRA, guardado,
tensorboard). El modelo se poda en FP32, como en el original (model.float()), y se evalúa en BF16.
Cambios documentados:
- Calibración: 128 x 2048 de C4 común (original: 128 x 4096 de wikitext2-train para Llama).
- Se omite la evaluación de PPL en wikitext2-test después de cada disparo (solo se registraba).
- Pythia (MLP GELU): lista de lineales como la rama OPT del repo (q/k/v/o + up/down, sin gate).
- Qwen2/Qwen3 (y Mistral/Gemma-2 desde el 2026-11-04): el código solo reconoce LlamaForCausalLM / LlamaDecoderLayer por isinstance; se amplían esas
  comprobaciones a las clases Qwen (mismas proyecciones q/k/v/o y gate/up/down; los sesgos de q/k/v de Qwen2
  los trata el propio código, que aumenta A con la columna de sesgo).
- Como en el original (device_map="auto" sobre 4 GPU), el modelo se reparte entre las GPU visibles (2 H200 por
  ejecución): los acumuladores de KFAC viven en la GPU de cada módulo (buffer_dev=None, por defecto) y en una
  sola H200 no caben (OOM); con buffer_dev="cpu" cabe pero tarda > 50 h. curvature_dev = "cpu" (por defecto).
- `ratio` = sparsity del repo: fracción de pesos de las capas lineales de los bloques que se ponen a cero
  (misma definición que Wanda/SparseGPT en el benchmark).
Las filas y columnas eliminadas no están alineadas entre capas (una fila de q_proj no implica la columna de
k_proj, etc.), así que el resultado son máscaras estructuradas: parámetros almacenados y latencia = densos.
"""
import gc
import sys

import torch
from torch.utils.data import DataLoader

from c1bench import data as D
from c1bench import model as M
from c1bench.paths import METODOS

INFO = {"family": "no estructurada (máscara de filas/columnas)", "modes": ("native",), "calib": True,
        "code": "oficial", "repo": "metodos/Qualcomm-AI-research_llm-surgeon", "rec": False,
        "note": "OBS con curvatura Kronecker (KFAC) re-estimada en 40 disparos; elimina filas y columnas y "
                "actualiza los pesos restantes"}
REPO = "Qualcomm-AI-research_llm-surgeon"


class _NullWriter:
    def add_scalar(self, *a, **k):
        pass


def prune(model, tok, splits, ratio, mode, log=print, seed=0, shots=40, nsamples=128, buffer_dev=None, **kw):
    repo = str(METODOS / REPO)
    sys.path.insert(0, repo)
    try:
        import curvature as cv
        import sparsify as sp
        from transformers import DefaultDataCollator
        from transformers import LlamaForCausalLM, Qwen2ForCausalLM, Qwen3ForCausalLM
        from transformers.models.llama.modeling_llama import LlamaDecoderLayer
        from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer
        from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer
        from transformers import MistralForCausalLM, Gemma2ForCausalLM
        from transformers.models.mistral.modeling_mistral import MistralDecoderLayer
        from transformers.models.gemma2.modeling_gemma2 import Gemma2DecoderLayer
    finally:
        sys.path.remove(repo)
    causal = (LlamaForCausalLM, Qwen2ForCausalLM, Qwen3ForCausalLM, MistralForCausalLM, Gemma2ForCausalLM,
              type(model))                                  # + la clase real (Pythia: vista c1bench/neox.py)
    cv.LlamaForCausalLM = sp.LlamaForCausalLM = causal          # isinstance(...) acepta tuplas
    cv.LlamaDecoderLayer = (LlamaDecoderLayer, Qwen2DecoderLayer, Qwen3DecoderLayer, MistralDecoderLayer, Gemma2DecoderLayer,
                            type(M.layers(model)[0]))

    get_mods = cv.get_mods

    def get_mods_gelu(layer):                               # Pythia: como la rama OPT del repo (MLP fc1/fc2 sin gate)
        if hasattr(layer, "mlp") and not hasattr(layer.mlp, "gate_proj"):
            a = layer.self_attn
            return [a.k_proj, a.q_proj, a.v_proj, a.o_proj, layer.mlp.up_proj, layer.mlp.down_proj]
        return get_mods(layer)
    cv.get_mods = get_mods_gelu
    if hasattr(sp, "get_mods"):
        sp.get_mods = get_mods_gelu

    torch.manual_seed(seed)
    trainenc = D.sparsegpt_loader(splits["calib"][:nsamples])
    model.eval()
    model.float()                                        # = surgeon.main
    n_gpu = torch.cuda.device_count()
    if n_gpu > 1:                                        # = device_map="auto" del original, repartido por igual
        from accelerate import dispatch_model, infer_auto_device_map
        per = sum(p.numel() * 4 for p in model.parameters()) / n_gpu * 1.3
        dmap = infer_auto_device_map(model, max_memory={i: int(per) for i in range(n_gpu)},
                                     no_split_module_classes=[type(model.model.layers[0]).__name__])
        assert all(isinstance(d, int) for d in dmap.values()), dmap
        model = dispatch_model(model, device_map=dmap)
        log(f"  modelo repartido en {n_gpu} GPU")
    model.config.use_cache = False
    for shot_i in range(1, shots + 1):
        loader = DataLoader(trainenc, shuffle=True, batch_size=1, num_workers=4, collate_fn=DefaultDataCollator)
        torch.cuda.empty_cache()
        curvature = cv.KFAC(model, loader, 0, 1, use_iad=True, nsamples=nsamples, kpca_iter=1, max_outgrad=0.0,
                            dev="cuda", writer=_NullWriter(), shot_i=shot_i, diagonal=False, buffer_dev=buffer_dev,
                            curvature_dev="cpu", save_curvature=0, double=False)
        if not curvature.isfinite():
            raise ValueError("Found non-finite value in curvature.")
        shot_sparsity = shot_i * ratio / shots
        sp.sparsify_model(model, shot_sparsity, ["row", "column"], curvature, False, 1.0, 0, 0.01, 0.01,
                          False, False, False, False, False, False)
        curvature.free()
        del curvature, loader
        gc.collect()
        log(f"  disparo {shot_i}/{shots}: sparsity objetivo {shot_sparsity:.4f}")
    if n_gpu > 1:
        from accelerate.hooks import remove_hook_from_submodules
        remove_hook_from_submodules(model)
        model.to("cuda:0")
    model.to(torch.bfloat16)
    for p in model.parameters():
        p.requires_grad_(False)
    lin = [m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and "lm_head" not in n]
    z = sum((m.weight == 0).sum().item() for m in lin)
    n = sum(m.weight.numel() for m in lin)
    return {"unstructured": True, "structured_masks": "row/column", "linear_sparsity": z / n, "shots": shots,
            "nonzero_params": sum(p.count_nonzero().item() for p in model.parameters()), "model": model}
