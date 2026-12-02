"""GRASPrune (ACL 2026) — repo oficial ZiY-Wang/GRASPrune (pipeline.run_pruning_pipeline).

Se ejecutan en memoria y en el mismo orden los pasos de run_pruning_pipeline: attach_pruning_gates ->
train_gates -> apply_final_hard_masks -> export_pruning_metadata -> train_rescale -> materialize_all_pruning,
con los hiperparámetros por defecto (epochs=4, lr=1e-2, tau=1.5, gate_init=0, 512 secuencias de 512 tokens,
rescale 512 muestras/1 época/lr 1e-2/alpha 0.5, seed 42).
Cambios documentados:
- Datos: las 512 secuencias de 512 tokens salen de cortar la calibración común (128 x 2048 de C4) en lugar de
  wikitext2-train; el reescalado usa los documentos de validación C4 (512 x 512) en lugar de wikitext2-validation.
- keep_ratio (presupuesto estructural sobre FFN + grupos KV) se fija para eliminar `ratio` de los parámetros
  totales. Reparto global no uniforme por diseño -> solo tabla nativa.
- Pythia (GELU, MHA): rama de envoltorio del repo para la atención, puerta GELU equivalente para el FFN, coste del
  grupo KV con neuronas de 2 matrices y materialización en memoria (el reconstructor solo conoce Llama/Qwen).
"""
import tempfile

import torch
from torch.utils.data import DataLoader

from c1bench import compat
from c1bench import data as D
from c1bench import model as M
from c1bench.paths import METODOS, SCRATCH

INFO = {"family": "eliminación (FFN + grupos KV)", "modes": ("native",), "calib": True, "code": "oficial",
        "repo": "metodos/ZiY-Wang_GRASPrune", "rec": False,
        "note": "puertas globales con presupuesto (STE proyectado) + reescalado de compensación"}
REPO = "ZiY-Wang_GRASPrune"


def _gelu_gate(gates):
    """Puerta de neuronas para un FFN GELU (Pythia): = LlamaMLPGate con inter = act(up(x)) en lugar de
    act(gate(x))·up(x); misma puntuación, máscaras, reescalado y materialización (sin gate_proj)."""
    import torch.nn as nn

    class GeluMLPGate(gates.LlamaMLPGate):
        def __init__(self, cfg, src, gate_init, tau, device):
            nn.Module.__init__(self)
            self.hidden_size, self.intermediate_size = src.up_proj.in_features, src.up_proj.out_features
            self.act_fn, self.tau = src.act_fn, tau
            self.up_proj, self.down_proj = src.up_proj, src.down_proj
            for prm in list(self.up_proj.parameters()) + list(self.down_proj.parameters()):
                prm.requires_grad_(False)
            self.gate_score = nn.Parameter(torch.full((self.intermediate_size,), gate_init, device=device))

        def forward(self, x):
            inter = self.act_fn(self.up_proj(x))
            dt = inter.dtype
            if getattr(self, "_rescale_mode", False) and hasattr(self, "eval_keep_mask"):
                z = self.eval_keep_mask.to(dt).view(1, 1, -1) * (
                    1.0 + getattr(self, "rescale_alpha", 0.5) * torch.tanh(self.gate_score.to(dt)).view(1, 1, -1))
            elif self.training and hasattr(self, "_batch_mask"):
                soft = torch.sigmoid(self.gate_score / self.tau).to(dt).view(1, 1, -1)
                z = self._batch_mask.to(dt) + (soft - soft.detach())
            elif hasattr(self, "eval_keep_mask"):
                z = self.eval_keep_mask.to(dt).view(1, 1, -1)
            else:
                z = torch.sigmoid(self.gate_score / self.tau).to(dt).view(1, 1, -1)
            return self.down_proj(inter * z)

        def materialize_pruning(self):
            self.gate_proj = nn.Linear(1, self.intermediate_size, bias=False, device=self.up_proj.weight.device)
            gates.LlamaMLPGate.materialize_pruning(self)   # mismo recorte (gate_proj es un marcador que se descarta)
            del self.gate_proj

    return GeluMLPGate


def prune(model, tok, splits, ratio, mode, log=print, **kw):
    pipe = compat.import_from(METODOS / REPO, "pipeline")
    import sys
    cfg_mod = sys.modules["config"]
    ls = M.layers(model)
    blocks = sum(p.numel() for l in ls for m in (l.self_attn, l.mlp) for p in m.parameters())
    total = sum(p.numel() for p in model.parameters())
    keep = max(0.05, 1 - ratio * total / blocks)
    # rama "llama" = atención reescrita al estilo Llama; rama "qwen" = envoltorio con hooks sobre la atención original.
    # Gemma-2 usa la rama "qwen" (la reescrita perdería el softcapping de logits); Mistral, la de Llama (misma atención).
    # Pythia (GPT-NeoX, vista c1bench/neox.py): rama "qwen" (envoltorio sobre la atención original, que conserva el RoPE
    # parcial) con una puerta GELU para el FFN, y el coste de un grupo KV relativo a una neurona de 2 matrices (no 3).
    neox = model.config.model_type == "gpt_neox"
    fam = "qwen" if neox or any(f in model.config.model_type for f in ("qwen", "gemma")) else "llama"
    if neox:
        gates = sys.modules["gates"]
        gates.QwenMLPGate = _gelu_gate(gates)
        if not hasattr(model.config, "num_key_value_heads"):
            model.config.num_key_value_heads = model.config.num_attention_heads   # MHA
        cost = pipe.compute_attention_group_cost
        pipe.compute_attention_group_cost = lambda c, device: cost(c, device) * 3.0 / 2.0
    out = tempfile.mkdtemp(prefix="grasprune_", dir=str(SCRATCH))
    cfg = cfg_mod.PruningConfig(model_id=str(model.name_or_path), model_family=fam, dtype=model.dtype, device="cuda",
                                keep_ratio=keep, output_dir=out, run_acc_eval=False, run_ppl_eval=False)
    bos = D.split_bos(splits)                             # Gemma-2: cada bloque de 512 empieza por BOS
    blocks512 = D.with_bos(splits["calib"].reshape(-1, 512), bos)[: cfg.num_samples]
    data = [{"input_ids": r, "attention_mask": torch.ones_like(r)} for r in blocks512]
    pipe.build_train_dataloader = lambda tokenizer, config: DataLoader(data, batch_size=config.batch_size, shuffle=True)
    valid512 = D.with_bos(splits["valid"].reshape(-1, 512), bos)

    class _ValidBlocks(torch.utils.data.Dataset):          # train_rescale usa wikitext2-validation -> validación C4
        def __init__(self, *a, **k):
            pass

        def __len__(self):
            return valid512.shape[0]

        def __getitem__(self, i):
            return {"input_ids": valid512[i], "attention_mask": torch.ones_like(valid512[i])}

    pipe.load_text_dataset = lambda *a, **k: None
    pipe.TokenBlockDataset = _ValidBlocks
    pipe.set_seed(cfg.seed)
    model.config.use_cache = False
    pipe.attach_pruning_gates(model, gate_init=cfg.gate_init, tau=cfg.tau, device=cfg.device, model_family=fam)
    pipe.train_gates(model, tok, cfg)
    pipe.apply_final_hard_masks(model, cfg)
    pipe.summarize_pruning_masks(model, cfg)
    meta = pipe.export_pruning_metadata(model, cfg)
    pipe.train_rescale(model, tok, cfg)
    pipe.materialize_all_pruning(model)
    if neox:
        # el reconstructor del repo (load_pruned_model) solo conoce los nombres Llama/Qwen: se materializa en memoria
        # (atención: el módulo original ya recortado; FFN: up/down recortados en una MLP de la vista)
        from types import SimpleNamespace
        from c1bench.neox import NeoXMLP
        for l in ls:
            g = l.mlp
            l.mlp = NeoXMLP(SimpleNamespace(dense_h_to_4h=g.up_proj, dense_4h_to_h=g.down_proj, act=g.act_fn))
            a = l.self_attn
            a.num_heads = a.num_key_value_heads = a.q_proj.out_features // a.head_dim
        pipe.compute_attention_group_cost = cost
        for p in model.parameters():
            p.requires_grad_(False)
        return {"model": model, "keep_ratio": keep, "grasprune_meta": meta}
    # Como run_pruning_pipeline: se exporta el state_dict podado y se reconstruye un modelo limpio con
    # rebuild.load_pruned_model (el objeto en memoria conserva módulos de puerta a medio desmontar).
    import json
    pipe.export_pruned_state_dict_safetensors(model, cfg.pruned_state_dict_path)
    with open(cfg.pruned_meta_path, "w") as f:
        json.dump(meta, f)
    del model
    torch.cuda.empty_cache()
    new, _, _ = pipe.load_pruned_model(model_id=cfg.model_id, state_dict_path=cfg.pruned_state_dict_path,
                                       meta_path=cfg.pruned_meta_path, torch_dtype=cfg.dtype, device="cuda",
                                       use_fast_tokenizer=True, trust_remote_code=False, hf_token=None,
                                       local_only=True)
    new.eval()
    for p in new.parameters():
        p.requires_grad_(False)
    return {"model": new, "keep_ratio": keep, "grasprune_meta": meta}
