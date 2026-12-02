"""Bonsai (preprint 2024) — repo oficial ldery/Bonsai (main.py + lib/modelling_llama_mod.py).

Se usan sin cambios investigate_score_based_mask y prune_model, y el bucle de main(): rondas de prune_frac=0.05
hasta la sparsity objetivo (tol 0.02, recorte de la última ronda), 200 máscaras por ronda, 32 muestras,
prior de Wanda, modelo lineal "global" con los hiperparámetros por defecto (sm_reg_weight [1e2,1e-4,0],
sm_lr_factor [100,10,1,0.1], sm_bsz [32,64,128], 50 épocas, l1).
Entorno c1_legacy (el modelo es la clase LlamaForCausalLM modificada del repo, escrita para transformers 4.28;
solo Llama MHA).
Cambios documentados:
- Datos: get_loaders devuelve 32 secuencias de la calibración común de C4 elegidas con la semilla de cada ronda
  (el original: 32 ventanas de wikitext2-train de longitud = contexto del modelo, 4096 en Llama-2).
  model.seqlen = 2048.
- Poda en FP16 (las máscaras del repo son .half()); el modelo podado se pasa a BF16 para evaluarlo.
- wandb se sustituye por un registro nulo y se omite la evaluación en wikitext2-test de cada ronda (solo log).
- La sparsity de Bonsai se mide sobre parámetros sin embeddings ni cabeza; se fija para quitar `ratio` del total.
Familia: eliminación (cabezas + FFN) -> tabla nativa.
"""
import random
import sys
from types import SimpleNamespace

import torch

from c1bench import compat
from c1bench.paths import METODOS, model_path

INFO = {"family": "eliminación", "modes": ("native",), "calib": True, "code": "oficial", "env": "c1_legacy",
        "models": ("llama2-7b",), "repo": "metodos/ldery_Bonsai", "rec": False,
        "note": "perturbaciones solo forward: regresión de la PPL de 200 submodelos por ronda"}
REPO = "ldery_Bonsai"
_CALIB = {}


def load(name, device="cuda"):
    from transformers import AutoTokenizer
    mod = compat.import_from(METODOS / REPO, "lib.modelling_llama_mod")
    p = model_path(name)
    model = mod.LlamaForCausalLM.from_pretrained(p, torch_dtype=torch.float16, low_cpu_mem_usage=True,  # FP16 como get_llm
                                                 device_map=device)
    model.seqlen = 2048
    model.eval()
    return model, AutoTokenizer.from_pretrained(p, use_fast=False)


class _NullWandb:
    def log(self, *a, **k):
        pass


def prune(model, tok, splits, ratio, mode, log=print, seed=0, **kw):
    if "wandb" not in sys.modules:                       # main.py importa wandb; el registro se sustituye por _NullWandb
        import types
        sys.modules["wandb"] = types.SimpleNamespace(init=lambda *a, **k: _NullWandb())
    sys.path.insert(0, str(METODOS / REPO))
    try:
        import lib.eval as beval
        import main as bmain
    finally:
        sys.path.remove(str(METODOS / REPO))
    calib = splits["calib"]

    def get_loaders(name, nsamples=128, seed=0, seqlen=2048, tokenizer=None):
        g = torch.Generator().manual_seed(int(seed))
        rows = torch.randperm(calib.shape[0], generator=g)[:nsamples]
        return [(calib[r:r + 1], None) for r in rows.tolist()], None
    beval.get_loaders = get_loaders
    if hasattr(bmain, "get_loaders"):
        bmain.get_loaders = get_loaders

    total = sum(p.numel() for p in model.parameters())
    nonemb = bmain.get_param_count(model)
    target = min(0.9, ratio * total / nonemb)
    args = SimpleNamespace(model=str(model_path(kw.get("model_name", ""))), dataset="c4common", seed=seed, nsamples=32,
                           sparsity_ratio=target, prune_frac=0.05, bsz=4, mlp_attn_ratio=1.0, prune_method="wanda",
                           use_variant=False, masks_per_iter=200, tol=0.02, no_perturb=False,
                           sm_reg_weight="[1e2, 1e-4, 0]", sm_lr_factor="[100, 10, 1, 0.1]", sm_reg_type="l1",
                           sm_lin_model_type="global", sm_bsz="[32, 64, 128]", sm_nepochs=50,
                           wandb_project_name="c1")
    random.seed(seed)
    model.original_param_count = nonemb
    cur, epoch = 0.0, 1
    wb = _NullWandb()
    while True:                                           # = bucle de main()
        if abs(cur - args.sparsity_ratio) < args.tol or cur > args.sparsity_ratio:
            break
        if cur + args.prune_frac > args.sparsity_ratio:
            args.prune_frac = abs(args.sparsity_ratio - cur)
        mask_info = bmain.investigate_score_based_mask(args, model, wb, epoch_=epoch)
        bmain.prune_model(args, model, mask_info, tok)
        cur = 1.0 - bmain.get_param_count(model) / nonemb
        log(f"  ronda {epoch}: sparsity (sin embeddings) {cur:.3f}")
        epoch += 1
    model.to(torch.bfloat16)                           # poda en FP16 (receta original); evaluación en BF16 como el resto
    return {"target_sparsity_nonemb": target, "rounds": epoch - 1, "final_sparsity_nonemb": cur, "prune_dtype": "fp16"}
