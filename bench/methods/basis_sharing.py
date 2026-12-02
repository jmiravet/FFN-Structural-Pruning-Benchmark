"""Basis Sharing (ICLR 2025) — repo oficial TUDa-HWAI/Basis_Sharing (model_factory.create_model con las
configuraciones oficiales tasks/configs/wikitext_ppl/llama/share2/share_llama2_7b_{20,30,40,50}.yaml).

Se usan sin cambios create_model (calibración por hooks, bases compartidas por grupos de 2 capas en q/k/v/up/gate
y privadas en down/o, SVD con blanqueo) y la configuración oficial del ratio correspondiente
(compression_ratio = 20/30/40/50, su definición propia sobre las capas lineales).
Entorno c1_t445 (transformers 4.45.1, la versión del repo: hereda de LlamaSdpaAttention). Solo Llama.
Cambios documentados:
- prepare_data se sustituye por la calibración del benchmark: 256 secuencias de 2048 de C4-train (las 128 comunes
  + 128 adicionales disjuntas; el original: 256 de wikitext2-train).
- model_name apunta al checkpoint local (se añade al name_map con la misma clave "llama2-7b").
Familia: bajo rango (bases compartidas) -> tabla nativa.
"""
import sys
import tempfile
from types import SimpleNamespace

import torch

from c1bench import data as D
from c1bench.paths import METODOS, SCRATCH, model_path

INFO = {"family": "bajo rango (bases compartidas entre capas)", "modes": ("native",), "calib": True, "code": "oficial",
        "env": "c1_t445", "models": ("llama2-7b",), "repo": "metodos/TUDa-HWAI_Basis_Sharing", "rec": False,
        "note": "SVD con bases compartidas entre grupos de capas + coeficientes por capa"}
REPO = "TUDa-HWAI_Basis_Sharing"


def prune(model, tok, splits, ratio, mode, log=print, seed=0, model_name="?", **kw):
    repo = str(METODOS / REPO)
    sys.path[:0] = [repo, repo + "/models"]            # models/gpt2|opt|mistral importan `model_utils` sin paquete
    try:
        import config as bs_config
        import model_factory as mf
    finally:
        sys.path.remove(repo)
        sys.path.remove(repo + "/models")
    pct = int(round(ratio * 100))
    yaml = f"{repo}/tasks/configs/wikitext_ppl/llama/share2/share_llama2_7b_{pct}.yaml"
    mp = str(model_path(model_name))
    bs_config.ShareConfig.name_map[mp] = "llama2-7b"
    work = tempfile.mkdtemp(prefix="basis_sharing_", dir=str(SCRATCH))
    cfg = bs_config.ShareConfig(SimpleNamespace(yaml_config_file=yaml, calibration_size=256))
    cfg.model_name = mp
    cfg.calib_path = f"{work}/calib/"
    cfg.untrained_model_path = f"{work}/no_existe"          # fuerza la construcción (no carga un modelo guardado)
    cfg.build_calib = True
    calib = D.calibration(model_name, tok, 256, seed=seed)
    items = [{"input_ids": r, "attention_mask": torch.ones_like(r), "labels": r.clone()} for r in calib]
    from transformers import default_data_collator
    mf.prepare_data = lambda *a, **k: (items, None, None, default_data_collator)
    del model
    torch.cuda.empty_cache()
    new = mf.create_model(cfg)
    new = new.to(torch.bfloat16).to("cuda").eval()
    new.config.use_cache = True
    return {"model": new, "config_yaml": yaml, "compression_ratio_cfg": pct, "calibration_size": 256}
