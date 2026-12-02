#!/usr/bin/env python
"""Latencia diferida: mide en la GPU de referencia (c04, H200) los modelos que run.py --latency-gpu H200 guardó al
ejecutarse en otra GPU (c03, H100). Mismo protocolo que la campaña (evaluate.latency + peak_memory).

Un fichero por firma de formas en LAT_STAGE/<modelo>/<firma>.pt (+ .json con el método y el entorno conda).
Escribe la caché del sistema de c04 (RUNS/<modelo>/_cache/system/<firma>.json, la que reutiliza run.py) y su copia
en runs_backup; después borra el .pt. fill_latency.py rellena los results.json que tienen latency_pending.
  python latency_saved.py [--models mistral-7b ...] [--env c1]      # solo los guardados con ese entorno conda
"""
import argparse
import importlib
import json
import sys
import time
from pathlib import Path

BENCH = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH))
import torch

from c1bench import evaluate as E
from run import LAT_STAGE, _shape_signature, _sys_cache

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="*")
ap.add_argument("--env", default=None)
ap.add_argument("--keep", action="store_true", help="no borrar el .pt tras medir")
a = ap.parse_args()
assert "H200" in torch.cuda.get_device_name(0), torch.cuda.get_device_name(0)

for d in sorted(p for p in LAT_STAGE.iterdir() if p.is_dir()):
    if a.models and d.name not in a.models:
        continue
    for meta_f in sorted(d.glob("*.json")):
        meta = json.loads(meta_f.read_text())
        f = Path(meta["file"])
        if a.env and meta.get("env") != a.env or not f.exists():
            continue
        sig = meta["sig"]
        mirror = BENCH / "runs_backup" / d.name / "_cache" / "system" / f"{sig}.json"
        if _sys_cache(d.name, sig) is None:
            try:                                           # clases propias de los métodos (SVD, SliceGPT...)
                importlib.import_module(f"methods.{meta['method']}")
            except Exception as e:
                print(f"aviso: import methods.{meta['method']}: {e}")
            t0 = time.time()
            for r in meta.get("sys_path", []):
                sys.path.append(r) if r not in sys.path else None
            model = torch.load(f, map_location="cuda", weights_only=False,
                               **({"pickle_module": __import__("dill")} if meta.get("pickle") == "dill" else {}))
            if meta.get("neox_view"):
                from c1bench.neox import reapply_view
                reapply_view(model)
            model.eval()
            got = _shape_signature(model)
            if got != sig:
                print(f"ERROR {f}: firma {got} != {sig}; no se mide")
                continue
            val = {"peak_memory": E.peak_memory(model), "source": f"latency_saved:{meta['method']}/{meta['mode']}/"
                   f"r{meta['ratio']:.2f}", "gpu": torch.cuda.get_device_name(0)}
            try:
                val["latency"] = E.latency(model)
            except Exception as e:                         # como run.py: módulos sin soporte de KV-cache
                print(f"latencia con KV-cache falló ({e}); se mide sin caché")
                val["latency"] = E.latency(model, use_cache=False)
            _sys_cache(d.name, sig, val)
            l1 = val["latency"][0]
            print(f"{d.name} {meta['method']} {meta['mode']} {meta['ratio']}: prefill {l1['prefill_ms']['median']:.1f} "
                  f"ms, decode {l1['decode_ms_per_token']['median']:.2f} ms/tok ({time.time() - t0:.0f} s)", flush=True)
            del model
            torch.cuda.empty_cache()
        mirror.parent.mkdir(parents=True, exist_ok=True)
        mirror.write_text(json.dumps(_sys_cache(d.name, sig), default=float))
        if not a.keep:
            f.unlink()
            meta_f.rename(meta_f.with_suffix(".done"))
