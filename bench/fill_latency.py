#!/usr/bin/env python
"""Rellena latencia y memoria de los results.json de runs_backup que tienen latency_pending (ejecutados fuera de la
GPU de referencia) con la caché del sistema de c04 sincronizada en runs_backup/<modelo>/_cache/system.
  python fill_latency.py [--runs bench/runs_backup]
Lista lo que sigue pendiente (falta ejecutar latency_saved.py en c04 o falló el guardado del modelo)."""
import argparse
import glob
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default=str(Path(__file__).resolve().parent / "runs_backup"))
a = ap.parse_args()
filled, pending = 0, []
for f in sorted(glob.glob(f"{a.runs}/*/*/*/r*/results.json")):
    x = json.load(open(f))
    if x.get("status") != "ok" or "latency_pending" not in x or x.get("latency"):
        continue
    c = Path(a.runs) / x["model"] / "_cache" / "system" / f"{x['shape_signature']}.json"
    if not c.exists():
        pending.append((f, x["latency_pending"].get("error", "")))
        continue
    v = json.loads(c.read_text())
    x["peak_memory_run_gpu"] = x.get("peak_memory")
    x["peak_memory"], x["latency"] = v["peak_memory"], v["latency"]
    x["latency_from_cache"] = f"{v.get('source')} (diferida, {v.get('gpu', 'H200')})"
    Path(f).write_text(json.dumps(x, indent=1))
    filled += 1
print(f"rellenados: {filled}; pendientes: {len(pending)}")
for f, e in pending:
    print(f"  {f} {e}")
