#!/usr/bin/env python
"""Una ejecución del benchmark: modelo x método x modo (native|ffn) x ratio [x semilla] [+ LoRA].

Ejemplo:
  python run.py --model llama2-7b --method flap --mode ffn --ratio 0.3
Escribe RUNS/<modelo>/<modo>/<método>/r<ratio>_s<semilla>/results.json (+ log.txt).
"""
import argparse
import importlib
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

BENCH = Path(__file__).resolve().parent
sys.path.insert(0, str(BENCH))

import numpy as np
import torch

from c1bench import data as D
from c1bench import evaluate as E
from c1bench import model as M
from c1bench.paths import RUNS


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--method", required=True)
    p.add_argument("--mode", choices=["native", "ffn", "ffn_ls", "ffn_mask", "ffn_alloc"], required=True)   # ffn_ls/mask: todo.md §1; ffn_alloc: §4
    p.add_argument("--ratio", type=float, required=True, help="fracción eliminada (0.2 = 20 %%)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lora", action="store_true", help="tras la evaluación one-shot, LoRA en alpaca-cleaned y reevaluar")
    p.add_argument("--no-tasks", action="store_true")
    p.add_argument("--log-samples", action="store_true", help="guardar el acierto por ejemplo (samples*.json.gz)")
    p.add_argument("--no-mmlu", action="store_true")
    p.add_argument("--no-latency", action="store_true")
    p.add_argument("--latency-gpu", default=None,
                   help="medir la latencia solo si la GPU contiene este nombre (p. ej. H200); si no, guardar el modelo "
                        "en LAT_STAGE para medirla después en esa GPU (latency_saved.py)")
    p.add_argument("--limit", type=int, default=None, help="limitar ejemplos por tarea (solo pruebas)")
    p.add_argument("--quick-latency", action="store_true", help="2+3 repeticiones, solo bs=1/in=512 (pruebas)")
    p.add_argument("--save", action="store_true", help="guardar el checkpoint podado (safetensors)")
    p.add_argument("--tag", default="")
    p.add_argument("--opt", action="append", default=[], help="k=v extra para el método")
    p.add_argument("--out", default=None)
    p.add_argument("--force", action="store_true", help="repetir aunque ya exista un results.json correcto")
    return p.parse_args()


def git_rev(path):
    try:
        return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        src = Path(path) / ".SOURCE"
        return src.read_text().strip() if src.exists() else None


def main():
    a = parse()
    opts = {}
    for kv in a.opt:
        k, v = kv.split("=", 1)
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            pass
        opts[k] = v
    run_dir = Path(a.out) if a.out else RUNS / a.model / a.mode / a.method / f"r{a.ratio:.2f}_s{a.seed}{a.tag}"
    run_dir.mkdir(parents=True, exist_ok=True)
    prev = run_dir / "results.json"
    if prev.exists() and not a.force:
        try:
            ok = json.loads(prev.read_text()).get("status") == "ok"
            ok = ok and (not a.lora or "lora" in json.loads(prev.read_text()))
        except Exception:
            ok = False
        if ok:
            print(f"ya hecho: {prev} (usar --force para repetir)")
            sys.exit(0)
    logf = open(run_dir / "log.txt", "a")

    def log(*x):
        s = " ".join(str(i) for i in x)
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    meth = importlib.import_module(f"methods.{a.method}")
    info = dict(getattr(meth, "INFO", {}))
    if a.mode in ("ffn_ls", "ffn_mask"):                  # post-proceso LS común sobre la selección del método
        base_meth, meth = meth, importlib.import_module("methods.ls_refit")
        info = dict(info, refit=a.mode, refit_note=meth.INFO["note"])
        opts["base"] = a.method
        load_override = getattr(base_meth, "load", None)
    else:
        load_override = getattr(meth, "load", None)
    assert a.mode in info.get("modes", ("native", "ffn")) or a.mode in ("ffn_ls", "ffn_mask"), \
        f"{a.method} no soporta el modo {a.mode}"
    res = {"model": a.model, "method": a.method, "mode": a.mode, "ratio": a.ratio, "seed": a.seed,
           "opts": opts, "info": {k: v for k, v in info.items() if isinstance(v, (str, bool, int, float, list, tuple))},
           "env": {"torch": torch.__version__, "python": platform.python_version(),
                   "gpu": torch.cuda.get_device_name(0), "host": platform.node()},
           "started": time.strftime("%Y-%m-%d %H:%M:%S"), "status": "running"}
    if a.mode in ("ffn_ls", "ffn_mask"):                    # ejecución solo-FFN de la que sale la selección
        res["base_run"] = str(RUNS / a.model / "ffn" / a.method / f"r{a.ratio:.2f}_s{a.seed}")
    try:
        import transformers
        res["env"]["transformers"] = transformers.__version__
        if info.get("repo"):
            res["info"]["repo_rev"] = git_rev(BENCH.parent / "models" / info["repo"])

        log(f"== {a.model} | {a.method} | {a.mode} | ratio={a.ratio} | seed={a.seed}")
        load = load_override                               # algunos métodos cargan el modelo a su manera
        model, tok = (load or M.load)(a.model)
        splits = D.build(a.model, tok, seed=a.seed)
        dense = M.count_params(model)
        res["params_dense"] = dense

        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.time()
        meta = meth.prune(model, tok, splits, a.ratio, a.mode, seed=a.seed, log=log, model_name=a.model, **opts) or {}
        torch.cuda.synchronize()
        res["compress"] = {"seconds": time.time() - t0, "peak_gpu_bytes": int(torch.cuda.max_memory_allocated())}
        if isinstance(meta, dict) and "model" in meta:      # métodos que devuelven un modelo nuevo
            model = meta.pop("model")
        if isinstance(meta, dict) and "kept_idx" in meta:  # índices conservados por capa (todo.md §1)
            (run_dir / "kept_idx.json").write_text(json.dumps(meta.pop("kept_idx")))
        res["method_meta"] = meta
        if M.layers(model) is not None and hasattr(M.layers(model)[0], "mlp"):
            try:
                M.sync_config(model)
            except Exception:
                pass
        model.eval()
        model.config.use_cache = True
        p = M.count_params(model)
        res["params"] = p
        res["params"]["removed_total_frac"] = 1 - p["total"] / dense["total"]
        res["params"]["removed_ffn_frac"] = 1 - p["ffn"] / dense["ffn"]
        res["params"]["removed_nonemb_frac"] = 1 - p["non_embedding"] / dense["non_embedding"]
        res["storage_bytes"] = M.storage_bytes(model)
        log(f"compresión: {res['compress']['seconds']:.1f}s | parámetros {p['total']/1e9:.3f}B "
            f"(-{100*res['params']['removed_total_frac']:.1f}% total, -{100*res['params']['removed_ffn_frac']:.1f}% FFN)")

        res.update(evaluate(model, tok, splits, a, log, run_dir, res))
        if a.save:
            model.save_pretrained(run_dir / "model", safe_serialization=True)
            tok.save_pretrained(run_dir / "model")

        if a.lora:
            from c1bench import lora
            log("== LoRA (alpaca-cleaned, receta LLM-Pruner)")
            t0 = time.time()
            model, lmeta = lora.finetune(model, tok, log=log, seed=a.seed)
            res["lora"] = {"seconds": time.time() - t0, **lmeta}
            res["lora"]["eval"] = evaluate(model, tok, splits, a, log, run_dir, res, suffix="_lora")
        res["status"] = "ok"
    except Exception as e:
        res["status"] = "error"
        res["error"] = f"{type(e).__name__}: {e}"
        res["traceback"] = traceback.format_exc()
        log(res["traceback"])
    finally:
        res["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        (run_dir / "results.json").write_text(json.dumps(res, indent=1, default=_np))
        log(f"== estado: {res['status']} -> {run_dir}")
    sys.exit(0 if res["status"] == "ok" else 1)


def _np(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if torch.is_tensor(o):
        return o.tolist()
    return str(o)


def evaluate(model, tok, splits, a, log, run_dir, res, suffix=""):
    out = {}
    ref = _dense_ref(a.model, a.seed)
    t0 = time.time()
    ppl, raw = E.eval_ppl(model, splits, ref=ref)
    np.savez(run_dir / f"nll_windows{suffix}.npz", **raw)
    out["ppl"] = ppl
    out["t_ppl"] = time.time() - t0
    log("PPL " + "  ".join(f"{k}={v['ppl']:.3f}" for k, v in ppl.items()))
    if not a.no_tasks:
        t0 = time.time()
        out["tasks"] = E.eval_tasks(model, tok, mmlu=not a.no_mmlu, limit=a.limit, log_samples=a.log_samples)
        if "_samples" in out["tasks"]:
            import gzip
            with gzip.open(run_dir / f"samples{suffix}.json.gz", "wt") as fz:
                json.dump(out["tasks"].pop("_samples"), fz)
        out["t_tasks"] = time.time() - t0
        log("tareas " + "  ".join(f"{k}={v.get(E.MAIN_METRIC.get(k, 'acc'), v) if isinstance(v, dict) else v}"
                                  for k, v in out["tasks"].items() if k != "lm_eval_version"))
    sig = _shape_signature(model)
    cached = _sys_cache(a.model, sig) if not a.quick_latency else None
    if cached is None and a.latency_gpu and not a.quick_latency:
        cached = _sys_cache_shared(a.model, sig)          # ya medida en la GPU de referencia (espejo en /home)
    out["shape_signature"] = sig
    if cached is not None:                                  # misma arquitectura exacta ya medida en este modelo
        out["peak_memory"], out["latency"] = cached["peak_memory"], cached["latency"]
        out["latency_from_cache"] = cached["source"]
        log(f"latencia/memoria reutilizadas de {cached['source']} (misma firma de formas)")
        return out
    out["peak_memory"] = E.peak_memory(model)
    if not a.no_latency and a.latency_gpu and a.latency_gpu not in torch.cuda.get_device_name(0):
        out["latency_pending"] = _save_for_latency(model, a, sig, log)
        return out
    if not a.no_latency:
        t0 = time.time()
        kw = dict(batch_sizes=(1,), in_lens=(512,), warmup=2, reps=3) if a.quick_latency else {}
        try:
            out["latency"] = E.latency(model, **kw)
        except Exception as e:                             # p. ej. módulos sin soporte de KV-cache
            log(f"latencia con KV-cache falló ({e}); se mide sin caché")
            out["latency"] = E.latency(model, use_cache=False, **kw)
        out["t_latency"] = time.time() - t0
        for r in out["latency"]:
            log(f"lat bs={r['bs']} in={r['in_len']}: prefill {r['prefill_ms']['median']:.1f} ms, "
                f"decode {r['decode_ms_per_token']['median']:.2f} ms/tok")
        if not a.quick_latency:
            _sys_cache(a.model, sig, {"peak_memory": out["peak_memory"], "latency": out["latency"],
                                      "source": str(run_dir)})
    return out


def _shape_signature(model):
    """Huella de la arquitectura ejecutada: tipos de módulo + formas/dtypes de todos los parámetros y buffers.
    Dos modelos con la misma huella ejecutan exactamente los mismos kernels -> misma latencia y memoria."""
    import hashlib
    h = hashlib.sha1()
    for n, m in model.named_modules():
        h.update(f"{n}:{type(m).__name__};".encode())
    for n, p in list(model.named_parameters()) + list(model.named_buffers()):
        h.update(f"{n}:{tuple(p.shape)}:{p.dtype};".encode())
    return h.hexdigest()


def _sys_cache(model_name, sig, value=None):
    f = RUNS / model_name / "_cache" / "system" / f"{sig}.json"
    if value is None:
        return json.loads(f.read_text()) if f.exists() else None
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(value, default=_np))


from c1bench.paths import STAGE as LAT_STAGE                   # C1_STAGE: visible desde todos los nodos


def _sys_cache_shared(model_name, sig):
    """Caché de latencia de la GPU de referencia (c04), sincronizada en runs_backup (/home)."""
    f = BENCH / "runs_backup" / model_name / "_cache" / "system" / f"{sig}.json"
    if not f.exists():
        return None
    v = json.loads(f.read_text())
    v["source"] = f"{v.get('source')} (espejo c04)"
    return v


def _save_for_latency(model, a, sig, log):
    """Guarda el modelo comprimido (uno por firma de formas) para medir su latencia después en la GPU de referencia."""
    d = LAT_STAGE / a.model
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{sig}.pt"
    meta = {"model": a.model, "method": a.method, "mode": a.mode, "ratio": a.ratio, "env": os.environ.get(
        "CONDA_DEFAULT_ENV"), "sig": sig, "file": str(f)}
    if f.exists():
        log(f"latencia pendiente: el modelo con esta firma ya está guardado ({f})")
        return meta
    roots = set()                                          # de dónde importar las clases de los repos al cargar
    for m in model.modules():
        mod = type(m).__module__
        src = getattr(sys.modules.get(mod), "__file__", None)
        if src and mod.split(".")[0] not in ("torch", "transformers"):
            r = Path(src).resolve()
            r = r.parent if r.name == "__init__.py" else r
            for _ in mod.split("."):
                r = r.parent
            roots.add(str(r))
    meta["sys_path"] = sorted(roots)
    view = type(model).__name__.endswith("View")          # Pythia: vista estilo Llama (c1bench/neox.py)
    meta["neox_view"] = view
    try:
        tmp = d / f"{sig}.pt.tmp{os.getpid()}"
        def save():
            try:
                torch.save(model, tmp)
            except Exception:                              # clases locales (p. ej. adaptador de SliceGPT en Pythia)
                import dill
                torch.save(model, tmp, pickle_module=dill)
                meta["pickle"] = "dill"
        if view:
            from c1bench.neox import reapply_view, unview
            unview(model)
            try:
                save()
            finally:
                reapply_view(model)
        else:
            save()
        os.replace(tmp, f)
        (d / f"{sig}.json").write_text(json.dumps(meta, indent=1))
        log(f"latencia pendiente: modelo guardado en {f} ({f.stat().st_size / 1e9:.1f} GB)")
    except Exception as e:
        meta["error"] = f"{type(e).__name__}: {e}"[:500]
        log(f"no se pudo guardar el modelo para medir la latencia: {meta['error']}")
        try:
            tmp.unlink()
        except Exception:
            pass
    return meta


def _dense_ref(model_name, seed):
    f = RUNS / model_name / "native" / "dense" / f"r0.00_s{seed}" / "nll_windows.npz"
    if not f.exists():
        f = RUNS / model_name / "native" / "dense" / "r0.00_s0" / "nll_windows.npz"
    if not f.exists():                                     # /scratch es local: copia en /home (runs_backup)
        f = BENCH / "runs_backup" / model_name / "native" / "dense" / "r0.00_s0" / "nll_windows.npz"
    return dict(np.load(f)) if f.exists() else None


if __name__ == "__main__":
    main()
