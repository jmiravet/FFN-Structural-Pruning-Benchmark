#!/usr/bin/env python
"""todo.md §3: latencia en un entorno optimizado (solo formas, sin evaluación de calidad).

La latencia solo depende de la forma, así que se mide una forma por (modelo, ratio) y unos representantes nativos:
  dense                      modelo denso
  ffn:<r>                    solo FFN al r (ancho uniforme, múltiplo de 128, como la Tabla 2)
  run:<método>:<r>           forma de la ejecución nativa <método> al r reconstruida con su method_meta
                             (anchos FFN por capa, cabezas, capas eliminadas); con --align128 los anchos se redondean
                             hacia arriba a múltiplos de 128 (contraste con Beyond FLOPs)
  rerun:<método>:<r>         vuelve a podar con el método (SliceGPT, SVD-LLM: su forma no se reconstruye de los metadatos)
Backends: eager (la medida de la campaña, evaluate.latency) y compile (torch.compile mode="reduce-overhead"
= CUDA graphs, con caché estática y generate()). Mismo protocolo: lotes 1 y 8, entradas 512 y 2048, salida 128,
10 calentamientos, 30 repeticiones.
  python latency_opt.py --model llama2-7b --specs dense ffn:0.3 run:osscar:0.3 --backends eager compile
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from c1bench import data as D
from c1bench import evaluate as E
from c1bench import model as M
from c1bench.paths import RUNS


def _meta(model_name, method, ratio):
    d = RUNS / model_name / "native" / method / f"r{ratio:.2f}_s0"
    f = d / "results.json"
    if not f.exists():
        f = d / "results_ratio_bloques_v1.json"
    if not f.exists():                                   # ejecución hecha en c03: copia en runs_backup
        f = Path(__file__).resolve().parent / "runs_backup" / model_name / "native" / method / f"r{ratio:.2f}_s0" / "results.json"
    r = json.loads(f.read_text())
    return r.get("method_meta", {}), str(f)


def _round_up(x, m=128):
    return int(math.ceil(x / m) * m)


@torch.no_grad()
def build(model_name, spec, align128=False, log=print):
    model, tok = M.load(model_name)
    kind, *rest = spec.split(":")
    src = None
    if kind == "ffn":
        r = float(rest[0])
        for l in M.layers(model):
            k = M.uniform_keep_width(M.ffn_width(l.mlp), r)
            M.prune_ffn(l.mlp, torch.arange(k, device="cuda"))
    elif kind == "run":
        method, r = rest[0], float(rest[1])
        meta, src = _meta(model_name, method, r)
        ls = M.layers(model)
        if "removed_blocks" in meta or "fused_layers" in meta:          # profundidad (SLEB, MKA)
            n = meta.get("num_remove") or meta.get("fused_layers")
            rm = meta.get("removed_blocks") or list(range(len(ls) - n, len(ls)))
            M.drop_layers(model, sorted(rm))
        else:
            widths, heads = meta.get("widths"), meta.get("heads")
            for i, l in enumerate(ls):
                if widths:
                    w = widths[i]
                    if align128:
                        w = min(M.ffn_width(l.mlp), _round_up(w))
                    if w < M.ffn_width(l.mlp):
                        M.prune_ffn(l.mlp, torch.arange(w, device="cuda"))
                if heads:
                    h = heads[i]
                    if h < l.self_attn.q_proj.out_features // l.self_attn.head_dim:
                        M.prune_heads(l.self_attn, torch.arange(h, device="cuda"))
    elif kind == "rerun":
        import importlib
        method, r = rest[0], float(rest[1])
        splits = D.build(model_name, tok)
        out = importlib.import_module(f"methods.{method}").prune(model, tok, splits, r, "native", log=log,
                                                                  model_name=model_name) or {}
        if isinstance(out, dict) and "model" in out:
            model = out["model"]
    else:
        assert kind == "dense", spec
    try:
        M.sync_config(model)
    except Exception:
        pass
    model.eval()
    model.config.use_cache = True
    return model, src


def _static_cache(model, bs, max_len):
    """StaticCache con las cabezas KV de cada capa (FLAP/OSSCAR nativos podan cabezas distintas por capa)."""
    from transformers import HybridCache, StaticCache
    dtype = next(model.parameters()).dtype
    if model.config.model_type.startswith("gemma2"):
        return HybridCache(model.config, max_batch_size=bs, max_cache_len=max_len, device="cuda", dtype=dtype)
    c = StaticCache(model.config, max_batch_size=bs, max_cache_len=max_len, device="cuda", dtype=dtype)
    for i, l in enumerate(M.layers(model)):
        a = l.self_attn
        kv = a.k_proj.out_features // a.head_dim
        shape = (bs, kv, max_len, a.head_dim)
        if tuple(c.key_cache[i].shape) != shape:
            c.key_cache[i] = torch.zeros(shape, dtype=dtype, device="cuda")
            c.value_cache[i] = torch.zeros(shape, dtype=dtype, device="cuda")
            torch._dynamo.mark_static_address(c.key_cache[i])
            torch._dynamo.mark_static_address(c.value_cache[i])
    return c


@torch.no_grad()
def latency_compiled(model, batch_sizes=(1, 8), in_lens=(512, 2048), out_len=128, warmup=10, reps=30):
    """Caché estática + paso de decode compilado con CUDA graphs (torch.compile mode="reduce-overhead").
    prefill: forward del prompt (eager; está limitado por cómputo, la sobrecarga de lanzamiento es despreciable);
    decode: out_len pasos de 1 token con el forward compilado (formas fijas [bs, 1], posiciones como tensor)."""
    res = []
    vocab = model.config.vocab_size
    for bs in batch_sizes:
        for L in in_lens:
            x = torch.randint(100, min(vocab, 30000), (bs, L), device="cuda")
            cache = _static_cache(model, bs, L + out_len + 1)

            def step(ids, pos):
                return model(ids, past_key_values=cache, cache_position=pos, use_cache=True).logits[:, -1:]
            cstep = torch.compile(step, mode="reduce-overhead", fullgraph=False)
            pre, dec = [], []
            for r in range(warmup + reps):
                cache.reset()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                o = model(x, past_key_values=cache, cache_position=torch.arange(L, device="cuda"), use_cache=True)
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                nxt = o.logits[:, -1:].argmax(-1)
                for i in range(out_len):
                    nxt = cstep(nxt, torch.tensor([L + i], device="cuda")).argmax(-1)
                torch.cuda.synchronize()
                t2 = time.perf_counter()
                if r >= warmup:
                    pre.append((t1 - t0) * 1e3)
                    dec.append((t2 - t1) * 1e3 / out_len)
                del o
            res.append({"bs": bs, "in_len": L, "out_len": out_len, "backend": "compile",
                        "prefill_ms": E._stats(pre), "decode_ms_per_token": E._stats(dec),
                        "prefill_tok_s": bs * L / (np.median(pre) / 1e3), "decode_tok_s": bs / (np.median(dec) / 1e3)})
            del cache, cstep
            torch._dynamo.reset()
            torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--specs", nargs="+", required=True)
    ap.add_argument("--backends", nargs="+", default=["eager", "compile"])
    ap.add_argument("--align128", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--quick", action="store_true", help="2+3 repeticiones, bs=1/in=512 (pruebas)")
    a = ap.parse_args()
    out = Path(a.out or RUNS / a.model / "_latency_opt")
    out.mkdir(parents=True, exist_ok=True)
    kw = dict(batch_sizes=(1,), in_lens=(512,), warmup=2, reps=3) if a.quick else {}
    for spec in a.specs:
        for backend in a.backends:
            model, src = build(a.model, spec, align128=a.align128)
            p = M.count_params(model)
            rec = {"model": a.model, "spec": spec, "align128": a.align128, "backend": backend, "source": src,
                   "params": p, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}
            t0 = time.time()
            try:
                rec["latency"] = E.latency(model, **kw) if backend == "eager" else latency_compiled(model, **kw)
                rec["status"] = "ok"
            except Exception as e:
                rec["status"] = "error"
                rec["error"] = f"{type(e).__name__}: {e}"[:2000]
            rec["seconds"] = time.time() - t0
            name = f"{spec.replace(':', '_')}{'_a128' if a.align128 else ''}_{backend}.json"
            (out / name).write_text(json.dumps(rec, indent=1, default=float))
            l1 = next((x for x in rec.get("latency", []) if x["bs"] == 1 and x["in_len"] == 512), None)
            print(f"{spec} {backend} align128={a.align128}: {rec['status']}"
                  + (f" prefill {l1['prefill_ms']['median']:.1f} ms, decode {l1['decode_ms_per_token']['median']:.2f} ms/tok"
                     if l1 else f" {rec.get('error', '')[:200]}"), flush=True)
            del model
            torch.cuda.empty_cache()
            torch._dynamo.reset()


if __name__ == "__main__":
    main()
