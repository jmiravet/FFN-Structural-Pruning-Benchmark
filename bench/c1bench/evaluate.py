"""Evaluación común a todos los métodos (survey.md §3; detalles de C1 §3).

- Lenguaje: NLL/PPL en WikiText-2, C4-validation y PTB, con IC95 % por ventana (bootstrap).
- Zero-shot (lm-eval, versión fijada): BoolQ, PIQA, HellaSwag, WinoGrande, ARC-e, ARC-c, OBQA; MMLU 5-shot.
  Se informan acc y acc_norm; la métrica principal de cada tarea está en MAIN_METRIC.
- Sistema: parámetros, bytes almacenados, pico de memoria, prefill y decode por separado
  (lotes 1 y 8, entrada 512/2048, salida 128, 10 calentamientos, 30 repeticiones sincronizadas).
"""
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from .paths import BENCH, SCRATCH

ZS_TASKS = ["boolq", "piqa", "hellaswag", "winogrande", "arc_easy", "arc_challenge", "openbookqa"]
# Métrica principal por tarea (la que reportan LLM-Pruner, FLAP, SliceGPT, Wanda-sp...).
MAIN_METRIC = {"boolq": "acc", "piqa": "acc_norm", "hellaswag": "acc_norm", "winogrande": "acc",
               "arc_easy": "acc", "arc_challenge": "acc_norm", "openbookqa": "acc_norm", "mmlu": "acc"}


# ---------------------------------------------------------------- NLL / PPL
@torch.no_grad()
def nll_windows(model, enc: torch.Tensor, bs: int = 4, device="cuda") -> np.ndarray:
    """NLL media por token de cada ventana [N,L] (predicción del token t+1, sin solapamiento)."""
    out = []
    for i in range(0, enc.shape[0], bs):
        x = enc[i:i + bs].to(device)
        logits = model(x, use_cache=False).logits[:, :-1].float()
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1), reduction="none")
        out.append(loss.view(x.shape[0], -1).mean(1).cpu())
    return torch.cat(out).numpy()


def summarize_nll(nll: np.ndarray, ref: np.ndarray = None, n_boot: int = 2000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(nll), size=(n_boot, len(nll)))
    boot = nll[idx].mean(1)
    r = {"nll": float(nll.mean()), "ppl": float(math.exp(nll.mean())),
         "nll_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
         "ppl_ci95": [float(math.exp(np.percentile(boot, 2.5))), float(math.exp(np.percentile(boot, 97.5)))],
         "n_windows": int(len(nll))}
    if ref is not None and len(ref) == len(nll):      # ΔNLL pareado por ventana frente al modelo original
        d = nll - ref
        bd = d[idx].mean(1)
        r["dnll"] = float(d.mean())
        r["dnll_ci95"] = [float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))]
    return r


def eval_ppl(model, splits: dict, names=("wikitext2", "c4", "ptb"), ref: dict = None, bs: int = 4) -> dict:
    res, raw = {}, {}
    for n in names:
        nll = nll_windows(model, splits[n], bs=bs)
        raw[n] = nll
        res[n] = summarize_nll(nll, None if ref is None else ref.get(n))
    return res, raw


def _uneven_kv(model):
    """Cabezas KV por capa si difieren de config.num_key_value_heads (poda de cabezas por capa, p. ej. NIRVANA), si no
    None. La caché híbrida de Gemma-2 se reserva con el número de config para todas las capas. Recorre los módulos de
    atención estén donde estén (capas envueltas por SLEB/BlockPruner...) y solo cuenta k_proj que sigan siendo Linear."""
    if not model.config.model_type.startswith("gemma2"):
        return None
    kv = []
    for m in model.modules():
        k, hd = getattr(m, "k_proj", None), getattr(m, "head_dim", None)
        if k is not None and isinstance(hd, int):
            if not isinstance(k, torch.nn.Linear):           # k_proj sustituida (ASVD, SVD-LLM...)
                return None
            kv.append(k.out_features // hd)
    if len(kv) != model.config.num_hidden_layers:           # capas eliminadas: no hay poda de cabezas
        return None
    return kv if any(k != model.config.num_key_value_heads for k in kv) else None


# ---------------------------------------------------------------- lm-eval
def _task_dir():
    """Copia bench/tasks a C1_SCRATCH/tasks_c1 sustituyendo ${C1_SCRATCH} por la ruta real (lm-eval no expande variables)."""
    import shutil
    src, dst = BENCH / "tasks", SCRATCH / "tasks_c1"
    if dst.exists():
        shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("__pycache__", "make_tasks.py"), dirs_exist_ok=True)
    for f in list(dst.rglob("*.yaml")) + list(dst.rglob("_default_template_yaml")):
        f.write_text(f.read_text().replace("${C1_SCRATCH}", str(SCRATCH)))
    return dst


def eval_tasks(model, tok, tasks=None, mmlu: bool = True, bs=16, limit=None, log_samples: bool = False) -> dict:
    """lm-eval sobre el modelo en memoria, con las tareas locales de bench/tasks (sufijo _c1).
    log_samples: añade out["_samples"] = {tarea: {doc_id, acc, acc_norm}} por ejemplo (pruebas pareadas, todo.md §5)."""
    import lm_eval
    from lm_eval.models.huggingface import HFLM
    from lm_eval.tasks import TaskManager

    tasks = list(tasks or ZS_TASKS)
    tm = TaskManager(include_path=str(_task_dir()), include_defaults=False)
    out = {}
    used_bs = {}

    def run(name, **kw):
        """Lote fijo (auto = 64 agota memoria en BoolQ). Si no cabe (Gemma-2, vocabulario de 256k, MMLU 5-shot en
        H100 de 80 GB) se repite con la mitad; en H200 cabe con 16 en todos los modelos."""
        b = bs
        while True:
            try:
                r = lm_eval.simple_evaluate(model=HFLM(pretrained=model, tokenizer=tok, batch_size=b),
                                            task_manager=tm, limit=limit, log_samples=log_samples,
                                            bootstrap_iters=1000, **kw)
                used_bs[name] = b
                return r
            except torch.OutOfMemoryError:
                if b == 1:
                    raise
                torch.cuda.empty_cache()
                b //= 2
                print(f"lm-eval {name}: sin memoria, se repite con lote {b}", flush=True)

    # Gemma-2 crea en cada forward una caché híbrida con config.num_key_value_heads; con cabezas KV podadas por capa
    # no encaja. lm-eval (loglikelihood) no usa la caché: se desactiva solo en ese caso, el resultado es el mismo.
    uc = model.config.use_cache
    if _uneven_kv(model):
        model.config.use_cache = False
    try:
        return _eval_tasks(run, out, used_bs, tasks, mmlu, log_samples)
    finally:
        model.config.use_cache = uc


def _eval_tasks(run, out, used_bs, tasks, mmlu, log_samples):
    zs = run("zero_shot", tasks=[t + "_c1" for t in tasks], num_fewshot=0)
    out.update(_collect(zs["results"], tasks))
    samples = _samples(zs) if log_samples else {}
    if mmlu:
        mm = run("mmlu", tasks=["mmlu_c1"], num_fewshot=5)
        out.update(_collect(mm["results"], ["mmlu"]))
        if log_samples:
            samples.update(_samples(mm))
    main = [out[t][MAIN_METRIC[t]] for t in tasks if t in out]
    out["zs_mean"] = float(np.mean(main)) if main else None
    from importlib.metadata import version
    out["lm_eval_version"] = version("lm_eval")
    out["batch_size"] = used_bs
    if log_samples:
        out["_samples"] = samples
    return out


def _samples(res) -> dict:
    """Acierto por ejemplo de cada tarea (y subtarea de MMLU), compacto."""
    out = {}
    for task, rows in (res.get("samples") or {}).items():
        rows = sorted(rows, key=lambda r: r["doc_id"])
        d = {"doc_id": [int(r["doc_id"]) for r in rows]}
        for m in ("acc", "acc_norm"):
            if rows and m in rows[0]:
                d[m] = [float(r[m]) for r in rows]
        out[task] = d
    return out


def _collect(results: dict, tasks) -> dict:
    out = {}
    for t in tasks:
        r = results.get(t + "_c1", {})
        d = {}
        for m in ("acc", "acc_norm"):
            if f"{m},none" in r:
                d[m] = float(r[f"{m},none"])
                se = r.get(f"{m}_stderr,none")
                d[m + "_stderr"] = float(se) if isinstance(se, (int, float)) else None
        out[t] = d
    return out


# ---------------------------------------------------------------- sistema
@torch.no_grad()
def peak_memory(model, seqlen: int = 2048, bs: int = 1) -> dict:
    """Pico de memoria de GPU (pesos + activaciones) de un forward de bs x seqlen."""
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    x = torch.randint(100, 1000, (bs, seqlen), device="cuda")
    model(x, use_cache=False)
    torch.cuda.synchronize()
    return {"peak_bytes": int(torch.cuda.max_memory_allocated()), "seqlen": seqlen, "bs": bs}


@torch.no_grad()
def latency(model, batch_sizes=(1, 8), in_lens=(512, 2048), out_len: int = 128,
            warmup: int = 10, reps: int = 30, use_cache: bool = True) -> list:
    """Prefill (forward del prompt) y decode (out_len pasos de 1 token con KV-cache) medidos aparte."""
    res = []
    vocab = model.config.vocab_size
    for bs in batch_sizes:
        for L in in_lens:
            x = torch.randint(100, min(vocab, 30000), (bs, L), device="cuda")
            pre, dec = [], []
            # Gemma-2: caché híbrida de tamaño fijo (la que crea por defecto solo cabe el prompt y el primer token
            # decodificado se sale del índice). Se reserva para prompt + salida, como hace generate().
            hybrid = None
            if use_cache and model.config.model_type.startswith("gemma2"):
                from transformers import HybridCache
                hybrid = HybridCache(model.config, max_batch_size=bs, max_cache_len=L + out_len, device="cuda",
                                     dtype=next(model.parameters()).dtype)
                for i, k in enumerate(_uneven_kv(model) or []):      # cabezas KV podadas por capa
                    for c in (hybrid.key_cache, hybrid.value_cache):
                        if c[i].shape[1] != k:
                            c[i] = c[i].new_zeros((c[i].shape[0], k) + tuple(c[i].shape[2:]))
            for r in range(warmup + reps):
                ckw = {}
                if hybrid is not None:
                    hybrid.reset()
                    ckw = {"past_key_values": hybrid, "cache_position": torch.arange(L, device="cuda")}
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                o = model(x, use_cache=use_cache, **ckw)
                torch.cuda.synchronize()
                t1 = time.perf_counter()
                pkv = o.past_key_values if use_cache else None
                nxt = o.logits[:, -1:].argmax(-1)
                seq = x
                for i in range(out_len):
                    if use_cache:
                        ckw = {"cache_position": torch.tensor([L + i], device="cuda")} if hybrid is not None else {}
                        o = model(nxt, past_key_values=pkv, use_cache=True, **ckw)
                        pkv = o.past_key_values
                    else:                                  # modelos sin caché propia (p. ej. algunos SVD/Slice)
                        seq = torch.cat([seq, nxt], 1)
                        o = model(seq, use_cache=False)
                    nxt = o.logits[:, -1:].argmax(-1)
                torch.cuda.synchronize()
                t2 = time.perf_counter()
                if r >= warmup:
                    pre.append((t1 - t0) * 1e3)
                    dec.append((t2 - t1) * 1e3 / out_len)
                del o, pkv
            res.append({"bs": bs, "in_len": L, "out_len": out_len, "use_cache": use_cache,
                        "prefill_ms": _stats(pre), "decode_ms_per_token": _stats(dec),
                        "prefill_tok_s": bs * L / (np.median(pre) / 1e3),
                        "decode_tok_s": bs / (np.median(dec) / 1e3)})
            torch.cuda.empty_cache()
    return res


def _stats(v):
    v = np.asarray(v)
    return {"median": float(np.median(v)), "p25": float(np.percentile(v, 25)), "p75": float(np.percentile(v, 75)),
            "std": float(v.std()), "n": int(len(v))}
