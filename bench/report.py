#!/usr/bin/env python
"""Agrega RUNS/<modelo>/<modo>/<método>/r*_s*/results.json en tablas (CSV + Markdown) y figuras.

  python report.py [--runs $C1_SCRATCH/runs] [--out bench/results]

Tablas: native (Tabla 1), ffn (Tabla 2), lora (Tabla LoRA). Métricas: % parámetros eliminados (total y FFN),
PPL WikiText-2/C4/PTB (+ ΔNLL frente al denso), media zero-shot (7 tareas, métrica principal por tarea), MMLU,
memoria pico y latencia (prefill bs1/in512, decode bs1, ms/token), tiempo de compresión.
Figuras (survey.md §3 / C1 §3): calidad frente a parámetros y frente a latencia real, por modelo y tabla.
"""
import argparse
import json
from pathlib import Path

ZS = ["boolq", "piqa", "hellaswag", "winogrande", "arc_easy", "arc_challenge", "openbookqa"]
MAIN = {"boolq": "acc", "piqa": "acc_norm", "hellaswag": "acc_norm", "winogrande": "acc", "arc_easy": "acc",
        "arc_challenge": "acc_norm", "openbookqa": "acc_norm", "mmlu": "acc"}


def row(r, ev=None, table=None):
    ev = ev or r
    p = r.get("params", {})
    ppl = ev.get("ppl", {})
    t = ev.get("tasks", {}) or {}
    lat = {(x["bs"], x["in_len"]): x for x in ev.get("latency", [])}
    l1 = lat.get((1, 512), {})
    out = {"table": table, "model": r["model"], "method": r["method"], "ratio": r["ratio"], "status": r["status"],
           "family": r.get("info", {}).get("family"), "code": r.get("info", {}).get("code"),
           "removed_total_%": 100 * p.get("removed_total_frac", 0), "removed_ffn_%": 100 * p.get("removed_ffn_frac", 0),
           "params_B": p.get("total", 0) / 1e9}
    for d in ("wikitext2", "c4", "ptb"):
        out[f"ppl_{d}"] = ppl.get(d, {}).get("ppl")
        out[f"dnll_{d}"] = ppl.get(d, {}).get("dnll")
    for k in ZS + ["mmlu"]:
        out[k] = (t.get(k) or {}).get(MAIN[k])
    out["zs_mean"] = t.get("zs_mean")
    out["peak_mem_GB"] = (ev.get("peak_memory") or {}).get("peak_bytes", 0) / 1e9
    out["prefill_ms_bs1_512"] = (l1.get("prefill_ms") or {}).get("median")
    out["decode_ms_tok_bs1_512"] = (l1.get("decode_ms_per_token") or {}).get("median")
    out["compress_s"] = r.get("compress", {}).get("seconds")
    out["error"] = r.get("error") or ""
    return out


def collect(runs: Path):
    rows = []
    for f in sorted(runs.glob("*/*/*/r*_s*/results.json")):
        r = json.loads(f.read_text())
        table = r["mode"]                                    # native, ffn, ffn_ls, ffn_mask
        rows.append(row(r, table=table))
        if r.get("lora", {}).get("eval"):
            rows.append(row(r, ev=r["lora"]["eval"], table="lora"))
    return rows


def write(rows, out: Path):
    import pandas as pd
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "all_runs.csv", index=False)
    cols = ["method", "ratio", "removed_total_%", "removed_ffn_%", "ppl_wikitext2", "ppl_c4", "ppl_ptb", "zs_mean",
            "mmlu", "peak_mem_GB", "prefill_ms_bs1_512", "decode_ms_tok_bs1_512", "compress_s", "status"]
    md = []
    for table in ("native", "ffn", "ffn_mask", "ffn_ls", "lora"):
        for model in sorted(df.model.unique()):
            sub = df[(df.table == table) & (df.model == model)].sort_values(["method", "ratio"])
            if sub.empty:
                continue
            md.append(f"\n### Tabla {table} — {model}\n")
            md.append(sub[cols].to_markdown(index=False, floatfmt=".3g"))
            sub.to_csv(out / f"table_{table}_{model}.csv", index=False)
    bad = df[(df.status != "ok") & (df.table != "lora")].sort_values(["model", "method", "table", "ratio"])
    if not bad.empty:
        md.append("\n### Ejecuciones no válidas (fuera de las tablas)\n")
        for (model, method, status, err), g in bad.groupby(["model", "method", "status", "error"], sort=False):
            rs = ", ".join(f"{t} {100 * x:.0f} %" for t, x in zip(g.table, g.ratio))
            md.append(f"- **{method}** ({model}; {rs}) — `{status}`: {err}")
    (out / "tables.md").write_text("\n".join(md))
    figures(df, out)
    return df


def figures(df, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ok = df[df.status == "ok"]
    for table in ("native", "ffn"):
        for model in sorted(ok.model.unique()):
            sub = ok[(ok.table == table) & (ok.model == model)]
            dense = ok[(ok.method == "dense") & (ok.model == model)]
            if sub.empty:
                continue
            fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
            for meth, g in sub.groupby("method"):
                g = g.sort_values("ratio")
                axes[0].plot(g["params_B"], g["zs_mean"], marker="o", label=meth)
                axes[1].plot(g["decode_ms_tok_bs1_512"], g["zs_mean"], marker="o", label=meth)
            for ax, x in zip(axes, ("params_B", "decode_ms_tok_bs1_512")):
                if not dense.empty:
                    ax.scatter(dense[x], dense["zs_mean"], marker="*", s=150, c="k", label="dense", zorder=5)
            axes[0].set_xlabel("parámetros (B)")
            axes[1].set_xlabel("decode bs=1 (ms/token)")
            for ax in axes:
                ax.set_ylabel("media zero-shot (7 tareas)")
                ax.grid(alpha=0.3)
            axes[1].legend(fontsize=7, ncol=2, loc="lower right")
            fig.suptitle(f"{model} — tabla {table}")
            fig.tight_layout()
            fig.savefig(out / f"fig_{table}_{model}.png", dpi=130)
            plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(Path(__import__("os").environ.get("C1_SCRATCH", Path(__file__).resolve().parents[1] / "scratch")) / "runs"))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "results"))
    a = ap.parse_args()
    df = write(collect(Path(a.runs)), Path(a.out))
    print(f"{len(df)} filas -> {a.out}")
