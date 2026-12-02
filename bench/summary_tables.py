#!/usr/bin/env python
"""Tablas de resultados para summary.md: todas las ejecuciones planificadas en campaign.py, con los valores de
results.json si existen y PENDIENTE si aún no se han ejecutado.

  python summary_tables.py [--runs bench/runs_backup] > tablas.md
"""
import argparse
import json
import subprocess
from pathlib import Path

import campaign as C
from report import MAIN, ZS

P = "PENDIENTE"


def fmt(x, nd=2, pct=False):
    if x is None:
        return "—"
    return f"{100 * x:.1f}" if pct else (f"{x:.{nd}f}" if abs(x) < 1e4 else f"{x:.3g}")


def cells(r, ev):
    p = r.get("params", {})
    ppl = ev.get("ppl", {})
    t = ev.get("tasks", {}) or {}
    lat = {(x["bs"], x["in_len"]): x for x in ev.get("latency", []) or []}.get((1, 512), {})
    out = [fmt(p.get("removed_total_frac"), pct=True), fmt(p.get("removed_nonemb_frac"), pct=True),
           fmt(p.get("removed_ffn_frac"), pct=True)]
    out += [fmt((ppl.get(d) or {}).get("ppl")) for d in ("wikitext2", "c4", "ptb")]
    out += [fmt((t.get(k) or {}).get(MAIN[k]), pct=True) for k in ZS]
    out += [fmt(t.get("zs_mean"), pct=True), fmt((t.get("mmlu") or {}).get("acc"), pct=True)]
    pk = (ev.get("peak_memory") or {}).get("peak_bytes")
    out += [fmt(pk / 1e9 if pk else None, 1), fmt((lat.get("prefill_ms") or {}).get("median"), 1),
            fmt((lat.get("decode_ms_per_token") or {}).get("median"), 2)]
    s = (r.get("compress") or {}).get("seconds")
    out.append(fmt(s / 3600 if s else None, 2))
    return out


HEAD = (["método", "ratio", "% elim. total", "% elim. sin emb.", "% elim. FFN", "PPL Wiki2", "PPL C4", "PPL PTB"]
        + ZS + ["media ZS", "MMLU", "mem. pico GB", "prefill ms", "decode ms/tok", "compresión h"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(C.BENCH / "runs_backup"))
    runs = Path(ap.parse_args().runs)
    plan = C.plan()
    try:                                       # en cola o en ejecución -> PENDIENTE aunque haya un results.json viejo
        queued = set(subprocess.check_output(["squeue", "-u", __import__("getpass").getuser(), "-h", "-o", "%j"], text=True).split())
    except Exception:
        queued = set()
    n_ok = n_pend = n_bad = 0
    for table in ("native", "ffn", "lora"):
        title = {"native": "Tabla 1 — configuración nativa", "ffn": "Tabla 2 — solo FFN",
                 "lora": "Tabla 3 — recuperación LoRA (métodos «Rec.», modo nativo)"}[table]
        for model in C.MODELS:
            sel = [r for r in plan if r["model"] == model and
                   (r["lora"] if table == "lora" else (r["mode"] == table or r["method"] == "dense"))]
            if table == "ffn":
                sel = [r for r in sel if r["mode"] == "ffn" or r["method"] == "dense"]
            if table == "lora":
                sel = [r for r in plan if r["model"] == model and r["method"] == "dense"] + sel
            sel.sort(key=lambda r: (r["method"] != "dense", r["method"], r["ratio"]))
            print(f"\n#### {title} — {model}\n")
            print("| " + " | ".join(HEAD) + " |")
            print("|" + "---|" * len(HEAD))
            for r in sel:
                f = runs / model / ("native" if r["method"] == "dense" else r["mode"]) / r["method"] / \
                    f"r{r['ratio']:.2f}_s0" / "results.json"
                lead = [r["method"], "0" if r["method"] == "dense" else f"{100 * r['ratio']:.0f} %"]
                res = json.loads(f.read_text()) if f.exists() else None
                if r["method"] != "dense" and f"{model}|{r['method']}|{r['mode']}|{r['ratio']}" in queued:
                    res = None
                if table == "lora" and r["method"] != "dense":
                    ev = ((res or {}).get("lora") or {}).get("eval")
                    if res and res.get("status") == "ok" and ev:
                        row = cells(res, ev)
                        n_ok += 1
                    elif res and res.get("status") != "ok":
                        row = [f"NO VÁLIDO ({res.get('status')})"] + [""] * (len(HEAD) - 3)
                        n_bad += 1
                    else:
                        row = [P] * (len(HEAD) - 2)
                        n_pend += 1
                elif res is None or res.get("status") in (None, "running"):
                    row = [P] * (len(HEAD) - 2)
                    n_pend += 1
                elif res.get("status") != "ok":
                    row = [f"NO VÁLIDO ({res.get('status')})"] + [""] * (len(HEAD) - 3)
                    n_bad += 1
                else:
                    row = cells(res, res)
                    n_ok += 1
                print("| " + " | ".join(lead + row) + " |")
    print(f"\n<!-- filas: {n_ok} con resultado, {n_pend} PENDIENTE, {n_bad} no válidas -->")


if __name__ == "__main__":
    main()
