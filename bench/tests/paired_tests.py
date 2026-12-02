"""todo.md §5: pruebas pareadas sin semillas nuevas, con el acierto por ejemplo (run.py --log-samples).

Para cada modelo y cada par de métodos (solo FFN al 30 %, tag _samples):
- McNemar exacto (binomial, bilateral) por tarea, con la métrica principal de la tarea (acc o acc_norm);
- bootstrap pareado (10 000 remuestreos de ejemplos dentro de cada tarea) de la diferencia de la media zero-shot
  de 7 tareas (la misma media que zs_mean), con IC95 % y p bilateral;
- Holm sobre los pares de cada modelo para la media zero-shot.
  python tests/paired_tests.py [--runs bench/runs_backup] [--out bench/results/paired_tests.md]
"""
import argparse
import gzip
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ZS = {"boolq": "acc", "piqa": "acc_norm", "hellaswag": "acc_norm", "winogrande": "acc", "arc_easy": "acc",
      "arc_challenge": "acc_norm", "openbookqa": "acc_norm"}
METHODS = ["osscar", "flap", "cfsp", "wanda_sp", "putri", "magnitude_ls"]


def load(f):
    d = json.load(gzip.open(f, "rt"))
    out = {}
    for t, m in ZS.items():
        s = d[t + "_c1"]
        out[t] = (np.array(s["doc_id"]), np.array(s[m]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(Path(__file__).resolve().parents[1] / "runs_backup"))
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "results" / "paired_tests.md"))
    ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    md = ["# Pruebas pareadas (todo.md §5): solo FFN al 30 %", "",
          "McNemar exacto por tarea y bootstrap pareado de la media zero-shot (7 tareas); p de Holm sobre los pares "
          "de cada modelo. Δ = método A − método B en puntos.", ""]
    for model in sorted(p.name for p in Path(a.runs).iterdir() if p.is_dir()):
        S = {}
        for m in METHODS:
            f = Path(a.runs) / model / "ffn" / m / "r0.30_s0_samples" / "samples.json.gz"
            if f.exists():
                S[m] = load(f)
        if len(S) < 2:
            continue
        md += [f"## {model}", "", "| A | B | Δ media ZS | IC95 % | p bootstrap | p Holm | tareas con McNemar p<0,05 (signo) |",
               "|---|---|---|---|---|---|---|"]
        rows = []
        for A, B in itertools.combinations(S, 2):
            diffs, per = [], []
            boot = np.zeros(a.boot)
            for t in ZS:
                ia, xa = S[A][t]
                ib, xb = S[B][t]
                assert np.array_equal(ia, ib), (model, t)
                d = xa - xb
                diffs.append(d.mean())
                n = len(d)
                idx = rng.integers(0, n, size=(a.boot, n))
                boot += d[idx].mean(1)
                b10, b01 = int(((xa == 1) & (xb == 0)).sum()), int(((xa == 0) & (xb == 1)).sum())
                p = binomtest(b10, b10 + b01, 0.5).pvalue if b10 + b01 else 1.0
                if p < 0.05:
                    per.append(f"{t} ({'+' if b10 > b01 else '−'}, p={p:.3f})")
            boot /= len(ZS)
            delta = float(np.mean(diffs))
            lo, hi = np.percentile(boot, [2.5, 97.5])
            pb = min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))
            rows.append([A, B, 100 * delta, 100 * lo, 100 * hi, pb, per])
        order = np.argsort([r[5] for r in rows])
        m = len(rows)
        adj, run = [0.0] * m, 0.0
        for rank, i in enumerate(order):                 # Holm
            run = max(run, min(1.0, (m - rank) * rows[i][5]))
            adj[i] = run
        for r, ph in zip(rows, adj):
            md.append(f"| {r[0]} | {r[1]} | {r[2]:+.2f} | [{r[3]:+.2f}, {r[4]:+.2f}] | {r[5]:.4f} | {ph:.4f} | "
                      f"{'; '.join(r[6]) or '—'} |")
        md.append("")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
