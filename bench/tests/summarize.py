"""Resumen tabular de ejecuciones (results.json) bajo un directorio. Uso: python summarize.py [dir] [filtro]"""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else __import__("os").environ.get("C1_SCRATCH", str(Path(__file__).resolve().parents[2] / "scratch")) + "/runs_test")
filt = sys.argv[2] if len(sys.argv) > 2 else ""
rows = []
for f in sorted(root.rglob("results.json")):
    if filt and filt not in str(f):
        continue
    r = json.loads(f.read_text())
    p = r.get("params", {})
    ppl = r.get("ppl", {})
    t = r.get("tasks", {})
    meta = r.get("method_meta", {}) or {}
    rows.append([r["model"], r["method"], r["mode"], f'{r["ratio"]:.2f}', r["status"],
                 f'{100 * p.get("removed_total_frac", 0):.1f}', f'{100 * p.get("removed_ffn_frac", 0):.1f}',
                 f'{ppl.get("wikitext2", {}).get("ppl", float("nan")):.2f}', f'{ppl.get("c4", {}).get("ppl", float("nan")):.2f}',
                 f'{t.get("zs_mean") or float("nan"):.3f}' if t else "-",
                 f'{r.get("compress", {}).get("seconds", 0):.0f}',
                 (r.get("error", "") or "")[:70]])
hdr = ["modelo", "método", "modo", "ratio", "estado", "-tot%", "-ffn%", "wiki", "c4", "zs", "t_comp", "error"]
w = [max(len(str(x[i])) for x in rows + [hdr]) for i in range(len(hdr))]
print("  ".join(h.ljust(w[i]) for i, h in enumerate(hdr)))
for x in rows:
    print("  ".join(str(v).ljust(w[i]) for i, v in enumerate(x)))
