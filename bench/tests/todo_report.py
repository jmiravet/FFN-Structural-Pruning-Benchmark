"""Informe de los experimentos de todo.md (§1 LS común, §2 PTB, §3 latencia optimizada, §4 reparto por capa, §5 pruebas pareadas).
  python tests/todo_report.py [--runs bench/runs_backup] > bench/results/todo_results.md
Lo que falta aparece como PENDIENTE. No contiene conclusiones (las redacta quien escriba el paper)."""
import argparse
import glob
import json
import os
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default=str(Path(__file__).resolve().parents[1] / "runs_backup"))
a = ap.parse_args()
B = a.runs
MODELS = ["llama2-7b", "qwen2.5-7b", "qwen3-8b", "mistral-7b", "gemma2-2b", "pythia-410m"]
R = ["random_ffn", "ppm", "wanda_sp", "amp", "cfsp", "llm_pruner", "nirvana", "prunenet", "functional_networks",
     "model_folding"]
C = ["flap", "osscar", "putri"]


def res(model, mode, meth, r, tag=""):
    f = f"{B}/{model}/{mode}/{meth}/r{r:.2f}_s0{tag}/results.json"
    if not os.path.exists(f):
        return None
    x = json.load(open(f))
    return x if x.get("status") == "ok" else "ERR"


def cell(x):
    if x is None:
        return "PENDIENTE"
    if x == "ERR":
        return "NO VÁLIDO"
    p, t = x["ppl"], x.get("tasks") or {}
    zs = f"{100 * t['zs_mean']:.1f}" if t.get("zs_mean") is not None else "—"
    mm = f"{100 * t['mmlu']['acc']:.1f}" if t.get("mmlu") else "—"
    return f"{zs} / {mm} / {p['wikitext2']['ppl']:.2f} / {p['ptb']['ppl']:.1f}"


out = ["# Experimentos de todo.md: resultados", "",
       "Generado por `bench/tests/todo_report.py`. **PENDIENTE** = aún no ejecutado. Sin conclusiones.", "",
       "## §1 Reajuste LS común sobre todas las selecciones (solo FFN)", "",
       "Celdas: media zero-shot (7 tareas, %) / MMLU (%) / PPL WikiText-2 / PPL PTB.",
       "`orig` = ejecución solo FFN de la Tabla 2 (c04, H200). `mask` = neuronas conservadas por el método con los pesos "
       "originales y sin su compensación. `ls` = mismas neuronas + reajuste LS común de W_d (Model Folding: sus "
       "neuronas plegadas + reajuste de W_d). `mask` y `ls` se ejecutaron en c03 (H100): la selección se recalcula en "
       "el mismo trabajo (ver reproducibilidad abajo).", "",
       "Definición del LS común (la de Magnitud+LS, que por eso no se repite): por bloque y en secuencia; la entrada de "
       "la capa l es la del modelo ya reajustado hasta l−1 y el objetivo es la salida del FFN denso de la capa l sobre "
       "esa misma entrada; ridge con λ = λ_rel · mean(diag(HᵀH)), λ_rel ∈ {1e-4, 1e-3, 1e-2, 1e-1} elegido por capa "
       "con el error en los 128 documentos de validación de C4; 128 ventanas de calibración de C4 (también para los "
       "métodos sin calibración); resolución por Cholesky en FP64, pesos en BF16; estadísticos HᵀH y HᵀY acumulados "
       "por bloques.", ""]
for model in MODELS:
    for r in (0.3, 0.5):
        rows = []
        for m in R + C + ["magnitude", "magnitude_ls"]:
            o = res(model, "ffn", m, r)
            mk = res(model, "ffn_mask", m, r) if m in C else "n/a"
            ls = res(model, "ffn_ls", m, r) if m not in ("magnitude", "magnitude_ls") else "n/a"
            if m == "putri" and model not in ("llama2-7b", "qwen3-8b"):
                continue
            t = lambda x: "—" if x == "n/a" else cell(x)
            rows.append(f"| {m} | {cell(o)} | {t(mk)} | {t(ls)} |")
        out += [f"### {model}, {int(100 * r)} %", "", "| método | orig | mask | ls |", "|---|---|---|---|"] + rows + [""]

out += ["### Reproducibilidad de la selección", "",
        "PPL WikiText-2 del modelo comprimido por el método dentro del trabajo `mask`/`ls` frente a la ejecución `orig`:", "",
        "| modelo | variante | método | ratio | recalculada | orig | diferencia |", "|---|---|---|---|---|---|---|"]
n = 0
for f in sorted(glob.glob(f"{B}/*/ffn_[lm]*/*/r*_s0/results.json")):
    x = json.load(open(f))
    if x.get("status") != "ok":
        continue
    _, model, mode, meth, rd = f[len(B):].split("/")[:5]
    o = f"{B}/{model}/ffn/{meth}/{rd}/results.json"
    if not os.path.exists(o) or json.load(open(o)).get("status") != "ok":
        continue
    sel, op = x["method_meta"]["ppl_wikitext2_base_selection"], json.load(open(o))["ppl"]["wikitext2"]["ppl"]
    n += 1
    if abs(sel - op) / op > 0.005:
        out.append(f"| {model} | {mode} | {meth} | {rd[1:5]} | {sel:.3f} | {op:.3f} | {100 * (sel - op) / op:+.1f} % |")
out += ["", f"Las demás comparaciones (de {n}) coinciden dentro del 0,5 %. Functional Networks y Putri no son "
        "deterministas entre ejecuciones (y c03 usa H100 en lugar de H200), así que para ellos `ls − orig` incluye "
        "esa variación.", ""]

out += ["## §2 Diagnóstico de la PTB de Magnitud+LS (Llama-2-7B, solo FFN 30 %)", "",
        "| calibración del LS | λ × | ZS | MMLU | PPL WikiText-2 | PPL C4 | PPL PTB |", "|---|---|---|---|---|---|---|"]
for calib, tagc in (("C4", "c4"), ("64 C4 + 64 WikiText-2-train", "c4wiki")):
    for mult in (1, 10, 100):
        tag = "" if (tagc == "c4" and mult == 1) else f"_ptb_{tagc}_x{mult}"
        x = res("llama2-7b", "ffn", "magnitude_ls", 0.3, tag)
        if x in (None, "ERR"):
            out.append(f"| {calib} | {mult} | {'PENDIENTE' if x is None else 'NO VÁLIDO'} | | | | |")
            continue
        p, t = x["ppl"], x["tasks"]
        out.append(f"| {calib} | {mult} | {100 * t['zs_mean']:.1f} | {100 * t['mmlu']['acc']:.1f} | "
                   f"{p['wikitext2']['ppl']:.2f} | {p['c4']['ppl']:.2f} | {p['ptb']['ppl']:.1f} |")
out += ["", "λ × m: el λ elegido por capa en validación se multiplica por m. La validación de λ es siempre la de C4.", ""]

out += ["## §3 Latencia en un entorno optimizado", ""]
lat = sorted(glob.glob(f"{B}/*/_latency_opt/*.json"))
if not lat:
    out += ["PENDIENTE (encolado en c04, H200: `bench/latency_opt.py`, trabajos lat_*).", ""]
else:
    out += ["| modelo | forma | align128 | backend | prefill bs1/512 (ms) | decode bs1/512 (ms/tok) | estado |",
            "|---|---|---|---|---|---|---|"]
    for f in lat:
        x = json.load(open(f))
        l1 = next((y for y in x.get("latency", []) if y["bs"] == 1 and y["in_len"] == 512), None)
        out.append(f"| {x['model']} | {x['spec']} | {x['align128']} | {x['backend']} | "
                   f"{l1['prefill_ms']['median']:.1f} | {l1['decode_ms_per_token']['median']:.2f} | {x['status']} |"
                   if l1 else f"| {x['model']} | {x['spec']} | {x['align128']} | {x['backend']} | | | {x['status']} |")
    out.append("")

def dec(x):
    if not isinstance(x, dict) or not x.get("latency"):
        return "—"
    l1 = next((y for y in x["latency"] if y["bs"] == 1 and y["in_len"] == 512), None)
    return f"{l1['decode_ms_per_token']['median']:.2f}" if l1 else "—"


def wrange(x):
    w = (x.get("method_meta") or {}).get("widths") if isinstance(x, dict) else None
    return f"{min(w)}–{max(w)}" if w else "—"


out += ["## §4 Asignación por capa a igual presupuesto FFN", "",
        "Solo FFN con el reparto por capa propio de cada método (`ffn_alloc`) frente al ancho uniforme de la Tabla 2 "
        "(`ffn`), con el mismo número total de neuronas FFN, atención intacta y anchos múltiplos de 128. FLAP: "
        "puntuación WIFV estandarizada por capa con umbral global (su AL-AM restringido al FFN). CFSP: su reparto por "
        "importancia angular de bloque. NIRVANA: umbral global sobre la saliencia |∇·W| sin normalizar. OSSCAR y AMP "
        "no tienen reparto propio (sus ejecuciones nativas dejan el mismo ancho en todas las capas). Celdas como en §1; "
        "«decode» = ms/token con lote 1 y entrada 512 (H200); «anchos» = mínimo–máximo por capa en `ffn_alloc`.", ""]
for model in MODELS:
    for r in (0.2, 0.3, 0.4, 0.5):
        rows = []
        for m in ("flap", "cfsp", "nirvana"):
            u, al = res(model, "ffn", m, r), res(model, "ffn_alloc", m, r)
            rows.append(f"| {m} | {cell(u)} | {cell(al)} | {dec(u)} | {dec(al)} | {wrange(al)} |")
        out += [f"### {model}, {int(100 * r)} %", "",
                "| método | uniforme (`ffn`) | reparto propio (`ffn_alloc`) | decode uniforme | decode reparto | anchos |",
                "|---|---|---|---|---|---|"] + rows + [""]

out += ["## §5 Pruebas pareadas", "",
        "Ver `bench/results/paired_tests.md` (generado por `bench/tests/paired_tests.py` a partir de `samples.json.gz`).", ""]
print("\n".join(out))
