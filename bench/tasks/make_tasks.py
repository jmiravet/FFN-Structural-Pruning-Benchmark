"""Genera tareas lm-eval *_c1: copias exactas de las de lm-eval 0.4.8 que leen los parquet locales
de ${C1_SCRATCH}/eval (descargados según descargar.md). Solo cambian dataset_path/dataset_name/dataset_kwargs
y el nombre de la tarea (sufijo _c1). Prompts, métricas y splits son los originales."""
import re
import shutil
import sys
from pathlib import Path

import lm_eval

SRC = Path(lm_eval.__file__).parent / "tasks"
DST = Path(__file__).parent
EVAL = "${C1_SCRATCH}/eval"            # se sustituye al cargar las tareas (c1bench/evaluate.py, _task_dir)


def files(d, **splits):
    return {k: f"{EVAL}/{d}/{v}" for k, v in splits.items()}


TASKS = {  # tarea: (yaml origen, ficheros auxiliares, data_files)
    "boolq": ("super_glue/boolq/default.yaml", [], files("super_glue_boolq/boolq",
              train="train-00000-of-00001.parquet", validation="validation-00000-of-00001.parquet")),
    "piqa": ("piqa/piqa.yaml", [], files("piqa", train="piqa_train.parquet", validation="piqa_validation.parquet")),
    "hellaswag": ("hellaswag/hellaswag.yaml", ["hellaswag/utils.py"], files("hellaswag/data",
                  train="train-00000-of-00001.parquet", validation="validation-00000-of-00001.parquet")),
    "winogrande": ("winogrande/default.yaml", ["winogrande/preprocess_winogrande.py"], files(
        "winogrande/winogrande_xl", train="train-00000-of-00001.parquet", validation="validation-00000-of-00001.parquet")),
    "arc_easy": ("arc/arc_easy.yaml", [], files("ai2_arc/ARC-Easy", train="train-00000-of-00001.parquet",
                 validation="validation-00000-of-00001.parquet", test="test-00000-of-00001.parquet")),
    "arc_challenge": ("arc/arc_easy.yaml", [], files("ai2_arc/ARC-Challenge", train="train-00000-of-00001.parquet",
                      validation="validation-00000-of-00001.parquet", test="test-00000-of-00001.parquet")),
    "openbookqa": ("openbookqa/openbookqa.yaml", [], files("openbookqa/main", train="train-00000-of-00001.parquet",
                   validation="validation-00000-of-00001.parquet", test="test-00000-of-00001.parquet")),
}


def kwargs_block(df):
    lines = ["dataset_path: parquet", "dataset_name: null", "dataset_kwargs:", "  data_files:"]
    lines += [f"    {k}: {v}" for k, v in df.items()]
    return "\n".join(lines) + "\n"


def strip_dataset(text):
    text = re.sub(r"^dataset_path:.*\n", "", text, flags=re.M)
    text = re.sub(r"^dataset_name:.*\n", "", text, flags=re.M)
    text = re.sub(r"^dataset_kwargs:\n(  .*\n)*", "", text, flags=re.M)
    text = re.sub(r'^"?dataset_name"?:.*\n', "", text, flags=re.M)
    return text


def main():
    for t, (yml, aux, df) in TASKS.items():
        d = DST / t
        d.mkdir(exist_ok=True)
        for a in aux:
            shutil.copy(SRC / a, d / Path(a).name)
        text = strip_dataset((SRC / yml).read_text())
        text = re.sub(r"^task: .*$", f"task: {t}_c1", text, flags=re.M)
        text = re.sub(r"^tag:\n(  - .*\n)*", "", text, flags=re.M)
        (d / f"{t}_c1.yaml").write_text(text + kwargs_block(df))

    # MMLU (57 materias, 5-shot): misma plantilla y grupos que lm-eval, renombrados a mmlu_c1*
    d = DST / "mmlu"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir()
    src = SRC / "mmlu/default"
    tmpl = strip_dataset((src / "_default_template_yaml").read_text())
    (d / "_default_template_yaml").write_text("dataset_path: parquet\ndataset_name: null\n" + tmpl)
    for f in sorted(src.glob("*.yaml")):
        text = f.read_text()
        if f.name.startswith("_mmlu"):
            text = re.sub(r"^group: mmlu(\w*)$", lambda m: f"group: mmlu_c1{m.group(1)}", text, flags=re.M)
            text = re.sub(r"^  - mmlu_(\w+)$", lambda m: f"  - mmlu_c1_{m.group(1)}", text, flags=re.M)
            (d / f.name.replace("_mmlu", "_mmlu_c1")).write_text(text)
            continue
        subj = re.search(r'"dataset_name": "(\w+)"', text).group(1)
        text = strip_dataset(text)
        text = re.sub(r'"task": "mmlu_(\w+)"', r'"task": "mmlu_c1_\1"', text)
        text = re.sub(r'"tag": "mmlu_(\w+)"', r'"tag": "mmlu_c1_\1"', text)
        df = files(f"mmlu/{subj}", dev="dev-00000-of-00001.parquet", validation="validation-00000-of-00001.parquet",
                   test="test-00000-of-00001.parquet")
        text += "dataset_kwargs:\n  data_files:\n" + "".join(f"    {k}: {v}\n" for k, v in df.items())
        (d / f.name.replace("mmlu_", "mmlu_c1_")).write_text(text)
    print("tareas generadas en", DST)


if __name__ == "__main__":
    main()
