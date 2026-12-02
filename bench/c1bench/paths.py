"""Rutas del benchmark. Todo lo pesado (modelos, datos, resultados) vive en C1_SCRATCH (por defecto <repo>/scratch);
C1_STAGE es un directorio visible desde todos los nodos para la latencia diferida (por defecto C1_SCRATCH/lat_models)."""
import os
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]          # survey/bench
SURVEY = BENCH.parent                                  # survey/
REPOS = SURVEY / "models"                              # código clonado: metodos/, bibliotecas/, benchmarks/
METODOS = REPOS / "metodos"
BIBLIOTECAS = REPOS / "bibliotecas"

SCRATCH = Path(os.environ.get("C1_SCRATCH", str(SURVEY / "scratch")))
STAGE = Path(os.environ.get("C1_STAGE", str(SCRATCH / "lat_models")))
MODELS = SCRATCH / "models"
DATA = SCRATCH                                         # wikitext/, c4/, ptb/, alpaca*/, eval/
CACHE = SCRATCH / "bench_cache"                        # tensores tokenizados congelados por modelo
RUNS = SCRATCH / "runs"                                # resultados y checkpoints de cada ejecución

# Modelos del survey (§5) + los pequeños para pruebas de control
MODEL_DIRS = {
    "llama2-7b": "Llama-2-7b-hf",
    "qwen2.5-7b": "Qwen2.5-7B",
    "qwen3-8b": "Qwen3-8B",
    # 2026-11-04: más familias de survey.md §5
    "mistral-7b": "Mistral-7B-v0.1",
    "gemma2-2b": "gemma-2-2b",
    # control / depuración
    "llama3.2-1b": "Llama-3.2-1B",
    "qwen2.5-0.5b": "Qwen2.5-0.5B",
    "qwen3-0.6b": "Qwen3-0.6B",
    "pythia-410m": "pythia-410m",
}


def model_path(name: str) -> Path:
    return MODELS / MODEL_DIRS.get(name, name)
