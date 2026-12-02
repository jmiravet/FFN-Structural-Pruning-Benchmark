# FFN Structural Pruning Benchmark

Benchmark of 28 published structured-pruning methods for LLMs, plus controls, under a common protocol. It covers six models (Llama-2-7B, Qwen2.5-7B, Qwen3-8B, Mistral-7B, Gemma-2-2B and Pythia-410M), four compression ratios (20–50 %) and two modes: the native mode of each method and FFN-only pruning. Every run measures perplexity, zero-shot accuracy, MMLU, peak memory, prefill and decode latency, and compression time. The methods that prescribe LoRA recovery also get it. Additional experiments: a common least-squares refit of W_down (+LS), per-layer allocation at equal FFN budget, latency with CUDA graphs and 128-alignment, and paired significance tests.

The documentation is in Spanish.

## Documents

| File | Content |
|---|---|
| [`summary.md`](summary.md) | Main document: scope, protocol, methods and adaptations, incidents and all result tables |
| [`bench/METHODS.md`](bench/METHODS.md) | Per-method integration notes (environment, adaptations, status) |
| [`bench/CAMPAIGN.md`](bench/CAMPAIGN.md) | Campaign log: what was launched, what failed and how it was fixed |
| [`todo.md`](todo.md) | Design of the additional experiments |
| [`bench/results/todo_results.md`](bench/results/todo_results.md) | Results of the additional experiments |
| [`bench/results/tables.md`](bench/results/tables.md), `bench/results/*.csv` | Result tables per model and mode; `all_runs.csv` has every run |
| [`bench/results/paired_tests.md`](bench/results/paired_tests.md) | McNemar and paired bootstrap tests |
| [`descargar.md`](descargar.md) | Models, datasets and code to download |

## Layout

| Path | Content |
|---|---|
| `bench/run.py` | One run: load, compress, evaluate (PPL, zero-shot, memory, latency) and optional LoRA |
| `bench/campaign.py` | Plans and submits the campaign to Slurm (`plan` / `submit`) |
| `bench/report.py`, `bench/summary_tables.py`, `bench/tests/todo_report.py` | Tables and reports from the `results.json` files |
| `bench/c1bench/` | Common core: data, model utilities, evaluation, LoRA, Llama view of GPT-NeoX, paths |
| `bench/methods/` | One adapter per method |
| `bench/patches/` | Our changes to the official repositories, applied automatically |
| `bench/tasks/` | lm-evaluation-harness task definitions |
| `bench/env/` | Conda environment scripts and their `pip freeze` |
| `bench/slurm/`, `bench/tests/` | Slurm templates; submission, sync, paired tests and control tests |
| `scripts/` | Download of the official code (`get_code.sh`), models and datasets |

## Setup

1. Create the conda environments with `bench/env/create_*.sh`:
   - `c1`: most methods;
   - `c1_legacy`: Bonsai and Dobi-SVD;
   - `c1_t445`: Basis Sharing.
2. Fetch the official code of the methods at the exact commits used: `bash scripts/get_code.sh`. It is not redistributed here, because several repositories have no license. The patched copies in `bench/vendor/` are built on the first run from `bench/patches/`.
3. Download the models and datasets (`descargar.md`, `scripts/`).
4. Set the environment variables (no paths are hard-coded):

   | Variable | Meaning | Default |
   |---|---|---|
   | `C1_ROOT` | Repository root | Derived from the script location; for `sbatch`, the submit directory |
   | `C1_SCRATCH` | Fast disk for models, datasets, caches and run outputs | `<repo>/scratch` |
   | `C1_STAGE` | Directory visible from all nodes, for models whose latency is measured later on the reference GPU (`run.py --latency-gpu`) | `$C1_SCRATCH/lat_models` |
   | `C1_CONDA` | Conda installation | `~/miniconda3` |
   | `HF` | `hf` CLI used by the download scripts | `hf` |

   Submit Slurm jobs from the repository root (`campaign.py` and `bench/tests/submit_*` already do so): job logs go to `logs/bench/`. The Slurm partition and node names (`-p C`, `-w c03/c04`) are those of the original cluster.

## Not included

- Model weights, checkpoints and dataset contents.
- Raw per-run outputs: `results.json` and per-window NLL files. The aggregated results are in `bench/results/`.
- LoRAPrune (integrated, but training diverges) and Minitron (blocked by the cluster container runtime). See `summary.md` §7.

`bench/vendor/WhatAboutMyStar_LLM_ACTIVATION_nb/single_ica.py` is a cell of the official Functional Networks notebook (MIT license, included), extracted unchanged into a module.
