#!/bin/bash
# Prueba de run.py --latency-gpu H200 en una GPU que no es H200: guarda el modelo, se recarga y la firma coincide.
source /home/jmiravet/miniconda3/etc/profile.d/conda.sh; conda activate c1
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/scratch/grover/hf_home HF_DATASETS_CACHE=/scratch/grover/hf_home/datasets TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
cd /home/jmiravet/Grover/survey/bench
for m in ${METHODS:-flap svd_llm slicegpt asvd grasprune sleb mka llm_pruner depgraph}; do
  python run.py --model pythia-410m --method $m --mode native --ratio 0.3 --no-tasks --latency-gpu H200 \
    --out /scratch/grover/runs_test/latsave_$m --force 2>&1 | grep -E "latencia pendiente|no se pudo|Error|== estado" | tail -3
done
python - <<'PY'
import json, sys, importlib, torch
sys.path.insert(0, ".")
from run import LAT_STAGE, _shape_signature
for meta_f in sorted((LAT_STAGE / "pythia-410m").glob("*.json")):
    meta = json.loads(meta_f.read_text())
    try:
        importlib.import_module(f"methods.{meta['method']}")
        for r in meta.get("sys_path", []):
            sys.path.append(r) if r not in sys.path else None
        model = torch.load(meta["file"], map_location="cuda", weights_only=False,
                               **({"pickle_module": __import__("dill")} if meta.get("pickle") == "dill" else {}))
        if meta.get("neox_view"):
            from c1bench.neox import reapply_view
            reapply_view(model)
        x = torch.randint(100, 1000, (1, 16), device="cuda")
        model(x)
        print(meta["method"], "firma ok" if _shape_signature(model) == meta["sig"] else "FIRMA DISTINTA", flush=True)
    except Exception as e:
        print(meta["method"], "ERROR", type(e).__name__, str(e)[:300], flush=True)
PY
