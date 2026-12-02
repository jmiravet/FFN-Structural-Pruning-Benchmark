"""Particiones congeladas del benchmark (survey.md §3-§4; detalles de C1 §3).

- Calibración: 128 documentos de C4-train, ventana aleatoria de SEQLEN tokens por documento.
- Validación: 128 documentos de C4-train disjuntos de la calibración (para hiperparámetros).
- PPL: WikiText-2 test, PTB test y C4-validation (256 x SEQLEN, protocolo SparseGPT/Wanda).

Todo se tokeniza una vez por modelo y se guarda en CACHE/<modelo>/ junto con un manifest
con los ids de documento y offsets, para poder publicar la selección sin redistribuir texto.
"""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .paths import CACHE, DATA

SEQLEN = 2048
N_CALIB = 128
N_VALID = 128
N_C4VAL = 256
MIN_CHARS = 15000          # pre-filtro: con ~4 caracteres/token garantiza >2048 tokens


def _c4_train_texts():
    with gzip.open(DATA / "c4/en/c4-train.00000-of-01024.json.gz", "rt") as f:
        return [json.loads(l)["text"] for l in f]


def _c4_val_texts():
    with gzip.open(DATA / "c4/en/c4-validation.00000-of-00008.json.gz", "rt") as f:
        return [json.loads(l)["text"] for l in f]


def _wikitext_test():
    import pandas as pd
    df = pd.read_parquet(DATA / "wikitext/wikitext-2-raw-v1/test-00000-of-00001.parquet")
    return "\n\n".join(df["text"].tolist())          # igual que SparseGPT/Wanda/FLAP


def _ptb_test():
    lines = (DATA / "ptb/ptb.test.txt").read_text().splitlines()
    return " ".join(l.strip() for l in lines)       # equivalente a ptb_text_only 'sentence' unido por ' '


def _windows(ids: torch.Tensor, seqlen: int) -> torch.Tensor:
    n = ids.numel() // seqlen                       # ventanas no solapadas; se descarta el resto
    return ids[: n * seqlen].view(n, seqlen)


def _sample_docs(texts, tok, rng, n, exclude, seqlen):
    """Toma n documentos (en orden aleatorio fijo) con al menos seqlen+1 tokens."""
    order = rng.permutation(len(texts))
    rows, meta = [], []
    for i in order:
        i = int(i)
        if i in exclude or len(texts[i]) < MIN_CHARS:
            continue
        ids = tok(texts[i], return_tensors="pt", add_special_tokens=False).input_ids[0]
        if ids.numel() <= seqlen:
            continue
        start = int(rng.randint(0, ids.numel() - seqlen))
        rows.append(ids[start:start + seqlen])
        meta.append({"doc": i, "start": start, "ntok": int(ids.numel())})
        exclude.add(i)
        if len(rows) == n:
            break
    return torch.stack(rows), meta


def bos_every_window(model_name: str):
    """Id de BOS si el modelo necesita BOS al inicio de cada secuencia (Gemma-2: sin él la PPL del modelo denso pasa
    de 8,7 a 68,9 en WikiText-2, tests/diag_bos.py), si no None. Llama-2, Mistral, Qwen y Pythia siguen el protocolo
    de SparseGPT (BOS solo al principio del texto unido; en Llama-2/Mistral la diferencia es < 1,5 %)."""
    from .paths import model_path
    cfg = json.loads((model_path(model_name) / "config.json").read_text())
    return cfg.get("bos_token_id") if cfg.get("model_type", "").startswith("gemma") else None


def with_bos(x: torch.Tensor, bos):
    """Pone BOS en la 1.ª posición de cada fila (misma longitud) si `bos` no es None; para los métodos que cortan
    sub-secuencias de la calibración (los cortes no empiezan en el inicio de la ventana)."""
    if bos is None:
        return x
    x = x.clone()
    x[:, 0] = bos
    return x


def split_bos(splits):
    """BOS común de las ventanas de calibración (Gemma-2) o None (resto: las ventanas empiezan en tokens distintos)."""
    c = splits["calib"]
    return int(c[0, 0]) if bool((c[:, 0] == c[0, 0]).all()) else None


def build(model_name: str, tok, seed: int = 0, seqlen: int = SEQLEN, force: bool = False) -> dict:
    """Construye (o carga de caché) todas las particiones para un modelo/semilla."""
    out = CACHE / model_name / f"seed{seed}_L{seqlen}"
    f = out / "splits.pt"
    if f.exists() and not force:
        return torch.load(f)
    out.mkdir(parents=True, exist_ok=True)

    train = _c4_train_texts()
    # La validación se fija con la semilla 0 para que no cambie entre semillas de calibración;
    # la calibración usa la semilla pedida y excluye los documentos de validación.
    used = set()
    valid, vmeta = _sample_docs(train, tok, np.random.RandomState(10_000), N_VALID, used, seqlen)
    calib, cmeta = _sample_docs(train, tok, np.random.RandomState(seed), N_CALIB, used, seqlen)

    # SparseGPT/Wanda unen los primeros 1100 documentos; con tokenizadores más eficientes (Llama-3, Qwen)
    # no llegan a 256 x 2048 tokens, así que se añaden documentos (en orden) hasta alcanzarlos.
    vt, n_docs = _c4_val_texts(), 1100
    while True:
        c4val = tok(" ".join(vt[:n_docs]), return_tensors="pt").input_ids[0]
        if c4val.numel() >= N_C4VAL * seqlen:
            break
        n_docs += 200
    c4val = c4val[: N_C4VAL * seqlen].view(N_C4VAL, seqlen)
    wiki = _windows(tok(_wikitext_test(), return_tensors="pt").input_ids[0], seqlen)
    ptb = _windows(tok(_ptb_test(), return_tensors="pt").input_ids[0], seqlen)

    splits = {"calib": calib, "valid": valid, "c4": c4val, "wikitext2": wiki, "ptb": ptb}
    bos = bos_every_window(model_name)
    splits = {k: with_bos(v, bos) for k, v in splits.items()}   # Gemma-2: BOS en la 1.ª posición de cada ventana
    manifest = {
        "bos_every_window": bos,
        "model": model_name, "seed": seed, "seqlen": seqlen,
        "calib": cmeta, "valid": vmeta,
        "c4_validation": f"primeros {n_docs} docs de c4-validation.00000-of-00008 unidos por ' ', "
                         f"primeros {N_C4VAL}x{seqlen} tokens",
        "wikitext2": "test unido por '\\n\\n', ventanas no solapadas", "ptb": "test unido por ' ', ventanas no solapadas",
        "shapes": {k: list(v.shape) for k, v in splits.items()},
        "sha1": {k: hashlib.sha1(v.numpy().tobytes()).hexdigest() for k, v in splits.items()},
    }
    torch.save(splits, f)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return splits


def wikitext_train_calib(model_name: str, tok, n: int, seed: int = 0, seqlen: int = SEQLEN) -> torch.Tensor:
    """n ventanas aleatorias de WikiText-2-train (semilla fija) para el diagnóstico de PTB (todo.md §2)."""
    import pandas as pd
    df = pd.read_parquet(DATA / "wikitext/wikitext-2-raw-v1/train-00000-of-00001.parquet")
    ids = tok("\n\n".join(df["text"].tolist()), return_tensors="pt").input_ids[0]
    rs = np.random.RandomState(20_000 + seed)
    starts = rs.randint(0, ids.numel() - seqlen - 1, size=n)
    x = torch.stack([ids[s:s + seqlen] for s in starts])
    return with_bos(x, bos_every_window(model_name))


def sparsegpt_loader(calib: torch.Tensor):
    """Formato [(inp, tar)] que usan SparseGPT, Wanda, FLAP, OSSCAR, SliceGPT... (bs=1)."""
    loader = []
    for row in calib:
        inp = row.unsqueeze(0)
        tar = inp.clone()
        tar[:, :-1] = -100
        loader.append((inp, tar))
    return loader


def calibration(model_name: str, tok, n: int, seed: int = 0, seqlen: int = SEQLEN) -> torch.Tensor:
    """n secuencias de calibración: las 128 comunes y, si un método pide más (p. ej. Dobi-SVD: 256),
    documentos adicionales de C4-train con la misma semilla, disjuntos de calibración y validación."""
    splits = build(model_name, tok, seed=seed, seqlen=seqlen)
    if n <= splits["calib"].shape[0]:
        return splits["calib"][:n]
    f = CACHE / model_name / f"seed{seed}_L{seqlen}" / f"calib_extra{n}.pt"
    if f.exists():
        return torch.load(f)
    man = json.loads((f.parent / "manifest.json").read_text())
    used = {m["doc"] for m in man["calib"]} | {m["doc"] for m in man["valid"]}
    extra, meta = _sample_docs(_c4_train_texts(), tok, np.random.RandomState(seed + 777),
                               n - splits["calib"].shape[0], used, seqlen)
    out = torch.cat([splits["calib"], extra])
    torch.save(out, f)
    (f.parent / f"calib_extra{n}.json").write_text(json.dumps(meta))
    return out
