"""PruneNet: _multinomial_sort == torch.multinomial (sin reemplazo) con el mismo estado del generador, y la poda de
Qwen3-8B (nativo 20 %, que fallaba en el episodio 12) termina los 20 episodios."""
import sys

import torch

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
import methods.prunenet as P

bad = 0
for size in (11008, 12288, 18944):
    for frac in (0.5, 0.6, 0.7, 0.8):
        for seed in range(5):
            n = int(frac * size)
            g = torch.Generator(device="cuda").manual_seed(seed)
            p = torch.sigmoid(torch.randn(size, device="cuda", generator=g) * 20)   # saturada como la política
            torch.manual_seed(seed + 100)
            a = torch.multinomial(p, n, replacement=False).sort().values
            torch.manual_seed(seed + 100)
            b = P._multinomial_sort(p, n).sort().values
            bad += int(not torch.equal(a, b))
print(f"iguales: {60 - bad}/60", flush=True)
assert bad == 0
if len(sys.argv) > 1:
    from c1bench import data as D
    from c1bench import model as M
    model, tok = M.load("qwen3-8b")
    splits = D.build("qwen3-8b", tok, 0, 2048)
    meta = P.prune(model, tok, splits, 0.2, "native", model_name="qwen3-8b")
    print("anchos", meta["widths"][:4], flush=True)
print("PRUNENET_OK")
