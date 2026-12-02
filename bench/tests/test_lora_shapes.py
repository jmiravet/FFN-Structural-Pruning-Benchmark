"""Control: tras CFSP (que no actualiza down_proj.in_features) el modelo con LoRA hace forward/backward."""
import sys, torch
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
from c1bench import model as M, data as D
import importlib
from peft import LoraConfig, get_peft_model
model, tok = M.load("llama2-7b")
splits = D.build("llama2-7b", tok, 0, 2048)
meth = importlib.import_module("methods.cfsp")
meth.prune(model, tok, splits, 0.2, "native", model_name="llama2-7b")
for m in model.modules():
    if isinstance(m, torch.nn.Linear):
        m.out_features, m.in_features = m.weight.shape
pm = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"], task_type="CAUSAL_LM"))
x = splits["calib"][:1, :256].cuda()
out = pm(input_ids=x, labels=x)
out.loss.backward()
print("LORA_OK loss", float(out.loss))
