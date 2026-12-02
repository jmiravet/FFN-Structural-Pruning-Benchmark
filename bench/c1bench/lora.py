"""Recuperación con LoRA, receta de LLM-Pruner (scripts/llama_prune.sh + post_training.py):
alpaca-cleaned, 2000 ejemplos de validación, r=8, alpha=16, dropout=0.05, las 7 proyecciones lineales,
lr=1e-4, batch 64 (micro 4), 2 épocas, cutoff 256, warmup 100, sin entrenar sobre el prompt,
eval cada 100 pasos y se conserva el mejor checkpoint.
Cambio documentado: BF16 en lugar de FP16 (misma precisión que el resto del benchmark)."""
import json

import torch

from .paths import DATA, SCRATCH

ALPACA = {
    "prompt_input": "Below is an instruction that describes a task, paired with an input that provides further "
                    "context. Write a response that appropriately completes the request.\n\n### Instruction:\n"
                    "{instruction}\n\n### Input:\n{input}\n\n### Response:\n",
    "prompt_no_input": "Below is an instruction that describes a task. Write a response that appropriately "
                       "completes the request.\n\n### Instruction:\n{instruction}\n\n### Response:\n",
}
RECIPE = dict(r=8, alpha=16, dropout=0.05, lr=1e-4, batch=64, micro=4, epochs=2, cutoff=256, val=2000,
              targets=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "down_proj", "up_proj"])


def _prompt(d, with_label=True):
    p = (ALPACA["prompt_input"].format(**d) if d.get("input") else ALPACA["prompt_no_input"].format(**d))
    return p + d["output"] if with_label else p


def finetune(model, tok, out_dir=None, log=print, seed=0, recipe=None):
    import tempfile

    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments

    R = dict(RECIPE, **(recipe or {}))
    tok = tok.__class__.from_pretrained(tok.name_or_path) if hasattr(tok, "name_or_path") else tok
    if tok.pad_token_id is None:
        tok.pad_token_id = 0
    tok.padding_side = "left"

    def tokenize(text, add_eos=True):
        r = tok(text, truncation=True, max_length=R["cutoff"], padding=False, return_tensors=None)
        if add_eos and r["input_ids"][-1] != tok.eos_token_id and len(r["input_ids"]) < R["cutoff"]:
            r["input_ids"].append(tok.eos_token_id)
            r["attention_mask"].append(1)
        r["labels"] = r["input_ids"].copy()
        return r

    def proc(d):
        full = tokenize(_prompt(d))
        n = len(tokenize(_prompt(d, False), add_eos=False)["input_ids"])
        full["labels"] = [-100] * n + full["labels"][n:]
        return full

    raw = json.loads((DATA / "alpaca-cleaned/alpaca_data_cleaned.json").read_text())
    ds = Dataset.from_list(raw).train_test_split(test_size=R["val"], shuffle=True, seed=42)
    cols = ds["train"].column_names
    train = ds["train"].shuffle(seed=seed).map(proc, remove_columns=cols)
    val = ds["test"].shuffle(seed=seed).map(proc, remove_columns=cols)

    present = {n.split(".")[-1] for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    for m in model.modules():                            # algunos métodos recortan .weight sin actualizar in/out_features
        if isinstance(m, torch.nn.Linear):
            m.out_features, m.in_features = m.weight.shape
    targets = [t for t in R["targets"] if t in present]
    model.config.use_cache = False
    for p in model.parameters():
        p.requires_grad_(False)
    model.enable_input_require_grads()
    pm = get_peft_model(model, LoraConfig(r=R["r"], lora_alpha=R["alpha"], lora_dropout=R["dropout"],
                                          target_modules=targets, bias="none", task_type="CAUSAL_LM"))
    out_dir = out_dir or tempfile.mkdtemp(prefix="lora_", dir=str(SCRATCH))
    args = TrainingArguments(
        output_dir=str(out_dir), per_device_train_batch_size=R["micro"], per_device_eval_batch_size=R["micro"],
        gradient_accumulation_steps=R["batch"] // R["micro"], warmup_steps=100, num_train_epochs=R["epochs"],
        learning_rate=R["lr"], bf16=True, logging_steps=10, optim="adamw_torch", eval_strategy="steps",
        save_strategy="steps", eval_steps=100, save_steps=200, save_total_limit=2, load_best_model_at_end=True,
        report_to=[], seed=seed, group_by_length=False, remove_unused_columns=False)
    tr = Trainer(model=pm, args=args, train_dataset=train, eval_dataset=val,
                 data_collator=DataCollatorForSeq2Seq(tok, pad_to_multiple_of=8, return_tensors="pt", padding=True))
    out = tr.train()
    best = tr.state.best_metric
    log(f"LoRA: pérdida final {out.training_loss:.4f}, mejor eval_loss {best}")
    merged = pm.merge_and_unload()
    merged.eval()
    merged.config.use_cache = True
    return merged, {"recipe": R, "targets": targets, "train_loss": out.training_loss, "best_eval_loss": best,
                    "steps": tr.state.global_step}
