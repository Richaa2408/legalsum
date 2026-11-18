"""QLoRA fine-tuning for Track A.

- GPU: base model loaded in 4-bit NF4 (bitsandbytes) with LoRA adapters (QLoRA).
- CPU: no quantisation (bitsandbytes needs CUDA); LoRA on a small model, smoke tests only.
Loss is computed on the answer tokens only (prompt tokens are masked with -100).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from legalsum.models.track_a.data import Example
from legalsum.models.track_a.prompts import messages, target


def load_base(name: str, revision: str | None, quant: dict[str, Any] | None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name, revision=revision)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    kwargs: dict[str, Any] = {"revision": revision}
    if quant and quant.get("load_in_4bit") and torch.cuda.is_available():
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=quant["bnb_4bit_quant_type"],
            bnb_4bit_compute_dtype=getattr(torch, quant["bnb_4bit_compute_dtype"]),
            bnb_4bit_use_double_quant=quant["bnb_4bit_use_double_quant"],
        )
        kwargs["device_map"] = {"": 0}
    elif torch.cuda.is_available():
        kwargs["dtype"] = torch.float16
        kwargs["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    return model, tok


def encode_example(tok, ex: Example, max_seq_length: int) -> dict[str, list[int]] | None:
    """Prompt + answer token ids with prompt positions masked; None if it does not fit."""
    prompt = tok.apply_chat_template(
        messages(ex.category, ex.definition, ex.excerpt), tokenize=False, add_generation_prompt=True
    )
    answer = target(ex.quotes) + (tok.eos_token or "")
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tok(answer, add_special_tokens=False)["input_ids"]
    if len(p_ids) + len(a_ids) > max_seq_length:
        return None
    return {
        "input_ids": p_ids + a_ids,
        "attention_mask": [1] * (len(p_ids) + len(a_ids)),
        "labels": [-100] * len(p_ids) + a_ids,
    }


class _Collator:
    def __init__(self, pad_id: int) -> None:
        self.pad_id = pad_id

    def __call__(self, batch: list[dict[str, list[int]]]) -> dict[str, Any]:
        import torch

        n = max(len(b["input_ids"]) for b in batch)
        out = {k: [] for k in ("input_ids", "attention_mask", "labels")}
        for b in batch:
            pad = n - len(b["input_ids"])
            out["input_ids"].append(b["input_ids"] + [self.pad_id] * pad)
            out["attention_mask"].append(b["attention_mask"] + [0] * pad)
            out["labels"].append(b["labels"] + [-100] * pad)
        return {k: torch.tensor(v) for k, v in out.items()}


def train(
    cfg: dict[str, Any],
    examples: list[Example],
    output_dir: str,
    model_name: str,
    revision: str | None,
    max_steps: int | None = None,
    resume: bool = False,
) -> tuple[str, dict[str, int]]:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import Trainer, TrainingArguments

    m, lora, t = cfg["model"], cfg["lora"], cfg["training"]
    cuda = torch.cuda.is_available()
    model, tok = load_base(model_name, revision, m.get("quantization"))
    if cuda and m.get("quantization", {}).get("load_in_4bit"):
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(
        model,
        LoraConfig(
            r=lora["r"],
            lora_alpha=lora["alpha"],
            lora_dropout=lora["dropout"],
            target_modules=lora["target_modules"],
            task_type="CAUSAL_LM",
        ),
    )
    encoded = [encode_example(tok, ex, t["max_seq_length"]) for ex in examples]
    data = [e for e in encoded if e is not None]
    stats = {"examples": len(examples), "encoded": len(data), "too_long": len(examples) - len(data)}
    args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=t["epochs"],
        max_steps=max_steps if max_steps else -1,
        learning_rate=t["learning_rate"],
        per_device_train_batch_size=t["per_device_batch_size"],
        gradient_accumulation_steps=t["grad_accumulation"],
        warmup_steps=t.get("warmup_ratio", 0.03),
        lr_scheduler_type="cosine",
        fp16=cuda,
        gradient_checkpointing=cuda,
        save_strategy="steps",
        save_steps=t["checkpoint_every_steps"],
        save_total_limit=2,
        logging_steps=10,
        seed=cfg["seed"],
        data_seed=cfg["seed"],
        report_to=[],
        dataloader_pin_memory=cuda,
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model, args=args, train_dataset=data, data_collator=_Collator(tok.pad_token_id)
    )
    has_ckpt = any(Path(output_dir).glob("checkpoint-*"))
    trainer.train(resume_from_checkpoint=True if resume and has_ckpt else None)
    model.save_pretrained(output_dir)  # adapter weights only
    tok.save_pretrained(output_dir)
    return output_dir, stats
