"""QLoRA training loop."""

import gc
import json
import math
import os

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import Trainer

from .compat import make_training_args
from .data import ListDataset, PadCollator, load_train_items, tokenize_items

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def train_qlora(model, tokenizer, args):
    """Attach LoRA adapters to the 4-bit model, train, save to <output_dir>/adapter.
    Returns the trained PeftModel."""
    items = load_train_items(args.max_train_samples + args.val_loss_samples, args.seed)
    val_items, train_items = items[:args.val_loss_samples], items[args.val_loss_samples:]
    train_ds = ListDataset(tokenize_items(train_items, tokenizer, args.max_seq_len))
    val_ds = ListDataset(tokenize_items(val_items, tokenizer, args.max_seq_len))
    print(f"[data] tokenized train={len(train_ds)} val={len(val_ds)}")
    has_val = len(val_ds) > 0

    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        bias="none", task_type="CAUSAL_LM", target_modules=LORA_TARGETS))
    model.print_trainable_parameters()

    # warmup as a step count (transformers v5 removed `warmup_ratio`)
    steps_per_epoch = math.ceil(len(train_ds) / (args.batch_size * args.grad_accum))
    total_steps = max(1, math.ceil(steps_per_epoch * args.epochs))
    warmup_steps = int(total_steps * args.warmup_ratio)
    print(f"[train] optimizer steps={total_steps}, warmup steps={warmup_steps}")

    bf16 = torch.cuda.is_bf16_supported()
    targs = make_training_args(
        output_dir=os.path.join(args.output_dir, "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        weight_decay=0.0,
        max_grad_norm=0.3,
        optim="paged_adamw_8bit",
        bf16=bf16,
        fp16=not bf16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=args.logging_steps,
        eval_strategy="steps" if has_val else "no",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.eval_steps,
        save_total_limit=2,
        load_best_model_at_end=has_val,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none",
        seed=args.seed,
        remove_unused_columns=False,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=train_ds,
                      eval_dataset=val_ds if has_val else None,
                      data_collator=PadCollator(tokenizer.pad_token_id))

    print("\n========== TRAINING ==========")
    result = trainer.train()

    adapter_dir = os.path.join(args.output_dir, "adapter")
    trainer.model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    print(f"[train] adapter saved to {adapter_dir}")
    with open(os.path.join(args.output_dir, "train_log.json"), "w") as f:
        json.dump({"train_metrics": result.metrics,
                   "log_history": trainer.state.log_history}, f, indent=2)

    model = trainer.model
    del trainer
    gc.collect()
    torch.cuda.empty_cache()
    return model
