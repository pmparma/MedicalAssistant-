"""QLoRA fine-tuning with identical pre- and post-training evaluation.

    python -u -m medllm.finetune --output_dir /path/to/run
    python -u -m medllm.finetune --max_train_samples 500 --max_eval_samples 100   # smoke test
    python -u -m medllm.finetune --eval_only --adapter_path /path/to/run/adapter

Outputs in --output_dir: adapter/, checkpoints/, train_log.json, results.json, samples.json
"""

import argparse
import json
import os

import torch
from transformers import set_seed

from .data import load_eval_sets
from .evaluation import generate, score_mcq
from .modeling import DEFAULT_MODEL, attach_adapter, load_4bit_model, load_tokenizer
from .prompts import LETTERS, build_mcq_prompt
from .stats import mcnemar


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_name", default=DEFAULT_MODEL)
    p.add_argument("--output_dir", default="./outputs/finetune")
    p.add_argument("--seed", type=int, default=42)
    # data
    p.add_argument("--max_train_samples", type=int, default=20000)
    p.add_argument("--max_eval_samples", type=int, default=None,
                   help="Cap each eval set (default: full MedQA test 1273 / MedMCQA val 4183)")
    p.add_argument("--max_seq_len", type=int, default=1024)
    p.add_argument("--val_loss_samples", type=int, default=500)
    # LoRA
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    # training
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--warmup_ratio", type=float, default=0.03)
    p.add_argument("--logging_steps", type=int, default=10)
    p.add_argument("--eval_steps", type=int, default=200)
    # evaluation
    p.add_argument("--eval_batch_size", type=int, default=8)
    p.add_argument("--num_generation_samples", type=int, default=5)
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--skip_pre_eval", action="store_true")
    p.add_argument("--eval_only", action="store_true", help="Skip training; needs --adapter_path")
    p.add_argument("--adapter_path", default=None)
    args = p.parse_args()
    if args.eval_only and not args.adapter_path:
        p.error("--eval_only requires --adapter_path")
    return args


def evaluate_all(model, tok, eval_sets, sample_items, args, tag):
    print(f"\n========== {tag} EVALUATION ==========")
    model.config.use_cache = True
    results = {}
    for name, items in eval_sets.items():
        prompts = [build_mcq_prompt(tok, it["question"], it["options"]) for it in items]
        gold = [it["answer"] for it in items]
        results[name] = score_mcq(model, tok, prompts, gold, args.eval_batch_size, f"{tag}/{name}")
    sample_prompts = [build_mcq_prompt(tok, it["question"], it["options"]) for it in sample_items]
    samples = generate(model, tok, sample_prompts, args.max_new_tokens)
    return results, samples


def compare(pre, post, eval_sets):
    print("\n================ PRE vs POST ================")
    print(f"{'Dataset':<16}{'Pre':>9}{'Post':>9}{'Delta':>9}{'Fixed':>8}{'Broken':>8}{'p':>10}")
    summary = {}
    for name, items in eval_sets.items():
        gold = [it["answer"] for it in items]
        a, b = pre[name], post[name]
        m = mcnemar(a["predictions"], b["predictions"], gold)
        delta = b["accuracy"] - a["accuracy"]
        print(f"{name:<16}{a['accuracy']:>9.4f}{b['accuracy']:>9.4f}{delta:>+9.4f}"
              f"{m['fixed']:>8}{m['broken']:>8}{m['p_value']:>10.3g}")
        summary[name] = {"pre_acc": a["accuracy"], "post_acc": b["accuracy"], "delta": delta,
                         "pre_ci95": a["ci95"], "post_ci95": b["ci95"], "n": a["n"], **m}
    print("Fixed = wrong before, right after; Broken = right before, wrong after; "
          "p = exact McNemar test")
    return summary


def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    if not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU is required for 4-bit QLoRA (did the job request a GPU?)")

    tok = load_tokenizer(args.model_name)
    eval_sets = load_eval_sets(args.max_eval_samples, args.seed)
    sample_items = eval_sets["MedQA-USMLE"][:args.num_generation_samples]
    model = load_4bit_model(args.model_name)

    pre = pre_samples = None
    if not args.skip_pre_eval:
        pre, pre_samples = evaluate_all(model, tok, eval_sets, sample_items, args, "PRE")

    if args.eval_only:
        model = attach_adapter(model, args.adapter_path)
    else:
        from .training import train_qlora
        model = train_qlora(model, tok, args)

    post, post_samples = evaluate_all(model, tok, eval_sets, sample_items, args, "POST")

    report = {"config": vars(args), "post": post}
    if pre is not None:
        report["pre"] = pre
        report["comparison"] = compare(pre, post, eval_sets)
    with open(os.path.join(args.output_dir, "results.json"), "w") as f:
        json.dump(report, f, indent=2)

    samples = [{"question": it["question"], "options": dict(zip(LETTERS, it["options"])),
                "gold": it["answer"], "pre": pre_samples[i] if pre_samples else None,
                "post": post_samples[i]} for i, it in enumerate(sample_items)]
    with open(os.path.join(args.output_dir, "samples.json"), "w") as f:
        json.dump(samples, f, indent=2, ensure_ascii=False)
    print(f"\nResults written to {args.output_dir}/ (results.json, samples.json, train_log.json)")


if __name__ == "__main__":
    main()
