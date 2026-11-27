"""MedQA-USMLE accuracy with and without retrieval, from one model load:

    base | base+RAG | finetuned | finetuned+RAG   (last two need --adapter_path)

    python -u -m medllm.rag.evaluate --index_dir IDX --adapter_path ADAPTER --output_dir OUT
"""

import argparse
import json
import os

from ..data import load_medqa_test
from ..evaluation import score_mcq
from ..modeling import DEFAULT_MODEL, adapter_ctx, load_model_and_tokenizer
from ..prompts import build_mcq_prompt
from ..stats import mcnemar
from .retriever import Retriever, format_context

PAIRS = [("base", "base+RAG"), ("base", "finetuned"),
         ("finetuned", "finetuned+RAG"), ("base", "finetuned+RAG")]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--index_dir", required=True)
    p.add_argument("--model_name", default=DEFAULT_MODEL)
    p.add_argument("--adapter_path", default=None)
    p.add_argument("--output_dir", default="./outputs/rag_eval")
    p.add_argument("--top_k", type=int, default=5)
    p.add_argument("--max_ctx_tokens", type=int, default=1500)
    p.add_argument("--max_eval_samples", type=int, default=None)
    p.add_argument("--eval_batch_size", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    items = load_medqa_test(args.max_eval_samples, args.seed)
    gold = [it["answer"] for it in items]
    print(f"[eval] MedQA-USMLE test: {len(items)} questions")

    model, tok = load_model_and_tokenizer(args.model_name, args.adapter_path)
    retriever = Retriever(args.index_dir, str(model.device))

    # retrieve once; the same passages are used for base and fine-tuned
    queries = [it["question"] + " " + " ".join(it["options"]) for it in items]
    all_docs = retriever.search(queries, k=args.top_k)
    contexts = [format_context(d, tok, args.max_ctx_tokens) for d in all_docs]

    plain = [build_mcq_prompt(tok, it["question"], it["options"]) for it in items]
    rag = [build_mcq_prompt(tok, it["question"], it["options"], c) for it, c in zip(items, contexts)]

    setups = [("base", False, plain), ("base+RAG", False, rag)]
    if args.adapter_path:
        setups += [("finetuned", True, plain), ("finetuned+RAG", True, rag)]

    results = {}
    for name, use_adapter, prompts in setups:
        print(f"\n===== {name} =====")
        # RAG prompts are ~4x longer: halve the batch to keep memory similar
        bs = args.eval_batch_size if prompts is plain else max(1, args.eval_batch_size // 2)
        with adapter_ctx(model, use_adapter):
            results[name] = score_mcq(model, tok, prompts, gold, bs, name)

    comparisons = {f"{a} -> {b}": mcnemar(results[a]["predictions"], results[b]["predictions"], gold)
                   for a, b in PAIRS if a in results and b in results}

    print("\n================ MedQA-USMLE accuracy ================")
    for name, r in results.items():
        print(f"{name:<16}{r['accuracy']:.4f} ±{r['ci95']:.4f}  ({r['correct']}/{r['n']})")
    print("\nPaired comparisons (exact McNemar test):")
    for k, v in comparisons.items():
        print(f"{k:<28} fixed={v['fixed']:<4} broken={v['broken']:<4} p={v['p_value']:.3g}")

    with open(os.path.join(args.output_dir, "rag_results.json"), "w") as f:
        json.dump({"config": vars(args), "index": retriever.meta, "n": len(items),
                   "results": results, "comparisons": comparisons}, f, indent=2)
    examples = [{"question": it["question"], "gold": it["answer"],
                 **{n: results[n]["predictions"][i] for n in results},
                 "retrieved": [{"title": d["title"], "score": round(d["score"], 4),
                                "text": d["text"][:300]} for d in all_docs[i]]}
                for i, it in enumerate(items[:20])]
    with open(os.path.join(args.output_dir, "rag_examples.json"), "w") as f:
        json.dump(examples, f, indent=2, ensure_ascii=False)
    print(f"\nSaved {args.output_dir}/rag_results.json and rag_examples.json")


if __name__ == "__main__":
    main()
