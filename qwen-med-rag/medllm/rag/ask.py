"""Ask questions with retrieval; answers and sources are printed and optionally saved.

    # one question
    python -u -m medllm.rag.ask --index_dir IDX --adapter_path ADAPTER --question "..."
    # many questions (one per line), saved as JSON lines
    python -u -m medllm.rag.ask --index_dir IDX --adapter_path ADAPTER \
        --questions_file questions.txt --output_file answers.jsonl
    # interactive (needs a terminal: srun --pty, not sbatch)
    python -u -m medllm.rag.ask --index_dir IDX --adapter_path ADAPTER
"""

import argparse
import json
from datetime import datetime

import torch

from ..modeling import DEFAULT_MODEL, adapter_ctx, load_model_and_tokenizer
from ..prompts import build_free_prompt
from .retriever import Retriever, format_context


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--index_dir", default=None)
    p.add_argument("--model_name", default=DEFAULT_MODEL)
    p.add_argument("--adapter_path", default=None, help="LoRA adapter from fine-tuning")
    p.add_argument("--top_k", type=int, default=5)
    p.add_argument("--max_ctx_tokens", type=int, default=1500)
    p.add_argument("--max_new_tokens", type=int, default=512)
    p.add_argument("--question", default=None)
    p.add_argument("--questions_file", default=None, help="Text file, one question per line")
    p.add_argument("--output_file", default=None, help="Append results here as JSON lines")
    p.add_argument("--no_rag", action="store_true", help="Answer without retrieval")
    p.add_argument("--base", action="store_true", help="Disable the adapter (base model)")
    args = p.parse_args()
    if not args.no_rag and not args.index_dir:
        p.error("--index_dir is required unless --no_rag")
    return args


@torch.no_grad()
def answer_question(model, tok, retriever, question, args):
    docs, context = [], None
    if retriever is not None:
        docs = retriever.search([question], k=args.top_k)[0]
        context = format_context(docs, tok, args.max_ctx_tokens)
    enc = tok(build_free_prompt(tok, question, context), return_tensors="pt",
              add_special_tokens=False).to(model.device)
    with adapter_ctx(model, use_adapter=not args.base):
        gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id)
    answer = tok.decode(gen[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    return {
        "time": datetime.now().isoformat(timespec="seconds"),
        "question": question,
        "answer": answer,
        "model": "base" if (args.base or not args.adapter_path) else "finetuned",
        "rag": retriever is not None,
        "sources": [{"rank": i, "title": d["title"], "score": round(d["score"], 4),
                     "text": d["text"]} for i, d in enumerate(docs, 1)],
    }


def print_result(r):
    print(f"\n=== QUESTION ===\n{r['question']}\n\n=== ANSWER ===\n{r['answer']}")
    if r["sources"]:
        print("\n=== SOURCES ===")
        for s in r["sources"]:
            print(f"[{s['rank']}] ({s['score']:.3f}) {s['title']}: {s['text'][:150]}...")


def main():
    args = parse_args()
    model, tok = load_model_and_tokenizer(args.model_name, args.adapter_path)
    retriever = None if args.no_rag else Retriever(args.index_dir, str(model.device))
    out = open(args.output_file, "a") if args.output_file else None

    def handle(q):
        r = answer_question(model, tok, retriever, q, args)
        print_result(r)
        if out:
            out.write(json.dumps(r, ensure_ascii=False) + "\n")
            out.flush()

    if args.question:
        handle(args.question)
    elif args.questions_file:
        with open(args.questions_file) as f:
            questions = [line.strip() for line in f if line.strip()]
        print(f"[ask] {len(questions)} questions from {args.questions_file}")
        for q in questions:
            handle(q)
    else:
        while True:
            try:
                q = input("\nQuestion (blank to quit): ").strip()
            except EOFError:
                break
            if not q:
                break
            handle(q)

    if out:
        out.close()
        print(f"\n[ask] results appended to {args.output_file}")


if __name__ == "__main__":
    main()
