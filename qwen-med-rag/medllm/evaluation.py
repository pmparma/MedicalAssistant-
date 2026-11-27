"""Multiple-choice scoring and free-text generation."""

import time
from typing import Dict, List

import torch

from .prompts import LETTERS
from .stats import accuracy_ci95


def letter_token_ids(tokenizer) -> List[List[int]]:
    """Token ids for each option letter (' A' and 'A' variants)."""
    ids = []
    for L in LETTERS:
        variants = set()
        for s in (f" {L}", L):
            t = tokenizer.encode(s, add_special_tokens=False)
            if len(t) == 1:
                variants.add(t[0])
        assert variants, f"no single-token id for letter {L}"
        ids.append(sorted(variants))
    return ids


@torch.no_grad()
def score_mcq(model, tokenizer, prompts: List[str], gold: List[str],
              batch_size: int = 8, desc: str = "") -> Dict:
    """Append 'Answer:' to each prompt and pick the letter with the highest
    next-token log-probability. Deterministic; no answer parsing."""
    model.eval()
    tokenizer.padding_side = "left"
    lids = letter_token_ids(tokenizer)
    preds, t0 = [], time.time()
    for start in range(0, len(prompts), batch_size):
        batch = [p + "Answer:" for p in prompts[start:start + batch_size]]
        enc = tokenizer(batch, return_tensors="pt", padding=True,
                        add_special_tokens=False).to(model.device)
        logprobs = torch.log_softmax(model(**enc).logits[:, -1, :].float(), dim=-1)
        scores = torch.stack([torch.logsumexp(logprobs[:, i], dim=-1) for i in lids], dim=-1)
        preds += [LETTERS[int(r.argmax())] for r in scores]
        if (start // batch_size) % 25 == 0 or len(preds) == len(prompts):
            acc = sum(p == g for p, g in zip(preds, gold)) / len(preds)
            print(f"  [{desc}] {len(preds)}/{len(prompts)} running acc={acc:.4f}")
    correct = sum(p == g for p, g in zip(preds, gold))
    acc = correct / len(prompts)
    ci = accuracy_ci95(acc, len(prompts))
    print(f"  [{desc}] accuracy={acc:.4f} (±{ci:.4f}) in {time.time() - t0:.0f}s")
    return {"accuracy": acc, "ci95": ci, "n": len(prompts), "correct": correct,
            "predictions": preds}


@torch.no_grad()
def generate(model, tokenizer, prompts: List[str], max_new_tokens: int = 256) -> List[str]:
    """Greedy generation, one prompt at a time."""
    model.eval()
    tokenizer.padding_side = "left"
    outs = []
    for prompt in prompts:
        enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tokenizer.pad_token_id, use_cache=True)
        outs.append(tokenizer.decode(gen[0, enc["input_ids"].shape[1]:],
                                     skip_special_tokens=True).strip())
    return outs
