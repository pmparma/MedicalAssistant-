"""Datasets: MedQA / MedMCQA loading, tokenization and batching."""

import random
from dataclasses import dataclass
from typing import Dict, List

import torch

from .prompts import LETTERS, build_mcq_prompt, build_target

MEDQA_ID = "GBaker/MedQA-USMLE-4-options"
MEDMCQA_ID = "openlifescienceai/medmcqa"


def _load_dataset(*args, **kwargs):
    from datasets import load_dataset
    return load_dataset(*args, **kwargs)


def _subsample(items, max_n, seed):
    if max_n and len(items) > max_n:
        return random.Random(seed).sample(items, max_n)
    return items


def medmcqa_to_item(ex) -> Dict:
    return {
        "question": ex["question"],
        "options": [ex["opa"], ex["opb"], ex["opc"], ex["opd"]],
        "answer": LETTERS[int(ex["cop"])],
        "explanation": ex.get("exp") or "",
        "subject": ex.get("subject_name") or "",
    }


def load_medqa_test(max_n=None, seed=42) -> List[Dict]:
    """MedQA-USMLE 4-option test split (1,273 questions). Never used for training."""
    ds = _load_dataset(MEDQA_ID, split="test")
    items = [{"question": ex["question"],
              "options": [ex["options"][L] for L in LETTERS],
              "answer": ex["answer_idx"].strip()} for ex in ds]
    return _subsample(items, max_n, seed)


def load_medmcqa_val(max_n=None, seed=42) -> List[Dict]:
    """MedMCQA validation split (4,183 questions). Held out from training."""
    ds = _load_dataset(MEDMCQA_ID, split="validation")
    return _subsample([medmcqa_to_item(ex) for ex in ds], max_n, seed)


def load_eval_sets(max_n=None, seed=42) -> Dict[str, List[Dict]]:
    sets = {"MedQA-USMLE": load_medqa_test(max_n, seed),
            "MedMCQA-val": load_medmcqa_val(max_n, seed)}
    for name, items in sets.items():
        print(f"[data] eval set {name}: {len(items)} questions")
    return sets


def load_train_items(n, seed=42) -> List[Dict]:
    """MedMCQA train rows with a usable explanation and a single correct answer."""
    ds = _load_dataset(MEDMCQA_ID, split="train")
    ds = ds.filter(lambda ex: ex["exp"] is not None and len(ex["exp"].strip()) > 20
                   and ex["choice_type"] == "single")
    ds = ds.shuffle(seed=seed)
    if n:
        ds = ds.select(range(min(n, len(ds))))
    items = [medmcqa_to_item(ex) for ex in ds]
    print(f"[data] training items: {len(items)}")
    return items


def tokenize_items(items, tokenizer, max_len) -> List[Dict]:
    """Prompt + target token ids; prompt tokens get label -100 so loss is on the answer only."""
    rows = []
    for it in items:
        prompt = build_mcq_prompt(tokenizer, it["question"], it["options"])
        target = build_target(it["answer"], it["explanation"]) + tokenizer.eos_token + "\n"
        p_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        t_ids = tokenizer(target, add_special_tokens=False)["input_ids"]
        if len(p_ids) >= max_len - 8:
            continue
        rows.append({"input_ids": (p_ids + t_ids)[:max_len],
                     "labels": ([-100] * len(p_ids) + t_ids)[:max_len]})
    return rows


class ListDataset(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


@dataclass
class PadCollator:
    pad_id: int

    def __call__(self, batch):
        L = max(len(b["input_ids"]) for b in batch)
        ids, labels, mask = [], [], []
        for b in batch:
            n, pad = len(b["input_ids"]), L - len(b["input_ids"])
            ids.append(b["input_ids"] + [self.pad_id] * pad)
            labels.append(b["labels"] + [-100] * pad)
            mask.append([1] * n + [0] * pad)
        return {"input_ids": torch.tensor(ids, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
                "attention_mask": torch.tensor(mask, dtype=torch.long)}
