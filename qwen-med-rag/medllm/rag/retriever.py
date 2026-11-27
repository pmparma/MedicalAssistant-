"""The vector index: saving, loading and searching.

An index is a folder with three files:
    embeddings.pt  (N, dim) float16 tensor, one unit vector per passage
    chunks.jsonl   passage text + title + source, same order as the vectors
    meta.json      embedding model name, source, counts

Search is exact (brute-force) cosine similarity: one matrix multiply on the GPU,
which takes milliseconds for ~100k passages. No vector database needed.
"""

import json
import os
from typing import Dict, List

import torch

from .embedder import Embedder

EMB_FILE, CHUNKS_FILE, META_FILE = "embeddings.pt", "chunks.jsonl", "meta.json"


def save_index(index_dir: str, vectors: torch.Tensor, chunks: List[Dict], meta: Dict):
    os.makedirs(index_dir, exist_ok=True)
    torch.save(vectors, os.path.join(index_dir, EMB_FILE))
    with open(os.path.join(index_dir, CHUNKS_FILE), "w") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    with open(os.path.join(index_dir, META_FILE), "w") as f:
        json.dump(meta, f, indent=2)


class Retriever:
    def __init__(self, index_dir: str, device: str = None):
        meta_path = os.path.join(index_dir, META_FILE)
        if not os.path.exists(meta_path):
            raise SystemExit(
                f"No index found in {os.path.abspath(index_dir)}.\n"
                f"Build it first:  python -u -m medllm.rag.build_index --index_dir {index_dir}\n"
                "and pass the same --index_dir to ask / evaluate.")
        with open(meta_path) as f:
            self.meta = json.load(f)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.vecs = torch.load(os.path.join(index_dir, EMB_FILE)).to(self.device)
        if not self.device.startswith("cuda"):
            self.vecs = self.vecs.float()
        with open(os.path.join(index_dir, CHUNKS_FILE)) as f:
            self.chunks = [json.loads(line) for line in f]
        self.embedder = Embedder(self.meta["embed_model"], self.device)
        print(f"[rag] index: {self.meta['num_chunks']} chunks from {self.meta['source']} "
              f"(embedder {self.meta['embed_model']})")

    def search(self, queries: List[str], k: int = 5, batch_size: int = 64) -> List[List[Dict]]:
        """Top-k passages for each query, each with a cosine `score`."""
        results = []
        for s in range(0, len(queries), batch_size):
            q = self.embedder.encode(queries[s:s + batch_size], is_query=True)
            q = q.to(self.device).to(self.vecs.dtype)
            scores, idx = (q @ self.vecs.T).topk(k, dim=-1)
            for srow, irow in zip(scores.tolist(), idx.tolist()):
                results.append([dict(self.chunks[j], score=s_) for s_, j in zip(srow, irow)])
        return results


def format_context(docs: List[Dict], tokenizer, max_ctx_tokens: int = 1500) -> str:
    """Numbered references for the prompt, cut to a token budget."""
    parts, used = [], 0
    for i, d in enumerate(docs, 1):
        piece = f"[{i}] {d['title']}\n{d['text']}".strip()
        ids = tokenizer(piece, add_special_tokens=False)["input_ids"]
        if used + len(ids) > max_ctx_tokens:
            remaining = max_ctx_tokens - used
            if remaining > 64:  # keep a truncated passage rather than nothing
                parts.append(tokenizer.decode(ids[:remaining]) + " ...")
            break
        parts.append(piece)
        used += len(ids)
    return "\n\n".join(parts)
