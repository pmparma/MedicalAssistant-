"""Sentence embeddings (BGE family: CLS pooling + L2 normalisation)."""

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

DEFAULT_EMBED_MODEL = "BAAI/bge-base-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder:
    def __init__(self, name: str = DEFAULT_EMBED_MODEL, device: str = None):
        self.name = name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(self.device).eval()
        if self.device.startswith("cuda"):
            self.model = self.model.half()
        self.query_prefix = BGE_QUERY_PREFIX if "bge" in name.lower() else ""

    @torch.no_grad()
    def encode(self, texts, batch_size=128, max_length=512, is_query=False) -> torch.Tensor:
        """Returns an (N, dim) float16 CPU tensor of unit-length vectors."""
        out = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            if is_query:
                batch = [self.query_prefix + t for t in batch]
            enc = self.tok(batch, padding=True, truncation=True, max_length=max_length,
                           return_tensors="pt").to(self.device)
            cls = self.model(**enc).last_hidden_state[:, 0]
            out.append(F.normalize(cls.float(), dim=-1).half().cpu())
        return torch.cat(out)
