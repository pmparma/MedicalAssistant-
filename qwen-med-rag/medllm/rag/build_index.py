"""Build a vector index from MedRAG textbooks (default) or your own documents.

    python -u -m medllm.rag.build_index --index_dir /path/to/indexes/med_textbooks
    python -u -m medllm.rag.build_index --index_dir /path/to/indexes/my_docs --docs_dir /path/to/docs
"""

import argparse
import os
import time

import torch

from .corpus import TEXTBOOKS_ID, iter_docs_dir, iter_textbooks
from .embedder import DEFAULT_EMBED_MODEL, Embedder
from .retriever import save_index


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--index_dir", required=True, help="Folder to write the index to")
    p.add_argument("--docs_dir", default=None,
                   help="Your .txt/.md/.pdf files (default: MedRAG textbooks)")
    p.add_argument("--max_docs", type=int, default=None, help="Limit textbook snippets (tests)")
    p.add_argument("--embed_model", default=DEFAULT_EMBED_MODEL)
    p.add_argument("--embed_batch_size", type=int, default=128)
    p.add_argument("--chunk_words", type=int, default=250)
    p.add_argument("--chunk_overlap", type=int, default=50)
    return p.parse_args()


def main():
    args = parse_args()
    if args.docs_dir:
        chunks = list(iter_docs_dir(args.docs_dir, args.chunk_words, args.chunk_overlap))
        source = f"docs_dir:{os.path.abspath(args.docs_dir)}"
    else:
        chunks = list(iter_textbooks(args.max_docs))
        source = TEXTBOOKS_ID
    if not chunks:
        raise SystemExit("No text found to index.")
    print(f"[index] {len(chunks)} chunks from {source}")

    embedder = Embedder(args.embed_model)
    texts = [f"{c['title']}\n{c['text']}" if c["title"] else c["text"] for c in chunks]
    vecs, t0, block = [], time.time(), 10000
    for i in range(0, len(texts), block):
        vecs.append(embedder.encode(texts[i:i + block], batch_size=args.embed_batch_size))
        print(f"[index] embedded {min(i + block, len(texts))}/{len(texts)} "
              f"({time.time() - t0:.0f}s)")
    vecs = torch.cat(vecs)

    save_index(args.index_dir, vecs, chunks, {
        "embed_model": args.embed_model, "source": source,
        "num_chunks": len(chunks), "dim": int(vecs.shape[1]),
        "chunk_words": args.chunk_words, "chunk_overlap": args.chunk_overlap,
    })
    print(f"[index] saved to {args.index_dir}  shape={tuple(vecs.shape)}")


if __name__ == "__main__":
    main()
