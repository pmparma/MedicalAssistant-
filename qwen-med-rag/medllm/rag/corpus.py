"""Knowledge sources for the index: MedRAG textbooks or your own documents."""

from pathlib import Path
from typing import Dict, Iterator, List

TEXTBOOKS_ID = "MedRAG/textbooks"
SUPPORTED_SUFFIXES = {".txt", ".md", ".pdf"}


def chunk_text(text: str, chunk_words: int = 250, overlap: int = 50) -> List[str]:
    """Split text into overlapping windows of `chunk_words` words."""
    if not 0 <= overlap < chunk_words:
        raise ValueError("need 0 <= overlap < chunk_words")
    words = text.split()
    step = chunk_words - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + chunk_words]))
        if start + chunk_words >= len(words):
            break
    return chunks


def iter_textbooks(max_docs=None) -> Iterator[Dict]:
    """~126k pre-chunked snippets from 18 medical textbooks (the MedQA reference books)."""
    from datasets import load_dataset
    ds = load_dataset(TEXTBOOKS_ID, split="train")
    text_col = "content" if "content" in ds.column_names else "contents"
    for i, ex in enumerate(ds):
        if max_docs and i >= max_docs:
            break
        text = (ex[text_col] or "").strip()
        if text:
            yield {"title": ex.get("title", "") or "", "text": text, "source": TEXTBOOKS_ID}


def read_file_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in (".txt", ".md"):
        return path.read_text(errors="ignore")
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError:
            print(f"[corpus] skipping {path.name}: `pip install pypdf` to read PDFs")
            return ""
        text = "\n".join((page.extract_text() or "") for page in PdfReader(str(path)).pages)
        if not text.strip():
            print(f"[corpus] warning: no text in {path.name} (scanned PDF? needs OCR)")
        return text
    return ""


def iter_docs_dir(root, chunk_words=250, overlap=50) -> Iterator[Dict]:
    """Chunks from every .txt/.md/.pdf file under `root` (subfolders included)."""
    root = Path(root)
    if not root.is_dir():
        raise SystemExit(f"--docs_dir {root} is not a directory")
    files = sorted(f for f in root.rglob("*") if f.is_file())
    skipped = [f.name for f in files if f.suffix.lower() not in SUPPORTED_SUFFIXES]
    if skipped:
        print(f"[corpus] skipping {len(skipped)} unsupported files, e.g. {skipped[:5]}")
    for f in files:
        if f.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        rel = f.relative_to(root)
        for i, chunk in enumerate(chunk_text(read_file_text(f), chunk_words, overlap), 1):
            if len(chunk) > 50:
                yield {"title": f"{rel} (part {i})", "text": chunk, "source": str(f)}
