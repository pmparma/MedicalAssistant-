# qwen-med-rag

QLoRA fine-tuning of **Qwen2.5-7B-Instruct** for medical question answering, plus
**RAG** (retrieval-augmented generation) on top of the fine-tuned model, with
before/after evaluation on MedQA (USMLE) and MedMCQA.

## Project structure

```
qwen-med-rag/
├── medllm/                     # the Python package
│   ├── prompts.py              # prompt formats shared by training, eval and RAG
│   ├── modeling.py             # 4-bit model / tokenizer / LoRA adapter loading
│   ├── data.py                 # MedQA + MedMCQA loading, tokenization, batching
│   ├── training.py             # QLoRA training loop
│   ├── evaluation.py           # multiple-choice scoring, generation
│   ├── stats.py                # confidence intervals, McNemar test
│   ├── compat.py               # transformers 4.x / 5.x compatibility
│   ├── finetune.py             # CLI: pre-eval -> train -> post-eval
│   └── rag/
│       ├── corpus.py           # textbooks / your documents -> chunks
│       ├── embedder.py         # BGE embedding model
│       ├── retriever.py        # vector index: save, load, search
│       ├── build_index.py      # CLI: build an index
│       ├── ask.py              # CLI: ask questions (print + save answers)
│       └── evaluate.py         # CLI: base / +RAG / finetuned / +RAG accuracy
├── slurm/
│   ├── common.sh               # shared paths + environment (edit once)
│   ├── finetune.sbatch
│   ├── build_index.sbatch
│   ├── rag_eval.sbatch
│   └── ask.sbatch
├── tests/test_core.py          # fast CPU tests (pytest)
├── questions.txt               # example questions for ask.sbatch
├── logs/                       # Slurm logs
├── requirements.txt
└── pyproject.toml
```

Large artifacts (checkpoints, adapters, indexes, results) are written under `$WORK`
(set in `slurm/common.sh`), not inside the repo.

## 1. Setup (login node, once)

```bash
cd /storage/tracka/users/learner02/parma/qwen-med-rag
conda create -n qwen-med python=3.11 -y      # skip if the env exists
conda activate qwen-med
pip install -r requirements.txt
pytest -q                                     # 8 fast tests, no GPU needed
```

Edit the top of **`slurm/common.sh`**: `WORK`, `ADAPTER`, `INDEX_DIR`, `CONDA_BASE`
(`conda info --base`), `CONDA_ENV`. Also check `--partition` / `--gres` in the
`.sbatch` files match your cluster.

**If compute nodes have no internet**, pre-download on the login node and then
uncomment `export HF_HUB_OFFLINE=1` in `common.sh`:

```bash
huggingface-cli download Qwen/Qwen2.5-7B-Instruct
huggingface-cli download BAAI/bge-base-en-v1.5
python -c "from datasets import load_dataset as l; l('openlifescienceai/medmcqa'); l('GBaker/MedQA-USMLE-4-options'); l('MedRAG/textbooks')"
```

## 2. Workflow

All commands run **from the project root**. Each job's log is `logs/<name>-<jobid>.out`.

| Step | Command | Output |
|---|---|---|
| Fine-tune (pre-eval, train, post-eval) | `sbatch slurm/finetune.sbatch` | `$WORK/checkpoints/job-<id>/` |
| Build RAG index | `sbatch slurm/build_index.sbatch` | `$INDEX_DIR/` |
| Evaluate RAG | `sbatch slurm/rag_eval.sbatch` | `$OUTPUTS/rag_eval-<id>/` |
| Ask questions | `sbatch slurm/ask.sbatch` | log + `$OUTPUTS/answers.jsonl` |

Extra arguments are passed through to Python, e.g. a smoke test:

```bash
sbatch slurm/finetune.sbatch --max_train_samples 500 --max_eval_samples 100
sbatch slurm/rag_eval.sbatch --max_eval_samples 100
```

Index your own documents (`.txt`, `.md`, `.pdf`, subfolders included) into a separate index:

```bash
INDEX_DIR=$WORK/indexes/my_docs sbatch slurm/build_index.sbatch --docs_dir $WORK/med_docs
INDEX_DIR=$WORK/indexes/my_docs sbatch slurm/ask.sbatch
```

Use a different adapter for any job: `ADAPTER=$WORK/checkpoints/job-200/adapter sbatch slurm/rag_eval.sbatch`

### Interactive Q&A

`sbatch` jobs cannot read keyboard input, so use an interactive GPU session:

```bash
srun --partition=vm3_slurm --gres=gpu:1 --mem=32G --time=1:00:00 --pty bash
source slurm/common.sh
python -m medllm.rag.ask --index_dir $INDEX_DIR --adapter_path $ADAPTER --output_file answers.jsonl
```

Flags: `--no_rag` (no retrieval), `--base` (adapter off), `--top_k 5`, `--max_ctx_tokens 1500`.

### Running without Slurm

Every CLI is a module: `python -u -m medllm.finetune --help`,
`python -u -m medllm.rag.build_index --help`, `... rag.ask --help`, `... rag.evaluate --help`.

## 3. Outputs

**Fine-tuning** (`$WORK/checkpoints/job-<id>/`)
- `adapter/` – the LoRA weights (keep this; it *is* the fine-tuned model)
- `checkpoints/` – intermediate snapshots (safe to delete after training)
- `train_log.json` – training / validation loss history
- `results.json` – pre/post accuracy, CI, fixed/broken counts, McNemar p-value, all predictions
- `samples.json` – free-text answers before vs after for 5 questions

**RAG index** (`$INDEX_DIR/`) – `embeddings.pt` (vectors), `chunks.jsonl` (passage text), `meta.json`.
Search is exact cosine similarity in PyTorch; no vector database is needed at this scale.

**RAG eval** – `rag_results.json` (4 setups + paired tests), `rag_examples.json`
(20 questions with retrieved passages, to check retrieval quality).

**Ask** – one JSON line per question in `answers.jsonl`: question, answer, model, sources.

## 4. Results so far (job-129, 20k MedMCQA examples, 1 epoch)

| Test set | Before | After | Δ | Fixed / Broken | p (McNemar) |
|---|---|---|---|---|---|
| MedQA-USMLE (1,273, not trained on) | 59.1% | 61.3% | +2.2 | 101 / 73 | 0.04 |
| MedMCQA val (4,183) | 55.8% | 59.9% | +4.1 | 461 / 289 | 4e-10 |

## 5. Troubleshooting

| Symptom | Fix |
|---|---|
| Log shows no `print` output | `PYTHONUNBUFFERED=1` is set in `common.sh`; make sure the job sources it |
| `ModuleNotFoundError: datasets` | env not activated in the job: check `CONDA_BASE` / `CONDA_ENV` in `common.sh` |
| `ModuleNotFoundError: medllm` | submit from the project root (the job runs in the submit directory) |
| `No index found in ...` | run `build_index.sbatch` first, with the same `INDEX_DIR` |
| `squeue --me` shows `PD (Resources)` | waiting for a free GPU; `scontrol show job <id>` shows the estimate |
| Job disappears instantly, no log | `logs/` missing – it is created by the repo; don't delete it |
| `unexpected keyword argument` in TrainingArguments | handled by `compat.py`; unsupported args are skipped with a note |

> For research and education only; model answers are not medical advice.
