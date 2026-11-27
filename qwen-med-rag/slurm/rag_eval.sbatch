#!/usr/bin/env bash
#SBATCH --job-name=rag-eval
#SBATCH --partition=vm3_slurm_partition
#SBATCH --gres=gpu:1
#SBATCH --exclusive
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#
#
# MedQA accuracy: base / base+RAG / finetuned / finetuned+RAG.
# Needs the index ($INDEX_DIR) to exist - run build_index.sbatch first.
# Usage (from project root):
#   sbatch slurm/rag_eval.sbatch
#   sbatch slurm/rag_eval.sbatch --max_eval_samples 100      # quick check

set -Eeuo pipefail
source "$HOME/.tracka_environment"
source "$HOME/venv/bin/activate"

source slurm/common.sh

python -m medllm.rag.evaluate \
    --index_dir "$INDEX_DIR" \
    --adapter_path "$ADAPTER" \
    --output_dir "$OUTPUTS/rag_eval-$SLURM_JOB_ID" "$@"
