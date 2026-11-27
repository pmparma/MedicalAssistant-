#!/usr/bin/env bash
#SBATCH --job-name=rag-index
#SBATCH --partition=vm3_slurm_partition
#SBATCH --gres=gpu:1
#SBATCH --exclusive
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Build the vector index into $INDEX_DIR.
# Usage (from project root):
#   sbatch slurm/build_index.sbatch                                   # MedRAG textbooks
#   INDEX_DIR=$WORK/indexes/my_docs sbatch slurm/build_index.sbatch --docs_dir $WORK/med_docs

set -Eeuo pipefail
source "$HOME/.tracka_environment"
source "$HOME/venv/bin/activate"

source slurm/common.sh

python -m medllm.rag.build_index --index_dir "$INDEX_DIR" "$@"
