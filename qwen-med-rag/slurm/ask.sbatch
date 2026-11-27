#!/usr/bin/env bash
#SBATCH --job-name=rag-ask
#SBATCH --partition=vm3_slurm_partition
#SBATCH --gres=gpu:1
#SBATCH --exclusive
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Answer a file of questions (one per line) with the fine-tuned model + RAG.
# Answers are printed to the log AND saved to $OUTPUTS/answers.jsonl
# Usage (from project root):
#   sbatch slurm/ask.sbatch                         # uses questions.txt
#   sbatch slurm/ask.sbatch --questions_file my_questions.txt
# For interactive Q&A use an interactive session instead (see README).

set -Eeuo pipefail
source "$HOME/.tracka_environment"
source "$HOME/venv/bin/activate"

source slurm/common.sh

python -m medllm.rag.ask \
    --index_dir "$INDEX_DIR" \
    --adapter_path "$ADAPTER" \
    --questions_file questions.txt \
    --output_file "$OUTPUTS/answers.jsonl" "$@"
