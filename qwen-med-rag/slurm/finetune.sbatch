#!/usr/bin/env bash
#SBATCH --job-name=qlora_ft
#SBATCH --partition=vm3_slurm_partition
#SBATCH --gres=gpu:1
#SBATCH --exclusive
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Pre-eval -> QLoRA training -> post-eval.
# Usage (from project root):
#   sbatch slurm/finetune.sbatch
#   sbatch slurm/finetune.sbatch --max_train_samples 500 --max_eval_samples 100   # smoke test
# The new adapter lands in $WORK/checkpoints/job-<jobid>/adapter

set -Eeuo pipefail
source "$HOME/.tracka_environment"
source "$HOME/venv/bin/activate"

source slurm/common.sh

python -m medllm.finetune --output_dir "$WORK/checkpoints/job-$SLURM_JOB_ID" "$@"
