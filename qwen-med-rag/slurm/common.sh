#!/bin/bash
# Shared settings for every Slurm job in this project.
# Sourced by the *.sbatch files. Edit the paths below ONCE for your cluster.
# Always submit from the project root:  sbatch slurm/<job>.sbatch

# ---- paths (override any of them per job:  ADAPTER=/x sbatch slurm/ask.sbatch) ----
export WORK=${WORK:-/storage/tracka/users/learner02/parma/qwen-med-rag}
export ADAPTER=${ADAPTER:-$WORK/checkpoints/job-154/adapter}
export INDEX_DIR=${INDEX_DIR:-$WORK/indexes/med_textbooks}
export OUTPUTS=${OUTPUTS:-$WORK/outputs}

# ---- runtime ----
export PYTHONUNBUFFERED=1        # print() shows up in the log immediately
# export HF_HUB_OFFLINE=1        # uncomment if compute nodes have no internet
#                                # (download models/datasets on the login node first; see README)

mkdir -p logs "$OUTPUTS"
echo "job=${SLURM_JOB_ID:-local} host=$(hostname) python=$(which python)"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv 2>/dev/null || echo "no GPU visible"
