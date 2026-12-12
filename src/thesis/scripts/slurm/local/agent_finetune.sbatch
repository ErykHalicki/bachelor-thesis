#!/bin/bash
# The agent's LoRA policy update (task agent_finetune) on eryk-pc, in the training
# environment (`uv sync --extra agent-train` with UV_PROJECT_ENVIRONMENT=.venv-agent-train):
#
#   sbatch src/thesis/scripts/slurm/local/agent_finetune.sbatch run=agent_finetune_small dataset.roots=[<dataset>]
#   sbatch --gres=gpu:v100:1,gpu:rtx2060:1 --mem=27500M -c 12 -t 2:00:00 \
#       src/thesis/scripts/slurm/local/agent_finetune.sbatch run=agent_finetune_qwen4 dataset.roots=[<dataset>]
#
# The small model fits the 2060; Qwen4-35B needs the V100 (and its host-RAM/NVMe offload).
# AGENT_VENV picks another environment.
#SBATCH --partition=main
#SBATCH --gres=gpu:rtx2060:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12000
#SBATCH --time=01:00:00
#SBATCH --job-name=agent-finetune
#SBATCH --output=outputs/slurm/%x-%j.out

set -euo pipefail
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
VENV=${AGENT_VENV:-$PWD/.venv-agent-train}
export PYTHONPATH=$PWD/src${PYTHONPATH:+:$PYTHONPATH}
echo "job $SLURM_JOB_ID on $(hostname): $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | paste -sd';')"
srun "$VENV/bin/python" main.py "$@"
