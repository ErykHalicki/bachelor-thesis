#!/bin/bash
# One gcsearch run on eryk-pc through the local Slurm. The first argument picks
# thesis.algorithms.gcsearch.{pretrain,practice}; the rest are the config and key=value overrides:
#
#   sbatch scripts/local/gcsearch.sbatch pretrain configs/gcsearch/pusht.yaml
#   sbatch --gres=shard:1 scripts/local/gcsearch.sbatch practice configs/gcsearch/pusht.yaml seed=1
#
# A sweep is a job array whose task id becomes the seed and the run's output directory:
#
#   sbatch --array=0-3 --gres=shard:1 scripts/local/gcsearch.sbatch practice configs/gcsearch/pusht.yaml
#SBATCH --partition=main
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12000
#SBATCH --job-name=gcsearch
#SBATCH --output=outputs/slurm/%x-%A_%a.out

set -euo pipefail
export PYTHONUNBUFFERED=1 MUJOCO_GL=egl PYTHONWARNINGS=ignore
kind=$1
config=$2
shift 2
extra=()
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    read -r out name < <(.venv/bin/python -c "import yaml,sys; c=yaml.safe_load(open(sys.argv[1])); print(c['$kind']['out_dir'], c.get('wandb', {}).get('name', 'gcsearch'))" "$config")
    s=$SLURM_ARRAY_TASK_ID
    extra=(seed="$s" "$kind.out_dir=$out/seed$s" "wandb.name=${name}_${kind}_seed$s")
fi
echo "job $SLURM_JOB_ID on $(hostname): $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
srun .venv/bin/python -m thesis.algorithms.gcsearch.$kind "$config" "${extra[@]}" "$@"
