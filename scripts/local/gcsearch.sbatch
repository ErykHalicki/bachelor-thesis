#!/bin/bash
# One gcsearch run on eryk-pc through the local Slurm: the arguments go to main.py.
#
#   sbatch scripts/local/gcsearch.sbatch run=gcsearch_pusht experiment.tasks=[pretrain]
#   sbatch --gres=shard:1 scripts/local/gcsearch.sbatch run=gcsearch_pusht experiment.tasks=[practice] seed=1
#
# A sweep is a job array whose task id becomes the seed, the run's name and the output
# directory of the stage(s) it runs (STAGE, default practice):
#
#   STAGE=practice sbatch --array=0-3 --gres=shard:1 scripts/local/gcsearch.sbatch run=gcsearch_pusht experiment.tasks=[practice]
#SBATCH --partition=main
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12000
#SBATCH --job-name=gcsearch
#SBATCH --output=outputs/slurm/%x-%A_%a.out

set -euo pipefail
export PYTHONUNBUFFERED=1 MUJOCO_GL=egl PYTHONWARNINGS=ignore
extra=()
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    stage=${STAGE:-practice}
    s=$SLURM_ARRAY_TASK_ID
    out=$(.venv/bin/python main.py "$@" --cfg job --package gcsearch.$stage 2>/dev/null | sed -n 's/^ *out_dir: //p' | head -1)
    extra=(seed="$s" "gcsearch.$stage.out_dir=$out/seed$s" "name=\${hydra:runtime.choices.run}_${stage}_seed$s")
fi
echo "job $SLURM_JOB_ID on $(hostname): $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
srun .venv/bin/python main.py "$@" "${extra[@]}"
