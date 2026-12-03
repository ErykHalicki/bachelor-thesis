#!/bin/bash
# One method of the gcsearch comparison, its seeds run in parallel on one GPU slot (a serial
# run barely loads the GPU). kind: offline (baselines.py), online (online.py) or practice
# (gcsearch's own serial practice). Results go under $ROOT/<kind>/<method>_seed<s>.
#
#   sbatch scripts/local/gcsearch_compare.sbatch offline gciql
#   sbatch scripts/local/gcsearch_compare.sbatch online sac online.updates_per_episode=250
#SBATCH --partition=main
#SBATCH --gres=shard:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=9000
#SBATCH --time=1-00:00:00
#SBATCH --job-name=gcs-compare
#SBATCH --output=outputs/slurm/%x-%j.out

set -euo pipefail
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
kind=$1
method=$2
shift 2
config=${CONFIG:-configs/gcsearch/pusht_expert.yaml}
root=${ROOT:-/mnt/hdd/gcsearch/compare}
tag=${TAG:-$method}
seeds=${SEEDS:-"0 1 2"}
mkdir -p outputs/slurm/compare
echo "job $SLURM_JOB_ID: $kind $tag seeds $seeds on $(nvidia-smi --query-gpu=name --format=csv,noheader)"
for s in $seeds; do
    case $kind in
        offline) args=(-m thesis.algorithms.gcsearch.baselines.offline "$config" baseline.method="$method"
                       baseline.out_dir="$root/offline_$tag" baseline.tag="$tag") ;;
        online)  args=(-m thesis.algorithms.gcsearch.baselines.online "$config" online.method="$method"
                       online.out_dir="$root/online_$tag" online.tag="$tag") ;;
        practice) args=(-m thesis.algorithms.gcsearch.practice "$config" practice.out_dir="$root/online_$tag/gcsearch_seed$s"
                        wandb.project=thesis-gcsearch-baselines wandb.name="online_${tag}_seed$s") ;;
        *) echo "unknown kind $kind"; exit 1 ;;
    esac
    .venv/bin/python "${args[@]}" seed="$s" "$@" > "outputs/slurm/compare/${kind}_${tag}_seed$s-$SLURM_JOB_ID.log" 2>&1 &
done
wait
