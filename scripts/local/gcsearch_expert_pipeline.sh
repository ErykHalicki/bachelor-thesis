#!/bin/bash
# Expert demonstrations -> pretraining on them alone -> serial practice, as dependent Slurm
# jobs on eryk-pc. Extra key=value arguments go to all three stages.
#
#   scripts/local/gcsearch_expert_pipeline.sh [configs/gcsearch/pusht_expert.yaml] [key=value ...]
set -euo pipefail
cd "$(dirname "$0")/../.."
config=${1:-configs/gcsearch/pusht_expert.yaml}
shift || true
run="scripts/local/gcsearch.sbatch"
collect=$(sbatch --parsable --gres=shard:1 --mem=10000 --time=03:00:00 --job-name=gcs-collect \
    $run collect_expert "$config" "$@")
pretrain=$(sbatch --parsable --dependency=afterok:$collect --gres=shard:1 --mem=10000 --time=03:00:00 \
    --job-name=gcs-pretrain $run pretrain "$config" "$@")
practice=$(sbatch --parsable --dependency=afterok:$pretrain --gres=shard:1 --mem=12000 --time=2-00:00:00 \
    --job-name=gcs-practice $run practice "$config" "$@")
echo "collect $collect -> pretrain $pretrain -> practice $practice"
