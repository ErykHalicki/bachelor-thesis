#!/bin/bash
# Expert demonstrations -> pretraining on them alone -> serial practice, as dependent Slurm
# jobs on eryk-pc. Extra main.py overrides go to all three stages.
#
#   scripts/local/gcsearch_expert_pipeline.sh [key=value ...]
set -euo pipefail
cd "$(dirname "$0")/../.."
run="scripts/local/gcsearch.sbatch"
cfg=(run=gcsearch_pusht_expert "$@")
collect=$(sbatch --parsable --gres=shard:1 --mem=10000 --time=03:00:00 --job-name=gcs-collect \
    $run "${cfg[@]}" experiment.tasks=[collect_expert])
pretrain=$(sbatch --parsable --dependency=afterok:$collect --gres=shard:1 --mem=10000 --time=03:00:00 \
    --job-name=gcs-pretrain $run "${cfg[@]}" experiment.tasks=[pretrain])
practice=$(sbatch --parsable --dependency=afterok:$pretrain --gres=shard:1 --mem=12000 --time=2-00:00:00 \
    --job-name=gcs-practice $run "${cfg[@]}" experiment.tasks=[practice])
echo "collect $collect -> pretrain $pretrain -> practice $practice"
