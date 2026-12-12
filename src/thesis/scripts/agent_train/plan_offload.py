"""Print the placement `algorithm.placement.plan` gives for an episode length (see
thesis.algorithms.vlm_backends.offload_plan).

    python -m thesis.scripts.agent_train.plan_offload 24576
"""
import json
import sys

from thesis.algorithms.vlm_backends.offload_plan import plan

if __name__ == "__main__":
    print(json.dumps(plan(int(sys.argv[1])), indent=1))
