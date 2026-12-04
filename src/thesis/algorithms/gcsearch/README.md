# gcsearch: goal-conditioned search and serial practice

A learned goal value, goal policy, chunk Q-function and world model on one feature vector z
per observation, progressive-widening MCTS over them, and serial practice (one world, no
resets, success judged by the value) that improves all of them after every episode. Ported
from the state Push-T prototype in `scratch/gc_search`, and generalized to OCBench from state
or from camera frames.

## Pieces

This package never builds an environment: everything here takes an `env` object
(`thesis.envs.make_env`, interface in `src/thesis/envs/goal_env.py`), so the same code trains in
Push-T, OCBench or any env added there. The envs live in `thesis.envs` (`pusht`, `ocbench_env`,
and the privileged Push-T expert `pusht_expert`), and the stages run as tasks of the `gcsearch` experiment
(`thesis.experiments.gcsearch`): `collect_expert` (expert demonstrations, successful episodes only, resumable), `pretrain`,
`practice`, and the baselines' `offline_baseline` (pretraining data only) and
`online_baseline` (the same serial practice protocol). Before a task builds anything, the
experiment checks it against what the env provides (`requirements` in `build.py`, `provides`
on the env): every task stores simulator snapshots, so none of them runs on a real arm yet.

| module | contents |
|---|---|
| `encoders.py` | obs -> z. `state`: the env's features, goals are `goal_dims` of z. `pixels`: a frozen `thesis.algorithms.encoders` backbone per camera (mean-pooled) + robot joints, goals are the image part |
| `buffer.py` | real episodes as z rows `obs_stride` env steps apart, every normalized env action, snapshots; batches drawn on the device |
| `nets.py` | `Learner`: V (TRL, expectile), HT policy, Q, residual world model, feature `Normalizer` |
| `search.py` | batched PW-MCTS; terminals by the value (`terminal: value`) or the env's check on predicted features (`oracle`, state only) |
| `planners.py` | `search` (max_depth 1 = best-of-N one-step lookahead), `q_rerank` (no world model), `policy` |
| `goals.py` | practice goals: `uniform` (random env state) or `buffer_v` (recent buffer rows with V in a band); held-out tasks |
| `rollout.py` | action conversion and batched evaluation |
| `data.py` | offline episodes: `pusht_npz`, `ocbench_npz` (dense state, or sparse frames whose interval equals the chunk) |
| `baselines/` | comparison methods, one per module (`gcbc`, `flow_gcbc`, `gciql`, `hiql`, `crl`, `sac`, `dreamer`) on `common.py`; `agents.py` registers them |

One decision is `env.chunk` env steps. The policy outputs a normalized chunk (chunk x
action_dim); the env executes it times `action_scale`. Robot hours are decisions x chunk /
control rate.

## Running

The fair Push-T pipeline (1000 expert demonstrations -> pretraining on them alone -> serial
practice) is `python main.py run=gcsearch_pusht_expert`, or the same as three dependent jobs:
`scripts/local/gcsearch_expert_pipeline.sh` (`configs/gcsearch/pusht_expert.yaml`). The older `pusht.yaml` pretrains on the prototype's
self-play data, which came from ~61k episodes of parallel practice; use it for development only.

```
python main.py run=gcsearch_pusht                                   # pretrain, then practice
sbatch scripts/local/gcsearch.sbatch run=gcsearch_pusht experiment.tasks=[pretrain]
sbatch --gres=shard:1 scripts/local/gcsearch.sbatch run=gcsearch_pusht experiment.tasks=[practice]
sbatch --array=0-3 --gres=shard:1 scripts/local/gcsearch.sbatch run=gcsearch_pusht experiment.tasks=[practice] gcsearch.search.max_depth=1
python main.py run=gcsearch_offline gcsearch.baseline.method=gciql seed=1
python main.py run=gcsearch_pusht gcsearch=ocbench_state            # the same stages in another env
```

Configs: `configs/gcsearch/{pusht,pusht_expert,ocbench_state,ocbench_pixels}.yaml`, the
`gcsearch:` section; any key can be overridden as `gcsearch.a.b=value` (`++gcsearch.a.b=value`
for a knob the YAML leaves at its code default), and the run's `seed` seeds it. A practice run writes `log.json` (per-episode rows and every
evaluation), `best.pt`, `last.pt`, `final.pt` to `practice.out_dir`, and logs to wandb
project `thesis-gcsearch`. Evaluation scores every planner in `eval.planners` on fixed
uniformly random tasks in a separate batched env.
